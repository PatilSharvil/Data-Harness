from __future__ import annotations

import json

import pandas as pd

import dataharness.cli as cli
from tests.fakes import ScriptedModel, ai_tool_calls, finish_message


def _write_csv_and_env(tmp_path, *, with_env: bool = True):
    csv_path = tmp_path / "sales.csv"
    pd.DataFrame({"region": ["North", "South"], "revenue": [10, 20]}).to_csv(
        csv_path, index=False
    )
    env_file = tmp_path / "missing.env"
    if with_env:
        env_path = tmp_path / ".env"
        env_path.write_text(
            "OPENROUTER_API_KEY=test-key\nOPENROUTER_MODEL=fake/model\n",
            encoding="utf-8",
        )
        env_file = env_path
    return csv_path, env_file


def test_cli_missing_configuration_returns_2_without_running(tmp_path, monkeypatch, capsys):
    for name in ("OPENROUTER_API_KEY", "OPENROUTER_MODEL"):
        monkeypatch.delenv(name, raising=False)
    csv_path, env_file = _write_csv_and_env(tmp_path, with_env=False)
    runs_dir = tmp_path / "runs"

    code = cli.main(
        [
            "run",
            str(csv_path),
            "How many rows?",
            "--runs-dir",
            str(runs_dir),
            "--env-file",
            str(env_file),
        ]
    )

    assert code == 2
    captured = capsys.readouterr()
    assert "Missing required setting(s)" in captured.err
    assert "OPENROUTER_API_KEY" in captured.err
    assert "OPENROUTER_MODEL" in captured.err
    assert captured.out == ""
    assert not runs_dir.exists()


def test_cli_bad_table_spec_returns_2_before_model_call(tmp_path, monkeypatch, capsys):
    csv_path, env_file = _write_csv_and_env(tmp_path)
    runs_dir = tmp_path / "runs"
    called = {"value": False}

    def fail_if_called(config):
        called["value"] = True
        raise AssertionError("The model must not be built for invalid arguments.")

    monkeypatch.setattr(cli, "build_chat_model", fail_if_called)

    code = cli.main(
        [
            "run",
            str(csv_path),
            "How many rows?",
            "--table",
            "not-a-name-value",
            "--runs-dir",
            str(runs_dir),
            "--env-file",
            str(env_file),
        ]
    )

    assert code == 2
    assert called["value"] is False
    assert "NAME=PATH" in capsys.readouterr().err
    assert not runs_dir.exists()


def test_cli_runs_end_to_end_with_injected_model_and_formats_result(
    tmp_path, monkeypatch, capsys
):
    csv_path, env_file = _write_csv_and_env(tmp_path)
    runs_dir = tmp_path / "runs"
    fake = ScriptedModel(
        [
            ai_tool_calls([("profile_data", {})], id_prefix="profile"),
            finish_message("The table has 2 rows.", call_id="finish"),
        ]
    )
    captured = {}

    def fake_builder(llm_config):
        captured["model"] = llm_config.model
        return fake

    monkeypatch.setattr(cli, "build_chat_model", fake_builder)

    code = cli.main(
        [
            "run",
            str(csv_path),
            "How",
            "many",
            "rows?",
            "--runs-dir",
            str(runs_dir),
            "--env-file",
            str(env_file),
            "--max-steps",
            "3",
        ]
    )

    assert code == 0
    output = capsys.readouterr().out
    assert "Status: finished" in output
    assert "Verdict: verified" in output
    assert "Steps: 2" in output
    assert "Checks:" in output
    assert "[PASS] numeric_grounding" in output
    assert "Answer:" in output
    assert "The table has 2 rows." in output
    assert "Trace:" in output
    assert "Report:" in output
    assert captured["model"] == "fake/model"
    assert len(fake.calls) == 2
    assert fake.calls[0][-1].content == "How many rows?"

    run_dirs = list(runs_dir.iterdir())
    assert len(run_dirs) == 1
    report = json.loads((run_dirs[0] / "report.json").read_text(encoding="utf-8"))
    assert report["status"] == "finished"
    assert report["verdict"] == "verified"
    assert report["max_steps"] == 3
    assert report["model"] == "fake/model"
    assert report["features"] == {
        "checks": True,
        "repair": True,
        "clarification": True,
    }
    assert (run_dirs[0] / "trace.jsonl").is_file()


def test_cli_table_flag_loads_extra_table_for_tools(tmp_path, monkeypatch, capsys):
    csv_path, env_file = _write_csv_and_env(tmp_path)
    regions_path = tmp_path / "regions.csv"
    pd.DataFrame(
        {"region": ["North", "South"], "manager": ["Asha", "Ben"]}
    ).to_csv(regions_path, index=False)
    runs_dir = tmp_path / "runs"
    fake = ScriptedModel(
        [
            ai_tool_calls([("profile_data", {"table": "regions"})], id_prefix="p"),
            finish_message("Regions are managed by Asha and Ben.", call_id="f"),
        ]
    )
    monkeypatch.setattr(cli, "build_chat_model", lambda llm_config: fake)

    code = cli.main(
        [
            "run",
            str(csv_path),
            "Who manages each region?",
            "--table",
            f"regions={regions_path}",
            "--runs-dir",
            str(runs_dir),
            "--env-file",
            str(env_file),
        ]
    )

    assert code == 0
    output = capsys.readouterr().out
    assert "Status: finished" in output
    observation = fake.calls[1][-1]
    assert observation.name == "profile_data"
    assert observation.status == "success"
    payload = json.loads(observation.content)
    assert payload["table"] == "regions"
    assert payload["rows"] == 2
    assert payload["column_names"] == ["region", "manager"]


def test_cli_returns_1_and_prints_reason_when_model_fails(tmp_path, monkeypatch, capsys):
    csv_path, env_file = _write_csv_and_env(tmp_path)
    runs_dir = tmp_path / "runs"
    fake = ScriptedModel([RuntimeError("network is down")])
    monkeypatch.setattr(cli, "build_chat_model", lambda llm_config: fake)

    code = cli.main(
        [
            "run",
            str(csv_path),
            "How many rows?",
            "--runs-dir",
            str(runs_dir),
            "--env-file",
            str(env_file),
        ]
    )

    assert code == 1
    output = capsys.readouterr().out
    assert "Status: error" in output
    assert "No final answer." in output
    assert "network is down" in output
    assert "Trace:" in output
