from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path

import pandas as pd
import pytest

from dataharness.config import HarnessConfig
from dataharness.dataset import Dataset, load_dataset


@pytest.fixture
def make_dataset(tmp_path: Path) -> Callable[..., Dataset]:
    """Write DataFrames as CSVs and load them through the real loader."""

    counter = {"value": 0}

    def _make(
        main: pd.DataFrame,
        extras: Mapping[str, pd.DataFrame] | None = None,
    ) -> Dataset:
        counter["value"] += 1
        folder = tmp_path / f"inputs-{counter['value']}"
        folder.mkdir()
        main_path = folder / "main.csv"
        main.to_csv(main_path, index=False)
        extra_paths: dict[str, Path] = {}
        for name, frame in (extras or {}).items():
            path = folder / f"{name}.csv"
            frame.to_csv(path, index=False)
            extra_paths[name] = path
        return load_dataset(main_path, extra_paths)

    return _make


@pytest.fixture
def sales_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "order_id": [1, 2, 3, 4],
            "region": ["North", "South", "North", "East"],
            "product": ["Widget", "Gadget", "Widget", "Gadget"],
            "revenue": [100.0, 50.0, 100.0, 70.0],
        }
    )


@pytest.fixture
def regions_frame() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "region": ["North", "South", "East", "West"],
            "manager": ["Asha", "Ben", "Chitra", "Dev"],
        }
    )


@pytest.fixture
def sales_dataset(make_dataset: Callable[..., Dataset], sales_frame: pd.DataFrame) -> Dataset:
    return make_dataset(sales_frame)


@pytest.fixture
def config(tmp_path: Path) -> HarnessConfig:
    return HarnessConfig(
        runs_dir=tmp_path / "runs",
        sql_timeout_s=3.0,
        python_timeout_s=15.0,
    )
