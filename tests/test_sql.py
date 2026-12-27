from __future__ import annotations

import pytest

from dataharness.errors import ToolExecutionError
from dataharness.tools.sql import execute_sql


def test_sql_join_aggregates_across_registered_tables(
    make_dataset, sales_frame, regions_frame
):
    dataset = make_dataset(sales_frame, {"regions": regions_frame})
    query = """
        SELECT r.manager, SUM(s.revenue) AS total
        FROM data AS s
        JOIN regions AS r ON s.region = r.region
        GROUP BY r.manager
        ORDER BY total DESC
    """

    result = execute_sql(dataset, query, timeout_s=2, max_rows=10)

    assert result["columns"] == ["manager", "total"]
    assert result["rows"] == [["Asha", 200.0], ["Chitra", 70.0], ["Ben", 50.0]]
    assert result["returned_rows"] == 3
    assert result["truncated"] is False


def test_sql_cte_trailing_semicolon_and_row_limit(sales_dataset):
    query = """
        WITH totals AS (
            SELECT region, SUM(revenue) AS total
            FROM data
            GROUP BY region
        )
        SELECT region, total FROM totals ORDER BY total DESC;
    """

    result = execute_sql(sales_dataset, query, timeout_s=2, max_rows=2)

    assert result["columns"] == ["region", "total"]
    assert result["rows"] == [["North", 200.0], ["East", 70.0]]
    assert result["returned_rows"] == 2
    assert result["truncated"] is True


def test_sql_returns_empty_result_with_columns(sales_dataset):
    result = execute_sql(
        sales_dataset,
        "SELECT region, revenue FROM data WHERE region = 'Nowhere'",
        timeout_s=2,
        max_rows=10,
    )
    assert result["columns"] == ["region", "revenue"]
    assert result["rows"] == []
    assert result["returned_rows"] == 0
    assert result["truncated"] is False


@pytest.mark.parametrize(
    ("query", "fragment"),
    [
        ("", "empty"),
        ("SELECT 1; SELECT 2", "exactly one"),
        ("CREATE TABLE copied AS SELECT * FROM data", "read-only"),
        ("COPY data TO 'out.csv'", "read-only"),
        ("PRAGMA show_tables", "read-only"),
        ("ATTACH ':memory:' AS other", "read-only"),
        ("INSTALL httpfs", "read-only"),
        ("SELECT * FROM missing_table", "SQL error"),
    ],
)
def test_sql_rejects_writes_and_multiple_statements(sales_dataset, query, fragment):
    with pytest.raises(ToolExecutionError) as excinfo:
        execute_sql(sales_dataset, query, timeout_s=2, max_rows=10)
    assert fragment.lower() in str(excinfo.value).lower()


def test_sql_blocks_external_file_reads(sales_dataset, tmp_path):
    secret = tmp_path / "secret.csv"
    secret.write_text("x\n1\n", encoding="utf-8")
    query = f"SELECT * FROM read_csv_auto('{secret.as_posix()}')"

    with pytest.raises(ToolExecutionError) as excinfo:
        execute_sql(sales_dataset, query, timeout_s=2, max_rows=10)

    assert "SQL error" in str(excinfo.value)


def test_sql_timeout_interrupts_expensive_query(sales_dataset):
    query = (
        "SELECT SUM(a.range * b.range) AS total "
        "FROM range(20000) AS a, range(20000) AS b"
    )

    with pytest.raises(ToolExecutionError) as excinfo:
        execute_sql(sales_dataset, query, timeout_s=0.05, max_rows=10)

    assert "timed out" in str(excinfo.value).lower()
