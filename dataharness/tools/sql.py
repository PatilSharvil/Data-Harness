"""run_sql: one read-only DuckDB SELECT over the loaded tables."""

from __future__ import annotations

import threading
from typing import Any

import duckdb
from langchain_core.tools import BaseTool, tool

from dataharness.dataset import Dataset
from dataharness.errors import ToolExecutionError
from dataharness.jsonutil import jsonable
from dataharness.tools.context import ToolContext


def execute_sql(
    dataset: Dataset,
    query: str,
    *,
    timeout_s: float = 10.0,
    max_rows: int = 200,
) -> dict[str, Any]:
    text = query.strip()
    if not text:
        raise ToolExecutionError("The SQL query is empty.")

    try:
        statements = duckdb.extract_statements(text)
    except Exception as exc:
        raise ToolExecutionError(f"SQL could not be parsed: {exc}") from exc

    if len(statements) != 1:
        raise ToolExecutionError(
            "Run exactly one SQL statement at a time; multiple statements are not allowed."
        )
    if statements[0].type != duckdb.StatementType.SELECT:
        raise ToolExecutionError(
            "Only a single read-only SELECT (or WITH ... SELECT) query is allowed."
        )

    connection = duckdb.connect(
        ":memory:",
        config={
            "enable_external_access": False,
            "autoinstall_known_extensions": False,
            "autoload_known_extensions": False,
            "allow_unsigned_extensions": False,
            "lock_configuration": True,
        },
    )

    timed_out = threading.Event()

    def interrupt() -> None:
        timed_out.set()
        try:
            connection.interrupt()
        except Exception:
            pass

    timer = threading.Timer(timeout_s, interrupt)
    timer.daemon = True
    try:
        for table in dataset.tables.values():
            connection.register(table.name, table.frame)

        timer.start()
        try:
            cursor = connection.execute(text)
            description = cursor.description or []
            columns = [str(column[0]) for column in description]
            fetched = cursor.fetchmany(max_rows + 1) if columns else []
        except Exception as exc:
            if timed_out.is_set():
                raise ToolExecutionError(
                    f"SQL query timed out after {timeout_s:g} seconds and was interrupted."
                ) from exc
            raise ToolExecutionError(f"SQL error: {exc}") from exc
    finally:
        timer.cancel()
        connection.close()

    truncated = len(fetched) > max_rows
    rows = [list(row) for row in fetched[:max_rows]]
    return jsonable(
        {
            "columns": columns,
            "rows": rows,
            "returned_rows": len(rows),
            "truncated": truncated,
        }
    )


def build_sql_tool(ctx: ToolContext) -> BaseTool:
    @tool("run_sql")
    def run_sql(query: str) -> dict[str, Any]:
        """Run one read-only SELECT (or WITH ... SELECT) query with DuckDB against
        the loaded tables. Use SQL for filters, joins and aggregations. Only
        registered table names may be referenced; writes, external files,
        extensions and network access are blocked. Results are capped at a fixed
        number of rows, so aggregate large results instead of selecting raw rows.
        """

        return execute_sql(
            ctx.dataset,
            query,
            timeout_s=ctx.config.sql_timeout_s,
            max_rows=ctx.config.max_sql_rows,
        )

    return run_sql
