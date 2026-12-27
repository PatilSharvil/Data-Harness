"""Load CSV files into named in-memory tables shared by all data tools."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from dataharness.errors import DataLoadError

PRIMARY_TABLE = "data"
_TABLE_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass
class Table:
    name: str
    path: Path
    frame: pd.DataFrame


@dataclass
class Dataset:
    """Named tables. The main CSV is always called ``data``."""

    tables: dict[str, Table]

    @property
    def names(self) -> list[str]:
        return list(self.tables)

    def get(self, name: str = PRIMARY_TABLE) -> Table:
        try:
            return self.tables[name]
        except KeyError as exc:
            available = ", ".join(self.names)
            raise DataLoadError(
                f"Unknown table {name!r}. Available tables: {available}."
            ) from exc

    def frame(self, name: str = PRIMARY_TABLE) -> pd.DataFrame:
        return self.get(name).frame

    def overview(self) -> str:
        """A short description of the tables for the system prompt."""

        lines: list[str] = []
        for table in self.tables.values():
            columns = ", ".join(
                f"{column} ({dtype})"
                for column, dtype in table.frame.dtypes.items()
            )
            lines.append(
                f'- Table "{table.name}": {len(table.frame)} rows; columns: {columns}'
            )
        return "\n".join(lines)


def _read_csv(name: str, path: Path) -> Table:
    resolved = path.expanduser().resolve()
    if not resolved.is_file():
        raise DataLoadError(f"CSV file for table {name!r} was not found: {resolved}")
    try:
        frame = pd.read_csv(resolved)
    except Exception as exc:
        raise DataLoadError(f"Could not read CSV {resolved}: {exc}") from exc
    return Table(name=name, path=resolved, frame=frame)


def load_dataset(
    main_csv: str | Path,
    extra_tables: Mapping[str, str | Path] | None = None,
) -> Dataset:
    """Load the primary CSV and optional named extra tables."""

    tables: dict[str, Table] = {PRIMARY_TABLE: _read_csv(PRIMARY_TABLE, Path(main_csv))}
    for name, path in (extra_tables or {}).items():
        if not _TABLE_NAME.match(name):
            raise DataLoadError(
                f"Invalid table name {name!r}. Use letters, digits and underscores, "
                "and start with a letter or underscore."
            )
        if name == PRIMARY_TABLE:
            raise DataLoadError(
                "The primary CSV is already loaded as 'data'; choose another name "
                "for an extra table."
            )
        tables[name] = _read_csv(name, Path(path))
    return Dataset(tables=tables)
