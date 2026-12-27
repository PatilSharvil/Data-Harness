from __future__ import annotations

import pandas as pd
import pytest

from dataharness.dataset import load_dataset
from dataharness.errors import DataLoadError


def test_load_dataset_keeps_primary_and_extra_tables(tmp_path):
    main = tmp_path / "sales.csv"
    extra = tmp_path / "regions.csv"
    main.write_text("region,revenue\nNorth,10\nSouth,20\n", encoding="utf-8")
    extra.write_text("region,manager\nNorth,Asha\nSouth,Ben\n", encoding="utf-8")

    dataset = load_dataset(main, {"regions": extra})

    assert dataset.names == ["data", "regions"]
    assert dataset.frame("data")["revenue"].tolist() == [10, 20]
    assert dataset.frame("regions")["manager"].tolist() == ["Asha", "Ben"]
    overview = dataset.overview()
    assert 'Table "data": 2 rows' in overview
    assert 'Table "regions": 2 rows' in overview
    assert "manager (str)" in overview


def test_unknown_table_lists_available_names(sales_dataset):
    with pytest.raises(DataLoadError) as excinfo:
        sales_dataset.frame("missing")
    message = str(excinfo.value)
    assert "missing" in message
    assert "data" in message


def test_invalid_extra_table_names_are_rejected(tmp_path):
    main = tmp_path / "sales.csv"
    main.write_text("x\n1\n", encoding="utf-8")

    with pytest.raises(DataLoadError):
        load_dataset(main, {"bad-name": main})
    with pytest.raises(DataLoadError):
        load_dataset(main, {"data": main})
    with pytest.raises(DataLoadError):
        load_dataset(main, {"9lives": main})


def test_missing_and_empty_csv_files_raise_load_errors(tmp_path):
    with pytest.raises(DataLoadError) as missing:
        load_dataset(tmp_path / "nope.csv")
    assert "was not found" in str(missing.value)

    empty = tmp_path / "empty.csv"
    empty.write_text("", encoding="utf-8")
    with pytest.raises(DataLoadError):
        load_dataset(empty)


def test_csv_with_headers_only_is_allowed(tmp_path):
    path = tmp_path / "empty_rows.csv"
    path.write_text("region,revenue\n", encoding="utf-8")

    dataset = load_dataset(path)

    assert dataset.frame().empty
    assert list(dataset.frame().columns) == ["region", "revenue"]
    assert isinstance(dataset.frame(), pd.DataFrame)
