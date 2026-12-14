import logging

import pandas as pd
import pytest

from depression_classification.data.loader import load_csv
from depression_classification.preprocessing.data_checks import (
    handle_duplicates,
    remove_unnecessary_columns,
)


def test_load_csv_maps_headers_by_name(tmp_path):
    path = tmp_path / "data.csv"
    pd.DataFrame({"Depression": [1], "Age": [25], "Name": ["A"]}).to_csv(path, index=False)

    result = load_csv(path, ["name", "age", "depression"])

    assert result.to_dict("records") == [{"name": "A", "age": 25, "depression": 1}]
    with pytest.raises(KeyError):
        load_csv(path, ["missing"])


def test_remove_duplicates_without_identifiers():
    data = pd.DataFrame({
        "id": [1, 2, 3],
        "name": ["A", "B", "C"],
        "age": [20, 20, 30],
        "depression": [1, 1, 0],
    })
    logger = logging.getLogger("test-data")

    cleaned = remove_unnecessary_columns(data, logger, ["id", "name"])
    result = handle_duplicates(cleaned, logger)

    assert result.to_dict("records") == [
        {"age": 20, "depression": 1},
        {"age": 30, "depression": 0},
    ]
