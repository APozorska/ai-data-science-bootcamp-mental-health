import copy
from pathlib import Path

import pytest
import yaml

from depression_classification.utils.config import (
    ConfigurationError,
    load_config,
    parse_config,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def test_loads_quick_and_full_profiles():
    quick = load_config(PROJECT_ROOT / "config" / "config.yaml")
    full = load_config(PROJECT_ROOT / "config" / "full.yaml")

    assert quick.cross_validation.n_splits == 3
    assert full.cross_validation.n_splits == 5
    assert len(quick.models.estimators["logistic_regression"].params_grid["model__C"]) == 1
    assert len(full.models.estimators["logistic_regression"].params_grid["model__C"]) == 3
    assert quick.models.estimators["random_forest"].model_output_path == Path(
        "models/random_forest_tuned_model.pkl"
    )
    assert quick.feature_engineering.rare_category_columns == ["profession", "city"]
    assert {
        item.fill_value
        for item in quick.feature_engineering.relational_imputations
        if item.strategy == "constant"
    } == {quick.feature_engineering.not_applicable_value}


def test_parse_config_rejects_non_list_imputations():
    with (PROJECT_ROOT / "config" / "config.yaml").open(encoding="utf-8") as file:
        raw_config = copy.deepcopy(yaml.safe_load(file))
    raw_config["feature_engineering"]["relational_imputations"] = None

    with pytest.raises(ConfigurationError, match="relational_imputations must be a list"):
        parse_config(raw_config)


@pytest.mark.parametrize(
    ("section", "message"),
    [
        ("relational_imputations", "relational_imputations must contain at least one entry"),
        ("feature_combinations", "feature_combinations must contain at least one entry"),
    ],
)
def test_parse_config_rejects_empty_pipeline_steps(section, message):
    with (PROJECT_ROOT / "config" / "config.yaml").open(encoding="utf-8") as file:
        raw_config = copy.deepcopy(yaml.safe_load(file))
    raw_config["feature_engineering"][section] = []

    with pytest.raises(ConfigurationError, match=message):
        parse_config(raw_config)


def test_parse_config_rejects_unconfigured_model():
    with (PROJECT_ROOT / "config" / "config.yaml").open(encoding="utf-8") as file:
        raw_config = copy.deepcopy(yaml.safe_load(file))
    raw_config["models"]["to_test"] = ["missing_model"]

    with pytest.raises(ConfigurationError, match="models.to_test"):
        parse_config(raw_config)


def test_parse_config_rejects_unsupported_model():
    with (PROJECT_ROOT / "config" / "config.yaml").open(encoding="utf-8") as file:
        raw_config = copy.deepcopy(yaml.safe_load(file))
    raw_config["models"]["unsupported"] = raw_config["models"].pop("logistic_regression")

    with pytest.raises(ConfigurationError, match="supported model"):
        parse_config(raw_config)
