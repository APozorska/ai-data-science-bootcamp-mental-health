from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

import yaml

from depression_classification.utils.settings import CFG_PATH

SUPPORTED_MODEL_NAMES = {"logistic_regression", "random_forest"}


class ConfigurationError(ValueError):
    """Raised when a configuration file is malformed or invalid."""


@dataclass
class FeatureGroups:
    cat_binary_features: list[str]
    cat_multiclass_features: list[str]
    cat_highcard_features: list[str]
    num_standard_features: list[str]
    num_custom_features: list[str]


@dataclass
class DataConfig:
    raw_data_path: Path
    external_data_path: Path
    data_splitted_train_path: Path
    data_splitted_val_path: Path
    data_splitted_test_path: Path
    target_col: str
    columns: list[str]
    features: FeatureGroups


@dataclass
class DataSplitConfig:
    test_size: float
    val_size: float
    random_state: int


@dataclass
class FeatureSelectionConfig:
    estimator: str
    estimator_params: dict[str, Any]
    params: dict[str, Any]
    params_grid: dict[str, list[Any]]


@dataclass
class ModelConfig:
    name: str
    params: dict[str, Any]
    params_grid: dict[str, list[Any]]
    model_output_path: Path
    metadata_output_path: Path


@dataclass
class ModelsConfig:
    output_dir: Path
    to_test: list[str]
    primary_scoring: str
    estimators: dict[str, ModelConfig]


@dataclass
class CrossValidationConfig:
    n_splits: int
    shuffle: bool
    random_state: int


@dataclass
class OutputsConfig:
    models_selection_output_path: Path
    final_metadata_output_path: Path
    final_model_output_path: Path
    final_evaluation_output_path: Path
    predictions_output_path: Path


@dataclass
class RelationalImputationConfig:
    step_name: str
    columns: list[str]
    condition_col: str
    condition_value: str
    strategy: str
    fill_value: Any = None


@dataclass
class FeatureCombinationConfig:
    step_name: str
    output_name: str
    columns: list[str]
    strategy: str


@dataclass
class FeatureEngineeringConfig:
    student_label: str
    working_professional_label: str
    not_applicable_value: int | float
    rare_category_min_count: int
    rare_category_columns: list[str]
    other_category_label: str
    category_mappings: dict[str, dict[str, list[str]]]
    categorical_imputations: list[RelationalImputationConfig]
    relational_imputations: list[RelationalImputationConfig]
    feature_combinations: list[FeatureCombinationConfig]


@dataclass
class AppConfig:
    data: DataConfig
    data_split: DataSplitConfig
    feature_selection: FeatureSelectionConfig
    models: ModelsConfig
    cross_validation: CrossValidationConfig
    outputs: OutputsConfig
    flagging_map: dict[str, Any]
    feature_engineering: FeatureEngineeringConfig


def _mapping(value: Any, context: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise ConfigurationError(f"{context} must be a mapping.")
    return value


def _required(mapping: Mapping[str, Any], key: str, context: str) -> Any:
    if key not in mapping:
        raise ConfigurationError(f"Missing required configuration key: {context}.{key}")
    return mapping[key]


def _string(value: Any, context: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ConfigurationError(f"{context} must be a non-empty string.")
    return value


def _path(mapping: Mapping[str, Any], key: str, context: str) -> Path:
    return Path(_string(_required(mapping, key, context), f"{context}.{key}"))


def _string_list(value: Any, context: str) -> list[str]:
    if not isinstance(value, list) or not all(isinstance(item, str) for item in value):
        raise ConfigurationError(f"{context} must be a list of strings.")
    return value


def _parameter_grid(value: Any, context: str) -> dict[str, list[Any]]:
    grid = _mapping(value, context)
    parsed = {}
    for key, candidates in grid.items():
        if not isinstance(candidates, list) or not candidates:
            raise ConfigurationError(f"{context}.{key} must be a non-empty list.")
        parsed[_string(key, context)] = candidates
    return parsed


def _parse_relational_imputations(
    raw: Any,
    context: str,
    allow_empty: bool = False,
) -> list[RelationalImputationConfig]:
    if not isinstance(raw, list):
        raise ConfigurationError(f"{context} must be a list.")
    if not raw and not allow_empty:
        raise ConfigurationError(f"{context} must contain at least one entry.")
    imputations = []
    for index, item in enumerate(raw):
        item_context = f"{context}[{index}]"
        item_values = _mapping(item, item_context)
        strategy = _string(_required(item_values, "strategy", item_context), f"{item_context}.strategy")
        if strategy not in {"constant", "median", "most_frequent"}:
            raise ConfigurationError(f"{item_context}.strategy is not supported.")
        if strategy == "constant" and (
            "fill_value" not in item_values or item_values["fill_value"] is None
        ):
            raise ConfigurationError(f"{item_context}.fill_value is required for constant imputation.")
        imputations.append(RelationalImputationConfig(
            step_name=_string(_required(item_values, "step_name", item_context), f"{item_context}.step_name"),
            columns=_string_list(_required(item_values, "columns", item_context), f"{item_context}.columns"),
            condition_col=_string(_required(item_values, "condition_col", item_context), f"{item_context}.condition_col"),
            condition_value=_string(_required(item_values, "condition_value", item_context), f"{item_context}.condition_value"),
            strategy=strategy,
            fill_value=item_values.get("fill_value"),
        ))
    return imputations


def _parse_feature_engineering(raw: Any) -> FeatureEngineeringConfig:
    context = "feature_engineering"
    values = _mapping(raw, context)
    occupation = _mapping(_required(values, "occupation_labels", context), f"{context}.occupation_labels")

    mappings = _mapping(_required(values, "category_mappings", context), f"{context}.category_mappings")
    category_mappings = {}
    for column, categories in mappings.items():
        column_name = _string(column, f"{context}.category_mappings key")
        category_map = _mapping(categories, f"{context}.category_mappings.{column_name}")
        category_mappings[column_name] = {}
        for category, variants in category_map.items():
            category_name = _string(category, f"{context}.category_mappings.{column_name} key")
            category_mappings[column_name][category_name] = _string_list(
                variants,
                f"{context}.category_mappings.{column_name}.{category_name}",
            )

    categorical_imputations = _parse_relational_imputations(
        _required(values, "categorical_imputations", context),
        f"{context}.categorical_imputations",
        allow_empty=True,
    )
    imputations = _parse_relational_imputations(
        _required(values, "relational_imputations", context),
        f"{context}.relational_imputations",
    )

    raw_combinations = _required(values, "feature_combinations", context)
    if not isinstance(raw_combinations, list):
        raise ConfigurationError(f"{context}.feature_combinations must be a list.")
    if not raw_combinations:
        raise ConfigurationError(f"{context}.feature_combinations must contain at least one entry.")
    combinations = []
    for index, item in enumerate(raw_combinations):
        item_context = f"{context}.feature_combinations[{index}]"
        item_values = _mapping(item, item_context)
        columns = _string_list(_required(item_values, "columns", item_context), f"{item_context}.columns")
        if len(columns) != 2:
            raise ConfigurationError(f"{item_context}.columns must contain exactly two feature names.")
        strategy = _string(_required(item_values, "strategy", item_context), f"{item_context}.strategy")
        if strategy not in {"max", "min", "sum", "mean"}:
            raise ConfigurationError(f"{item_context}.strategy is not supported.")
        combinations.append(FeatureCombinationConfig(
            step_name=_string(_required(item_values, "step_name", item_context), f"{item_context}.step_name"),
            output_name=_string(_required(item_values, "output_name", item_context), f"{item_context}.output_name"),
            columns=columns,
            strategy=strategy,
        ))

    sentinel = _required(values, "not_applicable_value", context)
    if not isinstance(sentinel, (int, float)) or isinstance(sentinel, bool):
        raise ConfigurationError(f"{context}.not_applicable_value must be numeric.")
    rare_min_count = _required(values, "rare_category_min_count", context)
    if not isinstance(rare_min_count, int) or isinstance(rare_min_count, bool) or rare_min_count < 1:
        raise ConfigurationError(f"{context}.rare_category_min_count must be a positive integer.")

    return FeatureEngineeringConfig(
        student_label=_string(_required(occupation, "student", f"{context}.occupation_labels"), f"{context}.occupation_labels.student"),
        working_professional_label=_string(_required(occupation, "working_professional", f"{context}.occupation_labels"), f"{context}.occupation_labels.working_professional"),
        not_applicable_value=sentinel,
        rare_category_min_count=rare_min_count,
        rare_category_columns=_string_list(
            _required(values, "rare_category_columns", context),
            f"{context}.rare_category_columns",
        ),
        other_category_label=_string(_required(values, "other_category_label", context), f"{context}.other_category_label"),
        category_mappings=category_mappings,
        categorical_imputations=categorical_imputations,
        relational_imputations=imputations,
        feature_combinations=combinations,
    )


def parse_config(raw: Any) -> AppConfig:
    root = _mapping(raw, "config")
    data_raw = _mapping(_required(root, "data", "config"), "data")
    features_raw = _mapping(_required(data_raw, "features", "data"), "data.features")
    columns = _string_list(_required(data_raw, "columns", "data"), "data.columns")
    target_col = _string(_required(data_raw, "target_col", "data"), "data.target_col")
    if target_col not in columns:
        raise ConfigurationError("data.target_col must be present in data.columns.")

    data = DataConfig(
        raw_data_path=_path(data_raw, "raw_data_path", "data"),
        external_data_path=_path(data_raw, "external_data_path", "data"),
        data_splitted_train_path=_path(data_raw, "data_splitted_train_path", "data"),
        data_splitted_val_path=_path(data_raw, "data_splitted_val_path", "data"),
        data_splitted_test_path=_path(data_raw, "data_splitted_test_path", "data"),
        target_col=target_col,
        columns=columns,
        features=FeatureGroups(
            cat_binary_features=_string_list(_required(features_raw, "cat_binary_features", "data.features"), "data.features.cat_binary_features"),
            cat_multiclass_features=_string_list(_required(features_raw, "cat_multiclass_features", "data.features"), "data.features.cat_multiclass_features"),
            cat_highcard_features=_string_list(_required(features_raw, "cat_highcard_features", "data.features"), "data.features.cat_highcard_features"),
            num_standard_features=_string_list(_required(features_raw, "num_standard_features", "data.features"), "data.features.num_standard_features"),
            num_custom_features=_string_list(_required(features_raw, "num_custom_features", "data.features"), "data.features.num_custom_features"),
        ),
    )

    split_raw = _mapping(_required(root, "data_split", "config"), "data_split")
    sizes = {}
    for key in ("test_size", "val_size"):
        size = _required(split_raw, key, "data_split")
        if not isinstance(size, (int, float)) or isinstance(size, bool) or not 0 < size < 1:
            raise ConfigurationError(f"data_split.{key} must be between 0 and 1.")
        sizes[key] = float(size)
    split_random_state = _required(split_raw, "random_state", "data_split")
    if not isinstance(split_random_state, int) or isinstance(split_random_state, bool):
        raise ConfigurationError("data_split.random_state must be an integer.")

    selection_raw = _mapping(_required(root, "feature_selection", "config"), "feature_selection")
    models_raw = _mapping(_required(root, "models", "config"), "models")
    model_output_dir = _path(models_raw, "output_dir", "models")
    reserved_model_keys = {"output_dir", "to_test", "scoring"}
    model_configs = {}
    for name, definition in models_raw.items():
        if name in reserved_model_keys:
            continue
        definition = _mapping(definition, f"models.{name}")
        model_name = _string(name, "models key")
        if model_name not in SUPPORTED_MODEL_NAMES:
            raise ConfigurationError(f"models.{model_name} is not a supported model.")
        model_configs[model_name] = ModelConfig(
            name=model_name,
            params=dict(_mapping(_required(definition, "params", f"models.{name}"), f"models.{name}.params")),
            params_grid=_parameter_grid(_required(definition, "params_grid", f"models.{name}"), f"models.{name}.params_grid"),
            model_output_path=model_output_dir / f"{model_name}_tuned_model.pkl",
            metadata_output_path=model_output_dir / f"{model_name}_metadata.json",
        )
    to_test = _string_list(_required(models_raw, "to_test", "models"), "models.to_test")
    if not to_test or any(name not in model_configs for name in to_test):
        raise ConfigurationError("models.to_test must list configured model names.")
    scoring_raw = _mapping(_required(models_raw, "scoring", "models"), "models.scoring")

    cv_raw = _mapping(_required(root, "cross_validation", "config"), "cross_validation")
    n_splits = _required(cv_raw, "n_splits", "cross_validation")
    if not isinstance(n_splits, int) or isinstance(n_splits, bool) or n_splits < 2:
        raise ConfigurationError("cross_validation.n_splits must be an integer of at least 2.")
    shuffle = _required(cv_raw, "shuffle", "cross_validation")
    if not isinstance(shuffle, bool):
        raise ConfigurationError("cross_validation.shuffle must be a boolean.")
    cv_random_state = _required(cv_raw, "random_state", "cross_validation")
    if not isinstance(cv_random_state, int) or isinstance(cv_random_state, bool):
        raise ConfigurationError("cross_validation.random_state must be an integer.")

    output_raw = _mapping(_required(root, "outputs", "config"), "outputs")
    flagging_map = dict(_mapping(_required(root, "flagging_map", "config"), "flagging_map"))
    feature_selection_estimator = _string(
        _required(selection_raw, "estimator", "feature_selection"),
        "feature_selection.estimator",
    )
    if feature_selection_estimator not in SUPPORTED_MODEL_NAMES:
        raise ConfigurationError("feature_selection.estimator is not a supported model.")

    return AppConfig(
        data=data,
        data_split=DataSplitConfig(
            test_size=sizes["test_size"],
            val_size=sizes["val_size"],
            random_state=split_random_state,
        ),
        feature_selection=FeatureSelectionConfig(
            estimator=feature_selection_estimator,
            estimator_params=dict(_mapping(_required(selection_raw, "estimator_params", "feature_selection"), "feature_selection.estimator_params")),
            params=dict(_mapping(_required(selection_raw, "params", "feature_selection"), "feature_selection.params")),
            params_grid=_parameter_grid(_required(selection_raw, "params_grid", "feature_selection"), "feature_selection.params_grid"),
        ),
        models=ModelsConfig(
            output_dir=model_output_dir,
            to_test=to_test,
            primary_scoring=_string(_required(scoring_raw, "primary", "models.scoring"), "models.scoring.primary"),
            estimators=model_configs,
        ),
        cross_validation=CrossValidationConfig(
            n_splits=n_splits,
            shuffle=shuffle,
            random_state=cv_random_state,
        ),
        outputs=OutputsConfig(
            models_selection_output_path=_path(output_raw, "models_selection_output_path", "outputs"),
            final_metadata_output_path=_path(output_raw, "final_metadata_output_path", "outputs"),
            final_model_output_path=_path(output_raw, "final_model_output_path", "outputs"),
            final_evaluation_output_path=_path(output_raw, "final_evaluation_output_path", "outputs"),
            predictions_output_path=_path(output_raw, "predictions_output_path", "outputs"),
        ),
        flagging_map=flagging_map,
        feature_engineering=_parse_feature_engineering(
            _required(root, "feature_engineering", "config")
        ),
    )


def load_config(config_path: str | Path | None = None) -> AppConfig:
    path = Path(config_path) if config_path is not None else Path(CFG_PATH)
    if not path.is_file():
        raise FileNotFoundError(
            f"Config file not found: {path}. "
            "Set CFG_PATH in .env or provide a valid config file path."
        )
    try:
        with path.open(encoding="utf-8") as file:
            raw_config = yaml.safe_load(file)
    except yaml.YAMLError as error:
        raise ConfigurationError(f"Invalid YAML in config file {path}: {error}") from error
    try:
        return parse_config(raw_config)
    except ConfigurationError as error:
        raise ConfigurationError(f"Invalid config file {path}: {error}") from error
