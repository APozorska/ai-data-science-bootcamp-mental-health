from sklearn.pipeline import Pipeline

from depression_classification.models.models import get_model
from depression_classification.preprocessing.preprocessor_custom import get_custom_preprocessor
from depression_classification.preprocessing.preprocessor_flagger import (
    get_conditional_flagger,
    get_inconsistency_flagger,
)
from depression_classification.preprocessing.preprocessor_standard import get_standard_preprocessor
from depression_classification.utils.config import AppConfig


def build_pipeline(config: AppConfig, model_name: str):
    features = config.data.features
    standard_preprocessor = get_standard_preprocessor(
        features.num_standard_features,
        features.num_custom_features,
        features.cat_multiclass_features,
        features.cat_highcard_features,
        features.cat_binary_features,
        random_state=config.data_split.random_state,
        other_category_label=config.feature_engineering.other_category_label,
    )
    feature_selector = ("feature_selector", "passthrough")
    model = get_model(model_name, config.models.estimators[model_name].params)

    return Pipeline([
        get_inconsistency_flagger(config.feature_engineering),
        get_conditional_flagger(config.flagging_map),
        get_custom_preprocessor(config.feature_engineering),
        standard_preprocessor,
        feature_selector,
        model,
    ])

