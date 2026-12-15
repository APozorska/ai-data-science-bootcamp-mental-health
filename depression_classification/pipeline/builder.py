from sklearn.pipeline import Pipeline

from depression_classification.models.models import get_model
from depression_classification.preprocessing.preprocessor_custom import get_custom_preprocessor
from depression_classification.preprocessing.preprocessor_flagger import (
    get_conditional_flagger,
    get_inconsistency_flagger,
)
from depression_classification.preprocessing.preprocessor_standard import get_standard_preprocessor


def build_pipeline(config: dict, model_name: str, feature_groups: dict[str, list[str]]):
    standard_preprocessor = get_standard_preprocessor(
        feature_groups["num_standard"],
        feature_groups["num_custom"],
        feature_groups["cat_multiclass"],
        feature_groups["cat_highcard"],
        feature_groups["cat_binary"],
        random_state=config["data_split"]["random_state"],
    )
    feature_selector = ("feature_selector", "passthrough")
    model = get_model(model_name, config["models"][model_name]["params"])

    return Pipeline([
        get_inconsistency_flagger(),
        get_conditional_flagger(config["flagging_map"]),
        get_custom_preprocessor(),
        standard_preprocessor,
        feature_selector,
        model,
    ])

