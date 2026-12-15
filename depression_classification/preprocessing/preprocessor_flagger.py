from depression_classification.preprocessing.custom_transformers.flagging import (
    ConditionalFlagger,
    InconsistencyFlagger
)
from depression_classification.utils.config import FeatureEngineeringConfig


def get_conditional_flagger(flagging_map: dict) -> tuple[str, ConditionalFlagger]:
    return "conditional_flagger", ConditionalFlagger(flagging_map)


def get_inconsistency_flagger(
    config: FeatureEngineeringConfig,
) -> tuple[str, InconsistencyFlagger]:
    return "inconsistency_flagger", InconsistencyFlagger(
        student_label=config.student_label,
        working_professional_label=config.working_professional_label,
    )
