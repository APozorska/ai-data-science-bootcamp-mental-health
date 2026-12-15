from sklearn.pipeline import Pipeline

from depression_classification.utils.config import FeatureEngineeringConfig
from depression_classification.preprocessing.custom_transformers.imputation import RelationalImputer
from depression_classification.preprocessing.custom_transformers.category_transformers import (
    FeatureCategoryMapper,
    RareCategoryCombiner
)
from depression_classification.preprocessing.custom_transformers.numerical_combination import FeatureCombiner
from depression_classification.preprocessing.custom_transformers.category_cleaning import (
    clean_category,
)


def get_custom_cat_pipe(config: FeatureEngineeringConfig):
    return Pipeline([
        (item.step_name, RelationalImputer(
            cols_to_impute=item.columns,
            condition_col=item.condition_col,
            condition_value=item.condition_value,
            strategy=item.strategy,
            fill_value=item.fill_value,
        ))
        for item in config.categorical_imputations
    ] + [
        ('cat_rare_combiner', RareCategoryCombiner(
            columns=config.rare_category_columns,
            min_count=config.rare_category_min_count,
            other_label=config.other_category_label,
        )),
        ('cat_mapper', FeatureCategoryMapper(
            mappings=config.category_mappings,
            other_value=config.other_category_label,
            clean_func=clean_category
        )),
    ])


def get_custom_num_pipe(config: FeatureEngineeringConfig):
    return Pipeline([
        (item.step_name, RelationalImputer(
            cols_to_impute=item.columns,
            condition_col=item.condition_col,
            condition_value=item.condition_value,
            strategy=item.strategy,
            fill_value=item.fill_value,
        ))
        for item in config.relational_imputations
    ])


def get_feature_combiner_pipe(config: FeatureEngineeringConfig):
    return Pipeline([
        (item.step_name, FeatureCombiner(
            col1=item.columns[0],
            col2=item.columns[1],
            strategy=item.strategy,
            new_col_name=item.output_name,
        ))
        for item in config.feature_combinations
    ])


def get_custom_preprocessor(config: FeatureEngineeringConfig):
    transformer = Pipeline([
        ('custom_cat', get_custom_cat_pipe(config)),
        ('custom_num', get_custom_num_pipe(config)),
        ('feature_combiner', get_feature_combiner_pipe(config))
    ])
    return "custom_preprocessor", transformer
