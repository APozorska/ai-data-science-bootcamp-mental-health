from sklearn.pipeline import Pipeline

from depression_classification.preprocessing.custom_transformers.imputation import RelationalImputer
from depression_classification.preprocessing.custom_transformers.category_transformers import (
    FeatureCategoryMapper,
    RareCategoryCombiner
)
from depression_classification.preprocessing.custom_transformers.numerical_combination import FeatureCombiner
from depression_classification.preprocessing.custom_transformers.constants import (
    NOT_APPLICABLE_VALUE,
    STUDENT,
    WORKING_PROFESSIONAL,
    clean_category,
    mappings,
)


def get_custom_cat_pipe():
    return Pipeline([
        ('cat_imputer_students', RelationalImputer(
            cols_to_impute=['profession'],
            condition_col='occupation_status',
            condition_value=STUDENT,
            fill_value=STUDENT
        )),
        ('cat_rare_combiner', RareCategoryCombiner(
            columns=['profession', 'city'],
            min_count=10,
            other_label='other'
        )),
        ('cat_mapper', FeatureCategoryMapper(
            mappings=mappings,
            other_value='other',
            clean_func=clean_category
        )),
    ])


def get_custom_num_pipe():
    return Pipeline([
        ('num_imputer_students_const', RelationalImputer(
            cols_to_impute=['work_pressure', 'job_satisfaction'],
            condition_col='occupation_status',
            condition_value=STUDENT,
            strategy='constant',
            fill_value=NOT_APPLICABLE_VALUE,
        )),
        ('num_imputer_workers_const', RelationalImputer(
            cols_to_impute=['academic_pressure', 'study_satisfaction', 'cgpa'],
            condition_col='occupation_status',
            condition_value=WORKING_PROFESSIONAL,
            strategy='constant',
            fill_value=NOT_APPLICABLE_VALUE,
        )),
        ('num_imputer_students_median', RelationalImputer(
            cols_to_impute=['academic_pressure', 'study_satisfaction', 'cgpa'],
            condition_col='occupation_status',
            condition_value=STUDENT,
            strategy='median'
        )),
        ('num_imputer_workers_median', RelationalImputer(
            cols_to_impute=['work_pressure', 'job_satisfaction'],
            condition_col='occupation_status',
            condition_value=WORKING_PROFESSIONAL,
            strategy='median'
        )),
    ])


def get_feature_combiner_pipe():
    return Pipeline([
        ('num_feature_combiner_satisfaction', FeatureCombiner(
            col1='job_satisfaction', col2='study_satisfaction',
            strategy='max',
            new_col_name='job_study_satisfaction'
        )),
        ('num_feature_combiner_pressure', FeatureCombiner(
            col1='work_pressure', col2='academic_pressure',
            strategy='max',
            new_col_name='work_academic_stress'
        )),
    ])


def get_custom_preprocessor():
    transformer = Pipeline([
        ('custom_cat', get_custom_cat_pipe()),
        ('custom_num', get_custom_num_pipe()),
        ('feature_combiner', get_feature_combiner_pipe())
    ])
    return "custom_preprocessor", transformer
