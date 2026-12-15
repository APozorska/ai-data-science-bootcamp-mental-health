import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from depression_classification.preprocessing.custom_transformers.feature_names import (
    get_feature_names_out,
)


class InconsistencyFlagger(BaseEstimator, TransformerMixin):
    """
    Adds an 'inconsistency_flag' column to the DataFrame, marking rows with logical inconsistencies
    based on pressure, satisfaction, and occupation/profession fields.
    """
    def __init__(
        self,
        student_label: str,
        working_professional_label: str,
    ):
        self.student_label = student_label
        self.working_professional_label = working_professional_label

    def fit(self, X: pd.DataFrame, y=None):
        required_columns = {
            "work_pressure", "academic_pressure", "study_satisfaction",
            "job_satisfaction", "occupation_status", "profession",
        }
        missing_columns = required_columns - set(X.columns)
        if missing_columns:
            raise ValueError(f"Missing inconsistency columns: {missing_columns}")
        self.feature_names_in_ = X.columns.to_numpy(dtype=object)
        return self

    def get_feature_names_out(self, input_features=None):
        return get_feature_names_out(self, input_features, ("inconsistency_flag",))

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X['inconsistency_flag'] = (
            ((X['work_pressure'] > 0) & (X['academic_pressure'] > 0)).astype(int) +
            ((X['study_satisfaction'] > 0) & (X['job_satisfaction'] > 0)).astype(int) +
            (
                ((X['occupation_status'] == self.working_professional_label) & (X['profession'] == self.student_label)) |
                ((X['occupation_status'] == self.student_label) & (X['profession'] != self.student_label) & (X['profession'].notna()))
            ).astype(int)
        )
        return X


class ConditionalFlagger(BaseEstimator, TransformerMixin):
    """
    Adds binary flag columns for missing values in specified columns, using user-defined conditional rules.
    Flags are set as 'not applicable' or 'imputed' depending on another column's value, as defined in the flagging_map dictionary.
    """
    def __init__(self, flagging_map, suffix_map=None):
        self.flagging_map = flagging_map
        self.suffix_map = suffix_map

    def fit(self, X: pd.DataFrame, y=None):
        self.feature_names_in_ = X.columns.to_numpy(dtype=object)
        self.suffix_map_ = self.suffix_map or {
            'not_applicable': '_not_applicable',
            'imputed': '_imputed',
        }
        missing_columns = set(self.flagging_map) - set(X.columns)
        missing_columns.update(
            condition_column
            for conditions in self.flagging_map.values()
            for condition in conditions.values()
            for condition_column in condition
            if condition_column not in X.columns
        )
        if missing_columns:
            raise ValueError(f"Missing flagging columns: {missing_columns}")

        unsupported_flags = {
            flag_type
            for conditions in self.flagging_map.values()
            for flag_type in conditions
            if flag_type not in self.suffix_map_
        }
        if unsupported_flags:
            raise ValueError(f"Unsupported flag types: {unsupported_flags}")
        return self

    def get_feature_names_out(self, input_features=None):
        added_features = tuple(
            f"{column}{self.suffix_map_[flag_type]}"
            for column, conditions in self.flagging_map.items()
            for flag_type in conditions
        )
        return get_feature_names_out(self, input_features, added_features)

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col, conditions in self.flagging_map.items():
            for flag_type, cond in conditions.items():
                cond_col, cond_val = list(cond.items())[0]
                mask = (X[cond_col] == cond_val) & (X[col].isna())
                flag_col = f"{col}{self.suffix_map_[flag_type]}"
                X[flag_col] = 0
                X.loc[mask, flag_col] = 1
        return X

