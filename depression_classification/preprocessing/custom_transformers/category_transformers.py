import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin

from depression_classification.preprocessing.custom_transformers.feature_names import (
    get_feature_names_out,
)


class FeatureCategoryMapper(BaseEstimator, TransformerMixin):
    def __init__(self, mappings: dict, other_value: str = "other", clean_func=None):
        """
        Maps categorical feature values to main categories using provided mappings.
        Args:
        mappings : Column to category mappings.
        other_value : Label for unmapped categories.
        clean_func : Function to normalize values before mapping.
        """
        self.mappings = mappings
        self.other_value = other_value
        self.clean_func = clean_func

    def fit(self, X: pd.DataFrame, y=None):
        missing_columns = set(self.mappings) - set(X.columns)
        if missing_columns:
            raise ValueError(f"Missing mapped columns: {missing_columns}")

        self.feature_names_in_ = X.columns.to_numpy(dtype=object)
        self.value_to_main_ = {}
        for col, mapping in self.mappings.items():
            value_to_main_col = {}
            for main_cat, variants in mapping.items():
                for v in variants:
                    key = self.clean_func(v) if self.clean_func else v
                    value_to_main_col[key] = main_cat
            self.value_to_main_[col] = value_to_main_col
        return self

    def get_feature_names_out(self, input_features=None):
        return get_feature_names_out(self, input_features)

    def transform(self, X: pd.DataFrame):
        X = X.copy()
        for col in self.mappings.keys():
            def map_func(x):
                if pd.isna(x):
                    return x
                key = self.clean_func(x) if self.clean_func else x
                return self.value_to_main_[col].get(key, self.other_value)

            X[col] = X[col].apply(map_func)
        return X


class RareCategoryCombiner(BaseEstimator, TransformerMixin):
    """
    Combines rare categories in specified categorical columns into an 'other' label.
    Args:
    columns : Columns to process.
    min_count : Minimum count to retain a category.
    other_label : Label to assign to rare categories.
    """
    def __init__(self, columns: list[str], min_count: int = 10, other_label: str = 'other'):
        self.columns = columns
        self.min_count = min_count
        self.other_label = other_label

    def fit(self, X: pd.DataFrame, y=None):
        missing_columns = set(self.columns) - set(X.columns)
        if missing_columns:
            raise ValueError(f"Missing categorical columns: {missing_columns}")

        self.feature_names_in_ = X.columns.to_numpy(dtype=object)
        self.rare_cats_ = {}
        for col in self.columns:
            counts = X[col].value_counts(dropna=True)
            self.rare_cats_[col] = counts[counts < self.min_count].index.tolist()
        return self

    def get_feature_names_out(self, input_features=None):
        return get_feature_names_out(self, input_features)

    def transform(self, X: pd.DataFrame):
        X = X.copy()
        for col in self.columns:
            mask = X[col].isin(self.rare_cats_[col])
            X.loc[mask, col] = self.other_label
        return X
