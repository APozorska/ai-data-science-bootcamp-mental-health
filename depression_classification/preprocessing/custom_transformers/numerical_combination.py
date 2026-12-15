import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin

from depression_classification.preprocessing.custom_transformers.feature_names import (
    get_feature_names_out,
)


class FeatureCombiner(BaseEstimator, TransformerMixin):
    """
    Combines two numerical columns using a specified aggregation strategy.
    Args
    col1: First column name.
    col2: Second column name.
    strategy: Aggregation method, {'max', 'min', 'sum', 'mean'}, default='max'
    new_col_name: Name of the new combined column.
    """
    def __init__(self, col1: str, col2: str, strategy='max', new_col_name=None):
        self.col1 = col1
        self.col2 = col2
        self.strategy = strategy
        self.new_col_name = new_col_name

    def fit(self, X: pd.DataFrame, y=None):
        missing_columns = {self.col1, self.col2} - set(X.columns)
        if missing_columns:
            raise ValueError(f"Missing feature columns: {missing_columns}")
        if self.strategy not in {'max', 'min', 'sum', 'mean'}:
            raise ValueError(f"Unknown strategy: {self.strategy}")

        self.feature_names_in_ = X.columns.to_numpy(dtype=object)
        self.feature_name_ = self.new_col_name or f"{self.col1}_{self.strategy}_{self.col2}"
        return self

    def get_feature_names_out(self, input_features=None):
        return get_feature_names_out(self, input_features, (self.feature_name_,))

    def transform(self, X: pd.DataFrame, y=None):
        X = X.copy()
        if self.strategy == 'max':
            X[self.feature_name_] = X[[self.col1, self.col2]].max(axis=1)
        elif self.strategy == 'min':
            X[self.feature_name_] = X[[self.col1, self.col2]].min(axis=1)
        elif self.strategy == 'sum':
            X[self.feature_name_] = X[self.col1] + X[self.col2]
        elif self.strategy == 'mean':
            X[self.feature_name_] = (X[self.col1] + X[self.col2]) / 2
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")
        return X
