import pandas as pd

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import KBinsDiscretizer

from depression_classification.preprocessing.custom_transformers.feature_names import (
    get_feature_names_out,
)


class UniformBinner(BaseEstimator, TransformerMixin):
    def __init__(self, col, n_bins=3, labels=None):
        self.col = col
        self.n_bins = n_bins
        self.labels = labels

    def fit(self, X: pd.DataFrame, y=None):
        if self.col not in X.columns:
            raise ValueError(f"Column not found: {self.col}")

        self.feature_names_in_ = X.columns.to_numpy(dtype=object)
        self.labels_ = (
            self.labels
            if self.labels is not None
            else {i: f"bin_{i}" for i in range(self.n_bins)}
        )
        self.est_ = KBinsDiscretizer(
            n_bins=self.n_bins,
            encode="ordinal",
            strategy="uniform",
        )
        valid_values = X.loc[X[self.col].notna(), [self.col]]
        if valid_values.empty:
            raise ValueError(f"Column '{self.col}' has no non-missing values to fit bins.")
        self.est_.fit(valid_values)
        return self

    def get_feature_names_out(self, input_features=None):
        return get_feature_names_out(self, input_features)

    def transform(self, X: pd.DataFrame):
        X = X.copy()
        mask_valid = X[self.col].notna()
        if mask_valid.any():
            bins = self.est_.transform(X.loc[mask_valid, [self.col]]).astype(int).flatten()
            X[self.col] = X[self.col].astype(object)
            X.loc[mask_valid, self.col] = pd.Series(bins).map(self.labels_).to_numpy()
        return X
