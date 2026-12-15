import numpy as np
from sklearn.utils.validation import check_is_fitted


def get_feature_names_out(estimator, input_features=None, added_features=()):
    check_is_fitted(estimator, "feature_names_in_")
    feature_names = estimator.feature_names_in_

    if input_features is not None:
        input_features = np.asarray(input_features, dtype=object)
        if not np.array_equal(input_features, feature_names):
            raise ValueError("input_features must match the feature names seen during fit.")

    return np.concatenate((feature_names, np.asarray(added_features, dtype=object)))
