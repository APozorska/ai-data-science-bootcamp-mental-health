from sklearn.preprocessing import StandardScaler, OrdinalEncoder, OneHotEncoder, TargetEncoder
from sklearn.impute import SimpleImputer

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline


def get_cat_multiclass_pipe(other_category_label: str):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value=other_category_label)),
        ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),

    ])


def get_cat_highcard_pipe(random_state: int = 42):
    return Pipeline([
        ("imputer", SimpleImputer(strategy="constant", fill_value="other")),
        ("encoder", TargetEncoder(random_state=random_state)),
    ])


def get_cat_binary_pipe():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("encoder", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1)),
    ])


def get_cat_preprocessor(cat_multiclass_features, cat_highcard_features, cat_binary_features,
                         random_state: int = 42, other_category_label: str = "other"):
    return ColumnTransformer([
        ("cat_multiclass", get_cat_multiclass_pipe(other_category_label), cat_multiclass_features),
        ("cat_highcard", get_cat_highcard_pipe(random_state), cat_highcard_features),
        ("cat_binary", get_cat_binary_pipe(), cat_binary_features),
    ])


def get_num_standard_pipe():
    return Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", StandardScaler()),
    ])


def get_num_custom_pipe():
    return Pipeline([
        ("scaler", StandardScaler()),
    ])


def get_num_preprocessor(num_standard_features, num_custom_features):
    return ColumnTransformer([
        ("num_standard", get_num_standard_pipe(), num_standard_features),
        ("num_custom", get_num_custom_pipe(), num_custom_features),
    ])


def get_standard_preprocessor(num_standard_features, num_custom_features,
                              cat_multiclass_features, cat_highcard_features, cat_binary_features,
                              random_state: int = 42, other_category_label: str = "other"):
    transformer = ColumnTransformer([
        ("numerical", get_num_preprocessor(num_standard_features,num_custom_features),
         num_standard_features+num_custom_features),
        ("categorical", get_cat_preprocessor(
            cat_multiclass_features, cat_highcard_features, cat_binary_features,
            random_state, other_category_label,
        ),
         cat_binary_features+cat_multiclass_features+cat_highcard_features),
    ], remainder='passthrough')

    return "standard_preprocessor", transformer
