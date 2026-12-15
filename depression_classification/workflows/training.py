import joblib
import pandas as pd
import time
import json

from sklearn.feature_selection import SelectFromModel
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.metrics import classification_report
from sklearn.base import clone

from depression_classification.data.loader import load_csv
from depression_classification.utils.config import load_config, get_feature_groups, get_target_col
from depression_classification.utils.logger import get_logger
from depression_classification.utils.json_utils import make_json_serializable

from depression_classification.preprocessing.data_checks import handle_duplicates, remove_unnecessary_columns

from depression_classification.pipeline.builder import build_pipeline
from depression_classification.models.param_grid import build_param_grid
from depression_classification.models.evaluation import evaluate_model, find_best_threshold

logger = get_logger("TRAIN AND TUNE", log_level="DEBUG")


def load_training_data(config: dict) -> pd.DataFrame:
    data_path = config["data"]["raw_data_path"]
    try:
        df = load_csv(data_path, config["data"]["columns"])
    except FileNotFoundError:
        logger.error(f"Data file not found: {data_path}")
        raise
    except Exception as error:
        logger.error(f"Error loading data: {error}")
        raise

    logger.info(f"Data loaded: {df.shape}")
    logger.debug(
        f"Columns: {df.columns.tolist()}\n"
        f"Shape: {df.shape}\n"
        f"First rows:\n{df.head(3).to_string()}\n"
        f"Missing values:\n{df.isnull().sum()}\n"
        f"Dtypes:\n{df.dtypes}\n"
        f"Describe:\n{df.describe().to_string()}"
    )
    df = remove_unnecessary_columns(df, logger, ["name", "id"])
    return handle_duplicates(df, logger)


def split_data(
    df: pd.DataFrame, target_col: str, config: dict
) -> dict[str, pd.DataFrame | pd.Series]:
    X = df.drop(columns=[target_col])
    y = df[target_col]
    split_config = config["data_split"]

    X_full_train, X_test, y_full_train, y_test = train_test_split(
        X,
        y,
        test_size=split_config["test_size"],
        random_state=split_config["random_state"],
        stratify=y,
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_full_train,
        y_full_train,
        test_size=split_config["val_size"],
        random_state=split_config["random_state"],
        stratify=y_full_train,
    )
    splits = {
        "X_train": X_train,
        "y_train": y_train,
        "X_val": X_val,
        "y_val": y_val,
        "X_full_train": X_full_train,
        "y_full_train": y_full_train,
        "X_test": X_test,
        "y_test": y_test,
    }
    logger.info(
        f"Data split: train={X_train.shape}, validation={X_val.shape}, test={X_test.shape}"
    )
    logger.debug(
        f"Class distribution — train: {y_train.value_counts().to_dict()}, "
        f"validation: {y_val.value_counts().to_dict()}, "
        f"test: {y_test.value_counts().to_dict()}"
    )
    return splits


def save_data_splits(
    splits: dict[str, pd.DataFrame | pd.Series], config: dict
) -> None:
    output_paths = {
        "train": config["data"]["data_splitted_train_path"],
        "val": config["data"]["data_splitted_val_path"],
        "test": config["data"]["data_splitted_test_path"],
    }
    for split_name, output_path in output_paths.items():
        features = splits[f"X_{split_name}"]
        target = splits[f"y_{split_name}"]
        pd.concat([features, target], axis=1).to_csv(output_path, index=False)
    logger.info(f"Data splits saved to: {', '.join(output_paths.values())}")


def tune_and_evaluate_model(
    model_name: str,
    config: dict,
    feature_groups: dict[str, list[str]],
    splits: dict[str, pd.DataFrame | pd.Series],
    cv: StratifiedKFold,
    primary_scoring: str,
) -> dict:
    logger.info(f"=== HYPERPARAMETER TUNING OF {model_name} ===")
    pipeline = build_pipeline(config, model_name, feature_groups)
    param_grid = build_param_grid(config, model_name=model_name)

    start = time.time()
    optimizer = GridSearchCV(
        estimator=pipeline,
        param_grid=param_grid,
        scoring=primary_scoring,
        cv=cv,
        verbose=2,
    )
    try:
        optimizer.fit(splits["X_train"], splits["y_train"])
    except Exception as error:
        logger.error(f"Error during model training/optimization: {error}")
        raise
    best_estimator = optimizer.best_estimator_
    best_params = optimizer.best_params_
    best_score = optimizer.best_score_
    logger.info(
        f"GridSearchCV for {model_name} completed in {time.time() - start:.2f} seconds.\n"
        f"Best model includes feature selection: "
        f"{isinstance(best_estimator.named_steps['feature_selector'], SelectFromModel)}\n"
        f"Best params: {best_params}\n"
        f"Best score: {best_score}"
    )

    model_output_path = config["models"][model_name]["model_output_path"]
    joblib.dump(best_estimator, model_output_path)
    logger.info(f"Model {model_name} saved to: {model_output_path}")

    y_val = splits["y_val"]
    X_val = splits["X_val"]
    y_val_pred_default = best_estimator.predict(X_val)
    y_val_proba = best_estimator.predict_proba(X_val)[:, 1]
    default_report = classification_report(y_val, y_val_pred_default)
    logger.debug(f"Classification report with default threshold:\n{default_report}")
    metrics_default = evaluate_model(y_val, y_val_pred_default, y_proba=y_val_proba)

    best_threshold = find_best_threshold(y_val, y_val_proba, primary_scoring)
    y_val_pred_tuned = (y_val_proba >= best_threshold).astype(int)
    tuned_report = classification_report(y_val, y_val_pred_tuned)
    logger.debug(f"Classification report after threshold tuning:\n{tuned_report}")
    metrics_tuned = evaluate_model(y_val, y_val_pred_tuned, y_proba=y_val_proba)
    logger.info(
        f"Validation metrics for {model_name}: default={metrics_default}; "
        f"tuned threshold ({best_threshold:.2f})={metrics_tuned}"
    )

    metadata = {
        "model_name": model_name,
        "model_path": model_output_path,
        "best_score": best_score,
        "best_params": make_json_serializable(best_params),
        "metrics_default": metrics_default,
        "metrics_tuned": metrics_tuned,
        "best_threshold": float(best_threshold),
    }
    metadata_path = config["models"][model_name]["metadata_output_path"]
    with open(metadata_path, "w") as file:
        json.dump(metadata, file, indent=4)
    logger.info(f"Metadata {model_name} saved to: {metadata_path}")

    return {
        "best_score": best_score,
        "best_params": best_params,
        "val_recall_default": metrics_default["recall"],
        "val_precision_default": metrics_default["precision"],
        "val_f1_weighted_default": metrics_default["f1_weighted"],
        "val_roc_auc_default": metrics_default["roc_auc"],
        "val_recall_tuned": metrics_tuned["recall"],
        "val_precision_tuned": metrics_tuned["precision"],
        "val_f1_weighted_tuned": metrics_tuned["f1_weighted"],
        "val_roc_auc_tuned": metrics_tuned["roc_auc"],
        "best_threshold": best_threshold,
    }


def select_and_save_final_model(
    models_selection_df: pd.DataFrame,
    config: dict,
    splits: dict[str, pd.DataFrame | pd.Series],
    primary_scoring: str,
) -> dict:
    final_selection_metric = f"val_{primary_scoring}_tuned"
    best_model_name = models_selection_df[final_selection_metric].idxmax()
    best_row = models_selection_df.loc[best_model_name]
    logger.info(f"Selected best model: {best_model_name}\nSummary:\n{best_row}")

    best_model_path = config["models"][best_model_name]["model_output_path"]
    final_model = clone(joblib.load(best_model_path))
    final_model.fit(splits["X_full_train"], splits["y_full_train"])

    final_model_path = config["outputs"]["final_model_output_path"]
    joblib.dump(final_model, final_model_path)
    final_metadata = {
        "model_name": best_model_name,
        "model_path": final_model_path,
        "score": best_row[final_selection_metric],
        "selection_metric": final_selection_metric,
        "params": make_json_serializable(best_row["best_params"]),
        "best_threshold": best_row["best_threshold"],
    }
    metadata_path = config["outputs"]["final_metadata_output_path"]
    with open(metadata_path, "w") as file:
        json.dump(final_metadata, file, indent=4)
    logger.info(f"Final model and metadata saved to: {final_model_path}, {metadata_path}")
    return final_metadata


def main():

    # Load configuration
    logger.info("=== LOAD CONFIGURATION ===")
    try:
        config = load_config()
        logger.info("Configuration loaded.")
        logger.debug(f"Config: {config}")
    except FileNotFoundError:
        logger.error(f"Config file not found.")
        raise
    except Exception as e:
        logger.error(f"Error loading config: {str(e)}")
        raise

    # Load and clean data
    logger.info("=== LOAD DATA FROM CONFIGURATION ===")
    df = load_training_data(config)

    logger.info("=== LOAD FEATURE GROUPS AND TARGET FROM CONFIGURATION ===")
    feature_groups = get_feature_groups(config, logger)
    target_col = get_target_col(config)
    logger.info(f"Target loaded: {target_col}")

    # Split to X, y
    logger.info("=== SPLITTING THE DATA ===")
    splits = split_data(df, target_col, config)
    save_data_splits(splits, config)

    # Create pipeline
    models_to_test = config["models"]["to_test"]
    cv = StratifiedKFold(
        n_splits=config["cross_validation"]["n_splits"],
        shuffle=config["cross_validation"]["shuffle"],
        random_state=config["cross_validation"]["random_state"])
    primary_scoring = config["models"]["scoring"]["primary"]
    models_selection_results = {}

    for model_name in models_to_test:
        models_selection_results[model_name] = tune_and_evaluate_model(
            model_name,
            config,
            feature_groups,
            splits,
            cv,
            primary_scoring,
        )

    # Save evaluation metrics
    models_selection_df = pd.DataFrame(models_selection_results).T
    models_selection_path = config["outputs"]["models_selection_output_path"]
    models_selection_df.to_csv(models_selection_path)
    logger.info(f"Model selection metrics for all models saved to: {models_selection_path}")

    select_and_save_final_model(models_selection_df, config, splits, primary_scoring)


if __name__ == '__main__':
    main()
