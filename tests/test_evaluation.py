import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.metrics import f1_score

from depression_classification.workflows import evaluation as evaluation_workflow
from depression_classification.models.evaluation import evaluate_model, find_best_threshold
from depression_classification.utils.config import load_config


def test_metrics_with_and_without_probabilities():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 0, 1]
    metrics = evaluate_model(y_true, y_pred, [0.1, 0.8, 0.4, 0.9])

    assert metrics["accuracy"] == 0.5
    assert metrics["f1_weighted"] == 0.5
    assert metrics["confusion_matrix"] == [[1, 1], [1, 1]]
    assert metrics["roc_auc"] == pytest.approx(0.75)
    assert evaluate_model(y_true, y_pred)["roc_auc"] is None


def test_threshold_maximizes_weighted_f1():
    y_true = np.array([0, 1, 1, 0, 0, 1])
    probabilities = np.array([0.1, 0.35, 0.7, 0.45, 0.2, 0.8])
    threshold = find_best_threshold(y_true, probabilities, "f1_weighted")
    score = f1_score(y_true, probabilities >= threshold, average="weighted")
    candidates = np.unique(np.append(probabilities, 0.5))
    best_score = max(
        f1_score(y_true, probabilities >= candidate, average="weighted")
        for candidate in candidates
    )

    assert score == pytest.approx(best_score)


def test_evaluate_script_without_predict_proba(tmp_path, monkeypatch):
    class ModelWithoutProbabilities:
        def predict(self, X):
            return np.array([0, 1, 0, 1])

    test_path = tmp_path / "test.csv"
    metadata_path = tmp_path / "metadata.json"
    output_path = tmp_path / "evaluation.json"
    pd.DataFrame({"feature": [1, 2, 3, 4], "depression": [0, 1, 0, 1]}).to_csv(
        test_path, index=False
    )
    metadata_path.write_text(json.dumps({
        "model_name": "example",
        "model_path": "unused.pkl",
        "score": 0.75,
        "selection_metric": "val_f1_weighted_tuned",
        "params": {},
    }), encoding="utf-8")
    config_path = Path(__file__).resolve().parents[1] / "config" / "config.yaml"
    config = load_config(config_path)
    config = replace(
        config,
        data=replace(
            config.data,
            target_col="depression",
            data_splitted_test_path=test_path,
        ),
        outputs=replace(
            config.outputs,
            final_metadata_output_path=metadata_path,
            final_evaluation_output_path=output_path,
        ),
    )
    monkeypatch.setattr(evaluation_workflow, "load_config", lambda: config)
    monkeypatch.setattr(
        evaluation_workflow.joblib, "load", lambda _: ModelWithoutProbabilities()
    )

    evaluation_workflow.main()

    result = json.loads(output_path.read_text(encoding="utf-8"))
    assert result["metrics_default"]["accuracy"] == 1.0
    assert result["metrics_default"]["roc_auc"] is None
    assert result["metrics_tuned"] is None
