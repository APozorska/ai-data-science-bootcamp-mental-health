import json

import pandas as pd
import pytest
import yaml

import main
from depression_classification.utils import config as config_module


def test_full_pipeline(tmp_path, smoke_config, monkeypatch):
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(smoke_config), encoding="utf-8")
    monkeypatch.setattr(config_module, "CFG_PATH", config_path)

    main.main()

    outputs = smoke_config["outputs"]
    with open(outputs["final_metadata_output_path"], encoding="utf-8") as file:
        metadata = json.load(file)
    with open(outputs["final_evaluation_output_path"], encoding="utf-8") as file:
        evaluation = json.load(file)
    selection = pd.read_csv(outputs["models_selection_output_path"], index_col=0)
    predictions = pd.read_csv(outputs["predictions_output_path"])

    assert metadata["model_name"] == "logistic_regression"
    assert metadata["selection_metric"] == "val_f1_weighted_tuned"
    assert metadata["score"] == pytest.approx(
        selection.loc["logistic_regression", metadata["selection_metric"]]
    )
    assert 0 <= metadata["best_threshold"] <= 1
    assert evaluation["metrics_default"]["confusion_matrix"]
    assert evaluation["metrics_tuned"]["f1_weighted"] is not None
    assert predictions.columns.tolist() == ["id", "depression"]
    assert len(predictions) == 8
    assert set(predictions["depression"]).issubset({0, 1})
