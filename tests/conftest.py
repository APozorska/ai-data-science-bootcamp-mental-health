import copy
from pathlib import Path

import pandas as pd
import pytest
import yaml


@pytest.fixture
def sample_dataset():
    rows = []
    for i in range(120):
        student = i % 2 == 0
        rows.append({
            "id": i,
            "Name": f"Person {i}",
            "Gender": "Female" if i % 3 else "Male",
            "Age": 18 + i % 45,
            "City": "City A" if i % 3 else "City B",
            "Working Professional or Student": "Student" if student else "Working Professional",
            "Profession": "Student" if student else "Teacher",
            "Academic Pressure": i % 5 + 1 if student else None,
            "Work Pressure": None if student else i % 5 + 1,
            "CGPA": 6 + (i % 30) / 10 if student else None,
            "Study Satisfaction": i % 5 + 1 if student else None,
            "Job Satisfaction": None if student else i % 5 + 1,
            "Sleep Duration": "7-8 hours" if i % 3 else "Less than 5 hours",
            "Dietary Habits": "Healthy" if i % 3 else "Moderate",
            "Degree": "BSc" if i % 3 else "MSc",
            "Have you ever had suicidal thoughts ?": "Yes" if i % 4 < 2 else "No",
            "Work/Study Hours": i % 12,
            "Financial Stress": i % 5 + 1,
            "Family History of Mental Illness": "Yes" if i % 3 else "No",
            "Depression": (i // 2) % 2,
        })
    return pd.DataFrame(rows)


@pytest.fixture
def smoke_config(tmp_path, sample_dataset):
    project_root = Path(__file__).resolve().parents[1]
    with (project_root / "config" / "config.yaml").open(encoding="utf-8") as file:
        config = copy.deepcopy(yaml.safe_load(file))

    raw_path = tmp_path / "raw.csv"
    external_path = tmp_path / "external.csv"
    sample_dataset.to_csv(raw_path, index=False)
    sample_dataset.drop(columns="Depression").iloc[:8].to_csv(external_path, index=False)
    config["data"].update({
        "raw_data_path": str(raw_path),
        "external_data_path": str(external_path),
        "data_splitted_train_path": str(tmp_path / "train.csv"),
        "data_splitted_val_path": str(tmp_path / "val.csv"),
        "data_splitted_test_path": str(tmp_path / "test.csv"),
    })
    config["data_split"].update({"test_size": 0.2, "val_size": 0.25})
    config["cross_validation"].update({"n_splits": 2})
    config["models"]["to_test"] = ["logistic_regression"]
    model = config["models"]["logistic_regression"]
    model["params"].update({"max_iter": 200})
    model["params_grid"] = {"model__C": [1]}
    model["model_output_path"] = str(tmp_path / "model.pkl")
    model["metadata_output_path"] = str(tmp_path / "model_metadata.json")
    config["feature_selection"]["estimator_params"]["n_estimators"] = 5
    config["outputs"] = {
        "models_selection_output_path": str(tmp_path / "selection.csv"),
        "final_metadata_output_path": str(tmp_path / "final_metadata.json"),
        "final_model_output_path": str(tmp_path / "final_model.pkl"),
        "final_evaluation_output_path": str(tmp_path / "evaluation.json"),
        "predictions_output_path": str(tmp_path / "predictions.csv"),
    }
    return config
