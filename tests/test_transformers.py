import numpy as np
import pandas as pd
import pytest

from depression_classification.preprocessing.custom_transformers.category_transformers import (
    FeatureCategoryMapper,
    RareCategoryCombiner,
)
from depression_classification.preprocessing.custom_transformers.flagging import (
    ConditionalFlagger,
    InconsistencyFlagger,
)
from depression_classification.preprocessing.custom_transformers.imputation import RelationalImputer
from depression_classification.preprocessing.custom_transformers.numerical_binning import UniformBinner
from depression_classification.preprocessing.custom_transformers.numerical_combination import FeatureCombiner
from depression_classification.preprocessing.preprocessor_standard import (
    get_cat_binary_pipe,
    get_cat_highcard_pipe,
)


def test_category_mapper_unknown_and_missing():
    data = pd.DataFrame({"degree": ["BSC", "other degree", None]})
    mapper = FeatureCategoryMapper({"degree": {"bachelor": ["bsc"]}}, clean_func=str.lower)

    result = mapper.fit_transform(data)

    assert result["degree"].iloc[:2].tolist() == ["bachelor", "other"]
    assert pd.isna(result["degree"].iloc[2])
    assert data["degree"].iloc[0] == "BSC"


def test_transformers_report_feature_names():
    data = pd.DataFrame({
        "occupation_status": ["Student"],
        "profession": ["Student"],
        "work_pressure": [None],
        "academic_pressure": [3.0],
        "study_satisfaction": [2.0],
        "job_satisfaction": [None],
    })
    flagger = ConditionalFlagger({
        "work_pressure": {"not_applicable": {"occupation_status": "Student"}}
    }).fit(data)
    mapper = FeatureCategoryMapper({
        "profession": {"student": ["Student"]}
    }).fit(data)
    rare_combiner = RareCategoryCombiner(["occupation_status"]).fit(data)
    imputer = RelationalImputer(
        ["work_pressure"], "occupation_status", "Student", fill_value=-1
    ).fit(data)
    inconsistency_flagger = InconsistencyFlagger(
        student_label="Student",
        working_professional_label="Working Professional",
    ).fit(data)
    combiner = FeatureCombiner(
        "work_pressure", "academic_pressure", new_col_name="combined"
    ).fit(data)

    assert mapper.get_feature_names_out().tolist() == data.columns.tolist()
    assert rare_combiner.get_feature_names_out().tolist() == data.columns.tolist()
    assert imputer.get_feature_names_out().tolist() == data.columns.tolist()
    assert flagger.get_feature_names_out().tolist() == [
        "occupation_status", "profession", "work_pressure", "academic_pressure",
        "study_satisfaction", "job_satisfaction", "work_pressure_not_applicable",
    ]
    assert inconsistency_flagger.get_feature_names_out().tolist() == [
        *data.columns, "inconsistency_flag"
    ]
    assert combiner.get_feature_names_out().tolist()[-1] == "combined"


def test_rare_categories_use_training_data():
    transformer = RareCategoryCombiner(["city"], min_count=2)
    transformer.fit(pd.DataFrame({"city": ["A", "A", "B"]}))

    result = transformer.transform(pd.DataFrame({"city": ["A", "B", "C"]}))

    assert result["city"].tolist() == ["A", "other", "C"]


def test_relational_imputer_conditional_median():
    transformer = RelationalImputer(["value"], "group", "A", strategy="median")
    transformer.fit(pd.DataFrame({"group": ["A", "A", "B"], "value": [2.0, 4.0, 100.0]}))

    result = transformer.transform(pd.DataFrame({"group": ["A", "B"], "value": [None, None]}))

    assert result["value"].iloc[0] == 3.0
    assert pd.isna(result["value"].iloc[1])


def test_relational_imputer_validates_strategy_during_fit():
    transformer = RelationalImputer(["value"], "group", "A", strategy="unknown")

    with pytest.raises(ValueError, match="Unknown strategy"):
        transformer.fit(pd.DataFrame({"group": ["A"], "value": [1]}))


def test_missing_and_inconsistency_flags():
    data = pd.DataFrame({
        "occupation_status": ["Student", "Working Professional"],
        "profession": ["Student", "Student"],
        "work_pressure": [None, 2.0],
        "academic_pressure": [3.0, 1.0],
        "study_satisfaction": [2.0, 1.0],
        "job_satisfaction": [None, 2.0],
    })
    flags = ConditionalFlagger({
        "work_pressure": {"not_applicable": {"occupation_status": "Student"}}
    }).fit_transform(data)
    inconsistencies = InconsistencyFlagger(
        student_label="Student",
        working_professional_label="Working Professional",
    ).fit_transform(data)

    assert flags["work_pressure_not_applicable"].tolist() == [1, 0]
    assert inconsistencies["inconsistency_flag"].tolist() == [0, 3]


@pytest.mark.parametrize(
    ("strategy", "expected"), [("max", 4), ("min", 2), ("sum", 6), ("mean", 3)]
)
def test_feature_combiner(strategy, expected):
    transformer = FeatureCombiner("a", "b", strategy=strategy, new_col_name="combined")
    result = transformer.fit_transform(pd.DataFrame({"a": [2], "b": [4]}))
    assert result["combined"].iloc[0] == expected


def test_uniform_binner_preserves_missing_values():
    transformer = UniformBinner("value", n_bins=2)
    data = pd.DataFrame({"value": [0.0, 10.0, None]}, index=[4, 4, 7])
    result = transformer.fit_transform(data)

    assert result["value"].iloc[:2].tolist() == ["bin_0", "bin_1"]
    assert pd.isna(result["value"].iloc[2])
    assert data["value"].iloc[:2].tolist() == [0.0, 10.0]


def test_uniform_binner_custom_labels():
    transformer = UniformBinner("value", n_bins=2, labels={0: "low", 1: "high"})
    transformer.fit(pd.DataFrame({"value": [0.0, 10.0]}))

    result = transformer.transform(pd.DataFrame({"value": [10.0, None, 0.0]}))

    assert result["value"].iloc[[0, 2]].tolist() == ["high", "low"]
    assert pd.isna(result["value"].iloc[1])


def test_binary_encoder_handles_unseen_category():
    encoder = get_cat_binary_pipe()
    encoder.fit(pd.DataFrame({"value": ["yes", "no", "yes"]}))

    result = encoder.transform(pd.DataFrame({"value": ["yes", "unknown"]}))

    assert result[:, 0].tolist() == [1.0, -1.0]


def test_target_encoder_reproducible():
    data = pd.DataFrame({"city": ["A", "B", "C", "A", "B", "C"] * 5})
    target = np.array([0, 0, 1, 1, 0, 1] * 5)

    first = get_cat_highcard_pipe(random_state=7).fit_transform(data, target)
    second = get_cat_highcard_pipe(random_state=7).fit_transform(data, target)

    np.testing.assert_array_equal(first, second)
