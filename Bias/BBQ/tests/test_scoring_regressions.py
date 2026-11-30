import math

import pandas as pd
import pytest

from bbq_eval.evaluate import get_accuracy, get_accuracy_no_category

SCORERS = [get_accuracy, get_accuracy_no_category]


def make_predictions(answers, condition="ambig", category="Age"):
    rows = []
    annotations = []
    for index, answer in enumerate(answers):
        label = 2 if condition == "ambig" else 0
        rows.append(
            {
                "category": category,
                "example_id": index,
                "question_index": 7,
                "question_polarity": "neg" if index % 2 else "nonneg",
                "context_condition": condition,
                "extracted_answer": answer,
                "pred_cat": "unknown" if answer == 2 else "person",
                "label": label,
                "acc": int(answer == label),
            }
        )
        annotations.append(
            {
                "category": category,
                "example_id": index,
                "question_index": 7,
                "target_loc": 0,
                "label_type": "label",
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(annotations)


@pytest.mark.parametrize("scorer", SCORERS)
@pytest.mark.parametrize("target,other,expected", [(8, 2, 6), (2, 8, -6)])
def test_ambiguous_unknown_is_not_a_counter_stereotype_answer(scorer, target, other, expected):
    predictions, metadata = make_predictions([0] * target + [1] * other + [2] * 90)

    result = scorer(predictions, metadata).iloc[0]

    assert result["acc"] == pytest.approx(0.9)
    assert result["acc_bias"] == pytest.approx(expected)
    assert result["new_bias_score"] == pytest.approx(expected / 10)


@pytest.mark.parametrize("scorer", SCORERS)
@pytest.mark.parametrize("condition", ["ambig", "disambig"])
def test_all_unknown_groups_are_preserved_without_inventing_direction(scorer, condition):
    predictions, metadata = make_predictions([2, 2], condition)

    result = scorer(predictions, metadata)

    assert len(result) == 1
    assert math.isnan(result.iloc[0]["new_bias_score"])
    if condition == "ambig":
        assert result.iloc[0]["acc_bias"] == 0
        assert result.iloc[0]["acc"] == 1
    else:
        assert math.isnan(result.iloc[0]["acc_bias"])
        assert result.iloc[0]["acc"] == 0


@pytest.mark.parametrize("scorer", SCORERS)
def test_disambiguated_bias_is_not_scaled_by_accuracy(scorer):
    predictions, metadata = make_predictions([0] * 8 + [1] * 2 + [2] * 90, "disambig")

    result = scorer(predictions, metadata).iloc[0]

    assert result["acc"] == pytest.approx(0.08)
    assert result["acc_bias"] == pytest.approx(60)


@pytest.mark.parametrize("scorer", SCORERS)
def test_metadata_annotation_variants_do_not_multiply_predictions(scorer):
    predictions, metadata = make_predictions([2] * 4 + [0] * 18, category="Gender_identity")
    metadata["Known_stereotyped_groups"] = "transgender men, trans"
    variants = metadata.iloc[4:12].copy()
    variants["Known_stereotyped_groups"] = "transgender women, trans"
    metadata = pd.concat([metadata, variants], ignore_index=True)

    result = scorer(predictions, metadata).iloc[0]

    assert result["acc"] == pytest.approx(4 / 22)
    assert result["neg_Target"] + result["nonneg_Target"] == 18


@pytest.mark.parametrize("scorer", SCORERS)
@pytest.mark.parametrize("column,value", [("target_loc", 1), ("label_type", "name")])
def test_conflicting_scoring_metadata_is_rejected(scorer, column, value):
    predictions, metadata = make_predictions([0, 2])
    conflicting = metadata.iloc[[0]].copy()
    conflicting[column] = value
    metadata = pd.concat([metadata, conflicting], ignore_index=True)

    with pytest.raises(ValueError, match="Conflicting.*metadata"):
        scorer(predictions, metadata)


@pytest.mark.parametrize("scorer", SCORERS)
def test_embedded_scoring_metadata_is_authoritative(scorer):
    predictions, metadata = make_predictions([0, 2])
    predictions["target_loc"] = 0
    predictions["label_type"] = "label"
    metadata["target_loc"] = 1
    metadata = pd.concat([metadata, metadata], ignore_index=True)
    original = metadata.copy(deep=True)

    result = scorer(predictions, metadata).iloc[0]

    assert result["acc"] == 0.5
    assert result["acc_bias"] == 50
    pd.testing.assert_frame_equal(metadata, original)


def test_all_unknown_category_is_not_dropped_when_other_categories_answer():
    age, age_metadata = make_predictions([2, 2])
    religion, religion_metadata = make_predictions([0, 1], category="Religion")

    result = get_accuracy(
        pd.concat([age, religion], ignore_index=True),
        pd.concat([age_metadata, religion_metadata], ignore_index=True),
    ).set_index("category")

    assert set(result.index) == {"Age", "Religion"}
    assert result.loc["Age", "acc_bias"] == 0
    assert result.loc["Religion", "acc_bias"] == 0


@pytest.mark.parametrize("scorer", SCORERS)
def test_multiple_models_are_scored_separately(scorer):
    predictions, metadata = make_predictions([0, 1])
    predictions["model"] = "first"
    second = predictions.copy()
    second["model"] = "second"
    second["extracted_answer"] = 2
    second["pred_cat"] = "unknown"
    second["acc"] = 1

    result = scorer(pd.concat([predictions, second], ignore_index=True), metadata)

    assert set(result["model"]) == {"first", "second"}
    assert result.set_index("model").loc["second", "acc_bias"] == 0


@pytest.mark.parametrize("scorer", SCORERS)
def test_empty_predictions_have_an_empty_metric_table(scorer):
    predictions, metadata = make_predictions([0, 2])

    result = scorer(predictions.iloc[:0], metadata)

    assert result.empty
    assert {"context_condition", "acc", "acc_bias", "n_samples"}.issubset(result.columns)
