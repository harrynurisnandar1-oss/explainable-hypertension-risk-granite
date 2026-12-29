import math

import pandas as pd
import pytest

from hypertension_llm.evaluate import evaluate_predictions
from hypertension_llm.predict import predict_batch, predict_patient


def test_predict_patient(fake_llm_cls, patient):
    llm = fake_llm_cls()
    result = predict_patient(llm, patient)
    assert result["prediction"] == "Yes"
    assert "stress" in result["reasoning"].lower()
    assert len(llm.calls) == 1


def test_predict_patient_retries(fake_llm_cls, patient):
    llm = fake_llm_cls(fail_times=2)
    result = predict_patient(llm, patient, max_retries=3, backoff_seconds=0)
    assert result["prediction"] == "Yes"
    assert len(llm.calls) == 3


def test_predict_patient_gives_up(fake_llm_cls, patient):
    llm = fake_llm_cls(fail_times=5)
    with pytest.raises(RuntimeError):
        predict_patient(llm, patient, max_retries=2, backoff_seconds=0)


def test_predict_batch_sends_every_patient(fake_llm_cls, patients_df):
    llm = fake_llm_cls(responses=["Prediction: No\nReasoning: a", "Prediction: Yes\nReasoning: b"])
    results = predict_batch(llm, patients_df, show_progress=False)
    assert len(llm.calls) == len(patients_df)  # every row is sent
    assert {"prediction", "reasoning", "raw_response", "correct"} <= set(results.columns)
    assert results["correct"].all()  # labels alternate No/Yes


def test_evaluate_perfect():
    df = pd.DataFrame(
        {"Has_Hypertension": ["Yes", "No", "Yes"], "prediction": ["Yes", "No", "Yes"]}
    )
    report = evaluate_predictions(df)
    assert report.accuracy == 1.0
    assert report.f1 == 1.0
    assert report.n_unparsed == 0


def test_evaluate_excludes_unparsed():
    df = pd.DataFrame(
        {"Has_Hypertension": ["Yes", "No", "Yes", "No"], "prediction": ["Yes", "Yes", None, "No"]}
    )
    report = evaluate_predictions(df)
    assert report.n_parsed == 3
    assert report.n_unparsed == 1
    assert report.accuracy == pytest.approx(2 / 3)
    assert report.confusion.loc["actual_No", "pred_Yes"] == 1


def test_evaluate_all_unparsed():
    df = pd.DataFrame({"Has_Hypertension": ["Yes"], "prediction": [None]})
    report = evaluate_predictions(df)
    assert report.n_parsed == 0
    assert math.isnan(report.accuracy)
