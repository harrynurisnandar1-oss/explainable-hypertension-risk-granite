import pandas as pd
import pytest


@pytest.fixture
def patient() -> dict:
    return {
        "Age": 69,
        "Salt_Intake": 8.0,
        "Stress_Score": 9,
        "BP_History": "Normal",
        "Sleep_Duration": 6.4,
        "BMI": 25.8,
        "Medication": "None",
        "Family_History": "Yes",
        "Exercise_Level": "Low",
        "Smoking_Status": "Non-Smoker",
        "Has_Hypertension": "Yes",
    }


@pytest.fixture
def patients_df(patient) -> pd.DataFrame:
    rows = []
    for i in range(10):
        row = dict(patient)
        row["Age"] = 30 + i
        row["Has_Hypertension"] = "Yes" if i % 2 else "No"
        rows.append(row)
    return pd.DataFrame(rows)


class FakeLLM:
    """Deterministic stand-in for the Replicate LLM."""

    def __init__(self, responses=None, fail_times: int = 0):
        self.responses = responses or ["Prediction: Yes\nReasoning: High stress and low exercise."]
        self.fail_times = fail_times
        self.calls: list[str] = []

    def invoke(self, prompt: str) -> str:
        self.calls.append(prompt)
        if self.fail_times > 0:
            self.fail_times -= 1
            raise ConnectionError("temporary failure")
        return self.responses[(len(self.calls) - 1) % len(self.responses)]


@pytest.fixture
def fake_llm_cls():
    return FakeLLM
