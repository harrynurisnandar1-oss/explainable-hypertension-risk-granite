import json

import numpy as np

from hypertension_llm.data import FEATURES
from hypertension_llm.prompts import build_prompt


def _patient_json(prompt: str) -> dict:
    block = prompt.split("### Patient data:\n", 1)[1].split("\n\n### Response:", 1)[0]
    return json.loads(block)


def test_prompt_contains_all_features(patient):
    data = _patient_json(build_prompt(patient))
    assert list(data) == FEATURES


def test_prompt_does_not_leak_target(patient):
    prompt = build_prompt(patient)
    assert "Has_Hypertension" not in prompt


def test_prompt_requests_structured_answer(patient):
    prompt = build_prompt(patient)
    assert "Prediction: <Yes or No>" in prompt
    assert prompt.rstrip().endswith("### Response:")


def test_prompt_handles_numpy_types(patient):
    patient["Age"] = np.int64(50)
    patient["BMI"] = np.float64(30.5)
    data = _patient_json(build_prompt(patient))
    assert data["Age"] == 50
    assert data["BMI"] == 30.5
