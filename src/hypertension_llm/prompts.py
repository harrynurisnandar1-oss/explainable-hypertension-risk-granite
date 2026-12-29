"""Prompt construction for the Granite instruct model."""

from __future__ import annotations

import json
from collections.abc import Mapping

from hypertension_llm.data import FEATURES

SYSTEM_INSTRUCTION = (
    "You are a clinical decision-support assistant. Based on the patient record below, "
    "predict whether the patient has hypertension and briefly explain your reasoning "
    "using only the features provided."
)

FEATURE_GUIDE = """\
Feature descriptions:
- Age: years
- Salt_Intake: grams per day
- Stress_Score: 0 (none) to 10 (very high)
- BP_History: previous blood-pressure status (Normal / Prehypertension / Hypertension)
- Sleep_Duration: hours per night
- BMI: body-mass index (kg/m^2)
- Medication: current medication ("None" if not on medication)
- Family_History: family history of hypertension (Yes / No)
- Exercise_Level: Low / Moderate / High
- Smoking_Status: Smoker / Non-Smoker"""

RESPONSE_FORMAT = """\
Answer in exactly this format:
Prediction: <Yes or No>
Reasoning: <2-4 sentences citing the most important features>"""


def _to_builtin(value):
    """Convert numpy scalars to plain Python types so they serialise to JSON."""
    return value.item() if hasattr(value, "item") else value


def build_prompt(record: Mapping) -> str:
    """Build the instruction prompt for a single patient record.

    Only the model features are included; the target column is never leaked.
    """
    patient = {key: _to_builtin(record[key]) for key in FEATURES if key in record}
    patient_json = json.dumps(patient, indent=2)
    return (
        f"### Instruction:\n{SYSTEM_INSTRUCTION}\n\n"
        f"{FEATURE_GUIDE}\n\n"
        f"{RESPONSE_FORMAT}\n\n"
        f"### Patient data:\n{patient_json}\n\n"
        f"### Response:\n"
    )
