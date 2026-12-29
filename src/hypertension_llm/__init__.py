"""Explainable hypertension risk prediction with IBM Granite (via Replicate)."""

from hypertension_llm.data import FEATURES, TARGET, load_dataset, sample_patients
from hypertension_llm.evaluate import EvaluationReport, evaluate_predictions
from hypertension_llm.parser import ParsedResponse, parse_response
from hypertension_llm.predict import predict_batch, predict_patient
from hypertension_llm.prompts import build_prompt

__version__ = "1.0.0"

__all__ = [
    "FEATURES",
    "TARGET",
    "EvaluationReport",
    "ParsedResponse",
    "build_prompt",
    "evaluate_predictions",
    "load_dataset",
    "parse_response",
    "predict_batch",
    "predict_patient",
    "sample_patients",
]
