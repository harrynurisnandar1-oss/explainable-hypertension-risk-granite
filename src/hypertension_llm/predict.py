"""Run the LLM over patient records."""

from __future__ import annotations

import logging
import time
from collections.abc import Mapping
from typing import Protocol

import pandas as pd

from hypertension_llm.data import TARGET
from hypertension_llm.parser import parse_response
from hypertension_llm.prompts import build_prompt

logger = logging.getLogger(__name__)


class SupportsInvoke(Protocol):
    def invoke(self, prompt: str) -> str: ...


def predict_patient(
    llm: SupportsInvoke,
    record: Mapping,
    max_retries: int = 3,
    backoff_seconds: float = 2.0,
) -> dict:
    """Send one patient to the model and return the parsed result."""
    prompt = build_prompt(record)
    last_error: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            raw = llm.invoke(prompt)
        except Exception as exc:  # network / API errors
            last_error = exc
            logger.warning("Attempt %d/%d failed: %s", attempt, max_retries, exc)
            if attempt < max_retries:
                time.sleep(backoff_seconds * attempt)
            continue
        parsed = parse_response(raw)
        return {"prediction": parsed.label, "reasoning": parsed.reasoning, "raw_response": raw}
    raise RuntimeError(f"Prediction failed after {max_retries} attempts") from last_error


def predict_batch(
    llm: SupportsInvoke,
    patients: pd.DataFrame,
    show_progress: bool = True,
    **kwargs,
) -> pd.DataFrame:
    """Predict every row of ``patients``; returns the input plus prediction columns."""
    rows = patients.iterrows()
    if show_progress:
        try:
            from tqdm.auto import tqdm

            rows = tqdm(rows, total=len(patients), desc="Predicting")
        except ImportError:
            pass

    results = []
    for idx, row in rows:
        result = predict_patient(llm, row.to_dict(), **kwargs)
        results.append({"patient_id": idx, **result})

    out = pd.DataFrame(results).set_index("patient_id")
    merged = patients.join(out)
    if TARGET in merged.columns:
        merged["correct"] = merged["prediction"] == merged[TARGET]
    return merged
