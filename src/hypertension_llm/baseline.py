"""Offline baseline: a classical ML model that needs no API, token or internet."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from hypertension_llm.data import FEATURES, TARGET

NUMERIC = ["Age", "Salt_Intake", "Stress_Score", "Sleep_Duration", "BMI"]
CATEGORICAL = [f for f in FEATURES if f not in NUMERIC]


def build_model() -> Pipeline:
    """Logistic regression with scaling for numbers and one-hot encoding for categories."""
    preprocess = ColumnTransformer(
        [
            ("num", StandardScaler(), NUMERIC),
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ]
    )
    return Pipeline([("preprocess", preprocess), ("model", LogisticRegression(max_iter=1000))])


def _source_features(model: Pipeline) -> list[str]:
    """Original column name for every transformed column, in transformer output order."""
    encoder = model.named_steps["preprocess"].named_transformers_["cat"]
    cat_sources = [
        feature
        for feature, cats in zip(CATEGORICAL, encoder.categories_, strict=True)
        for _ in cats
    ]
    return NUMERIC + cat_sources


def explain(model: Pipeline, patients: pd.DataFrame, top_n: int = 3) -> list[str]:
    """Name the ``top_n`` features that pushed each patient's prediction the most.

    Contribution = transformed feature value x logistic-regression coefficient, so only
    the categories a patient actually has (one-hot = 1) can contribute.
    """
    transformed = model.named_steps["preprocess"].transform(patients[FEATURES])
    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()
    contributions = transformed * model.named_steps["model"].coef_[0]
    sources = _source_features(model)

    explanations = []
    for row_contrib, (_, patient) in zip(contributions, patients.iterrows(), strict=True):
        parts = []
        for j in np.argsort(-np.abs(row_contrib))[:top_n]:
            feature = sources[j]
            direction = "↑ risk" if row_contrib[j] > 0 else "↓ risk"
            parts.append(f"{feature} = {patient[feature]} ({direction})")
        explanations.append("Main factors: " + ", ".join(parts))
    return explanations


class OfflineLLM:
    """Drop-in replacement for the Granite LLM that works without a token or internet.

    ``invoke(prompt)`` reads the patient JSON from a prompt built by
    :func:`hypertension_llm.prompts.build_prompt`, predicts with the logistic-regression
    baseline and answers in the same ``Prediction: / Reasoning:`` format as Granite, so
    the rest of the pipeline (parser, batch prediction, evaluation) works unchanged.

    The model is trained on the 80% training split of :func:`run_baseline`.
    """

    def __init__(self, df: pd.DataFrame | None = None, seed: int = 42):
        if df is None:
            from hypertension_llm.data import load_dataset

            df = load_dataset()
        _, _, self.model = run_baseline(df, seed=seed)

    def invoke(self, prompt: str, **_: object) -> str:
        import json

        block = prompt.split("### Patient data:", 1)[1].split("### Response:", 1)[0]
        patient = pd.DataFrame([json.loads(block)])[FEATURES]
        label = self.model.predict(patient)[0]
        reasoning = explain(self.model, patient)[0]
        return f"Prediction: {label}\nReasoning: {reasoning}"


def run_baseline(
    df: pd.DataFrame, test_size: float = 0.2, seed: int = 42
) -> tuple[pd.DataFrame, pd.Series, Pipeline]:
    """Train on a stratified split and predict the held-out patients.

    Returns:
        results: test patients with ``prediction`` / ``reasoning`` / ``correct`` columns
            (same shape as :func:`hypertension_llm.predict.predict_batch` output).
        weights: model coefficients per transformed feature, largest effect first.
        model: the fitted pipeline, usable for single-patient predictions.
    """
    train, test = train_test_split(df, test_size=test_size, stratify=df[TARGET], random_state=seed)
    model = build_model().fit(train[FEATURES], train[TARGET])

    results = test.copy()
    results["prediction"] = model.predict(test[FEATURES])
    results["reasoning"] = explain(model, test)
    results["correct"] = results["prediction"] == results[TARGET]

    names = model.named_steps["preprocess"].get_feature_names_out()
    coefs = model.named_steps["model"].coef_[0]
    weights = pd.Series(coefs, index=[n.split("__", 1)[1] for n in names])
    weights = weights.reindex(weights.abs().sort_values(ascending=False).index)
    return results, weights, model
