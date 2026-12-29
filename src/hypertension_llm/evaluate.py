"""Classification metrics for LLM predictions."""

from __future__ import annotations

from dataclasses import dataclass, field

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)

from hypertension_llm.data import TARGET

LABELS = ["No", "Yes"]


@dataclass
class EvaluationReport:
    n_total: int
    n_parsed: int
    accuracy: float
    precision: float
    recall: float
    f1: float
    confusion: pd.DataFrame = field(repr=False)

    @property
    def n_unparsed(self) -> int:
        return self.n_total - self.n_parsed

    def to_dict(self) -> dict:
        return {
            "n_total": self.n_total,
            "n_parsed": self.n_parsed,
            "accuracy": self.accuracy,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
        }

    def summary(self) -> str:
        return (
            f"Evaluated {self.n_parsed}/{self.n_total} patients "
            f"({self.n_unparsed} unparseable responses excluded)\n"
            f"  Accuracy : {self.accuracy:.3f}\n"
            f"  Precision: {self.precision:.3f}\n"
            f"  Recall   : {self.recall:.3f}\n"
            f"  F1-score : {self.f1:.3f}\n\n"
            f"Confusion matrix (rows = actual, cols = predicted):\n{self.confusion}"
        )


def evaluate_predictions(
    df: pd.DataFrame,
    target_col: str = TARGET,
    pred_col: str = "prediction",
    positive_label: str = "Yes",
) -> EvaluationReport:
    """Compute metrics, ignoring rows where the model's answer could not be parsed."""
    valid = df[df[pred_col].isin(LABELS)]
    index = [f"actual_{label}" for label in LABELS]
    columns = [f"pred_{label}" for label in LABELS]

    if valid.empty:
        nan = float("nan")
        empty = pd.DataFrame(0, index=index, columns=columns)
        return EvaluationReport(len(df), 0, nan, nan, nan, nan, empty)

    y_true, y_pred = valid[target_col], valid[pred_col]
    kwargs = {"pos_label": positive_label, "zero_division": 0}
    cm = confusion_matrix(y_true, y_pred, labels=LABELS)
    return EvaluationReport(
        n_total=len(df),
        n_parsed=len(valid),
        accuracy=float(accuracy_score(y_true, y_pred)),
        precision=float(precision_score(y_true, y_pred, **kwargs)),
        recall=float(recall_score(y_true, y_pred, **kwargs)),
        f1=float(f1_score(y_true, y_pred, **kwargs)),
        confusion=pd.DataFrame(cm, index=index, columns=columns),
    )
