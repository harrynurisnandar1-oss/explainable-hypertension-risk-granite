"""Dataset loading and sampling utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from hypertension_llm.config import DEFAULT_DATA_PATH

TARGET = "Has_Hypertension"
FEATURES = [
    "Age",
    "Salt_Intake",
    "Stress_Score",
    "BP_History",
    "Sleep_Duration",
    "BMI",
    "Medication",
    "Family_History",
    "Exercise_Level",
    "Smoking_Status",
]


def load_dataset(path: str | Path = DEFAULT_DATA_PATH) -> pd.DataFrame:
    """Load the hypertension CSV and validate its schema.

    ``keep_default_na=False`` keeps the literal category ``"None"`` in the
    ``Medication`` column instead of turning it into ``NaN``.
    """
    df = pd.read_csv(path, keep_default_na=False, na_values=[""])
    missing = set(FEATURES + [TARGET]) - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {sorted(missing)}")
    return df


def sample_patients(
    df: pd.DataFrame,
    n: int,
    seed: int = 42,
    stratify: bool = True,
) -> pd.DataFrame:
    """Draw ``n`` patients, optionally stratified on the target to keep class balance."""
    if n <= 0:
        raise ValueError("n must be positive")
    if n >= len(df):
        return df.sample(frac=1, random_state=seed)
    if not stratify or n < df[TARGET].nunique():
        return df.sample(n=n, random_state=seed)
    sample, _ = train_test_split(df, train_size=n, stratify=df[TARGET], random_state=seed)
    return sample
