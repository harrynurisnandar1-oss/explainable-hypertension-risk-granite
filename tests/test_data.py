import pandas as pd
import pytest

from hypertension_llm.config import DEFAULT_DATA_PATH
from hypertension_llm.data import FEATURES, TARGET, load_dataset, sample_patients


def test_bundled_dataset_loads():
    df = load_dataset(DEFAULT_DATA_PATH)
    assert set(FEATURES + [TARGET]) <= set(df.columns)
    assert len(df) > 1000


def test_medication_none_is_not_nan():
    df = load_dataset(DEFAULT_DATA_PATH)
    assert df["Medication"].isna().sum() == 0
    assert "None" in set(df["Medication"])


def test_missing_columns_raise(tmp_path):
    path = tmp_path / "bad.csv"
    pd.DataFrame({"Age": [1]}).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_dataset(path)


def test_stratified_sample_is_balanced(patients_df):
    sample = sample_patients(patients_df, 4, seed=0)
    assert len(sample) == 4
    assert sample[TARGET].value_counts().to_dict() == {"Yes": 2, "No": 2}


def test_sample_is_reproducible(patients_df):
    a = sample_patients(patients_df, 4, seed=1)
    b = sample_patients(patients_df, 4, seed=1)
    assert list(a.index) == list(b.index)


def test_sample_larger_than_data_returns_all(patients_df):
    assert len(sample_patients(patients_df, 100)) == len(patients_df)


def test_sample_rejects_non_positive(patients_df):
    with pytest.raises(ValueError):
        sample_patients(patients_df, 0)
