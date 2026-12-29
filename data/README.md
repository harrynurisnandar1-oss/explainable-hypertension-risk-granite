# Dataset

**Source:** [Hypertension Risk Prediction Dataset](https://www.kaggle.com/datasets/miadul/hypertension-risk-prediction-dataset) by *miadul* on Kaggle.
All credit for the data goes to the original author; check the Kaggle page for its license terms.

**File:** `hypertension_dataset.csv`, 1,985 rows × 11 columns, no missing values.

| Column | Type | Values / range | Description |
|---|---|---|---|
| `Age` | int | 18 – 84 | Age in years |
| `Salt_Intake` | float | 2.5 – 16.4 | Daily salt intake (g) |
| `Stress_Score` | int | 0 – 10 | Self-reported stress level |
| `BP_History` | category | Normal, Prehypertension, Hypertension | Previous blood-pressure status |
| `Sleep_Duration` | float | 1.5 – 11.4 | Average sleep (hours/night) |
| `BMI` | float | 11.9 – 41.9 | Body-mass index |
| `Medication` | category | None, Beta Blocker, ACE Inhibitor, Diuretic, Other | Current medication |
| `Family_History` | category | Yes, No | Family history of hypertension |
| `Exercise_Level` | category | Low, Moderate, High | Physical activity level |
| `Smoking_Status` | category | Smoker, Non-Smoker | Smoking status |
| **`Has_Hypertension`** | **target** | Yes (1,032), No (953) | Hypertension diagnosis |

> Note: `Medication = "None"` is a real category. Load the file with `hypertension_llm.load_dataset()` (or `pd.read_csv(..., keep_default_na=False)`) so pandas doesn't turn it into `NaN`.
