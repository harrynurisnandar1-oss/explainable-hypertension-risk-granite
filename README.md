# 🩺 Explainable Hypertension Risk Prediction with IBM Granite

[![CI](https://github.com/harrynurisnandar1-oss/explainable-hypertension-risk-granite/actions/workflows/ci.yml/badge.svg)](https://github.com/harrynurisnandar1-oss/explainable-hypertension-risk-granite/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![Model](https://img.shields.io/badge/LLM-IBM%20Granite%203.3%208B-0f62fe)
![LangChain](https://img.shields.io/badge/LangChain-Replicate-1c3c3c)

Zero-shot **classification and summarization** of tabular patient data with a large language model.
Each patient record is sent to **IBM Granite 3.3 8B Instruct**, which predicts whether the patient has hypertension and **explains why in plain language**. The predictions are then checked against the true labels with standard classification metrics.

> ⚠️ **Disclaimer:** this is an educational and research project. It is **not** a medical device and must not be used for diagnosis or treatment decisions.

---

## ✨ Features

- **LLM as a classifier:** no training or fine-tuning; Granite reasons over the structured features directly.
- **Explainable output:** every prediction comes with a short rationale that cites the features that drove it.
- **Robust parsing:** a structured prompt format (`Prediction:` / `Reasoning:`) plus a tolerant regex parser that handles markdown, casing and free-form answers.
- **Measured, not assumed:** accuracy, precision, recall, F1 and a confusion matrix on a stratified sample.
- **Reproducible:** seeded, stratified sampling, central config and a CLI that writes predictions and metrics to disk.
- **Tested:** offline unit tests (the LLM is mocked) and GitHub Actions CI with linting.

## 🧭 How it works

```mermaid
flowchart LR
    A[CSV dataset] --> B[Stratified sample]
    B --> C[Prompt builder<br/>features + units + output format]
    C --> D[IBM Granite 3.3 8B Instruct<br/>via Replicate]
    D --> E[Response parser<br/>label + reasoning]
    E --> F[Evaluation<br/>accuracy / F1 / confusion matrix]
    E --> G[predictions.csv]
```

## 📁 Project structure

```
├── src/hypertension_llm/
│   ├── config.py        # model id, generation parameters, paths, API token
│   ├── data.py          # dataset loading + stratified sampling
│   ├── prompts.py       # prompt template
│   ├── model.py         # Replicate / LangChain LLM factory
│   ├── parser.py        # Yes/No + reasoning extraction
│   ├── predict.py       # single and batch prediction with retries
│   ├── evaluate.py      # classification metrics
│   └── baseline.py      # offline logistic-regression baseline
├── scripts/
│   ├── run_prediction.py       # Granite predictions (needs Replicate token)
│   └── run_baseline.py         # offline results, no API needed
├── notebooks/                  # end-to-end walkthrough (EDA → prompting → evaluation)
├── data/                       # hypertension dataset (see data/README.md)
├── docs/presentation.pptx      # project presentation
├── tests/                      # pytest suite (no API calls)
└── results/                    # generated predictions and metrics (git-ignored)
```

## 🚀 Quick start

### 1. Install

```bash
git clone https://github.com/harrynurisnandar1-oss/explainable-hypertension-risk-granite.git
cd explainable-hypertension-risk-granite

python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

### 2. Add your Replicate API token

Create a token at <https://replicate.com/account/api-tokens>, then:

```bash
cp .env.example .env
# edit .env → REPLICATE_API_TOKEN=r8_...
```

### 3. Run

**Command line**

```bash
python scripts/run_prediction.py --n-samples 20 --seed 42
```

| Option | Default | Description |
|---|---|---|
| `--n-samples` | `20` | Number of patients to evaluate (1 API call each) |
| `--seed` | `42` | Random seed for sampling |
| `--no-stratify` | off | Use plain random sampling |
| `--temperature` | `0.2` | Sampling temperature |
| `--max-tokens` | `300` | Maximum tokens per response |
| `--data` | `data/hypertension_dataset.csv` | Input dataset |
| `--output` | `results/predictions.csv` | Predictions file (metrics go to `*_metrics.json`) |

**Notebook**

Open [`notebooks/hypertension_risk_prediction_ibm_granite.ipynb`](notebooks/hypertension_risk_prediction_ibm_granite.ipynb) locally or in Google Colab. In Colab, add a secret named `REPLICATE_API_TOKEN`.

**As a library**

```python
from hypertension_llm import load_dataset, sample_patients, predict_batch, evaluate_predictions
from hypertension_llm.model import get_llm

df = load_dataset()
results = predict_batch(get_llm(), sample_patients(df, 10))
print(evaluate_predictions(results).summary())
```

## 💬 Example

**Prompt (abridged)**

```text
### Instruction:
You are a clinical decision-support assistant. Based on the patient record below,
predict whether the patient has hypertension and briefly explain your reasoning ...

Answer in exactly this format:
Prediction: <Yes or No>
Reasoning: <2-4 sentences citing the most important features>

### Patient data:
{"Age": 69, "Salt_Intake": 8.0, "Stress_Score": 9, "BP_History": "Normal",
 "Sleep_Duration": 6.4, "BMI": 25.8, "Medication": "None", "Family_History": "Yes",
 "Exercise_Level": "Low", "Smoking_Status": "Non-Smoker"}

### Response:
```

**Expected response format**

```text
Prediction: Yes
Reasoning: <the model's explanation, citing e.g. age, stress, family history and exercise level>
```

## 📊 Results

### Offline baseline (no API needed)

A logistic-regression model trained on 80% of the data and tested on the remaining 20% (397 patients):

```bash
python scripts/run_baseline.py
```

| Metric | Logistic regression (offline) | IBM Granite (zero-shot) |
|---|---|---|
| Test patients | 397 | _run `run_prediction.py`_ |
| Accuracy | **0.872** | _to be filled_ |
| Precision | 0.886 | _to be filled_ |
| Recall | 0.864 | _to be filled_ |
| F1-score | 0.875 | _to be filled_ |

Strongest risk factors found by the baseline: **BP history of hypertension**, smoking, family history, stress score and age. Longer sleep lowers risk.

The Granite column comes from `python scripts/run_prediction.py` (requires a Replicate token) → `results/predictions_metrics.json`.

## ⚙️ Generation parameters

Defined in [`config.py`](src/hypertension_llm/config.py) and passed to Replicate as `model_kwargs`:

| Parameter | Value | Why |
|---|---|---|
| `temperature` | 0.2 | Stable classification with fluent explanations |
| `top_p` / `top_k` | 0.95 / 50 | Nucleus and top-k sampling |
| `max_tokens` / `min_tokens` | 300 / 20 | Room for a short rationale |
| `frequency_penalty` | 0.2 | Discourages repetitive phrasing |

## 📚 Dataset

[Hypertension Risk Prediction Dataset](https://www.kaggle.com/datasets/miadul/hypertension-risk-prediction-dataset) on Kaggle: 1,985 records, 10 features (age, salt intake, stress score, BP history, sleep duration, BMI, medication, family history, exercise level, smoking status) and a binary target `Has_Hypertension`. See [`data/README.md`](data/README.md).

## 🧪 Development

```bash
pip install -r requirements-dev.txt
pip install -e .
ruff check .
pytest
```

## ⚠️ Limitations

- Zero-shot LLM predictions can vary between runs and can sound convincing while being wrong.
- Evaluation uses a small sample to keep API costs low.
- Not validated clinically.

## 🗺️ Roadmap

- [x] Logistic-regression baseline for comparison (offline)
- [ ] Few-shot prompting
- [ ] Larger-scale evaluation with response caching
- [ ] Simple web demo (Streamlit / Gradio)

## 🎤 Presentation

The project slides are in [`docs/presentation.pptx`](docs/presentation.pptx).

## 👤 Author

**Harry Nur Isnandar**

---

© Harry Nur Isnandar. All rights reserved. The dataset is the property of its original author on Kaggle.
