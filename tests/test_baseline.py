from hypertension_llm.baseline import explain, run_baseline
from hypertension_llm.data import FEATURES, load_dataset
from hypertension_llm.evaluate import evaluate_predictions


def test_baseline_runs_offline():
    df = load_dataset()
    results, weights, _ = run_baseline(df, seed=0)
    report = evaluate_predictions(results)
    assert report.n_parsed == len(results) == round(len(df) * 0.2)
    assert report.accuracy > 0.6
    assert len(weights) > 10


def test_baseline_explanations_name_features():
    df = load_dataset()
    results, _, model = run_baseline(df, seed=0)
    assert results["reasoning"].str.startswith("Main factors: ").all()
    assert all(any(f in text for f in FEATURES) for text in results["reasoning"])

    single = explain(model, df.head(1), top_n=2)
    assert len(single) == 1
    assert single[0].count("risk)") == 2


def test_get_llm_without_token_is_offline(monkeypatch):
    from hypertension_llm import config
    from hypertension_llm.baseline import OfflineLLM
    from hypertension_llm.model import get_llm
    from hypertension_llm.parser import parse_response
    from hypertension_llm.prompts import build_prompt

    monkeypatch.delenv("REPLICATE_API_TOKEN", raising=False)
    monkeypatch.setattr(config, "PROJECT_ROOT", config.PROJECT_ROOT / "no-such-dir")
    llm = get_llm()
    assert isinstance(llm, OfflineLLM)

    patient = load_dataset().iloc[0].to_dict()
    parsed = parse_response(llm.invoke(build_prompt(patient)))
    assert parsed.label in {"Yes", "No"}
    assert parsed.reasoning.startswith("Main factors: ")
