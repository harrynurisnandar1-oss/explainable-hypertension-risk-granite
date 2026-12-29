import pytest

from hypertension_llm.parser import parse_response


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Prediction: Yes\nReasoning: Old age.", "Yes"),
        ("Prediction: no\nReasoning: Healthy lifestyle.", "No"),
        ("**Prediction:** **Yes**\n**Reasoning:** Stress.", "Yes"),
        ("prediction - NO. reasoning: fine.", "No"),
        ("Yes, the patient likely has hypertension.\nAge is high.", "Yes"),
    ],
)
def test_extracts_label(text, expected):
    assert parse_response(text).label == expected


def test_extracts_reasoning():
    parsed = parse_response("Prediction: Yes\nReasoning: High salt intake and stress.")
    assert parsed.reasoning == "High salt intake and stress."


def test_markdown_reasoning():
    parsed = parse_response("**Prediction:** Yes\n**Reasoning:** Family history.")
    assert parsed.reasoning == "Family history."


@pytest.mark.parametrize("text", ["", None, "I cannot determine this from the data."])
def test_unparseable_returns_none(text):
    assert parse_response(text).label is None


def test_reasoning_fallback_without_header():
    parsed = parse_response("Prediction: No\nThe patient exercises a lot.")
    assert parsed.label == "No"
    assert "exercises" in parsed.reasoning
