"""Parse free-text LLM responses into a structured prediction."""

from __future__ import annotations

import re
from dataclasses import dataclass

_PREDICTION_RE = re.compile(
    r"prediction\s*[:\-]?\s*[*_`\"']*\s*(yes|no)\b",
    re.IGNORECASE,
)
_REASONING_RE = re.compile(
    r"(?:reasoning|explanation|reason)\s*[*_]*\s*[:\-]\s*[*_]*\s*(.+)",
    re.IGNORECASE | re.DOTALL,
)
_FALLBACK_RE = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


@dataclass(frozen=True)
class ParsedResponse:
    label: str | None  # "Yes", "No", or None when the answer could not be parsed
    reasoning: str


def _normalise(label: str) -> str:
    return label.strip().capitalize()


def parse_response(text: str) -> ParsedResponse:
    """Extract the Yes/No prediction and the reasoning from a model response.

    Looks for an explicit ``Prediction: Yes/No`` line first, then falls back to
    the first standalone yes/no in the opening line of the response.
    """
    text = (text or "").strip()

    label = None
    match = _PREDICTION_RE.search(text)
    if match:
        label = _normalise(match.group(1))
    elif text:
        first_line = text.splitlines()[0]
        fallback = _FALLBACK_RE.search(first_line)
        if fallback:
            label = _normalise(fallback.group(1))

    reasoning_match = _REASONING_RE.search(text)
    if reasoning_match:
        reasoning = reasoning_match.group(1).strip()
    else:
        reasoning = _PREDICTION_RE.sub("", text, count=1).strip()

    return ParsedResponse(label=label, reasoning=reasoning)
