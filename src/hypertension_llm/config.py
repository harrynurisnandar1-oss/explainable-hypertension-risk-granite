"""Central configuration: model id, generation parameters and file paths."""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_DATA_PATH = PROJECT_ROOT / "data" / "hypertension_dataset.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "results" / "predictions.csv"

MODEL_ID = "ibm-granite/granite-3.3-8b-instruct"
API_TOKEN_ENV = "REPLICATE_API_TOKEN"


@dataclass(frozen=True)
class GenerationConfig:
    """Sampling parameters forwarded to the Replicate model as ``model_kwargs``."""

    max_tokens: int = 300
    min_tokens: int = 20
    temperature: float = 0.2
    top_p: float = 0.95
    top_k: int = 50
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.2

    def to_dict(self) -> dict:
        return asdict(self)


def get_api_token() -> str:
    """Return the Replicate API token from the environment or a local ``.env`` file."""
    try:
        from dotenv import load_dotenv

        load_dotenv(PROJECT_ROOT / ".env")
    except ImportError:  # python-dotenv is optional
        pass

    token = os.getenv(API_TOKEN_ENV)
    if not token:
        raise RuntimeError(
            f"{API_TOKEN_ENV} is not set. Copy .env.example to .env and add your token "
            "from https://replicate.com/account/api-tokens"
        )
    return token
