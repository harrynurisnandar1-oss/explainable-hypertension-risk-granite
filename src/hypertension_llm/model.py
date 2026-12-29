"""Factory for the IBM Granite LLM hosted on Replicate (with an offline fallback)."""

from __future__ import annotations

import logging
import os

from hypertension_llm.config import API_TOKEN_ENV, MODEL_ID, GenerationConfig, get_api_token

logger = logging.getLogger(__name__)


def get_llm(
    config: GenerationConfig | None = None,
    model_id: str = MODEL_ID,
    api_token: str | None = None,
    offline: bool | None = None,
):
    """Return the LLM used for predictions.

    - With a Replicate token (argument, environment or ``.env``): a LangChain
      ``Replicate`` LLM running IBM Granite.
    - Without a token, or with ``offline=True``: an :class:`OfflineLLM` that answers
      in the same format using the local logistic-regression baseline, so no token
      or internet connection is needed.
    """
    if offline is None:
        try:
            api_token = api_token or get_api_token()
            offline = False
        except RuntimeError:
            offline = True

    if offline:
        from hypertension_llm.baseline import OfflineLLM

        message = f"{API_TOKEN_ENV} not set → OFFLINE mode (local logistic-regression baseline)."
        logger.warning(message)
        print(message)
        return OfflineLLM()

    from langchain_community.llms import Replicate

    config = config or GenerationConfig()
    return Replicate(
        model=model_id,
        replicate_api_token=api_token or os.environ[API_TOKEN_ENV],
        model_kwargs=config.to_dict(),
    )
