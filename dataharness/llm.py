"""OpenRouter chat model through LangChain's OpenAI-compatible client."""

from __future__ import annotations

from langchain_openai import ChatOpenAI
from pydantic import SecretStr

from dataharness.config import LlmConfig


def build_chat_model(config: LlmConfig) -> ChatOpenAI:
    """Create a chat model that makes no hidden retries.

    OpenRouter uses the OpenAI chat-completions API. ``max_retries=0`` keeps
    retries explicit: any repair or retry loop belongs to our LangGraph and must
    show up in the trace.
    """

    return ChatOpenAI(
        model=config.model,
        api_key=SecretStr(config.api_key),
        base_url=config.base_url,
        temperature=config.temperature,
        timeout=config.request_timeout_s,
        max_retries=0,
        use_responses_api=False,
    )
