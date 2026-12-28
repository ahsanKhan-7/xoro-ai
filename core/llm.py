"""One place to build the chat model, with a timeout and a retry limit so a stuck call can't hang the app."""
from __future__ import annotations

import os


def get_llm(temperature: float = 0.3):
    from langchain_mistralai import ChatMistralAI

    return ChatMistralAI(
        model=os.getenv("XORO_LLM_MODEL", "mistral-small-latest"),
        mistral_api_key=os.getenv("MISTRAL_API_KEY"),
        temperature=temperature,
        timeout=int(os.getenv("XORO_LLM_TIMEOUT_S", "60")),
        max_retries=int(os.getenv("XORO_LLM_MAX_RETRIES", "2")),
    )
