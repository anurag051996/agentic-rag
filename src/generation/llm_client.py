"""
src/generation/llm_client.py
──────────────────────────────
Unified LLM client that dispatches to OpenAI or Anthropic.
Used by both the ReAct agent and the RAGAS evaluator.
"""

import logging
from tenacity import retry, stop_after_attempt, wait_exponential

from config.settings import settings

logger = logging.getLogger(__name__)


class LLMClient:
    """
    Thin wrapper around OpenAI / Anthropic chat completion APIs.

    Usage:
        client = LLMClient()
        text = client.chat(system="You are helpful.", user="What is RAG?")
    """

    def __init__(self, model: str | None = None, provider: str | None = None):
        self.model = model or settings.llm_model
        self.provider = (provider or settings.llm_provider).lower()
        self._client = None

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(min=1, max=10))
    def chat(
        self,
        user: str,
        system: str = "You are a helpful assistant.",
        temperature: float = 0.0,
        max_tokens: int = 2048,
    ) -> str:
        """Send a single-turn chat and return the response text."""
        if self.provider == "openai":
            return self._chat_openai(system, user, temperature, max_tokens)
        elif self.provider == "anthropic":
            return self._chat_anthropic(system, user, temperature, max_tokens)
        else:
            raise ValueError(f"Unknown provider: {self.provider!r}. Use 'openai' or 'anthropic'.")

    def _chat_openai(self, system: str, user: str, temperature: float, max_tokens: int) -> str:
        try:
            from openai import OpenAI
        except ImportError:
            raise ImportError("pip install openai")
        client = OpenAI(api_key=settings.openai_api_key)
        resp = client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            temperature=temperature,
            max_tokens=max_tokens,
        )
        return resp.choices[0].message.content.strip()

    def _chat_anthropic(self, system: str, user: str, temperature: float, max_tokens: int) -> str:
        try:
            import anthropic
        except ImportError:
            raise ImportError("pip install anthropic")
        client = anthropic.Anthropic(api_key=settings.anthropic_api_key)
        resp = client.messages.create(
            model=self.model,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": user}],
            temperature=temperature,
        )
        return resp.content[0].text.strip()
