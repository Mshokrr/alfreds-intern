"""The provider layer: one small class per API style, all with the same method.

The rest of the app only ever calls `llm.complete(system, messages, max_tokens)`
and only ever catches `LLMError`, so it never knows (or cares) which company's
model is answering. This is the adapter pattern.
"""

from dataclasses import dataclass
from typing import Protocol

import anthropic
import openai

from .config import Settings


@dataclass
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    stop_reason: str | None


class LLMError(Exception):
    """Any failure talking to any provider (bad key, rate limit, network, ...)."""


class LLMClient(Protocol):
    def complete(self, system: str, messages: list[dict], max_tokens: int) -> Reply: ...


class AnthropicClient:
    """Anthropic's Messages API: the system prompt is its own parameter."""

    def __init__(self, settings: Settings) -> None:
        self.model = settings.model
        self.client = anthropic.Anthropic(api_key=settings.api_key)

    def complete(self, system: str, messages: list[dict], max_tokens: int) -> Reply:
        try:
            r = self.client.messages.create(
                model=self.model, system=system, messages=messages, max_tokens=max_tokens
            )
        except anthropic.APIError as err:
            raise LLMError(str(err)) from err
        text = "".join(b.text for b in r.content if b.type == "text")
        return Reply(text, r.usage.input_tokens, r.usage.output_tokens, r.stop_reason)


class OpenAICompatibleClient:
    """OpenAI's Chat Completions format, spoken by Groq, Gemini, OpenRouter, Ollama and more.

    Differences from Anthropic worth noticing:
      - the system prompt is just the first message, with role "system"
      - the reply is in choices[0].message.content
      - token counts are called prompt_tokens / completion_tokens
    """

    def __init__(self, settings: Settings) -> None:
        self.model = settings.model
        self.client = openai.OpenAI(
            api_key=settings.api_key or "not-needed",  # Ollama ignores the key
            base_url=settings.base_url,
        )

    def complete(self, system: str, messages: list[dict], max_tokens: int) -> Reply:
        try:
            r = self.client.chat.completions.create(
                model=self.model,
                messages=[{"role": "system", "content": system}, *messages],
                max_tokens=max_tokens,
            )
        except openai.APIError as err:
            raise LLMError(str(err)) from err
        choice = r.choices[0]
        usage = r.usage
        return Reply(
            text=choice.message.content or "",
            input_tokens=getattr(usage, "prompt_tokens", 0) or 0,
            output_tokens=getattr(usage, "completion_tokens", 0) or 0,
            stop_reason=choice.finish_reason,
        )


def make_client(settings: Settings) -> LLMClient:
    if not settings.model:
        raise LLMError(f"No model set for provider '{settings.provider}'. Set ALFRED_MODEL in .env.")
    if settings.kind == "anthropic":
        return AnthropicClient(settings)
    return OpenAICompatibleClient(settings)
