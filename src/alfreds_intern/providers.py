"""The provider layer: one small class per API style, all with the same method.

The rest of the app only ever calls `llm.complete(system, messages, max_tokens, tools)`
and only ever catches `LLMError`, so it never knows (or cares) which company's
model is answering. This is the adapter pattern.

Messages use one neutral format inside the app:
    {"role": "user", "content": "..."}
    {"role": "assistant", "content": "...", "tool_calls": [ToolCall, ...]}   # tool_calls optional
    {"role": "tool", "tool_call_id": "...", "name": "...", "content": "<json result>"}
Each adapter translates that to and from its API's own format. Tool calls are where
the two styles differ most, so compare `_to_anthropic` with `_to_openai`.
"""

import json
from dataclasses import dataclass, field
from typing import Any, Protocol

import anthropic
import openai

from .config import Settings


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    stop_reason: str | None
    tool_calls: list[ToolCall] = field(default_factory=list)  # empty = a final answer


class LLMError(Exception):
    """Any failure talking to any provider (bad key, rate limit, network, ...)."""


class LLMClient(Protocol):
    def complete(
        self, system: str, messages: list[dict], max_tokens: int, tools: list[dict] | None = None
    ) -> Reply: ...


# --- Anthropic ----------------------------------------------------------------------------

def _to_anthropic(messages: list[dict]) -> list[dict]:
    """Tool calls are `tool_use` blocks inside the assistant message; their results are
    `tool_result` blocks inside the next *user* message (all results of a step together)."""
    out: list[dict] = []
    for m in messages:
        if m["role"] == "tool":
            block = {"type": "tool_result", "tool_use_id": m["tool_call_id"], "content": m["content"]}
            prev = out[-1] if out else None
            if prev and prev["role"] == "user" and isinstance(prev["content"], list):
                prev["content"].append(block)
            else:
                out.append({"role": "user", "content": [block]})
        elif m["role"] == "assistant" and m.get("tool_calls"):
            content: list[dict] = [{"type": "text", "text": m["content"]}] if m.get("content") else []
            content += [
                {"type": "tool_use", "id": c.id, "name": c.name, "input": c.arguments} for c in m["tool_calls"]
            ]
            out.append({"role": "assistant", "content": content})
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


class AnthropicClient:
    """Anthropic's Messages API: the system prompt is its own parameter."""

    def __init__(self, settings: Settings) -> None:
        self.model = settings.model
        self.client = anthropic.Anthropic(api_key=settings.api_key)

    def complete(self, system, messages, max_tokens, tools=None) -> Reply:
        extra = {}
        if tools:
            extra["tools"] = [
                {"name": t["name"], "description": t["description"], "input_schema": t["parameters"]} for t in tools
            ]
        try:
            r = self.client.messages.create(
                model=self.model, system=system, messages=_to_anthropic(messages), max_tokens=max_tokens, **extra
            )
        except anthropic.APIError as err:
            raise LLMError(str(err)) from err
        return Reply(
            text="".join(b.text for b in r.content if b.type == "text"),
            input_tokens=r.usage.input_tokens,
            output_tokens=r.usage.output_tokens,
            stop_reason=r.stop_reason,
            tool_calls=[ToolCall(b.id, b.name, dict(b.input)) for b in r.content if b.type == "tool_use"],
        )


# --- OpenAI-compatible (Groq, Gemini, OpenRouter, Ollama, OpenAI) -------------------------

def _to_openai(system: str, messages: list[dict]) -> list[dict]:
    """The system prompt is the first message. Tool calls are a `tool_calls` list on the
    assistant message (arguments as a JSON *string*); each result is its own `tool` message."""
    out: list[dict] = [{"role": "system", "content": system}]
    for m in messages:
        if m["role"] == "tool":
            out.append({"role": "tool", "tool_call_id": m["tool_call_id"], "content": m["content"]})
        elif m["role"] == "assistant" and m.get("tool_calls"):
            out.append({
                "role": "assistant",
                "content": m.get("content") or None,
                "tool_calls": [
                    {"id": c.id, "type": "function", "function": {"name": c.name, "arguments": json.dumps(c.arguments)}}
                    for c in m["tool_calls"]
                ],
            })
        else:
            out.append({"role": m["role"], "content": m["content"]})
    return out


def _parse_arguments(raw: str | None) -> dict[str, Any]:
    try:
        args = json.loads(raw or "{}")
        return args if isinstance(args, dict) else {"_invalid_arguments": raw}
    except json.JSONDecodeError:
        return {"_invalid_arguments": raw}  # run_tool reports this back to the model


class OpenAICompatibleClient:
    """OpenAI's Chat Completions format, spoken by Groq, Gemini, OpenRouter, Ollama and more."""

    def __init__(self, settings: Settings) -> None:
        self.model = settings.model
        self.client = openai.OpenAI(
            api_key=settings.api_key or "not-needed",  # Ollama ignores the key
            base_url=settings.base_url,
        )

    def complete(self, system, messages, max_tokens, tools=None) -> Reply:
        extra = {}
        if tools:
            extra["tools"] = [{"type": "function", "function": t} for t in tools]
        try:
            r = self.client.chat.completions.create(
                model=self.model, messages=_to_openai(system, messages), max_tokens=max_tokens, **extra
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
            tool_calls=[
                ToolCall(tc.id, tc.function.name, _parse_arguments(tc.function.arguments))
                for tc in (choice.message.tool_calls or [])
            ],
        )


def make_client(settings: Settings) -> LLMClient:
    if not settings.model:
        raise LLMError(f"No model set for provider '{settings.provider}'. Set ALFRED_MODEL in .env.")
    if settings.kind == "anthropic":
        return AnthropicClient(settings)
    return OpenAICompatibleClient(settings)
