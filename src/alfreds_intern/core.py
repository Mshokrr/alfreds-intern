"""The brain. Everything AI-related lives here; the CLI, API and frontend only call it.

The core is stateless on purpose: callers pass in the whole conversation (and the
running summary) and get one reply back. That mirrors how LLM APIs work, and it
means any interface (terminal, HTTP, browser) can hold the history however it likes.

Memory management: a sliding window plus a running summary.
  - The history grows until it has more than `history_max` messages.
  - Then the older messages are folded into the summary with one extra LLM call,
    and only the last ~`history_keep` messages are sent word for word.
  - The summary rides along in the system prompt.

Tools: the agent loop.
  - The model may answer with tool calls instead of text. We run them, append the
    results to the conversation, and call the model again, up to `max_steps` times.
  - Tool calls stay inside one reply: the caller only ever sees user/assistant text,
    plus a log of which tools ran.

Which model answers is decided by config + providers.py, never here.
"""

from dataclasses import dataclass, field

from . import config
from .prompts import SUMMARY_PROMPT, SYSTEM_PROMPT, TOOLS_PROMPT
from .providers import LLMClient, LLMError, Reply, make_client
from .tools import TOOL_SPECS, run_tool

__all__ = ["Intern", "Turn", "ToolUse", "Reply", "LLMError", "FALLBACK_REPLY", "describe_tool_use"]

# What the intern says when there's no API key: it's asleep.
FALLBACK_REPLY = "ZzzZZzz"


@dataclass
class ToolUse:
    name: str
    arguments: dict
    result: str  # JSON text, as the model saw it


@dataclass
class Turn:
    reply: Reply
    summary: str | None  # the running summary: send it back next time
    dropped: int         # how many of the oldest messages the caller should now drop
    tools_used: list[ToolUse] = field(default_factory=list)


class Intern:
    def __init__(
        self,
        llm: LLMClient | None = None,
        settings: config.Settings = config.SETTINGS,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        self.settings = settings
        self.system_prompt = system_prompt
        # No client passed in and no key for the chosen provider: sleep through every message.
        self.asleep = llm is None and not settings.has_key
        self.llm = None if self.asleep else (llm or make_client(settings))

    def describe(self) -> str:
        tools = "tools on" if self.settings.tools_enabled else "tools off"
        return f"{self.settings.provider} · {self.settings.model} · {tools}"

    def reply(self, messages: list[dict], summary: str | None = None) -> Turn:
        """Send the conversation (and running summary), get the next assistant message back."""
        if self.asleep:
            sleepy = Reply(text=FALLBACK_REPLY, input_tokens=0, output_tokens=0, stop_reason="asleep")
            return Turn(sleepy, summary, dropped=0)

        # 1. Memory: fold old messages into the summary if the history got long.
        dropped = 0
        if len(messages) > self.settings.history_max:
            old, messages = self._split(messages)
            if old:
                summary = self._summarize(summary, old)
                dropped = len(old)

        system = self.system_prompt
        if summary:
            system += f"\n\n## Earlier in this conversation\n{summary}"
        if self.settings.tools_enabled:
            system += "\n\n" + TOOLS_PROMPT  # last, so its voice reminder is the final word

        # 2. The agent loop.
        reply, tools_used = self._run(system, list(messages))
        return Turn(reply, summary, dropped, tools_used)

    def _run(self, system: str, transcript: list[dict]) -> tuple[Reply, list[ToolUse]]:
        tools = TOOL_SPECS if self.settings.tools_enabled else None
        used: list[ToolUse] = []
        tokens_in = tokens_out = 0

        for _ in range(self.settings.max_steps):
            reply = self.llm.complete(system, transcript, self.settings.max_tokens, tools)
            tokens_in += reply.input_tokens
            tokens_out += reply.output_tokens

            if not reply.tool_calls:  # a final answer: we're done
                reply.input_tokens, reply.output_tokens = tokens_in, tokens_out
                return reply, used

            # The model asked for tools: record its request, run each one, hand back the results.
            transcript.append({"role": "assistant", "content": reply.text, "tool_calls": reply.tool_calls})
            for call in reply.tool_calls:
                result = run_tool(call.name, call.arguments)
                used.append(ToolUse(call.name, call.arguments, result))
                transcript.append({"role": "tool", "tool_call_id": call.id, "name": call.name, "content": result})

        # Every step asked for more tools. Stop rather than loop (and spend) forever.
        stopped = Reply(
            text=f"(I stopped after {self.settings.max_steps} rounds of tool calls without reaching an answer.)",
            input_tokens=tokens_in, output_tokens=tokens_out, stop_reason="max_steps",
        )
        return stopped, used

    def _split(self, messages: list[dict]) -> tuple[list[dict], list[dict]]:
        """Cut into (old, recent). The recent part must start with a user message."""
        cut = max(1, len(messages) - self.settings.history_keep)
        while cut > 0 and messages[cut]["role"] != "user":
            cut -= 1
        return messages[:cut], messages[cut:]

    def _summarize(self, summary: str | None, old: list[dict]) -> str:
        transcript = "\n".join(f"{m['role']}: {m['content']}" for m in old)
        request = (
            f"Existing summary:\n{summary or '(none yet)'}\n\n"
            f"Newer messages to fold in:\n{transcript}"
        )
        result = self.llm.complete(SUMMARY_PROMPT, [{"role": "user", "content": request}], self.settings.max_tokens)
        return result.text.strip()


def describe_tool_use(use: ToolUse, width: int = 60) -> str:
    """One readable line, e.g. save_flashcard(topic='tcp', ...) -> {"saved": true, ...}"""
    args = ", ".join(f"{k}={v!r}" for k, v in use.arguments.items())
    result = use.result if len(use.result) <= width else use.result[: width - 1] + "…"
    return f"{use.name}({args}) -> {result}"

