"""The brain. Everything AI-related lives here; the CLI, API and frontend only call it.

The core is stateless on purpose: callers pass in the whole conversation and get
one reply back. That mirrors how LLM APIs work, and it means any interface
(terminal, HTTP, browser) can hold the history however it likes.

Which model answers is decided by config + providers.py, never here.
"""

from . import config
from .prompts import SYSTEM_PROMPT
from .providers import LLMClient, LLMError, Reply, make_client

__all__ = ["Intern", "Reply", "LLMError", "FALLBACK_REPLY"]

# What the intern says when there's no API key: it's asleep.
FALLBACK_REPLY = "ZzzZZzz"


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
        return f"{self.settings.provider} · {self.settings.model}"

    def reply(self, messages: list[dict]) -> Reply:
        """Send the full conversation, get the next assistant message back."""
        if self.asleep:
            return Reply(text=FALLBACK_REPLY, input_tokens=0, output_tokens=0, stop_reason="asleep")
        return self.llm.complete(self.system_prompt, messages, self.settings.max_tokens)
