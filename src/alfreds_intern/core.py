"""The brain. Everything AI-related lives here; the CLI, API and frontend only call it.

The core is stateless on purpose: callers pass in the whole conversation and get
one reply back. That mirrors how the LLM API itself works, and it means any
interface (terminal, HTTP, browser) can hold the history however it likes.
"""

from dataclasses import dataclass

import anthropic

from . import config
from .prompts import SYSTEM_PROMPT


@dataclass
class Reply:
    text: str
    input_tokens: int
    output_tokens: int
    stop_reason: str | None


class Intern:
    def __init__(
        self,
        client: anthropic.Anthropic | None = None,
        model: str = config.MODEL,
        system_prompt: str = SYSTEM_PROMPT,
        max_tokens: int = config.MAX_TOKENS,
    ) -> None:
        config.require_api_key()
        self.client = client or anthropic.Anthropic()  # reads ANTHROPIC_API_KEY
        self.model = model
        self.system_prompt = system_prompt
        self.max_tokens = max_tokens

    def reply(self, messages: list[dict]) -> Reply:
        """Send the full conversation, get the next assistant message back."""
        response = self.client.messages.create(
            model=self.model,
            max_tokens=self.max_tokens,
            system=self.system_prompt,
            messages=messages,
        )
        # A response is a list of content blocks; join the text ones.
        text = "".join(block.text for block in response.content if block.type == "text")
        return Reply(
            text=text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            stop_reason=response.stop_reason,
        )
