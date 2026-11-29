"""Settings, read once from the environment (and from a .env file if present).

Pick a provider with ALFRED_PROVIDER. Each preset knows its endpoint, which env var
holds its key, and a sensible default model. Any of these can be overridden.
"""

import os
from dataclasses import dataclass

from dotenv import load_dotenv

load_dotenv()  # finds the .env in the project root and loads it into os.environ

# kind: "anthropic" uses Anthropic's own API; "openai" means any OpenAI-compatible API.
PRESETS: dict[str, dict] = {
    "groq": {
        "kind": "openai",
        "base_url": "https://api.groq.com/openai/v1",
        "key_env": "GROQ_API_KEY",
        "model": "openai/gpt-oss-120b",
    },
    "gemini": {
        "kind": "openai",
        "base_url": "https://generativelanguage.googleapis.com/v1beta/openai/",
        "key_env": "GEMINI_API_KEY",
        "model": "gemini-flash-latest",
    },
    "openrouter": {
        "kind": "openai",
        "base_url": "https://openrouter.ai/api/v1",
        "key_env": "OPENROUTER_API_KEY",
        "model": None,  # pick one ending in ":free" and set ALFRED_MODEL
    },
    "ollama": {  # runs models on your own machine: free, no key
        "kind": "openai",
        "base_url": "http://localhost:11434/v1",
        "key_env": None,
        "model": "llama3.2",
    },
    "openai": {
        "kind": "openai",
        "base_url": None,  # the SDK's default
        "key_env": "OPENAI_API_KEY",
        "model": None,
    },
    "anthropic": {
        "kind": "anthropic",
        "base_url": None,
        "key_env": "ANTHROPIC_API_KEY",
        "model": "claude-haiku-5-5",
    },
}


def _real(value: str | None) -> str | None:
    """Treat empty values and placeholders like 'sk-ant-...' as missing."""
    value = (value or "").strip()
    return None if not value or "..." in value else value


@dataclass(frozen=True)
class Settings:
    provider: str
    kind: str
    base_url: str | None
    api_key: str | None
    model: str | None
    max_tokens: int
    needs_key: bool
    history_max: int   # summarize once the history has more messages than this
    history_keep: int  # ...keeping this many recent messages word for word
    tools_enabled: bool  # turn off for models without tool support
    max_steps: int       # most tool rounds per reply, so a confused model can't loop forever

    @property
    def has_key(self) -> bool:
        return bool(self.api_key) or not self.needs_key


def load_settings() -> Settings:
    provider = os.getenv("ALFRED_PROVIDER", "groq").strip().lower()
    if provider not in PRESETS:
        raise ValueError(f"Unknown ALFRED_PROVIDER '{provider}'. Choose one of: {', '.join(PRESETS)}")
    preset = PRESETS[provider]
    key_env = preset["key_env"]
    return Settings(
        provider=provider,
        kind=preset["kind"],
        base_url=_real(os.getenv("ALFRED_BASE_URL")) or preset["base_url"],
        api_key=(_real(os.getenv(key_env)) if key_env else None) or _real(os.getenv("ALFRED_API_KEY")),
        model=_real(os.getenv("ALFRED_MODEL")) or preset["model"],
        max_tokens=int(os.getenv("ALFRED_MAX_TOKENS", "2048")),
        needs_key=key_env is not None,
        history_max=int(os.getenv("ALFRED_HISTORY_MAX", "20")),
        history_keep=int(os.getenv("ALFRED_HISTORY_KEEP", "6")),
        tools_enabled=os.getenv("ALFRED_TOOLS", "on").strip().lower() not in {"off", "false", "0", "no"},
        max_steps=int(os.getenv("ALFRED_MAX_STEPS", "5")),
    )


SETTINGS = load_settings()
