"""Settings, read once from the environment (and from a .env file if present)."""

import os

from dotenv import load_dotenv

load_dotenv()  # finds the .env in the project root and loads it into os.environ

MODEL = os.getenv("ALFRED_MODEL", "claude-haiku-5-5")
MAX_TOKENS = int(os.getenv("ALFRED_MAX_TOKENS", "1024"))


def require_api_key() -> None:
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key."
        )
