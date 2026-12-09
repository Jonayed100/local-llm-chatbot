"""Application settings.

Every value can be overridden with an environment variable, so the app can be
pointed at a different Ollama server or model without changing code, e.g.

    OLLAMA_URL=http://127.0.0.1:11434 DEFAULT_MODEL=qwen3.5:4b python -m app
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, default))
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, default))
    except ValueError:
        return default


@dataclass
class Settings:
    # Where the local Ollama server listens. 127.0.0.1 (not "localhost") avoids
    # slow IPv6 lookups on some machines.
    ollama_url: str = "http://127.0.0.1:11434"
    default_model: str = "llama3.2:3b"

    # Network timeouts (seconds). The read timeout is the longest we wait for
    # the *next* chunk from Ollama, which covers loading a model into memory.
    connect_timeout: float = 5.0
    read_timeout: float = 300.0

    # How long Ollama keeps the model in memory after the last request.
    keep_alive: str = "10m"

    # Default generation parameters (each conversation can change them).
    temperature: float = 0.7
    top_p: float = 0.9
    num_ctx: int = 4096          # context window size in tokens
    max_tokens: int = 1024       # maximum tokens in one answer (num_predict)
    think: bool = False          # reasoning mode for models that support it

    # Hard limit on the size of a single user message (characters).
    max_message_chars: int = 20_000

    # Where conversations are saved as JSON files.
    data_dir: Path = field(default_factory=lambda: BASE_DIR / "data" / "conversations")

    host: str = "127.0.0.1"
    port: int = 8000

    @classmethod
    def from_env(cls) -> "Settings":
        s = cls()
        s.ollama_url = os.environ.get("OLLAMA_URL", s.ollama_url).rstrip("/")
        s.default_model = os.environ.get("DEFAULT_MODEL", s.default_model)
        s.connect_timeout = _env_float("OLLAMA_CONNECT_TIMEOUT", s.connect_timeout)
        s.read_timeout = _env_float("OLLAMA_READ_TIMEOUT", s.read_timeout)
        s.keep_alive = os.environ.get("OLLAMA_KEEP_ALIVE", s.keep_alive)
        s.temperature = _env_float("DEFAULT_TEMPERATURE", s.temperature)
        s.top_p = _env_float("DEFAULT_TOP_P", s.top_p)
        s.num_ctx = _env_int("DEFAULT_NUM_CTX", s.num_ctx)
        s.max_tokens = _env_int("DEFAULT_MAX_TOKENS", s.max_tokens)
        s.max_message_chars = _env_int("MAX_MESSAGE_CHARS", s.max_message_chars)
        if os.environ.get("DATA_DIR"):
            s.data_dir = Path(os.environ["DATA_DIR"])
        s.host = os.environ.get("HOST", s.host)
        s.port = _env_int("PORT", s.port)
        return s

    def default_generation(self) -> dict:
        """Generation settings given to every new conversation."""
        return {
            "temperature": self.temperature,
            "top_p": self.top_p,
            "num_ctx": self.num_ctx,
            "max_tokens": self.max_tokens,
            "think": self.think,
        }


# Allowed ranges for user-editable generation settings: name -> (min, max).
GENERATION_LIMITS = {
    "temperature": (0.0, 2.0),
    "top_p": (0.05, 1.0),
    "num_ctx": (512, 32768),
    "max_tokens": (16, 4096),
}


def clean_generation_settings(raw: dict, base: dict) -> dict:
    """Merge user-supplied settings into `base`, ignoring unknown keys and
    clamping numbers into safe ranges. Invalid values keep the base value."""
    result = dict(base)
    for key, (low, high) in GENERATION_LIMITS.items():
        if key not in raw:
            continue
        try:
            value = float(raw[key])
        except (TypeError, ValueError):
            continue
        value = max(low, min(high, value))
        result[key] = int(value) if key in ("num_ctx", "max_tokens") else round(value, 2)
    if "think" in raw:
        result["think"] = bool(raw["think"])
    return result
