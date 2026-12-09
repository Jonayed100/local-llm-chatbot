"""Start the chatbot:  python -m app"""
from __future__ import annotations

import uvicorn

from .config import Settings
from .server import create_app


def main() -> None:
    settings = Settings.from_env()
    app = create_app(settings)
    print(f"\n  Local LLM Chatbot running at http://{settings.host}:{settings.port}")
    print(f"  Ollama server: {settings.ollama_url}   default model: {settings.default_model}")
    print("  Press Ctrl+C to stop.\n")
    uvicorn.run(app, host=settings.host, port=settings.port, log_level="warning")


if __name__ == "__main__":
    main()
