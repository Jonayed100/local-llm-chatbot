"""Shared test fixtures."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from app.config import Settings  # noqa: E402
from app.runner import BackgroundServer, free_port  # noqa: E402
from app.server import create_app  # noqa: E402
from fake_ollama import FakeOllama  # noqa: E402


@pytest.fixture
def fake_ollama():
    with FakeOllama() as fake:
        yield fake


def make_settings(tmp_path, ollama_url, **overrides) -> Settings:
    settings = Settings()
    settings.ollama_url = ollama_url
    settings.default_model = "fake:chat"
    settings.data_dir = tmp_path / "conversations"
    settings.read_timeout = 10
    for key, value in overrides.items():
        setattr(settings, key, value)
    return settings


@pytest.fixture
def app_server(tmp_path, fake_ollama):
    """The real chatbot app, connected to the fake Ollama server."""
    with BackgroundServer(create_app(make_settings(tmp_path, fake_ollama.url))) as server:
        server.fake = fake_ollama
        yield server


@pytest.fixture
def app_without_ollama(tmp_path):
    """The chatbot app pointed at a port where nothing is listening."""
    url = f"http://127.0.0.1:{free_port()}"
    with BackgroundServer(create_app(make_settings(tmp_path, url, connect_timeout=1))) as server:
        yield server


def new_conversation(base_url: str, **body) -> dict:
    response = requests.post(f"{base_url}/api/conversations", json=body, timeout=10)
    assert response.status_code == 201, response.text
    return response.json()


def send(base_url: str, conversation_id: str, content=None, **extra):
    """Send a message and return (status_code, list_of_events_or_error_json)."""
    body = {"content": content, **extra}
    response = requests.post(f"{base_url}/api/conversations/{conversation_id}/messages",
                             json=body, stream=True, timeout=30)
    if response.status_code != 200:
        return response.status_code, response.json()
    events = [json.loads(line) for line in response.iter_lines() if line]
    return 200, events


def reply_text(events: list) -> str:
    return "".join(e["content"] for e in events if e["type"] == "token")
