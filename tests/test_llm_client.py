"""Tests for the Ollama client against the fake Ollama server."""
import threading

import pytest

from app.llm_client import (
    ModelNotFoundError,
    OllamaClient,
    OllamaConnectionError,
    OllamaResponseError,
    is_cloud_model,
)
from app.runner import free_port

HELLO = [{"role": "user", "content": "hello there"}]


def test_list_models(fake_ollama):
    models = OllamaClient(fake_ollama.url).list_models()
    chat = next(m for m in models if m["name"] == "fake:chat")
    assert chat["size_gb"] == 2.0
    assert chat["quantization"] == "Q4_K_M"
    assert next(m for m in models if m["name"] == "fake:cloud")["is_cloud"] is True


def test_cloud_model_detection():
    assert is_cloud_model("gpt-oss:120b-cloud")
    assert is_cloud_model("something:cloud")
    assert not is_cloud_model("llama3.2:3b")
    assert not is_cloud_model("qwen3.5")


def test_chat_stream_returns_text_and_stats(fake_ollama):
    chunks = list(OllamaClient(fake_ollama.url).chat_stream("fake:chat", HELLO))
    text = "".join(c.content for c in chunks)
    assert text.strip() == "Echo: hello there"
    assert chunks[-1].done and chunks[-1].stats["eval_count"] > 0


def test_options_and_think_are_sent(fake_ollama):
    list(OllamaClient(fake_ollama.url).chat_stream(
        "fake:chat", HELLO, options={"num_ctx": 2048}, think=False, keep_alive="5m"))
    payload = fake_ollama.chat_requests()[-1]["payload"]
    assert payload["options"]["num_ctx"] == 2048
    assert payload["think"] is False
    assert payload["keep_alive"] == "5m"
    assert payload["stream"] is True


def test_missing_model_gives_clear_error(fake_ollama):
    with pytest.raises(ModelNotFoundError) as info:
        list(OllamaClient(fake_ollama.url).chat_stream("not-installed:1b", HELLO))
    assert "ollama pull not-installed:1b" in str(info.value)


def test_ollama_not_running_gives_clear_error():
    client = OllamaClient(f"http://127.0.0.1:{free_port()}", connect_timeout=1)
    with pytest.raises(OllamaConnectionError) as info:
        list(client.chat_stream("fake:chat", HELLO))
    assert "Make sure Ollama is running" in str(info.value)
    with pytest.raises(OllamaConnectionError):
        client.version()


def test_error_in_the_middle_of_a_reply(fake_ollama):
    received = []
    with pytest.raises(OllamaResponseError):
        for chunk in OllamaClient(fake_ollama.url).chat_stream("fake:broken", HELLO):
            received.append(chunk.content)
    assert "".join(received) == "Partial answer"


def test_thinking_is_separated_from_the_answer(fake_ollama):
    chunks = list(OllamaClient(fake_ollama.url).chat_stream("fake:thinker", HELLO, think=True))
    assert "".join(c.thinking for c in chunks) == "Let me think."
    assert "".join(c.content for c in chunks).startswith("Echo:")


def test_model_without_thinking_support_is_retried(fake_ollama):
    chunks = list(OllamaClient(fake_ollama.url).chat_stream("fake:nothink", HELLO, think=False))
    assert "".join(c.content for c in chunks).startswith("Echo:")
    payloads = [r["payload"] for r in fake_ollama.chat_requests()]
    assert "think" in payloads[0] and "think" not in payloads[1]


def test_cancel_stops_the_stream_early(fake_ollama):
    cancel = threading.Event()
    received = 0
    for chunk in OllamaClient(fake_ollama.url).chat_stream("fake:slow", HELLO, cancel_event=cancel):
        received += 1
        if received == 5:
            cancel.set()
    assert received == 5


def test_cloud_models_are_refused(fake_ollama):
    with pytest.raises(OllamaResponseError):
        list(OllamaClient(fake_ollama.url).chat_stream("fake:cloud", HELLO))
    assert fake_ollama.chat_requests() == []
