"""Client for the local Ollama server (http://127.0.0.1:11434).

Ollama loads the model weights, runs inference on this machine (CPU or Apple
Silicon GPU) and exposes a small HTTP API. This module is the only place in
the app that talks to it, and it turns low-level failures into clear errors.

Endpoints used:
    GET  /api/version  - is the server running?
    GET  /api/tags     - models installed locally
    GET  /api/ps       - models currently loaded in memory
    POST /api/chat     - generate a reply (streamed as JSON lines)
"""
from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from typing import Iterator, Optional

import requests

# Timing fields Ollama adds to the final chunk of a response (nanoseconds).
STAT_KEYS = (
    "total_duration",
    "load_duration",
    "prompt_eval_count",
    "prompt_eval_duration",
    "eval_count",
    "eval_duration",
    "done_reason",
)


class LLMError(Exception):
    """Base class; `str(error)` is a message that can be shown to the user."""


class OllamaConnectionError(LLMError):
    pass


class ModelNotFoundError(LLMError):
    pass


class OllamaTimeoutError(LLMError):
    pass


class OllamaResponseError(LLMError):
    pass


@dataclass
class StreamChunk:
    content: str = ""
    thinking: str = ""
    done: bool = False
    stats: Optional[dict] = None


def is_cloud_model(name: str) -> bool:
    """Ollama can also proxy *cloud* models (tags ending in "cloud"). Those run on
    remote servers, which the assignment does not allow, so the app hides them."""
    tag = name.split(":", 1)[1] if ":" in name else ""
    return tag == "cloud" or tag.endswith("-cloud")


class OllamaClient:
    def __init__(self, base_url: str, connect_timeout: float = 5.0, read_timeout: float = 300.0):
        self.base_url = base_url.rstrip("/")
        self.connect_timeout = connect_timeout
        self.read_timeout = read_timeout
        self.session = requests.Session()
        self.session.trust_env = False  # never route local traffic through a proxy

    # ---- simple GET endpoints -----------------------------------------
    def _get(self, path: str) -> dict:
        try:
            response = self.session.get(
                self.base_url + path, timeout=(self.connect_timeout, 10)
            )
        except requests.ConnectionError as exc:
            raise self._connection_error() from exc
        except requests.Timeout as exc:
            raise OllamaTimeoutError("Ollama did not respond in time.") from exc
        if response.status_code != 200:
            raise OllamaResponseError(f"Ollama returned HTTP {response.status_code}: {_error_text(response)}")
        return response.json()

    def version(self) -> str:
        return self._get("/api/version").get("version", "unknown")

    def list_models(self) -> list:
        models = []
        for item in self._get("/api/tags").get("models", []):
            name = item.get("name") or item.get("model", "")
            details = item.get("details") or {}
            models.append({
                "name": name,
                "size_bytes": item.get("size", 0),
                "size_gb": round(item.get("size", 0) / 1e9, 2),
                "parameter_size": details.get("parameter_size", ""),
                "quantization": details.get("quantization_level", ""),
                "family": details.get("family", ""),
                "is_cloud": is_cloud_model(name) or bool(item.get("remote_host")),
            })
        return models

    def running_models(self) -> list:
        loaded = []
        for item in self._get("/api/ps").get("models", []):
            loaded.append({
                "name": item.get("name") or item.get("model", ""),
                "size_bytes": item.get("size", 0),
                "size_vram_bytes": item.get("size_vram", 0),
                "context_length": item.get("context_length"),
            })
        return loaded

    def unload(self, model: str) -> None:
        """Ask Ollama to free the memory used by `model` (keep_alive = 0)."""
        try:
            self.session.post(self.base_url + "/api/generate",
                              json={"model": model, "keep_alive": 0},
                              timeout=(self.connect_timeout, 60))
        except requests.RequestException:
            pass

    # ---- chat ----------------------------------------------------------
    def chat_stream(
        self,
        model: str,
        messages: list,
        options: Optional[dict] = None,
        think: Optional[bool] = None,
        keep_alive: Optional[str] = None,
        cancel_event: Optional[threading.Event] = None,
    ) -> Iterator[StreamChunk]:
        """Send the conversation to Ollama and yield the reply piece by piece.

        Setting `cancel_event` stops reading; closing the HTTP connection makes
        Ollama stop generating, which is how the Stop button works.
        """
        if is_cloud_model(model):
            raise OllamaResponseError(
                f"'{model}' is a cloud model. This app only runs models locally."
            )
        payload = {"model": model, "messages": messages, "stream": True}
        if options:
            payload["options"] = options
        if think is not None:
            payload["think"] = think
        if keep_alive:
            payload["keep_alive"] = keep_alive

        response = self._post_chat(payload)
        if response.status_code == 400 and "think" in payload and "does not support thinking" in _error_text(response):
            # Some models reject the `think` flag entirely; retry without it.
            response.close()
            payload.pop("think")
            response = self._post_chat(payload)

        with response:
            if response.status_code != 200:
                message = _error_text(response)
                if response.status_code == 404 or "not found" in message.lower():
                    raise ModelNotFoundError(
                        f"The model '{model}' is not installed. Install it with: ollama pull {model}"
                    )
                raise OllamaResponseError(f"Ollama error (HTTP {response.status_code}): {message}")

            try:
                for line in response.iter_lines():
                    if cancel_event is not None and cancel_event.is_set():
                        return
                    if not line:
                        continue
                    data = json.loads(line)
                    if data.get("error"):
                        raise OllamaResponseError(f"Ollama reported an error during generation: {data['error']}")
                    message = data.get("message") or {}
                    chunk = StreamChunk(
                        content=message.get("content") or "",
                        thinking=message.get("thinking") or "",
                        done=bool(data.get("done")),
                    )
                    if chunk.done:
                        chunk.stats = {key: data.get(key) for key in STAT_KEYS}
                    yield chunk
            except requests.ConnectionError as exc:
                # requests reports a read timeout during streaming as a ConnectionError.
                if "timed out" in str(exc).lower():
                    raise OllamaTimeoutError(
                        f"The model took longer than {int(self.read_timeout)} s to respond."
                    ) from exc
                raise OllamaConnectionError("The connection to Ollama was lost while generating.") from exc
            except ValueError as exc:  # invalid JSON line
                raise OllamaResponseError("Received an unreadable response from Ollama.") from exc

    def _post_chat(self, payload: dict) -> requests.Response:
        try:
            return self.session.post(
                self.base_url + "/api/chat",
                json=payload,
                stream=True,
                timeout=(self.connect_timeout, self.read_timeout),
            )
        except requests.ConnectionError as exc:
            raise self._connection_error() from exc
        except requests.Timeout as exc:
            raise OllamaTimeoutError(
                f"The model took longer than {int(self.read_timeout)} s to start responding."
            ) from exc

    def _connection_error(self) -> OllamaConnectionError:
        return OllamaConnectionError(
            f"Cannot connect to Ollama at {self.base_url}. Make sure Ollama is running "
            f"(open the Ollama app or run `ollama serve`)."
        )


def _error_text(response: requests.Response) -> str:
    try:
        return str(response.json().get("error", response.text))
    except ValueError:
        return response.text.strip() or response.reason or "unknown error"
