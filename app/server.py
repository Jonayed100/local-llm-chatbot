"""Web server: JSON API + the static chat page.

Built with Starlette (the lightweight ASGI toolkit that FastAPI is built on)
and served by Uvicorn. The browser talks only to this server; this server is
the only thing that talks to Ollama.

API overview
    GET    /api/health                       Ollama status
    GET    /api/config                       defaults and limits for the UI
    GET    /api/models                       locally installed models
    GET    /api/prompts                      system prompt presets
    GET    /api/system                       memory usage
    GET    /api/conversations                list saved conversations
    POST   /api/conversations                start a new conversation
    GET    /api/conversations/{id}           one conversation with its messages
    PATCH  /api/conversations/{id}           change model / system prompt / settings
    DELETE /api/conversations/{id}           delete a conversation
    POST   /api/conversations/{id}/clear     clear its message history
    POST   /api/conversations/{id}/messages  send a message, reply is streamed
    POST   /api/conversations/{id}/stop      stop the reply being generated
"""
from __future__ import annotations

import json
from pathlib import Path

from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import FileResponse, JSONResponse, StreamingResponse
from starlette.routing import Mount, Route
from starlette.staticfiles import StaticFiles

from .chat_service import ChatError, ChatService
from .config import GENERATION_LIMITS, Settings, clean_generation_settings
from .llm_client import LLMError, OllamaClient
from .metrics import memory_snapshot
from .prompts import DEFAULT_SYSTEM_PROMPT, list_presets
from .storage import ConversationStore

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"


def error(message: str, status: int) -> JSONResponse:
    return JSONResponse({"error": message}, status_code=status)


async def read_json(request: Request) -> dict:
    """Parse the request body; an empty or invalid body becomes {}."""
    body = await request.body()
    if not body:
        return {}
    try:
        data = json.loads(body)
    except ValueError:
        return {}
    return data if isinstance(data, dict) else {}


def create_app(settings: Settings | None = None, client: OllamaClient | None = None,
               store: ConversationStore | None = None) -> Starlette:
    settings = settings or Settings.from_env()
    client = client or OllamaClient(settings.ollama_url, settings.connect_timeout, settings.read_timeout)
    store = store or ConversationStore(settings.data_dir)
    chat = ChatService(store, client, settings)

    def get_conversation_or_404(request: Request):
        conversation = store.get(request.path_params["conversation_id"])
        if conversation is None:
            return None, error("Conversation not found.", 404)
        return conversation, None

    # Handlers written as plain `def` run in a worker thread, so blocking calls
    # to Ollama never freeze the server. `async def` is used where the request
    # body has to be awaited.

    # ---- general --------------------------------------------------------
    def index(request: Request):
        return FileResponse(STATIC_DIR / "index.html")

    def health(request: Request):
        try:
            version = client.version()
            return JSONResponse({"ok": True, "ollama": "running", "version": version, "url": settings.ollama_url})
        except LLMError as exc:
            return JSONResponse({"ok": False, "ollama": "unreachable", "error": str(exc), "url": settings.ollama_url})

    def config(request: Request):
        return JSONResponse({
            "default_model": settings.default_model,
            "default_system_prompt": DEFAULT_SYSTEM_PROMPT,
            "generation": settings.default_generation(),
            "limits": {key: list(value) for key, value in GENERATION_LIMITS.items()},
            "max_message_chars": settings.max_message_chars,
        })

    def models(request: Request):
        try:
            installed = [m for m in client.list_models() if not m["is_cloud"]]
        except LLMError as exc:
            return error(str(exc), 503)
        return JSONResponse({"models": installed, "default": settings.default_model})

    def prompts(request: Request):
        return JSONResponse({"presets": list_presets()})

    def system(request: Request):
        return JSONResponse(memory_snapshot(client))

    # ---- conversations ---------------------------------------------------
    def list_conversations(request: Request):
        return JSONResponse({"conversations": store.list()})

    async def create_conversation(request: Request):
        data = await read_json(request)
        model = str(data.get("model") or settings.default_model)
        system_prompt = data.get("system_prompt")
        if not isinstance(system_prompt, str):
            system_prompt = DEFAULT_SYSTEM_PROMPT
        generation = clean_generation_settings(data.get("settings") or {}, settings.default_generation())
        conversation = store.create(model, system_prompt, generation)
        return JSONResponse(conversation.to_dict(), status_code=201)

    def get_conversation(request: Request):
        conversation, err = get_conversation_or_404(request)
        return err or JSONResponse(conversation.to_dict())

    async def update_conversation(request: Request):
        conversation, err = get_conversation_or_404(request)
        if err:
            return err
        if chat.is_busy(conversation.id):
            return error("Wait for the current reply to finish before changing settings.", 409)
        data = await read_json(request)
        if isinstance(data.get("model"), str) and data["model"].strip():
            conversation.model = data["model"].strip()
        if isinstance(data.get("system_prompt"), str):
            conversation.system_prompt = data["system_prompt"]
        if isinstance(data.get("settings"), dict):
            conversation.settings = clean_generation_settings(data["settings"], conversation.settings)
        if isinstance(data.get("title"), str) and data["title"].strip():
            conversation.title = data["title"].strip()[:80]
        store.save(conversation)
        return JSONResponse(conversation.to_dict())

    async def delete_conversation(request: Request):
        conversation_id = request.path_params["conversation_id"]
        chat.stop(conversation_id)
        if not store.delete(conversation_id):
            return error("Conversation not found.", 404)
        return JSONResponse({"deleted": conversation_id})

    async def clear_conversation(request: Request):
        conversation, err = get_conversation_or_404(request)
        if err:
            return err
        if chat.is_busy(conversation.id):
            return error("Stop the current reply before clearing the conversation.", 409)
        conversation.messages = []
        store.save(conversation)
        return JSONResponse(conversation.to_dict())

    # ---- chatting ----------------------------------------------------------
    async def send_message(request: Request):
        data = await read_json(request)
        try:
            turn = chat.prepare_turn(
                request.path_params["conversation_id"],
                data.get("content"),
                regenerate=bool(data.get("regenerate")),
            )
        except ChatError as exc:
            return error(str(exc), exc.status)

        def events():
            for event in chat.stream_reply(turn):
                yield json.dumps(event, ensure_ascii=False) + "\n"

        # Newline-delimited JSON: one event per line, sent as soon as it exists.
        return StreamingResponse(
            events(),
            media_type="application/x-ndjson",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    async def stop_generation(request: Request):
        conversation_id = request.path_params["conversation_id"]
        if store.get(conversation_id) is None:
            return error("Conversation not found.", 404)
        return JSONResponse({"stopping": chat.stop(conversation_id)})

    routes = [
        Route("/", index),
        Route("/api/health", health),
        Route("/api/config", config),
        Route("/api/models", models),
        Route("/api/prompts", prompts),
        Route("/api/system", system),
        Route("/api/conversations", list_conversations, methods=["GET"]),
        Route("/api/conversations", create_conversation, methods=["POST"]),
        Route("/api/conversations/{conversation_id}", get_conversation, methods=["GET"]),
        Route("/api/conversations/{conversation_id}", update_conversation, methods=["PATCH"]),
        Route("/api/conversations/{conversation_id}", delete_conversation, methods=["DELETE"]),
        Route("/api/conversations/{conversation_id}/clear", clear_conversation, methods=["POST"]),
        Route("/api/conversations/{conversation_id}/messages", send_message, methods=["POST"]),
        Route("/api/conversations/{conversation_id}/stop", stop_generation, methods=["POST"]),
        Mount("/static", app=StaticFiles(directory=STATIC_DIR), name="static"),
    ]
    app = Starlette(routes=routes)
    app.state.settings = settings
    app.state.store = store
    app.state.chat = chat
    app.state.client = client
    return app
