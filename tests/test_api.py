"""End-to-end tests: real web app + fake Ollama, talking over HTTP.

These cover the five scenarios required by the assignment (normal chat,
follow-up memory, empty message, long message, model failure) plus new-chat
isolation, history trimming, stop, regenerate and settings.
"""
import threading
import time

import requests

from conftest import new_conversation, reply_text, send


# ---- scenario 1: normal conversation -----------------------------------------
def test_normal_conversation(app_server):
    conv = new_conversation(app_server.url)
    status, events = send(app_server.url, conv["id"], "Hello, how are you?")

    assert status == 200
    assert [e["type"] for e in events][0] == "start"
    assert events[-1]["type"] == "done"
    assert reply_text(events).strip() == "Echo: Hello, how are you?"
    metrics = events[-1]["metrics"]
    assert metrics["tokens_per_second"] > 0
    assert metrics["response_time_s"] > 0

    saved = requests.get(f"{app_server.url}/api/conversations/{conv['id']}").json()
    assert [m["role"] for m in saved["messages"]] == ["user", "assistant"]
    assert saved["title"] == "Hello, how are you?"


# ---- scenario 2: follow-up question needs memory ----------------------------
def test_follow_up_question_includes_history(app_server):
    conv = new_conversation(app_server.url)
    send(app_server.url, conv["id"], "My name is Jonayed.")
    send(app_server.url, conv["id"], "What is my name?")

    sent = app_server.fake.chat_requests()[-1]["payload"]["messages"]
    assert [m["role"] for m in sent] == ["system", "user", "assistant", "user"]
    assert sent[1]["content"] == "My name is Jonayed."
    assert sent[3]["content"] == "What is my name?"


# ---- scenario 3: empty message ------------------------------------------------
def test_empty_and_blank_messages_are_rejected(app_server):
    conv = new_conversation(app_server.url)
    for content in ["", "   \n\t ", None]:
        status, body = send(app_server.url, conv["id"], content)
        assert status == 400
        assert body["error"] == "Message cannot be empty."
    assert app_server.fake.chat_requests() == []          # model never called
    saved = requests.get(f"{app_server.url}/api/conversations/{conv['id']}").json()
    assert saved["messages"] == []


# ---- scenario 4: long message ------------------------------------------------
def test_long_message_that_fits_is_answered(app_server):
    conv = new_conversation(app_server.url)
    long_text = "This is a long paragraph about local language models. " * 150   # ~8,000 chars
    status, events = send(app_server.url, conv["id"], long_text)
    assert status == 200 and events[-1]["type"] == "done"


def test_message_too_big_for_context_is_rejected_clearly(app_server):
    conv = new_conversation(app_server.url)
    status, body = send(app_server.url, conv["id"], "word " * 3600)          # 18,000 chars
    assert status == 413
    assert "context window" in body["error"]
    assert app_server.fake.chat_requests() == []


def test_message_over_character_limit_is_rejected(app_server):
    conv = new_conversation(app_server.url)
    status, body = send(app_server.url, conv["id"], "x" * 25_000)
    assert status == 413
    assert "limit is 20,000 characters" in body["error"]


# ---- scenario 5: model connection / inference failure ------------------------
def test_model_not_installed(app_server):
    conv = new_conversation(app_server.url, model="missing-model:7b")
    status, events = send(app_server.url, conv["id"], "Hello")
    assert status == 200
    assert events[-1]["type"] == "error"
    assert events[-1]["error_type"] == "ModelNotFoundError"
    assert "ollama pull missing-model:7b" in events[-1]["message"]
    saved = requests.get(f"{app_server.url}/api/conversations/{conv['id']}").json()
    assert saved["messages"] == []    # failed turn rolled back


def test_ollama_not_running(app_without_ollama):
    url = app_without_ollama.url
    health = requests.get(f"{url}/api/health").json()
    assert health["ok"] is False and health["ollama"] == "unreachable"
    assert requests.get(f"{url}/api/models").status_code == 503

    conv = new_conversation(url)
    status, events = send(url, conv["id"], "Hello")
    assert events[-1]["type"] == "error"
    assert events[-1]["error_type"] == "OllamaConnectionError"
    assert "Make sure Ollama is running" in events[-1]["message"]


def test_failure_in_the_middle_keeps_partial_text_marked_incomplete(app_server):
    conv = new_conversation(app_server.url, model="fake:broken")
    status, events = send(app_server.url, conv["id"], "Hello")
    types = [e["type"] for e in events]
    assert "error" in types and types[-1] == "done"
    assert events[-1]["message"]["incomplete"] is True
    assert events[-1]["message"]["content"] == "Partial answer"


def test_empty_model_output_is_not_saved(app_server):
    conv = new_conversation(app_server.url, model="fake:empty")
    status, events = send(app_server.url, conv["id"], "Hello")
    assert events[-1]["type"] == "done" and events[-1]["message"] is None
    saved = requests.get(f"{app_server.url}/api/conversations/{conv['id']}").json()
    assert saved["messages"] == []


# ---- new conversation isolation ------------------------------------------------
def test_new_conversation_does_not_see_old_messages(app_server):
    first = new_conversation(app_server.url)
    send(app_server.url, first["id"], "The secret word is mango.")
    second = new_conversation(app_server.url)
    send(app_server.url, second["id"], "What is the secret word?")

    sent = app_server.fake.chat_requests()[-1]["payload"]["messages"]
    assert all("mango" not in m["content"] for m in sent)
    assert [m["role"] for m in sent] == ["system", "user"]


def test_clear_conversation(app_server):
    conv = new_conversation(app_server.url)
    send(app_server.url, conv["id"], "Remember 42.")
    cleared = requests.post(f"{app_server.url}/api/conversations/{conv['id']}/clear").json()
    assert cleared["messages"] == []
    send(app_server.url, conv["id"], "What number?")
    sent = app_server.fake.chat_requests()[-1]["payload"]["messages"]
    assert [m["role"] for m in sent] == ["system", "user"]


# ---- long history management --------------------------------------------------
def test_long_history_is_trimmed_to_fit(app_server):
    conv = new_conversation(app_server.url, settings={"num_ctx": 1024, "max_tokens": 128})
    for i in range(12):
        send(app_server.url, conv["id"], f"Message {i}: " + "lorem ipsum " * 25)
    status, events = send(app_server.url, conv["id"], "Final question")
    start = events[0]
    assert start["dropped_messages"] > 0
    sent = app_server.fake.chat_requests()[-1]["payload"]["messages"]
    assert sent[0]["role"] == "system"                 # system prompt survives
    assert sent[-1]["content"] == "Final question"
    assert app_server.fake.chat_requests()[-1]["payload"]["options"]["num_ctx"] == 1024


# ---- system prompt and settings -------------------------------------------------
def test_custom_system_prompt_and_settings_are_used(app_server):
    conv = new_conversation(app_server.url)
    updated = requests.patch(
        f"{app_server.url}/api/conversations/{conv['id']}",
        json={"system_prompt": "You are a pirate.", "settings": {"temperature": 5, "max_tokens": 256}},
    ).json()
    assert updated["settings"]["temperature"] == 2.0      # clamped to the allowed range
    send(app_server.url, conv["id"], "Hi")
    payload = app_server.fake.chat_requests()[-1]["payload"]
    assert payload["messages"][0] == {"role": "system", "content": "You are a pirate."}
    assert payload["options"]["temperature"] == 2.0
    assert payload["options"]["num_predict"] == 256


# ---- stop and regenerate ---------------------------------------------------------
def test_stop_generation_keeps_partial_answer(app_server):
    conv = new_conversation(app_server.url, model="fake:slow")
    result = {}

    def run():
        result["events"] = send(app_server.url, conv["id"], "Tell me a long story")[1]

    worker = threading.Thread(target=run)
    worker.start()
    time.sleep(0.4)
    # a second message while busy is refused
    status, body = send(app_server.url, conv["id"], "another")
    assert status == 409
    stop = requests.post(f"{app_server.url}/api/conversations/{conv['id']}/stop").json()
    assert stop["stopping"] is True
    worker.join(timeout=10)

    done = result["events"][-1]
    assert done["type"] == "done" and done["stopped"] is True
    assert 0 < len(done["message"]["content"].split()) < 200
    assert done["message"]["stopped"] is True


def test_regenerate_replaces_last_answer(app_server):
    conv = new_conversation(app_server.url)
    send(app_server.url, conv["id"], "First question")
    status, events = send(app_server.url, conv["id"], None, regenerate=True)
    assert status == 200 and events[-1]["type"] == "done"
    saved = requests.get(f"{app_server.url}/api/conversations/{conv['id']}").json()
    assert [m["role"] for m in saved["messages"]] == ["user", "assistant"]
    sent = app_server.fake.chat_requests()[-1]["payload"]["messages"]
    assert [m["role"] for m in sent] == ["system", "user"]


def test_regenerate_with_nothing_to_regenerate(app_server):
    conv = new_conversation(app_server.url)
    status, body = send(app_server.url, conv["id"], None, regenerate=True)
    assert status == 400


# ---- other endpoints ----------------------------------------------------------------
def test_reasoning_model_streams_thinking_separately(app_server):
    conv = new_conversation(app_server.url, model="fake:thinker", settings={"think": True})
    status, events = send(app_server.url, conv["id"], "Hi")
    assert any(e["type"] == "thinking" for e in events)
    assert events[-1]["message"]["thinking"] == "Let me think."


def test_models_endpoint_hides_cloud_models(app_server):
    names = [m["name"] for m in requests.get(f"{app_server.url}/api/models").json()["models"]]
    assert "fake:chat" in names and "fake:cloud" not in names


def test_health_prompts_config_system_and_page(app_server):
    assert requests.get(f"{app_server.url}/api/health").json()["ok"] is True
    assert len(requests.get(f"{app_server.url}/api/prompts").json()["presets"]) >= 3
    assert requests.get(f"{app_server.url}/api/config").json()["default_model"] == "fake:chat"
    system = requests.get(f"{app_server.url}/api/system").json()
    assert system["system_total_gb"] > 0 and system["loaded_models"][0]["name"] == "fake:chat"
    page = requests.get(f"{app_server.url}/")
    assert page.status_code == 200 and "<html" in page.text.lower()


def test_list_and_delete_conversations(app_server):
    conv = new_conversation(app_server.url)
    listed = requests.get(f"{app_server.url}/api/conversations").json()["conversations"]
    assert conv["id"] in [c["id"] for c in listed]
    assert requests.delete(f"{app_server.url}/api/conversations/{conv['id']}").status_code == 200
    assert requests.get(f"{app_server.url}/api/conversations/{conv['id']}").status_code == 404
    status, body = send(app_server.url, conv["id"], "hi")
    assert status == 404
