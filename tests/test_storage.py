"""Unit tests for saving and loading conversations."""
from app.storage import ConversationStore

SETTINGS = {"temperature": 0.7, "top_p": 0.9, "num_ctx": 4096, "max_tokens": 512, "think": False}


def test_create_get_list_delete(tmp_path):
    store = ConversationStore(tmp_path)
    a = store.create("m1", "sys", SETTINGS)
    b = store.create("m2", "sys", SETTINGS)
    assert store.get(a.id).model == "m1"
    assert {c["id"] for c in store.list()} == {a.id, b.id}
    assert store.delete(a.id) is True
    assert store.get(a.id) is None
    assert store.delete(a.id) is False


def test_conversations_survive_restart(tmp_path):
    store = ConversationStore(tmp_path)
    conv = store.create("m1", "sys", SETTINGS)
    conv.messages.append({"role": "user", "content": "Remember me"})
    store.save(conv)

    reloaded = ConversationStore(tmp_path).get(conv.id)
    assert reloaded.messages[0]["content"] == "Remember me"
    assert reloaded.title == "Remember me"


def test_conversations_are_isolated(tmp_path):
    store = ConversationStore(tmp_path)
    a = store.create("m", "sys", SETTINGS)
    b = store.create("m", "sys", SETTINGS)
    a.messages.append({"role": "user", "content": "secret"})
    store.save(a)
    assert store.get(b.id).messages == []


def test_invalid_ids_are_rejected(tmp_path):
    store = ConversationStore(tmp_path)
    assert store.get("../../etc/passwd") is None
    assert store.delete("../secret") is False


def test_damaged_file_is_skipped(tmp_path):
    (tmp_path / "abcdefabcdef.json").write_text("{not json")
    store = ConversationStore(tmp_path)
    assert store.list() == []


def test_no_temporary_files_left_behind(tmp_path):
    store = ConversationStore(tmp_path)
    store.create("m", "sys", SETTINGS)
    assert not list(tmp_path.glob("*.tmp"))
