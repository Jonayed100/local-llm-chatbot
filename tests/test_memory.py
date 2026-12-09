"""Unit tests for the context-window (conversation memory) logic."""
import pytest

from app.memory import (
    MessageTooLongError,
    build_context,
    estimate_tokens,
    input_budget,
)


def turn(role, text):
    return {"role": role, "content": text}


def test_estimate_tokens():
    assert estimate_tokens("") == 0
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2


def test_budget_reserves_room_for_answer():
    # 4096 context - 1024 for the answer - 64 safety margin
    assert input_budget(4096, 1024) == 3008
    # the answer reserve is capped at half the context
    assert input_budget(2048, 4096) == 960


def test_short_history_is_sent_completely():
    history = [turn("user", "Hi"), turn("assistant", "Hello!"), turn("user", "How are you?")]
    ctx = build_context(history, "Be nice.", num_ctx=4096, max_tokens=512)
    assert ctx.dropped == 0
    assert ctx.messages[0] == {"role": "system", "content": "Be nice."}
    assert [m["content"] for m in ctx.messages[1:]] == ["Hi", "Hello!", "How are you?"]


def test_oldest_messages_are_dropped_first_and_system_prompt_is_kept():
    history = []
    for i in range(30):
        history.append(turn("user", f"question {i} " + "x" * 400))
        history.append(turn("assistant", f"answer {i} " + "y" * 400))
    history.append(turn("user", "latest question"))

    ctx = build_context(history, "SYSTEM", num_ctx=2048, max_tokens=256)

    assert ctx.messages[0]["role"] == "system"
    assert ctx.messages[-1]["content"] == "latest question"
    assert ctx.dropped > 0
    assert ctx.estimated_tokens <= ctx.budget
    kept = [m["content"] for m in ctx.messages[1:-1]]
    assert kept, "some recent history should still fit"
    assert "question 29" in kept[-2] and "answer 29" in kept[-1]   # newest pair kept
    assert not any("question 0 " in text for text in kept)          # oldest dropped


def test_history_never_starts_with_an_orphan_answer():
    history = [
        turn("user", "q1 " + "a" * 3000),
        turn("assistant", "a1 " + "b" * 300),
        turn("user", "q2"),
    ]
    ctx = build_context(history, "", num_ctx=1024, max_tokens=256)
    assert ctx.messages[0]["role"] == "user"
    assert ctx.messages[0]["content"] == "q2"


def test_message_that_cannot_fit_raises_clear_error():
    history = [turn("user", "z" * 20000)]
    with pytest.raises(MessageTooLongError) as info:
        build_context(history, "SYSTEM", num_ctx=2048, max_tokens=512)
    assert "too long" in str(info.value)


def test_only_role_and_content_are_sent():
    history = [{"role": "user", "content": "hi", "created_at": "x", "metrics": {"a": 1}}]
    ctx = build_context(history, "", num_ctx=2048, max_tokens=256)
    assert ctx.messages == [{"role": "user", "content": "hi"}]


def test_history_must_end_with_user_message():
    with pytest.raises(ValueError):
        build_context([turn("assistant", "hi")], "", num_ctx=2048, max_tokens=256)
