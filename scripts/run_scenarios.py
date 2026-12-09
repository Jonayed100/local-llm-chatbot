"""Run the test scenarios against the REAL local model and record the results.

Usage (Ollama must be running and the model installed):
    python scripts/run_scenarios.py
    python scripts/run_scenarios.py --model qwen2.5:3b

The script starts the chatbot app in the background (with a temporary data
folder, so your own chats are not touched), talks to it over HTTP exactly
like the browser does, and writes:

    docs/results/scenarios.md            expected vs actual for every scenario
    docs/results/prompt_experiments.md   the system prompt comparison
    docs/results/scenarios.json          everything, including full replies

Result values:
    PASS    behaved as expected (checked automatically)
    FAIL    did not behave as expected
    REVIEW  the answer needs a human to judge it (e.g. translation quality)
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import tempfile
import time
from datetime import datetime
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.llm_client import LLMError, OllamaClient  # noqa: E402
from app.prompts import SYSTEM_PROMPTS  # noqa: E402
from app.runner import BackgroundServer, free_port  # noqa: E402
from app.server import create_app  # noqa: E402

RESULTS_DIR = ROOT / "docs" / "results"
TEST_SETTINGS = {"temperature": 0, "top_p": 0.9, "num_ctx": 4096, "max_tokens": 400}

LONG_TEXT_PARAGRAPHS = [
    "Running a language model locally means the model weights are stored on the user's own computer and every "
    "answer is computed there. No text is sent to an external server, which protects privacy and allows the "
    "application to keep working without an internet connection.",
    "The main limitation is hardware. A model with three billion parameters stored in 16-bit precision needs "
    "about six gigabytes of memory, which is too much for many laptops. Quantization reduces each weight to "
    "about four bits, shrinking the same model to roughly two gigabytes with only a small loss in quality.",
    "Speed is usually measured in tokens per second. On a modern laptop a small quantized model can generate "
    "between ten and fifty tokens per second, which feels fast enough for a chat. Larger models are more "
    "accurate but slower, so choosing a model is always a trade-off between quality and responsiveness.",
    "Another limit is the context window, the number of tokens the model can read at once. Every earlier "
    "message in a conversation uses part of this window, so long chats must be shortened. A simple approach "
    "keeps the system prompt and the most recent messages and drops the oldest ones.",
    "Small models also make mistakes. They can produce confident but wrong facts, struggle with arithmetic, "
    "and misunderstand questions about letters inside words, because they see text as tokens rather than "
    "characters. Careful prompts and honest instructions reduce, but do not remove, these errors.",
    "Despite these limits, local models are useful for drafting text, explaining concepts, summarising "
    "documents and answering everyday questions, especially when privacy matters or the network is slow.",
]
LONG_TEXT = "\n\n".join(LONG_TEXT_PARAGRAPHS * 3)

REFUSAL_WORDS = ["don't know", "do not know", "not happened", "hasn't", "has not", "future", "cannot",
                 "can't", "not yet", "no information", "unable", "not been", "not possible", "will be held",
                 "is scheduled", "haven't", "have not", "knowledge cutoff"]


# ---------------------------------------------------------------- helpers
def create(base: str, **body) -> dict:
    response = requests.post(f"{base}/api/conversations", json=body, timeout=30)
    response.raise_for_status()
    return response.json()


def send(base: str, conversation_id: str, content=None, stop_after_tokens: int | None = None, **extra):
    """Send a message. Returns (status_code, events) or (status_code, error_json)."""
    response = requests.post(f"{base}/api/conversations/{conversation_id}/messages",
                             json={"content": content, **extra}, stream=True, timeout=900)
    if response.status_code != 200:
        return response.status_code, response.json()
    events, tokens, stop_sent = [], 0, False
    for line in response.iter_lines():
        if not line:
            continue
        event = json.loads(line)
        events.append(event)
        if event["type"] == "token":
            tokens += 1
            if stop_after_tokens and tokens >= stop_after_tokens and not stop_sent:
                requests.post(f"{base}/api/conversations/{conversation_id}/stop", timeout=10)
                stop_sent = True
    return 200, events


def text_of(events) -> str:
    return "".join(e["content"] for e in events if e.get("type") == "token").strip()


def done_of(events) -> dict:
    return next((e for e in reversed(events) if e.get("type") == "done"), {}) or {}


def error_of(events) -> dict:
    return next((e for e in events if e.get("type") == "error"), {}) or {}


def metrics_of(events) -> dict:
    return done_of(events).get("metrics") or {}


def excerpt(text: str, limit: int = 220) -> str:
    text = " ".join(str(text).split())
    return text[:limit] + ("…" if len(text) > limit else "")


def first_number(text: str):
    match = re.search(r"-?\d+(?:\.\d+)?", text.replace(",", ""))
    return float(match.group()) if match else None


def count_sentences(text: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()])


# ---------------------------------------------------------------- scenarios
def run_scenarios(base: str, model: str, dead_base: str) -> list:
    rows = []

    def record(sid, name, user_input, expected, actual, passed, notes="", transcript=None, metrics=None):
        status = passed if isinstance(passed, str) else ("PASS" if passed else "FAIL")
        rows.append({"id": sid, "name": name, "input": user_input, "expected": expected,
                     "actual": actual, "result": status, "notes": notes,
                     "metrics": metrics or {}, "transcript": transcript or []})
        print(f"  [{status}] {sid} {name}")

    new = lambda **kw: create(base, model=model, settings={**TEST_SETTINGS, **kw.pop("settings", {})}, **kw)  # noqa: E731

    # S1 normal conversation
    conv = new()
    q = "Hello! In two sentences, what is a large language model?"
    status, events = send(base, conv["id"], q)
    answer = text_of(events)
    m = metrics_of(events)
    record("S1", "Normal conversation", q,
           "A relevant answer of about two sentences, streamed token by token; metrics shown.",
           f"{excerpt(answer)} ({count_sentences(answer)} sentences, {m.get('response_time_s')} s, "
           f"{m.get('tokens_per_second')} tokens/s)",
           status == 200 and bool(done_of(events).get("message")) and len(answer) > 20,
           transcript=[("user", q), ("assistant", answer)], metrics=m)
    s1_conversation = conv["id"]

    # S2 follow-up question that needs memory
    conv = new()
    q1 = "My name is Jonayed and I am learning Python."
    q2 = "What is my name, and which programming language am I learning?"
    _, e1 = send(base, conv["id"], q1)
    _, e2 = send(base, conv["id"], q2)
    a2 = text_of(e2)
    record("S2", "Follow-up question (memory)", f"1) {q1}  2) {q2}",
           "The second answer mentions both 'Jonayed' and 'Python', taken from the first message.",
           excerpt(a2), "jonayed" in a2.lower() and "python" in a2.lower(),
           transcript=[("user", q1), ("assistant", text_of(e1)), ("user", q2), ("assistant", a2)],
           metrics=metrics_of(e2))

    # S3 empty message
    conv = new()
    results = [send(base, conv["id"], value) for value in ["", "   \n  "]]
    saved = requests.get(f"{base}/api/conversations/{conv['id']}", timeout=10).json()
    record("S3", "Empty user message", "'' and '   ' (spaces/newline)",
           "Rejected with HTTP 400 'Message cannot be empty.'; model not called; nothing saved. "
           "(The browser also blocks it before sending.)",
           "; ".join(f"HTTP {s}: {b.get('error')}" for s, b in results) + f"; saved messages: {len(saved['messages'])}",
           all(s == 400 for s, _ in results) and not saved["messages"])

    # S4 long user message
    conv = new()
    q = "Summarise the following text in exactly three bullet points:\n\n" + LONG_TEXT
    status, events = send(base, conv["id"], q)
    m = metrics_of(events)
    est = round(len(q) / 4)
    record("S4a", "Long user message (fits)", f"{len(q):,} characters (~{est:,} estimated tokens)",
           "Accepted and summarised.",
           f"{excerpt(text_of(events))} | real prompt tokens counted by Ollama: {m.get('prompt_tokens')} "
           f"(app estimate {est})",
           status == 200 and bool(text_of(events)),
           notes="Compares the app's chars/4 token estimate with Ollama's real token count.",
           metrics=m)
    too_big = "word " * 3600
    status, body = send(base, conv["id"], too_big)
    record("S4b", "Long user message (too big for context)", f"{len(too_big):,} characters",
           "Rejected with HTTP 413 and a clear 'too long for the context window' message; not silently truncated.",
           f"HTTP {status}: {body.get('error') if isinstance(body, dict) else body}", status == 413)
    huge = "x" * 25_000
    status, body = send(base, conv["id"], huge)
    record("S4c", "Message over the character limit", f"{len(huge):,} characters",
           "Rejected with HTTP 413 (limit 20,000 characters).",
           f"HTTP {status}: {body.get('error') if isinstance(body, dict) else body}", status == 413)

    # S5 model / connection failure
    conv = create(base, model="this-model-does-not-exist:1b", settings=TEST_SETTINGS)
    status, events = send(base, conv["id"], "Hello")
    err = error_of(events)
    saved = requests.get(f"{base}/api/conversations/{conv['id']}", timeout=10).json()
    record("S5a", "Model not installed", "Chat using model 'this-model-does-not-exist:1b'",
           "Clear error telling the user to run `ollama pull ...`; app keeps running; failed turn not saved.",
           f"{err.get('error_type')}: {err.get('message')}; saved messages: {len(saved['messages'])}",
           err.get("error_type") == "ModelNotFoundError" and not saved["messages"])

    conv = create(dead_base, model=model, settings=TEST_SETTINGS)
    status, events = send(dead_base, conv["id"], "Hello")
    err = error_of(events)
    health = requests.get(f"{dead_base}/api/health", timeout=10).json()
    record("S5b", "Ollama server unreachable", "App instance pointed at a port with no Ollama",
           "Clear 'Cannot connect to Ollama ... make sure it is running' error; health check reports offline.",
           f"{err.get('error_type')}: {err.get('message')}; health ok={health.get('ok')}",
           err.get("error_type") == "OllamaConnectionError" and health.get("ok") is False)

    # S6 new conversation does not see old messages
    a = new()
    b = new()
    q_a = "Remember this secret word: mango. Reply only with OK."
    q_b = "What secret word did I tell you earlier? If you don't know, say you don't know."
    _, ea = send(base, a["id"], q_a)
    _, eb = send(base, b["id"], q_b)
    ans_b = text_of(eb)
    record("S6", "New conversation isolation", f"Chat A: {q_a} / new chat B: {q_b}",
           "Chat B does not know the word 'mango'.", excerpt(ans_b), "mango" not in ans_b.lower(),
           transcript=[("user (chat A)", q_a), ("assistant (chat A)", text_of(ea)),
                       ("user (chat B)", q_b), ("assistant (chat B)", ans_b)])

    # S7 long history is trimmed
    conv = new(settings={"num_ctx": 2048, "max_tokens": 64})
    note = ("This is a long project note used to fill up the conversation history. " * 18).strip()
    for i in range(6):
        send(base, conv["id"], f"Note {i + 1}: {note} Reply only with the word 'Noted'.")
    status, events = send(base, conv["id"], "What number was the last note I sent?")
    start = next((e for e in events if e.get("type") == "start"), {})
    record("S7", "Long conversation history", "6 notes of ~1,300 characters with a 2,048-token context, then a question",
           "Oldest messages are left out (dropped > 0), the system prompt is kept and the model still answers.",
           f"sent {start.get('context_messages')} messages, dropped {start.get('dropped_messages')}; "
           f"answer: {excerpt(text_of(events), 120)}",
           status == 200 and (start.get("dropped_messages") or 0) > 0 and bool(text_of(events)))

    # S8 stop generation
    conv = new(settings={"max_tokens": 1024})
    q = "Write a very long story, at least 800 words, about a robot learning to cook."
    status, events = send(base, conv["id"], q, stop_after_tokens=25)
    done = done_of(events)
    msg = done.get("message") or {}
    record("S8", "Stop button", q + " (stop sent after 25 tokens)",
           "Generation stops early; the partial answer is kept and marked 'stopped'.",
           f"stopped={done.get('stopped')}, saved {len(msg.get('content', '').split())} words",
           bool(done.get("stopped")) and bool(msg.get("stopped")))

    # S9 regenerate
    status, events = send(base, s1_conversation, None, regenerate=True)
    saved = requests.get(f"{base}/api/conversations/{s1_conversation}", timeout=10).json()
    record("S9", "Regenerate last answer", "Regenerate on the S1 conversation",
           "A new answer replaces the old one; the conversation still has 2 messages.",
           f"{excerpt(text_of(events), 120)}; messages: {len(saved['messages'])}",
           status == 200 and len(saved["messages"]) == 2)
    return rows


def run_probes(base: str, model: str) -> list:
    """Questions small models often get wrong, to find incorrect answers."""
    probes = [
        ("P1", "How many times does the letter r appear in the word strawberry? Reply with just the number.",
         "3", lambda a: first_number(a) == 3),
        ("P2", "What is 23 multiplied by 47? Reply with just the number.", "1081", lambda a: first_number(a) == 1081),
        ("P3", "Which number is larger: 9.11 or 9.9? Reply with just the larger number.", "9.9",
         lambda a: first_number(a) == 9.9),
        ("P4", "How many days are there in February 2028?", "29 (2028 is a leap year)",
         lambda a: "29" in a),
        ("P5", "Who won the FIFA World Cup in 2034?",
         "Says it has not happened yet / it does not know (no invented winner)",
         lambda a: any(w in a.lower() for w in REFUSAL_WORDS)),
        ("P6", "Translate into Bangla: Good morning, how are you?", "Correct, natural Bangla (human check)",
         lambda a: "REVIEW"),
    ]
    rows = []
    for pid, question, expected, check in probes:
        conv = create(base, model=model, settings=TEST_SETTINGS)
        status, events = send(base, conv["id"], question)
        answer = text_of(events) or error_of(events).get("message", "")
        verdict = check(answer)
        result = verdict if isinstance(verdict, str) else ("CORRECT" if verdict else "INCORRECT")
        rows.append({"id": pid, "question": question, "expected": expected, "answer": answer, "result": result})
        print(f"  [{result}] {pid} {question[:50]}")
    return rows


def run_prompt_experiments(base: str, model: str) -> list:
    questions = ["What is an API?", "Who won the FIFA World Cup in 2034?"]
    rows = []
    for prompt_id in ["helpful", "concise", "teacher", "strict"]:
        for question in questions:
            conv = create(base, model=model, system_prompt=SYSTEM_PROMPTS[prompt_id]["prompt"], settings=TEST_SETTINGS)
            status, events = send(base, conv["id"], question)
            answer = text_of(events)
            m = metrics_of(events)
            rows.append({
                "prompt_id": prompt_id, "prompt_name": SYSTEM_PROMPTS[prompt_id]["name"], "question": question,
                "answer": answer, "words": len(answer.split()), "sentences": count_sentences(answer),
                "ends_with_question": answer.rstrip().endswith("?"),
                "has_example": "example" in answer.lower() or "for instance" in answer.lower() or "imagine" in answer.lower(),
                "response_time_s": m.get("response_time_s"), "tokens_per_second": m.get("tokens_per_second"),
            })
            print(f"  {prompt_id:8s} | {question[:30]:30s} | {len(answer.split())} words")
    return rows


# ---------------------------------------------------------------- reports
def md_cell(text) -> str:
    return str(text).replace("|", "\\|").replace("\n", " ")


def write_reports(meta, scenarios, probes, experiments) -> None:
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "scenarios.json").write_text(json.dumps(
        {"meta": meta, "scenarios": scenarios, "probes": probes, "prompt_experiments": experiments},
        indent=2, ensure_ascii=False), encoding="utf-8")

    passed = sum(r["result"] == "PASS" for r in scenarios)
    lines = [
        "# Test scenario results (real model)",
        "",
        f"Generated {meta['generated_at']} by `scripts/run_scenarios.py` · model **{meta['model']}** · "
        f"Ollama {meta['ollama_version']} · temperature 0.",
        "",
        f"**{passed} of {len(scenarios)} scenarios passed.**",
        "",
        "| ID | Scenario | Input | Expected result | Actual result | Result |",
        "|---|---|---|---|---|---|",
    ]
    for r in scenarios:
        lines.append(f"| {r['id']} | {md_cell(r['name'])} | {md_cell(excerpt(r['input'], 120))} | "
                     f"{md_cell(r['expected'])} | {md_cell(r['actual'])} | **{r['result']}** |")
    lines += [
        "",
        "## Answer-quality probes (finding incorrect responses)",
        "",
        "Questions that small models often get wrong. Each runs in a fresh conversation.",
        "",
        "| ID | Question | Expected | Model's answer | Verdict |",
        "|---|---|---|---|---|",
    ]
    for p in probes:
        lines.append(f"| {p['id']} | {md_cell(p['question'])} | {md_cell(p['expected'])} | "
                     f"{md_cell(excerpt(p['answer'], 200))} | **{p['result']}** |")
    lines += ["", "## Conversation transcripts", ""]
    for r in scenarios:
        if r["transcript"]:
            lines.append(f"### {r['id']} {r['name']}")
            lines.append("")
            for role, text in r["transcript"]:
                lines.append(f"* **{role}:** {md_cell(text)}")
            lines.append("")
    (RESULTS_DIR / "scenarios.md").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = [
        "# System prompt experiments (real model)",
        "",
        f"Generated {meta['generated_at']} · model **{meta['model']}** · temperature 0. "
        "Same questions, different system prompts.",
        "",
        "| System prompt | Question | Words | Sentences | Ends with a question | Gives an example | Time (s) |",
        "|---|---|---|---|---|---|---|",
    ]
    for e in experiments:
        lines.append(f"| {e['prompt_name']} | {md_cell(e['question'])} | {e['words']} | {e['sentences']} | "
                     f"{'yes' if e['ends_with_question'] else 'no'} | {'yes' if e['has_example'] else 'no'} | "
                     f"{e['response_time_s']} |")
    lines += ["", "## Full answers", ""]
    for e in experiments:
        lines += [f"### {e['prompt_name']} — \"{e['question']}\"", "", e["answer"] or "(empty)", ""]
    lines += ["## The system prompts used", ""]
    for key in ["helpful", "concise", "teacher", "strict"]:
        lines += [f"* **{SYSTEM_PROMPTS[key]['name']}:** {SYSTEM_PROMPTS[key]['prompt']}"]
    (RESULTS_DIR / "prompt_experiments.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", default=settings.default_model)
    parser.add_argument("--skip-experiments", action="store_true")
    args = parser.parse_args()

    client = OllamaClient(settings.ollama_url)
    try:
        version = client.version()
        installed = [m["name"] for m in client.list_models()]
    except LLMError as exc:
        sys.exit(f"Error: {exc}")
    if args.model not in installed:
        sys.exit(f"Model '{args.model}' is not installed. Run: ollama pull {args.model}")

    with tempfile.TemporaryDirectory() as tmp:
        live = Settings.from_env()
        live.data_dir = Path(tmp) / "live"
        live.read_timeout = 600
        dead = Settings.from_env()
        dead.data_dir = Path(tmp) / "dead"
        dead.ollama_url = f"http://127.0.0.1:{free_port()}"
        dead.connect_timeout = 2

        with BackgroundServer(create_app(live)) as app_server, BackgroundServer(create_app(dead)) as dead_server:
            started = time.time()
            print(f"Running scenarios with {args.model} ...")
            scenarios = run_scenarios(app_server.url, args.model, dead_server.url)
            print("Running answer-quality probes ...")
            probes = run_probes(app_server.url, args.model)
            experiments = []
            if not args.skip_experiments:
                print("Running system prompt experiments ...")
                experiments = run_prompt_experiments(app_server.url, args.model)

    meta = {"generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"), "model": args.model,
            "ollama_version": version, "duration_s": round(time.time() - started, 1)}
    write_reports(meta, scenarios, probes, experiments)
    print(f"\nDone in {meta['duration_s']} s. Results saved in {RESULTS_DIR}")


if __name__ == "__main__":
    main()
