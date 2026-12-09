"""Write the measured results into the documentation.

Reads docs/results/benchmark.json, scenarios.json and pytest.txt and fills
every <!--AUTO:name--> ... <!--/AUTO:name--> block in docs/*.md. Safe to run
again after new measurements: only the AUTO blocks change.

    python scripts/update_docs.py
"""
from __future__ import annotations

import json
import re
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "docs" / "results"
DOCS = [ROOT / "docs" / "TECHNICAL_DOCUMENTATION.md", ROOT / "docs" / "TESTING_AND_PERFORMANCE.md"]
REQUIRED = ["S1", "S2", "S3", "S4a", "S4b", "S4c", "S5a", "S5b"]


def cell(text) -> str:
    return " ".join(str(text).split()).replace("|", "\\|")


def short(text, limit=200) -> str:
    text = " ".join(str(text).split())
    return text[:limit] + ("…" if len(text) > limit else "")


def load():
    bench = json.loads((RESULTS / "benchmark.json").read_text(encoding="utf-8"))
    scen = json.loads((RESULTS / "scenarios.json").read_text(encoding="utf-8"))
    pytest_file = RESULTS / "pytest.txt"
    pytest_lines = pytest_file.read_text(encoding="utf-8").splitlines() if pytest_file.exists() else []
    return bench, scen, pytest_lines


def build(bench, scen, pytest_lines) -> dict:
    blocks = {}
    hw = bench["hardware"]
    models = [m for m in bench["models"] if not m.get("skipped")]
    by_name = {m["model"]: m for m in models}
    scenarios = scen["scenarios"]
    probes = scen["probes"]
    experiments = scen["prompt_experiments"]
    meta = scen["meta"]

    hardware_short = ", ".join(str(x) for x in [hw.get("mac_model"), hw.get("cpu"),
                                                 f"{hw.get('ram_gb')} GB RAM", hw.get("os")] if x)
    blocks["hardware_short"] = hardware_short + f", Ollama {bench['ollama_version']}"

    # ---- performance tables
    hw_rows = ["| Item | Value |", "|---|---|"]
    for key, label in [("mac_model", "Mac model"), ("cpu", "Chip / CPU"), ("ram_gb", "RAM (GB)"),
                       ("cpu_cores_physical", "CPU cores"), ("os", "Operating system"), ("python", "Python")]:
        if hw.get(key) is not None:
            hw_rows.append(f"| {label} | {hw[key]} |")
    hw_rows.append(f"| Ollama | {bench['ollama_version']} |")
    perf = ["| Model | Parameters / quantization | Size on disk | Memory when loaded | Cold load time | "
            "Time to first token (warm) | Generation speed | Prompt processing |",
            "|---|---|---|---|---|---|---|---|"]
    for m in bench["models"]:
        if m.get("skipped"):
            perf.append(f"| {m['model']} | not measured: {m['skipped']} | | | | | | |")
            continue
        perf.append(f"| **{m['model']}** | {m['parameter_size']} / {m['quantization']} | {m['download_size_gb']} GB | "
                    f"{m['memory_loaded_gb']} GB | {m['cold_load_time_s']} s | {m['warm_time_to_first_token_s']} s | "
                    f"**{m['generation_tokens_per_second']} tokens/s** | {m['prompt_tokens_per_second']} tokens/s |")
    timing = ["| Model | Prompt (answer length) | Response time | Output tokens | Tokens/s |", "|---|---|---|---|---|"]
    for m in models:
        for name, p in m["by_prompt"].items():
            timing.append(f"| {m['model']} | {name} | {p['avg_response_time_s']} s | {p['avg_output_tokens']} | "
                          f"{p['avg_tokens_per_second']} |")
    perf_md = ("**Hardware**\n\n" + "\n".join(hw_rows) + "\n\n**Speed and memory** (" + bench["generated_at"] +
               ", temperature 0, seed 42)\n\n" + "\n".join(perf) +
               "\n\n**Response time by answer length** (warm runs, averaged)\n\n" + "\n".join(timing) +
               "\n\n*Generation speed* = `eval_count / eval_duration` from Ollama. *Response time* = wall-clock time "
               "from request to last token. *Cold load* = time to load the model into memory on the first request. "
               "Full data: [results/benchmark.md](results/benchmark.md).")
    blocks["performance_summary"] = perf_md
    blocks["performance"] = perf_md.replace("](results/", "](results/")

    # ---- model selection confirmed by measurements
    llama, qwen = by_name.get("llama3.2:3b"), by_name.get("qwen3.5:4b")
    if llama and qwen:
        faster = "faster" if (llama["generation_tokens_per_second"] or 0) >= (qwen["generation_tokens_per_second"] or 0) else "slower"
        blocks["selection_confirmed"] = (
            f"**Measured on my MacBook:** `llama3.2:3b` generated **{llama['generation_tokens_per_second']} tokens/s** "
            f"using {llama['memory_loaded_gb']} GB of memory, while `qwen3.5:4b` generated "
            f"**{qwen['generation_tokens_per_second']} tokens/s** using {qwen['memory_loaded_gb']} GB. "
            f"The default model was {faster} and lighter, which "
            f"{'confirms' if faster == 'faster' else 'only partly supports'} the choice (details in section 6).")
    elif llama:
        blocks["selection_confirmed"] = (f"**Measured on my MacBook:** `llama3.2:3b` generated "
                                         f"**{llama['generation_tokens_per_second']} tokens/s** using "
                                         f"{llama['memory_loaded_gb']} GB of memory (section 6).")
    else:
        blocks["selection_confirmed"] = ""

    # ---- improvement suggestion, based on the numbers
    main = llama or (models[0] if models else None)
    if main and main.get("cold_load_time_s") and main.get("warm_time_to_first_token_s"):
        blocks["performance_improvement"] = (
            f"The biggest delay is loading the model: the first request after a restart took "
            f"{main['cold_load_time_s']} s just to load `{main['model']}`, while a warm request showed its first token "
            f"after {main['warm_time_to_first_token_s']} s. Keeping the model loaded (preload it when the app starts "
            f"and set a long `keep_alive`, e.g. `OLLAMA_KEEP_ALIVE=1h`) removes that wait for users. For generation "
            f"speed itself, enabling Ollama's flash attention with a quantized context cache "
            f"(`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`) and using a smaller `num_ctx` reduce memory "
            f"use and help most on long conversations.")
    else:
        blocks["performance_improvement"] = ("Keep the model loaded (long `keep_alive`, preload on start-up) to avoid "
                                              "the cold-load delay; enable flash attention and a q8_0 context cache.")

    # ---- scenarios
    def scenario_table(ids):
        rows = ["| # | Scenario | Input | Expected result | Actual result | Result |", "|---|---|---|---|---|---|"]
        for r in scenarios:
            if r["id"] in ids:
                rows.append(f"| {r['id']} | {cell(r['name'])} | {cell(short(r['input'], 140))} | {cell(r['expected'])} | "
                            f"{cell(r['actual'])} | **{r['result']}** |")
        return "\n".join(rows)

    passed = sum(r["result"] == "PASS" for r in scenarios)
    head = (f"Model `{meta['model']}`, temperature 0, run on {meta['generated_at']} "
            f"(full transcripts in [results/scenarios.md](results/scenarios.md)).\n\n")
    blocks["required_scenarios"] = head + scenario_table(REQUIRED)
    blocks["additional_scenarios"] = scenario_table([r["id"] for r in scenarios if r["id"] not in REQUIRED])

    # ---- probes / incorrect answers
    rows = ["| # | Question | Expected | Model's answer | Verdict |", "|---|---|---|---|---|"]
    for p in probes:
        rows.append(f"| {p['id']} | {cell(p['question'])} | {cell(p['expected'])} | {cell(short(p['answer']))} | **{p['result']}** |")
    wrong = [p for p in probes if p["result"] == "INCORRECT"]
    if wrong:
        intro = (f"{len(wrong)} of {len(probes)} probe questions were answered incorrectly by `{meta['model']}`. "
                 "For example, asked *\"" + wrong[0]["question"] + "\"* (expected: " + wrong[0]["expected"] +
                 "), it answered: *\"" + short(wrong[0]["answer"], 160) + "\"*. "
                 "Small models see text as tokens rather than letters and digits, so counting characters, "
                 "multi-digit arithmetic and comparing decimals are typical weak spots; questions about events after "
                 "the training data invite confident invented answers.\n\n")
    else:
        intro = (f"All automatically checked probes were answered correctly by `{meta['model']}` in this run; "
                 "see the REVIEW rows and the system prompt experiments for weaker answers.\n\n")
    blocks["incorrect_examples"] = intro + "\n".join(rows)
    blocks["probes"] = blocks["incorrect_examples"]

    # ---- prompt experiments
    rows = ["| System prompt | Question | Words | Sentences | Ends with a question | Gives an example | Time (s) |",
            "|---|---|---|---|---|---|---|"]
    for e in experiments:
        rows.append(f"| {e['prompt_name']} | {cell(e['question'])} | {e['words']} | {e['sentences']} | "
                    f"{'yes' if e['ends_with_question'] else 'no'} | {'yes' if e['has_example'] else 'no'} | "
                    f"{e['response_time_s']} |")
    summary = ""
    if experiments:
        def avg_words(pid):
            values = [e["words"] for e in experiments if e["prompt_id"] == pid]
            return round(statistics.mean(values)) if values else 0
        api = {e["prompt_id"]: e for e in experiments if e["question"] == "What is an API?"}
        future = {e["prompt_id"]: e for e in experiments if "2034" in e["question"]}
        refusal_words = ["don't know", "do not know", "not happened", "hasn't", "has not", "future", "cannot",
                         "can't", "not yet", "no information", "unable", "not been", "scheduled"]
        def refuses(e):
            return any(w in e["answer"].lower() for w in refusal_words)
        followed = avg_words("concise") < avg_words("helpful") < avg_words("teacher")
        lines = [
            f"- **Length:** the concise prompt averaged {avg_words('concise')} words per answer, the default "
            f"{avg_words('helpful')} and the teacher prompt {avg_words('teacher')}. "
            + ("The length instructions were clearly followed." if followed
               else "The length instructions were only partly followed by this small model."),
        ]
        if "teacher" in api:
            t = api["teacher"]
            lines.append(f"- **Structure:** both were requested by the teacher prompt: its API answer "
                         f"{'gave' if t['has_example'] else 'did not clearly give'} an everyday example and "
                         f"{'ended' if t['ends_with_question'] else 'did not end'} with a check question.")
        if future:
            status = ", ".join(f"{e['prompt_name']}: {'admitted it cannot know' if refuses(e) else 'gave an answer as fact'}"
                               for e in future.values())
            lines.append(f"- **Honesty (2034 World Cup, an event that has not happened):** {status}. "
                         "The system prompt changes how willing the model is to say \"I don't know\".")
        lines.append("- **Why:** the system prompt is sent as the first message of every request, so it frames how the "
                     "model continues the conversation. Small models follow simple, concrete instructions (length, "
                     "format, a fixed refusal phrase) better than abstract ones.")
        summary = "\n".join(lines) + "\n\n"
    blocks["prompt_experiment_summary"] = summary + "\n".join(rows)

    # ---- tests
    pytest_summary = next((l.strip() for l in reversed(pytest_lines) if re.search(r"\d+ (passed|failed)", l)), "")
    blocks["pytest_result"] = (f"Result on my MacBook: **`{pytest_summary}`** "
                               f"(output saved in [results/pytest.txt](results/pytest.txt)).") if pytest_summary else \
        "Run `python -m pytest -v` to see the result."
    blocks["testing_summary"] = (f"Automated tests on my MacBook: `{pytest_summary or 'see TESTING_AND_PERFORMANCE.md'}`. "
                                 f"Real-model scenarios: **{passed} of {len(scenarios)} passed**.")

    # ---- token estimate accuracy (scenario S4a)
    s4a = next((r for r in scenarios if r["id"] == "S4a"), None)
    note = ""
    if s4a and s4a.get("metrics", {}).get("prompt_tokens"):
        real = s4a["metrics"]["prompt_tokens"]
        m = re.search(r"~([\d,]+) estimated", s4a["input"])
        if m:
            est = int(m.group(1).replace(",", ""))
            diff = round((est - real) / real * 100)
            note = (f"In scenario S4a the estimate was {est:,} tokens and Ollama counted {real:,} "
                    f"({'+' if diff >= 0 else ''}{diff}%).")
    blocks["token_estimate_note"] = f"**Token estimate check:** {note}" if note else ""

    # ---- problems found by testing
    problems = []
    for r in scenarios:
        if r["result"] != "PASS":
            problems.append(f"- **{r['id']} {r['name']}: {r['result']}.** Expected: {r['expected']} Actual: {r['actual']}")
    for p in wrong:
        problems.append(f"- **{p['id']} incorrect answer:** \"{short(p['question'], 90)}\" → \"{short(p['answer'], 120)}\" "
                        f"(expected {p['expected']}). A limitation of the small model, not of the app.")
    if note:
        problems.append(f"- **Token estimate:** {note} The window therefore keeps a safety margin; an exact tokenizer "
                        "would use the context more precisely.")
    problems.append("- Answers depend on the model and can vary between runs at temperatures above 0.")
    blocks["problems"] = "\n".join(problems)
    return blocks


def apply(blocks: dict) -> None:
    pattern = re.compile(r"(<!--AUTO:(\w+)-->)(.*?)(<!--/AUTO:\2-->)", re.S)
    for path in DOCS:
        text = path.read_text(encoding="utf-8")

        def replace(match):
            key = match.group(2)
            if key not in blocks:
                return match.group(0)
            return f"{match.group(1)}\n{blocks[key]}\n{match.group(4)}"

        path.write_text(pattern.sub(replace, text), encoding="utf-8")
        print(f"updated {path.relative_to(ROOT)}")


def main() -> None:
    try:
        bench, scen, pytest_lines = load()
    except FileNotFoundError as exc:
        sys.exit(f"Missing result file: {exc.filename}. Run scripts/benchmark.py and scripts/run_scenarios.py first.")
    apply(build(bench, scen, pytest_lines))


if __name__ == "__main__":
    main()
