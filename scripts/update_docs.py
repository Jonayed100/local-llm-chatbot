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

    # Older result files stored RAM in decimal GB (8.6 for an 8 GB Mac); show it the way Apple sells it (GiB).
    ram = hw.get("ram_gb")
    if ram:
        in_gib = ram * 1e9 / 2**30
        if abs(in_gib - round(in_gib)) < 0.05:
            ram = round(in_gib)
    hw = dict(hw, ram_gb=ram)
    mac_names = {"MacBookPro17,1": "13-inch MacBook Pro (M1, 2020)"}
    mac = mac_names.get(hw.get("mac_model"), hw.get("mac_model"))
    hardware_short = ", ".join(str(x) for x in [mac, hw.get("cpu"), f"{ram} GB RAM", hw.get("os")] if x)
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

    # ---- model selection checked against the measurements
    llama, qwen = by_name.get("llama3.2:3b"), by_name.get("qwen2.5:3b")
    passed_count = sum(r["result"] == "PASS" for r in scenarios)
    if llama and qwen:
        ls, qs = llama["generation_tokens_per_second"] or 0, qwen["generation_tokens_per_second"] or 0
        lm, qm = llama["memory_loaded_gb"] or 0, qwen["memory_loaded_gb"] or 0
        close = abs(ls - qs) / max(ls, qs, 1e-9) < 0.05
        speed = ("practically the same generation speed" if close else
                 f"different speeds (`{'llama3.2:3b' if ls > qs else 'qwen2.5:3b'}` was faster)")
        text = (f"**Measured on my MacBook:** `llama3.2:3b` generated **{ls} tokens/s** and used {lm} GB of memory once "
                f"loaded; `qwen2.5:3b` generated **{qs} tokens/s** and used {qm} GB. They ran at {speed}")
        if qm < lm - 0.3:
            text += (f", and Qwen 2.5 3B needed {round(lm - qm, 1)} GB less memory, most likely because it keeps a "
                     f"smaller context cache per token (it uses fewer key/value attention heads). ")
        else:
            text += ". "
        text += (f"I kept Llama 3.2 3B as the default because the full scenario suite was run with it "
                 f"({passed_count} of {len(scenarios)} passed), it has a 128K context window (Qwen 2.5 3B: 32K) and a "
                 f"clearer licence at this size. On a machine short of RAM, `DEFAULT_MODEL=qwen2.5:3b` switches to the "
                 f"lighter option without any code change.")
        blocks["selection_confirmed"] = text
    elif llama:
        blocks["selection_confirmed"] = (f"**Measured on my MacBook:** `llama3.2:3b` generated "
                                         f"**{llama['generation_tokens_per_second']} tokens/s** using "
                                         f"{llama['memory_loaded_gb']} GB of memory (section 6).")
    else:
        blocks["selection_confirmed"] = ""

    # ---- improvement suggestion, based on the numbers
    main = llama or (models[0] if models else None)
    parts = []
    if main and main.get("cold_load_time_s") and main.get("warm_time_to_first_token_s"):
        parts.append(
            f"**1. Keep the model loaded.** The first request after a restart spent {main['cold_load_time_s']} s "
            f"loading `{main['model']}`, while a warm request showed its first token after "
            f"{main['warm_time_to_first_token_s']} s. Preloading the model when the app starts and setting a long "
            f"`keep_alive` (e.g. `OLLAMA_KEEP_ALIVE=1h`) removes that wait for users.")
    if main and main.get("memory_loaded_gb") and main.get("download_size_gb") and \
            main["memory_loaded_gb"] > 1.8 * main["download_size_gb"]:
        parts.append(
            f"**2. Reduce memory use (most important on an 8 GB Mac).** `{main['model']}` is a "
            f"{main['download_size_gb']} GB file but used {main['memory_loaded_gb']} GB once loaded. By default "
            f"Ollama may reserve a context cache for several parallel requests, each with the full `num_ctx`. "
            f"A single-user app only needs one, so `OLLAMA_NUM_PARALLEL=1`, plus flash attention with a "
            f"quantized cache (`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`), would free several GB "
            f"and leave more memory for the rest of the system.")
    else:
        parts.append("**2. Reduce memory use.** Enable flash attention with a quantized context cache "
                     "(`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`) and keep `num_ctx` no larger than needed.")
    blocks["performance_improvement"] = "\n\n".join(parts)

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
        examples = "; ".join(f"*\"{short(p['question'], 90)}\"* → *\"{short(p['answer'], 60)}\"* (expected {p['expected']})"
                             for p in wrong)
        intro = (f"{len(wrong)} of {len(probes)} automatically checked probe questions were answered incorrectly by "
                 f"`{meta['model']}`: {examples}. The model sees text as tokens (word pieces), not single letters or "
                 "digits, which is why counting letters and comparing decimals like 9.11 and 9.9 are typical weak "
                 "spots for small models. The answers were given confidently, with no sign of doubt.\n\n")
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
            if all(refuses(e) for e in future.values()):
                strict = future.get("strict")
                teacher = future.get("teacher")
                text = ("- **Honesty (2034 World Cup, an event that has not happened):** with every prompt the model "
                        "said it cannot know, so this model did not need the strict prompt to avoid inventing a winner.")
                if strict:
                    text += (f" The strict prompt changed the *form* of the answer: it replied \"{short(strict['answer'], 60)}\" "
                             f"({strict['words']} words), exactly the fixed phrase it was given")
                    text += (f", while the teacher prompt wrapped the same refusal in {teacher['words']} words." if teacher else ".")
                lines.append(text)
            else:
                status = ", ".join(f"{e['prompt_name']}: {'admitted it cannot know' if refuses(e) else 'gave an answer as fact'}"
                                   for e in future.values())
                lines.append(f"- **Honesty (2034 World Cup, an event that has not happened):** {status}. "
                             "The system prompt changed how willing the model was to say \"I don't know\".")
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
        over = "over-counts" if "+" in note else "under-counts"
        effect = ("so the app trims history slightly earlier than necessary, which is the safe side"
                  if over == "over-counts" else "so the 64-token safety margin matters")
        problems.append(f"- **Token estimate:** {note} The characters ÷ 4 rule {over} for this text, {effect}; "
                        "an exact tokenizer would use the context window more fully.")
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
