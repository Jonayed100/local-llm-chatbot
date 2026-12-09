"""Measure how fast local models run on this machine.

Usage (Ollama must be running):
    python scripts/benchmark.py
    python scripts/benchmark.py --models llama3.2:3b qwen2.5:3b --runs 3

For every model it measures:
  * cold start  - time to load the model into memory and answer once
  * warm runs   - three prompts (short / medium / long answer), repeated --runs times
  * memory      - how much RAM Ollama uses with the model loaded

Settings are fixed (temperature 0, seed 42, same prompts) so models are
compared fairly. Results are written to docs/results/benchmark.md and .json.
"""
from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app.config import Settings  # noqa: E402
from app.llm_client import LLMError, OllamaClient  # noqa: E402
from app.metrics import hardware_info, response_metrics  # noqa: E402

PROMPTS = {
    "short": "What is the capital of Bangladesh? Answer in one sentence.",
    "medium": "Explain what a REST API is to a beginner in about 100 words.",
    "long": "Write a 250-word overview of how large language models generate text, token by token.",
}
OPTIONS = {"temperature": 0, "seed": 42, "num_ctx": 4096, "num_predict": 512}
RESULTS_DIR = ROOT / "docs" / "results"


def run_once(client: OllamaClient, model: str, prompt: str) -> tuple:
    started = time.perf_counter()
    first_token = None
    parts = []
    stats = None
    for chunk in client.chat_stream(model, [{"role": "user", "content": prompt}],
                                    options=OPTIONS, think=False, keep_alive="5m"):
        if chunk.content:
            if first_token is None:
                first_token = time.perf_counter() - started
            parts.append(chunk.content)
        if chunk.done:
            stats = chunk.stats
    text = "".join(parts)
    return response_metrics(stats, time.perf_counter() - started, first_token, len(text)), text


def mean(values):
    values = [v for v in values if v is not None]
    return round(statistics.mean(values), 2) if values else None


def benchmark_model(client: OllamaClient, model: str, installed: dict, runs: int) -> dict:
    info = installed[model]
    print(f"\n=== {model} ({info['parameter_size']}, {info['quantization']}, {info['size_gb']} GB) ===")

    # Start from a clean state so the cold-start number is real.
    for loaded in client.running_models():
        client.unload(loaded["name"])
    time.sleep(1)

    print("  cold start ...", flush=True)
    cold, _ = run_once(client, model, PROMPTS["short"])
    loaded = next((m for m in client.running_models() if m["name"] == model), None)

    runs_data = {name: [] for name in PROMPTS}
    samples = {}
    for name, prompt in PROMPTS.items():
        for i in range(runs):
            print(f"  {name} prompt, run {i + 1}/{runs} ...", flush=True)
            metrics, text = run_once(client, model, prompt)
            runs_data[name].append(metrics)
            samples.setdefault(name, text)

    all_runs = [m for items in runs_data.values() for m in items]
    result = {
        "model": model,
        "parameter_size": info["parameter_size"],
        "quantization": info["quantization"],
        "download_size_gb": info["size_gb"],
        "memory_loaded_gb": round(loaded["size_bytes"] / 1e9, 2) if loaded else None,
        "memory_on_gpu_gb": round(loaded["size_vram_bytes"] / 1e9, 2) if loaded else None,
        "cold_load_time_s": cold.get("load_time_s"),
        "cold_response_time_s": cold.get("response_time_s"),
        "warm_time_to_first_token_s": mean([m["time_to_first_token_s"] for m in all_runs]),
        "generation_tokens_per_second": mean([m["tokens_per_second"] for m in all_runs]),
        "prompt_tokens_per_second": mean([m["prompt_tokens_per_second"] for m in all_runs]),
        "by_prompt": {
            name: {
                "avg_response_time_s": mean([m["response_time_s"] for m in items]),
                "avg_output_tokens": mean([m["output_tokens"] for m in items]),
                "avg_tokens_per_second": mean([m["tokens_per_second"] for m in items]),
            }
            for name, items in runs_data.items()
        },
        "samples": samples,
        "raw_runs": runs_data,
    }
    print(f"  -> {result['generation_tokens_per_second']} tokens/s, cold load {result['cold_load_time_s']} s")
    client.unload(model)
    return result


def write_markdown(report: dict, path: Path) -> None:
    hw = report["hardware"]
    lines = [
        "# Performance results",
        "",
        f"Generated {report['generated_at']} by `scripts/benchmark.py` (Ollama {report['ollama_version']}).",
        "",
        "## Hardware",
        "",
        "| Item | Value |",
        "|---|---|",
    ]
    for key, label in [("mac_model", "Mac model"), ("cpu", "Chip / CPU"), ("ram_gb", "RAM (GB)"),
                       ("cpu_cores_physical", "CPU cores"), ("os", "Operating system"), ("python", "Python")]:
        if hw.get(key) is not None:
            lines.append(f"| {label} | {hw[key]} |")
    lines += [
        "",
        "## Summary",
        "",
        "| Model | Parameters | Quantization | Download size | Memory when loaded | Cold load time | Time to first token (warm) | Generation speed | Prompt processing |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for r in report["models"]:
        if r.get("skipped"):
            lines.append(f"| {r['model']} | – | – | – | – | – | – | skipped: {r['skipped']} | – |")
            continue
        lines.append(
            f"| {r['model']} | {r['parameter_size']} | {r['quantization']} | {r['download_size_gb']} GB | "
            f"{r['memory_loaded_gb']} GB | {r['cold_load_time_s']} s | {r['warm_time_to_first_token_s']} s | "
            f"**{r['generation_tokens_per_second']} tokens/s** | {r['prompt_tokens_per_second']} tokens/s |"
        )
    lines += [
        "",
        "## Response time by prompt (warm, average of runs)",
        "",
        "| Model | Prompt | Response time | Output tokens | Tokens/s |",
        "|---|---|---|---|---|",
    ]
    for r in report["models"]:
        for name, p in (r.get("by_prompt") or {}).items():
            lines.append(f"| {r['model']} | {name} | {p['avg_response_time_s']} s | "
                         f"{p['avg_output_tokens']} | {p['avg_tokens_per_second']} |")
    prompt_list = "; ".join('**%s**: "%s"' % (name, text) for name, text in PROMPTS.items())
    lines += [
        "",
        "## Method",
        "",
        f"* Prompts: {prompt_list}",
        f"* Options: temperature 0, seed 42, context 4096, max 512 output tokens, reasoning mode off; "
        f"{report['runs']} warm run(s) per prompt.",
        "* *Cold load time* = Ollama `load_duration` on the first request after unloading all models.",
        "* *Generation speed* = `eval_count / eval_duration` reported by Ollama (output tokens only).",
        "* *Prompt processing* = `prompt_eval_count / prompt_eval_duration`.",
        "* *Response time* = wall-clock time measured by the script from request to last token.",
        "* *Memory when loaded* = `size` from Ollama `/api/ps` (weights + context cache).",
        "",
        "## Sample outputs (first warm run)",
        "",
    ]
    for r in report["models"]:
        for name, text in (r.get("samples") or {}).items():
            excerpt = " ".join(text.split())
            excerpt = excerpt[:400] + ("…" if len(excerpt) > 400 else "")
            lines.append(f"* **{r['model']} / {name}:** {excerpt}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--models", nargs="+", default=["llama3.2:3b", "qwen2.5:3b"])
    parser.add_argument("--runs", type=int, default=2, help="warm runs per prompt (default 2)")
    parser.add_argument("--ollama-url", default=settings.ollama_url)
    args = parser.parse_args()

    client = OllamaClient(args.ollama_url, read_timeout=600)
    try:
        version = client.version()
        installed = {m["name"]: m for m in client.list_models() if not m["is_cloud"]}
    except LLMError as exc:
        sys.exit(f"Error: {exc}")

    report = {
        "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
        "ollama_version": version,
        "hardware": hardware_info(),
        "runs": args.runs,
        "models": [],
    }
    for model in args.models:
        if model not in installed:
            print(f"Skipping {model}: not installed (run: ollama pull {model})")
            report["models"].append({"model": model, "skipped": "not installed"})
            continue
        try:
            report["models"].append(benchmark_model(client, model, installed, args.runs))
        except LLMError as exc:
            print(f"  failed: {exc}")
            report["models"].append({"model": model, "skipped": str(exc)})

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    (RESULTS_DIR / "benchmark.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    write_markdown(report, RESULTS_DIR / "benchmark.md")
    print(f"\nSaved {RESULTS_DIR / 'benchmark.md'}")


if __name__ == "__main__":
    main()
