"""Performance and memory measurements."""
from __future__ import annotations

import os
import platform
import subprocess

import psutil

NS = 1_000_000_000  # Ollama reports durations in nanoseconds


def _seconds(ns) -> float | None:
    return round(ns / NS, 3) if ns else None


def response_metrics(stats: dict | None, wall_time_s: float, first_token_s: float | None,
                     output_chars: int) -> dict:
    """Turn Ollama's timing fields into readable numbers.

    tokens_per_second = eval_count / eval_duration (generation speed only,
    excluding model loading and prompt processing).
    """
    stats = stats or {}
    eval_count = stats.get("eval_count") or 0
    eval_duration = stats.get("eval_duration") or 0
    prompt_count = stats.get("prompt_eval_count") or 0
    prompt_duration = stats.get("prompt_eval_duration") or 0

    metrics = {
        "response_time_s": round(wall_time_s, 3),
        "time_to_first_token_s": round(first_token_s, 3) if first_token_s is not None else None,
        "output_tokens": eval_count or None,
        "prompt_tokens": prompt_count or None,
        "tokens_per_second": round(eval_count / (eval_duration / NS), 2) if eval_count and eval_duration else None,
        "prompt_tokens_per_second": round(prompt_count / (prompt_duration / NS), 2) if prompt_count and prompt_duration else None,
        "load_time_s": _seconds(stats.get("load_duration")),
        "total_duration_s": _seconds(stats.get("total_duration")),
        "done_reason": stats.get("done_reason"),
    }
    if metrics["tokens_per_second"] is None and wall_time_s > 0 and output_chars:
        # Fallback when Ollama sends no timing data: estimate from characters.
        metrics["tokens_per_second_estimated"] = round((output_chars / 4) / wall_time_s, 2)
    return metrics


def memory_snapshot(client=None) -> dict:
    """RAM used by the system, by this app, and by models loaded in Ollama."""
    vm = psutil.virtual_memory()
    snapshot = {
        "system_total_gb": round(vm.total / 1e9, 2),
        "system_used_gb": round((vm.total - vm.available) / 1e9, 2),
        "system_percent": vm.percent,
        "app_rss_mb": round(psutil.Process(os.getpid()).memory_info().rss / 1e6, 1),
        "loaded_models": [],
        "ollama_reachable": None,
    }
    if client is not None:
        try:
            snapshot["loaded_models"] = [
                {**m, "size_gb": round(m["size_bytes"] / 1e9, 2)} for m in client.running_models()
            ]
            snapshot["ollama_reachable"] = True
        except Exception:  # noqa: BLE001 - monitoring must never break the app
            snapshot["ollama_reachable"] = False
    return snapshot


def hardware_info() -> dict:
    """Describe the machine for the performance report."""
    info = {
        "os": f"{platform.system()} {platform.release()}",
        "machine": platform.machine(),
        "cpu": platform.processor() or platform.machine(),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),   # GiB, as Apple advertises it
        "python": platform.python_version(),
    }
    if platform.system() == "Darwin":
        try:
            info["cpu"] = subprocess.check_output(
                ["sysctl", "-n", "machdep.cpu.brand_string"], text=True, timeout=5
            ).strip()
            info["os"] = "macOS " + platform.mac_ver()[0]
            model = subprocess.check_output(["sysctl", "-n", "hw.model"], text=True, timeout=5).strip()
            info["mac_model"] = model
        except (OSError, subprocess.SubprocessError):
            pass
    return info
