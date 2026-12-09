#!/usr/bin/env bash
# Set up the project and produce every result file in one go:
#   Python environment -> Ollama check -> models -> unit tests -> benchmark -> real-model scenarios
# Output is shown in the terminal and saved to .logs/run_all.log
set -u
cd "$(dirname "$0")/.."
mkdir -p .logs
MODELS="${MODELS:-llama3.2:3b qwen2.5:3b}"

step() { echo; echo "========== $1 =========="; }

{
  step "1/7 Python environment"
  python3 --version
  [ -d .venv ] || python3 -m venv .venv
  .venv/bin/python -m pip install --quiet --upgrade pip
  .venv/bin/python -m pip install --quiet -r requirements.txt || { echo "pip install failed"; exit 1; }
  echo "Python packages installed."

  step "2/7 Ollama and hardware"
  ollama --version || { echo "Ollama not found. Install it from https://ollama.com and open it."; exit 1; }
  ollama list
  sysctl -n hw.model machdep.cpu.brand_string hw.memsize hw.physicalcpu 2>/dev/null
  sw_vers -productVersion 2>/dev/null

  step "3/7 Models"
  for m in $MODELS; do
    if ollama list | awk '{print $1}' | grep -qx "$m"; then echo "$m already installed"; else ollama pull "$m"; fi
  done
  ollama list

  step "4/7 Automated tests"
  mkdir -p docs/results
  .venv/bin/python -m pytest -q -p no:cacheprovider 2>&1 | tee docs/results/pytest.txt

  step "5/7 Benchmark"
  .venv/bin/python scripts/benchmark.py --models $MODELS

  step "6/7 Test scenarios with the real model"
  .venv/bin/python scripts/run_scenarios.py

  step "7/7 Write the results into the documentation"
  .venv/bin/python scripts/update_docs.py

  step "DONE - results are in docs/results/ and the docs are updated"
} 2>&1 | tee .logs/run_all.log
