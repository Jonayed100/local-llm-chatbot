# Testing and Performance Results

All numbers in this file come from my MacBook. They were produced by `bash scripts/run_all.sh` (VS Code task "0. Run everything"). Raw generated reports:

- [results/scenarios.md](results/scenarios.md): every scenario with full transcripts
- [results/prompt_experiments.md](results/prompt_experiments.md): system prompt comparison
- [results/benchmark.md](results/benchmark.md): speed and memory measurements
- `results/*.json`: the same data in machine-readable form

## 1. Test approach

| Layer | What it checks | How |
|---|---|---|
| Automated tests (46) | Memory logic, storage, Ollama client errors, every API route, streaming, stop, regenerate | `pytest` against a fake Ollama server, so the tests are fast and repeatable and need no model |
| Real-model scenarios (12 + 6 probes) | The behaviour a user actually sees with the real model | `scripts/run_scenarios.py` starts the app and talks to it over HTTP like the browser does |
| Benchmark | Speed and memory of each model on this hardware | `scripts/benchmark.py` with fixed prompts, temperature 0, seed 42 |
| Manual check | The interface itself | Used the chat page in the browser (also shown in the demo video) |

## 2. Automated tests

<!--AUTO:pytest_result-->
_Filled automatically from the measured results by `scripts/update_docs.py`._
<!--/AUTO:pytest_result-->

| File | Tests | Covers |
|---|---|---|
| `tests/test_memory.py` | 8 | token estimate, answer reserve, trimming oldest first, system prompt kept, no orphan answers, too-long message error |
| `tests/test_storage.py` | 6 | create/list/delete, survive restart, isolation between chats, path-traversal ids rejected, damaged file skipped |
| `tests/test_llm_client.py` | 11 | streaming + stats, options sent, model not installed, Ollama down, error mid-reply, thinking split, `think` retry, cancel, cloud models refused |
| `tests/test_api.py` | 21 | the 5 required scenarios end-to-end + isolation, clear, trimming, settings, stop, regenerate, busy (409), delete |

## 3. Required scenarios (real model)

<!--AUTO:required_scenarios-->
_Filled automatically from the measured results by `scripts/update_docs.py`._
<!--/AUTO:required_scenarios-->

## 4. Additional scenarios

<!--AUTO:additional_scenarios-->
_Filled automatically from the measured results by `scripts/update_docs.py`._
<!--/AUTO:additional_scenarios-->

## 5. Incorrect responses found

<!--AUTO:probes-->
_Filled automatically from the measured results by `scripts/update_docs.py`._
<!--/AUTO:probes-->

## 6. Performance

<!--AUTO:performance-->
_Filled automatically from the measured results by `scripts/update_docs.py`._
<!--/AUTO:performance-->

## 7. Problems identified

<!--AUTO:problems-->
_Filled automatically from the measured results by `scripts/update_docs.py`._
<!--/AUTO:problems-->
