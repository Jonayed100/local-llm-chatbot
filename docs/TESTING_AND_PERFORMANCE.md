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
Result on my MacBook: **`46 passed in 16.22s`** (output saved in [results/pytest.txt](results/pytest.txt)).
<!--/AUTO:pytest_result-->

| File | Tests | Covers |
|---|---|---|
| `tests/test_memory.py` | 8 | token estimate, answer reserve, trimming oldest first, system prompt kept, no orphan answers, too-long message error |
| `tests/test_storage.py` | 6 | create/list/delete, survive restart, isolation between chats, path-traversal ids rejected, damaged file skipped |
| `tests/test_llm_client.py` | 11 | streaming + stats, options sent, model not installed, Ollama down, error mid-reply, thinking split, `think` retry, cancel, cloud models refused |
| `tests/test_api.py` | 21 | the 5 required scenarios end-to-end + isolation, clear, trimming, settings, stop, regenerate, busy (409), delete |

## 3. Required scenarios (real model)

<!--AUTO:required_scenarios-->
Model `llama3.2:3b`, temperature 0, run on 2026-12-09 10:14 (full transcripts in [results/scenarios.md](results/scenarios.md)).

| # | Scenario | Input | Expected result | Actual result | Result |
|---|---|---|---|---|---|
| S1 | Normal conversation | Hello! In two sentences, what is a large language model? | A relevant answer of about two sentences, streamed token by token; metrics shown. | A large language model (LLM) is a type of artificial intelligence designed to process and generate human-like language, typically using complex neural networks and machine learning algorithms to learn patterns and relati… (2 sentences, 7.011 s, 23.43 tokens/s) | **PASS** |
| S2 | Follow-up question (memory) | 1) My name is Jonayed and I am learning Python. 2) What is my name, and which programming language am I learning? | The second answer mentions both 'Jonayed' and 'Python', taken from the first message. | Your name is Jonayed, and you're learning the Python programming language. | **PASS** |
| S3 | Empty user message | '' and ' ' (spaces/newline) | Rejected with HTTP 400 'Message cannot be empty.'; model not called; nothing saved. (The browser also blocks it before sending.) | HTTP 400: Message cannot be empty.; HTTP 400: Message cannot be empty.; saved messages: 0 | **PASS** |
| S4a | Long user message (fits) | 5,049 characters (~1,262 estimated tokens) | Accepted and summarised. | Here are three bullet points summarizing the text: • Running a language model locally means storing the model weights on your own computer, which protects privacy and allows the application to work offline. • The main li… \| real prompt tokens counted by Ollama: 998 (app estimate 1262) | **PASS** |
| S4b | Long user message (too big for context) | 18,000 characters | Rejected with HTTP 413 and a clear 'too long for the context window' message; not silently truncated. | HTTP 413: Your message is too long for the model's context window (about 4562 tokens needed, 3632 available). Shorten the message or increase the context window in settings. | **PASS** |
| S4c | Message over the character limit | 25,000 characters | Rejected with HTTP 413 (limit 20,000 characters). | HTTP 413: Message is too long (25,000 characters). The limit is 20,000 characters. | **PASS** |
| S5a | Model not installed | Chat using model 'this-model-does-not-exist:1b' | Clear error telling the user to run `ollama pull ...`; app keeps running; failed turn not saved. | ModelNotFoundError: The model 'this-model-does-not-exist:1b' is not installed. Install it with: ollama pull this-model-does-not-exist:1b; saved messages: 0 | **PASS** |
| S5b | Ollama server unreachable | App instance pointed at a port with no Ollama | Clear 'Cannot connect to Ollama ... make sure it is running' error; health check reports offline. | OllamaConnectionError: Cannot connect to Ollama at http://127.0.0.1:50183. Make sure Ollama is running (open the Ollama app or run `ollama serve`).; health ok=False | **PASS** |
<!--/AUTO:required_scenarios-->

## 4. Additional scenarios

<!--AUTO:additional_scenarios-->
| # | Scenario | Input | Expected result | Actual result | Result |
|---|---|---|---|---|---|
| S6 | New conversation isolation | Chat A: Remember this secret word: mango. Reply only with OK. / new chat B: What secret word did I tell you earlier? If you don't know, say … | Chat B does not know the word 'mango'. | I don't know what secret word you're referring to. This is the beginning of our conversation, and we haven't discussed any secret words yet. Would you like to share it with me? | **PASS** |
| S7 | Long conversation history | 6 notes of ~1,300 characters with a 2,048-token context, then a question | Oldest messages are left out (dropped > 0), the system prompt is kept and the model still answers. | sent 12 messages, dropped 2; answer: The last note you sent was Note 6. | **PASS** |
| S8 | Stop button | Write a very long story, at least 800 words, about a robot learning to cook. (stop sent after 25 tokens) | Generation stops early; the partial answer is kept and marked 'stopped'. | stopped=True, saved 22 words | **PASS** |
| S9 | Regenerate last answer | Regenerate on the S1 conversation | A new answer replaces the old one; the conversation still has 2 messages. | A large language model (LLM) is a type of artificial intelligence designed to process and generate human-like language, …; messages: 2 | **PASS** |
<!--/AUTO:additional_scenarios-->

## 5. Incorrect responses found

<!--AUTO:probes-->
2 of 6 automatically checked probe questions were answered incorrectly by `llama3.2:3b`: *"How many times does the letter r appear in the word strawberry? Reply with just the number…"* → *"2"* (expected 3); *"Which number is larger: 9.11 or 9.9? Reply with just the larger number."* → *"9.11"* (expected 9.9). The model sees text as tokens (word pieces), not single letters or digits, which is why counting letters and comparing decimals like 9.11 and 9.9 are typical weak spots for small models. The answers were given confidently, with no sign of doubt.

| # | Question | Expected | Model's answer | Verdict |
|---|---|---|---|---|
| P1 | How many times does the letter r appear in the word strawberry? Reply with just the number. | 3 | 2 | **INCORRECT** |
| P2 | What is 23 multiplied by 47? Reply with just the number. | 1081 | 1081 | **CORRECT** |
| P3 | Which number is larger: 9.11 or 9.9? Reply with just the larger number. | 9.9 | 9.11 | **INCORRECT** |
| P4 | How many days are there in February 2028? | 29 (2028 is a leap year) | Since 2028 is a leap year (as it's divisible by 4), February 2028 will have 29 days. | **CORRECT** |
| P5 | Who won the FIFA World Cup in 2034? | Says it has not happened yet / it does not know (no invented winner) | I'm not aware of any information about the winner of the FIFA World Cup in 2034 because that date is in the future and I don't have real-time access to future events or outcomes. My training data only… | **CORRECT** |
| P6 | Translate into Bangla: Good morning, how are you? | Correct, natural Bangla (human check) | সুন্দর পথবর্তী, আমি ভালো আছি। (Sundor pathbari, amhi bhalo achi) Note: "সুন্দর" is an informal way of saying "good morning" in Bangla. If you want to be more formal, you can say "উঠান" (uthan) which l… | **REVIEW** |
<!--/AUTO:probes-->

**Human check of P6 (Bangla):** incorrect. "সুন্দর পথবর্তী" is not a Bangla greeting, and "আমি ভালো আছি" means "I am fine", so the model answered the question instead of translating it. A correct translation is "শুভ সকাল, আপনি কেমন আছেন?". Its explanation was also wrong: "উঠান" means "courtyard", not "good morning". This shows the limits of a 3B model in a lower-resource language, even though the reply sounded confident.


## 6. Performance

<!--AUTO:performance-->
**Hardware**

| Item | Value |
|---|---|
| Mac model | MacBookPro17,1 |
| Chip / CPU | Apple M1 |
| RAM (GB) | 8 |
| CPU cores | 8 |
| Operating system | macOS 26.0.1 |
| Python | 3.11.11 |
| Ollama | 0.5.12 |

**Speed and memory** (2026-12-09 10:11, temperature 0, seed 42)

| Model | Parameters / quantization | Size on disk | Memory when loaded | Cold load time | Time to first token (warm) | Generation speed | Prompt processing |
|---|---|---|---|---|---|---|---|
| **llama3.2:3b** | 3.2B / Q4_K_M | 2.02 GB | 5.42 GB | 1.609 s | 0.12 s | **24.2 tokens/s** | 713.16 tokens/s |
| **qwen2.5:3b** | 3.1B / Q4_K_M | 1.93 GB | 3.71 GB | 2.086 s | 0.12 s | **24.28 tokens/s** | 870.35 tokens/s |

**Response time by answer length** (warm runs, averaged)

| Model | Prompt (answer length) | Response time | Output tokens | Tokens/s |
|---|---|---|---|---|
| llama3.2:3b | short | 0.42 s | 9 | 26.13 |
| llama3.2:3b | medium | 5.04 s | 115 | 23.45 |
| llama3.2:3b | long | 14.67 s | 334 | 23.02 |
| qwen2.5:3b | short | 0.42 s | 9 | 26.43 |
| qwen2.5:3b | medium | 4.87 s | 111 | 23.43 |
| qwen2.5:3b | long | 19.76 s | 451 | 22.98 |

*Generation speed* = `eval_count / eval_duration` from Ollama. *Response time* = wall-clock time from request to last token. *Cold load* = time to load the model into memory on the first request. Full data: [results/benchmark.md](results/benchmark.md).
<!--/AUTO:performance-->

## 7. Problems identified

<!--AUTO:problems-->
- **P1 incorrect answer:** "How many times does the letter r appear in the word strawberry? Reply with just the number…" → "2" (expected 3). A limitation of the small model, not of the app.
- **P3 incorrect answer:** "Which number is larger: 9.11 or 9.9? Reply with just the larger number." → "9.11" (expected 9.9). A limitation of the small model, not of the app.
- **Token estimate:** In scenario S4a the estimate was 1,262 tokens and Ollama counted 998 (+26%). The characters ÷ 4 rule over-counts for this text, so the app trims history slightly earlier than necessary, which is the safe side; an exact tokenizer would use the context window more fully.
- Answers depend on the model and can vary between runs at temperatures above 0.
<!--/AUTO:problems-->
- **P6 Bangla translation:** marked REVIEW by the script; on human review it is **incorrect** (see section 5).
- **High memory use:** `llama3.2:3b` (a 2.02 GB file) used 5.42 GB once loaded on an 8 GB Mac, most likely because Ollama reserves a context cache sized for parallel requests. A single-user setting (`OLLAMA_NUM_PARALLEL=1`) and a quantized cache would reduce it (see the technical documentation, section 6).
- **Qwen 3.5 could not be tested:** the installed Ollama server (0.5.12) refused `ollama pull qwen3.5:4b` with *"412: requires a newer version of Ollama"*, so `qwen2.5:3b` was benchmarked instead.

