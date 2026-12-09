# Local LLM Chatbot: Research and Technical Documentation

Enyx Digital technical assessment, AI Engineering / Software Engineering Intern. Author: Jonayed Hossain.

## 1. Goal and constraints

Build a working chatbot whose language model runs on the local machine, without cloud inference APIs, that can run offline after setup, handles errors, remembers the conversation and reports its own performance. Hardware used for development and measurement: <!--AUTO:hardware_short-->
13-inch MacBook Pro (M1, 2020), Apple M1, 8 GB RAM, macOS 26.0.1, Ollama 0.5.12
<!--/AUTO:hardware_short-->.

## 2. Research

### 2.1 Lightweight models compared

| Model (Ollama tag) | Parameters | Download size (Ollama, 4-bit) | Context window | Inputs | Notes |
|---|---|---|---|---|---|
| **Llama 3.2 3B** (`llama3.2:3b`) | 3.2 B | 2.0 GB | 128K | text | Meta, Sept 2024. Mature, fast, small; no reasoning mode. Llama 3.2 Community License. |
| **Qwen 2.5 3B** (`qwen2.5:3b`) | 3.1 B | 1.9 GB | 32K | text | Alibaba, Sept 2024. Strong maths and multilingual ability for its size; shorter context. Qwen licence for the 3B size. |
| Qwen 3.5 4B (`qwen3.5:4b`) | 4 B | 3.3–4.0 GB | 256K | text, image | Alibaba, 2026. Stronger reasoning; has a "thinking" mode that must be switched off for fast chat; needs a recent Ollama version. |
| Phi-4-mini (`phi4-mini`) | 3.8 B | 2.5 GB | 128K | text | Microsoft, MIT licence. Good at reasoning and code for its size. |
| Gemma 4 E2B (`gemma4:e2b`) | 2 B "effective" | 4.6–7.5 GB | 128K | text, image (audio in the model card) | Google. The download is much larger than "2B" suggests because it includes vision/audio parts. |

**Hardware rule of thumb.** A model needs roughly its download size in RAM, plus memory for the context cache (grows with `num_ctx`), plus the operating system. A 16-bit 3B model would need about 6 GB for the weights alone; 4-bit quantization (Q4_K_M, Ollama's default) cuts that to about 2 GB with a small quality loss. On an 8 GB laptop, models up to about 4B parameters at 4-bit are comfortable; 7–9B models fit but leave little room.

**Expected performance.** Speed falls as parameter count grows, and the newer 4B models should give better answers than the 3B ones. On an 8 GB M1 MacBook, all the 2–4 GB models fit in memory together with the OS; the 4.6 GB+ Gemma 4 E2B would leave little room. The two 3B models were measured on my machine (section 6).

**Selection: `llama3.2:3b` as the default model, `qwen2.5:3b` as the second (measured) model.**
Reasons for the default:
1. Small 2.0 GB download, so it runs on almost any 8 GB laptop, including CPU-only machines.
2. Text-only: no vision encoder is loaded that a text chatbot would never use.
3. No reasoning mode, so the first word of the answer appears quickly and behaviour is predictable.
4. Long 128K context window and a very mature, widely tested Ollama build.

Qwen 3.5 4B was my first choice for the second model because of its better reasoning. However, the Ollama server on my Mac is version 0.5.12, which cannot pull it (problem 10 in section 9), so I measured Qwen 2.5 3B, the previous generation that this version supports. Any installed model can be chosen in the app's model menu. Phi-4-mini was a close alternative; Gemma 4 E2B was ruled out by its large download size for an 8 GB machine.
<!--AUTO:selection_confirmed-->
**Measured on my MacBook:** `llama3.2:3b` generated **24.2 tokens/s** and used 5.42 GB of memory once loaded; `qwen2.5:3b` generated **24.28 tokens/s** and used 3.71 GB. They ran at practically the same generation speed, and Qwen 2.5 3B needed 1.7 GB less memory, most likely because it keeps a smaller context cache per token (it uses fewer key/value attention heads). I kept Llama 3.2 3B as the default because the full scenario suite was run with it (12 of 12 passed), it has a 128K context window (Qwen 2.5 3B: 32K) and a clearer licence at this size. On a machine short of RAM, `DEFAULT_MODEL=qwen2.5:3b` switches to the lighter option without any code change.
<!--/AUTO:selection_confirmed-->

### 2.2 Local inference frameworks compared

| Framework | What it is | Pros | Cons |
|---|---|---|---|
| **Ollama** (chosen) | Local model server built on llama.cpp | One-line model download (`ollama pull`), 4-bit GGUF models by default, Apple GPU (Metal) acceleration, simple REST API with streaming and timing data, works offline, MIT licence | Runs as a separate background service; less low-level control |
| llama.cpp / llama-cpp-python | C++ inference engine and its Python binding | Maximum control and speed, no extra service | Manual model download and conversion, compilation issues on some machines |
| LM Studio | Desktop app with a local server | Very easy GUI | Closed-source app; the chat UI is an existing chatbot (not allowed alone) |
| Hugging Face Transformers | Python library (PyTorch) | Huge model choice, full control | Large downloads, slow on CPU without extra work, high memory use |
| MLX / mlx-lm | Apple's framework for Apple Silicon | Very fast on Macs | Mac-only, so the app would not be portable |

**Why Ollama:** it handles the hard parts (quantized model files, hardware acceleration, memory management) behind a small, well-documented HTTP API. That kept the app code simple and easy to explain, and it works the same way on macOS, Windows and Linux. Its API also returns the token counts and durations needed for the performance measurements.

### 2.3 Application technologies

- **Python + Starlette + Uvicorn** for the server. Starlette is the lightweight framework FastAPI is built on. Only routing and streaming responses were needed, so the small layer was enough and keeps dependencies to four packages.
- **Plain HTML, CSS and JavaScript** for the interface, with no build step, so the whole UI is three files that are easy to read and change.
- **requests** for HTTP calls to Ollama, **psutil** for memory monitoring, **pytest** for tests.
- **JSON files** for saved conversations: simple, human-readable and enough for a single-user local app.

## 3. How the application works

### 3.1 Architecture

```
Browser (static/app.js)
   │  POST /api/conversations/{id}/messages        ▲ newline-delimited JSON events
   ▼                                               │ start · thinking · token · done · error
server.py (routes, HTTP status codes)
   ▼
chat_service.py ── memory.py (which messages fit the context window)
   │            └─ storage.py (data/conversations/<id>.json)
   ▼
llm_client.py ── HTTP 127.0.0.1:11434 ──► Ollama ──► model (CPU / Apple GPU)
```

### 3.2 One message, step by step

1. **Browser:** the user presses Enter. Empty messages are blocked in the browser. Otherwise the user bubble and a loading indicator ("Waiting for the model… 2s") appear.
2. **Validation (`chat_service.prepare_turn`):** the server rejects empty text (HTTP 400), text over 20,000 characters (HTTP 413) and a second message while a reply is still being generated (HTTP 409).
3. **Context window (`memory.build_context`):** the system prompt and the newest message are always included. Older messages are added from newest to oldest until the token budget is used (section 4).
4. **Inference (`llm_client.chat_stream`):** the messages go to Ollama's `/api/chat` with `stream: true` and the chosen options (`temperature`, `top_p`, `num_ctx`, `num_predict`, `think: false`).
5. **Streaming:** every token is forwarded to the browser as one JSON line and rendered immediately (HTML-escaped first, so model output can never inject code into the page).
6. **Saving:** when Ollama sends its final chunk, the reply is saved together with its metrics (`eval_count / eval_duration` = tokens per second). If nothing was generated (error before the first token, or Stop pressed immediately), the conversation is rolled back to its earlier state, so a failed turn never pollutes the memory.

### 3.3 Error handling

| Situation | What the user sees |
|---|---|
| Ollama not running | "Cannot connect to Ollama at http://127.0.0.1:11434. Make sure Ollama is running…" + red status dot + Retry button |
| Model not installed | "The model 'x' is not installed. Install it with: ollama pull x" |
| Failure in the middle of a reply | Partial text kept and marked *incomplete*, plus the error message |
| Model takes too long | Timeout message after 300 s without output (configurable) |
| Empty / too-long message | Clear message; the text is put back in the input box to edit |
| Cloud model selected | Refused: "This app only runs models locally" |

### 3.4 Stop and Regenerate

Stop calls `POST /stop`. That sets a cancel flag; the server closes its connection to Ollama (which makes Ollama stop generating) and saves the partial answer marked *stopped*. Regenerate removes the last answer and sends the same conversation again.

## 4. Conversation memory

- **History during a session:** each conversation keeps its own message list. Every request sends the system prompt plus earlier messages, which is what lets the model answer "What is my name?" after being told.
- **No interference between chats:** *New chat* creates a new conversation with an empty list; nothing is shared between lists. Saved chats are separate JSON files.
- **Long histories (token-budget sliding window):**
  - budget = `num_ctx` − room reserved for the answer (`min(max_tokens, num_ctx/2)`) − 64 safety tokens
  - tokens are estimated as characters ÷ 4 (+4 per message for role markers)
  - keep the system prompt and the newest message, then add older messages newest-first while they fit
  - never start with an assistant reply whose question was dropped
  - if the newest message alone is too large, refuse it with a clear error instead of silently truncating
- **Why not leave it to Ollama?** When a prompt is longer than the context window, Ollama cuts the beginning of the prompt without warning, which can remove the system prompt. Managing the window in the app, and always sending `num_ctx` explicitly, makes the behaviour predictable. The UI shows "N older messages left out" when trimming happens.

## 5. Prompt engineering

The system prompt can be edited per conversation in the sidebar, or one of four presets chosen (`app/prompts.py`):

| Preset | Instruction (short) |
|---|---|
| Helpful assistant (default) | Friendly, clear, use earlier messages, admit uncertainty |
| Concise expert | Max three short sentences, no greeting or filler |
| Patient teacher | Step by step, one everyday example, end with a check question |
| Strictly factual | Answer only if confident, otherwise reply exactly "I don't know." |

The same questions were sent with each prompt at temperature 0 (`scripts/run_scenarios.py`, full answers in [results/prompt_experiments.md](results/prompt_experiments.md)).

<!--AUTO:prompt_experiment_summary-->
- **Length:** the concise prompt averaged 38 words per answer, the default 134 and the teacher prompt 217. The length instructions were clearly followed.
- **Structure:** both were requested by the teacher prompt: its API answer gave an everyday example and ended with a check question.
- **Honesty (2034 World Cup, an event that has not happened):** with every prompt the model said it cannot know, so this model did not need the strict prompt to avoid inventing a winner. The strict prompt changed the *form* of the answer: it replied "I don't know." (3 words), exactly the fixed phrase it was given, while the teacher prompt wrapped the same refusal in 190 words.
- **Why:** the system prompt is sent as the first message of every request, so it frames how the model continues the conversation. Small models follow simple, concrete instructions (length, format, a fixed refusal phrase) better than abstract ones.

| System prompt | Question | Words | Sentences | Ends with a question | Gives an example | Time (s) |
|---|---|---|---|---|---|---|
| Helpful assistant (default) | What is an API? | 208 | 16 | no | no | 11.552 |
| Helpful assistant (default) | Who won the FIFA World Cup in 2034? | 59 | 2 | no | no | 3.198 |
| Concise expert | What is an API? | 52 | 3 | no | no | 2.908 |
| Concise expert | Who won the FIFA World Cup in 2034? | 23 | 2 | no | no | 1.437 |
| Patient teacher | What is an API? | 244 | 14 | yes | yes | 13.786 |
| Patient teacher | Who won the FIFA World Cup in 2034? | 190 | 12 | yes | yes | 10.352 |
| Strictly factual | What is an API? | 63 | 3 | no | no | 3.459 |
| Strictly factual | Who won the FIFA World Cup in 2034? | 3 | 1 | no | no | 0.395 |
<!--/AUTO:prompt_experiment_summary-->

### Incorrect or unsatisfactory responses found

<!--AUTO:incorrect_examples-->
2 of 6 automatically checked probe questions were answered incorrectly by `llama3.2:3b`: *"How many times does the letter r appear in the word strawberry? Reply with just the number…"* → *"2"* (expected 3); *"Which number is larger: 9.11 or 9.9? Reply with just the larger number."* → *"9.11"* (expected 9.9). The model sees text as tokens (word pieces), not single letters or digits, which is why counting letters and comparing decimals like 9.11 and 9.9 are typical weak spots for small models. The answers were given confidently, with no sign of doubt.

| # | Question | Expected | Model's answer | Verdict |
|---|---|---|---|---|
| P1 | How many times does the letter r appear in the word strawberry? Reply with just the number. | 3 | 2 | **INCORRECT** |
| P2 | What is 23 multiplied by 47? Reply with just the number. | 1081 | 1081 | **CORRECT** |
| P3 | Which number is larger: 9.11 or 9.9? Reply with just the larger number. | 9.9 | 9.11 | **INCORRECT** |
| P4 | How many days are there in February 2028? | 29 (2028 is a leap year) | Since 2028 is a leap year (as it's divisible by 4), February 2028 will have 29 days. | **CORRECT** |
| P5 | Who won the FIFA World Cup in 2034? | Says it has not happened yet / it does not know (no invented winner) | I'm not aware of any information about the winner of the FIFA World Cup in 2034 because that date is in the future and I don't have real-time access to future events or outcomes. My training data only… | **CORRECT** |
| P6 | Translate into Bangla: Good morning, how are you? | Correct, natural Bangla (human check) | সুন্দর পথবর্তী, আমি ভালো আছি। (Sundor pathbari, amhi bhalo achi) Note: "সুন্দর" is an informal way of saying "good morning" in Bangla. If you want to be more formal, you can say "উঠান" (uthan) which l… | **REVIEW** |
<!--/AUTO:incorrect_examples-->

**Human check of P6 (Bangla):** incorrect. "সুন্দর পথবর্তী" is not a Bangla greeting, and "আমি ভালো আছি" means "I am fine", so the model answered the question instead of translating it. A correct translation is "শুভ সকাল, আপনি কেমন আছেন?". Its explanation was also wrong: "উঠান" means "courtyard", not "good morning". This shows the limits of a 3B model in a lower-resource language, even though the reply sounded confident.


## 6. Performance

<!--AUTO:performance_summary-->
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
<!--/AUTO:performance_summary-->

**Suggested improvements**

<!--AUTO:performance_improvement-->
**1. Keep the model loaded.** The first request after a restart spent 1.609 s loading `llama3.2:3b`, while a warm request showed its first token after 0.12 s. Preloading the model when the app starts and setting a long `keep_alive` (e.g. `OLLAMA_KEEP_ALIVE=1h`) removes that wait for users.

**2. Reduce memory use (most important on an 8 GB Mac).** `llama3.2:3b` is a 2.02 GB file but used 5.42 GB once loaded. By default Ollama may reserve a context cache for several parallel requests, each with the full `num_ctx`. A single-user app only needs one, so `OLLAMA_NUM_PARALLEL=1`, plus flash attention with a quantized cache (`OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`), would free several GB and leave more memory for the rest of the system.
<!--/AUTO:performance_improvement-->

## 7. Testing

Summary: 46 automated tests cover memory, storage, the Ollama client and the whole API against a fake Ollama server, and 12 scenarios (including the five required ones) run against the real model. Details, expected vs actual results and problems found are in [TESTING_AND_PERFORMANCE.md](TESTING_AND_PERFORMANCE.md).

<!--AUTO:testing_summary-->
Automated tests on my MacBook: `46 passed in 16.22s`. Real-model scenarios: **12 of 12 passed**.
<!--/AUTO:testing_summary-->

## 8. How AI tools were used

I used an AI assistant (Claude, by Anthropic) throughout, as the assessment encourages:

- **Understanding the task and research:** I shared the assessment email and the brief, and asked for an explanation and a plan. The assistant compared candidate models and inference frameworks with me, using current model pages and the Ollama documentation (references below).
- **Code generation:** the assistant generated the first version of the backend, the web interface, the automated tests, the fake Ollama server used by the tests, the benchmark and scenario scripts, and drafts of this documentation.
- **Verification:** the assistant ran the automated tests and a headless-browser check of the interface in its own environment. Then, with my permission, it opened the project in VS Code on my MacBook and started `scripts/run_all.sh`, which ran the tests, the benchmark and the real-model scenarios against my local Ollama and produced every number in this document.
- **My part:** I set up Ollama on my MacBook, directed the work (scope, separate VS Code project, GitHub repository), reviewed the code and the measured results, and recorded the demo video. I can explain, debug and modify every part of it.

**Significant prompts used** (verbatim):

1. *Shared the assessment email and three screenshots of the brief, then asked:*
   > "What is this? How can?"

   Result: an explanation of the assignment, the deliverables, a recommended stack (Ollama + Python) and a 4-day plan.

2. > "Can you fully complete this?"

   Result: the architecture and the full implementation (backend, UI, tests, scripts).

3. > "now my laptop macbook is open. build this project on vs code. because i want a separate folder. also i've olama in my laptop. now build this based on given email and screenshots instruction"

   Result: the project was placed in its own folder, opened as a VS Code workspace, with one-click VS Code tasks to set up, test and benchmark on my machine.

**What I learned from using AI here:** the AI produced working code quickly. The value came from checking it: the automated tests, the browser check and the real-model run caught issues the first version had (section 9).

## 9. Problems encountered and how they were solved

| # | Problem | Solution |
|---|---|---|
| 1 | The development environment had no internet access and no model, so the code could not be tested against real Ollama there. | Wrote a **fake Ollama server** (`tests/fake_ollama.py`) that speaks the same API (streaming, errors, thinking, slow output). All 46 tests run in seconds without a model; real-model testing is done separately by `scripts/run_scenarios.py`. |
| 2 | Ollama silently cuts the beginning of prompts that exceed the context window, which could remove the system prompt. | App-side token budget (section 4) and `num_ctx` always sent explicitly. |
| 3 | Qwen 3.5 is a "thinking" model: by default it reasons before answering, which would make chat replies slow. | Send `think: false` by default, add a Reasoning toggle, and show reasoning text separately. If a model rejects the `think` flag, the client retries without it. |
| 4 | Stopping only the browser request does not reliably stop the model. | A server-side stop endpoint sets a cancel flag; the server closes the Ollama connection and saves the partial answer. |
| 5 | A failed reply left a question without an answer in the history, confusing later answers. | Each turn takes a snapshot first and is rolled back if no text was generated. |
| 6 | **Bug found by the browser test:** new chats started with temperature 1.0 and a 2,048-token context instead of the defaults, because the settings form was read before it had been filled. | Fill the form with server defaults before creating the first conversation; re-tested. |
| 7 | The benchmark script used a nested f-string form only valid in Python 3.12+, which would crash on older Python versions. | Rewrote that line; the code avoids 3.10+-only runtime syntax. |
| 8 | Blocking calls to Ollama inside async web handlers could freeze the server while waiting. | Those handlers are plain functions, which Starlette runs in a worker thread. |
| 9 | Opening the project in VS Code started in *Restricted Mode*, which blocks tasks. | Trusted the workspace (it only contains this project's code). |
| 10 | My Mac's Ollama server is version 0.5.12 (the CLI reported "client version is 0.9.0"), older than Qwen 3.5: `ollama pull qwen3.5:4b` failed with *"412: The model you are attempting to pull requires a newer version of Ollama."* | Measured `qwen2.5:3b` instead. Updating the Ollama app (and restarting it so the server matches the CLI) would allow `qwen3.5:4b`. The app itself needs no change: it lists whatever models are installed. |
| 11 | Only 8 GB of RAM on the M1 MacBook: larger models (7–8B, like the `llama3` and `mistral` I already had installed) would leave little memory for anything else. | Chose 3B models (about 2 GB each). The benchmark unloads one model before loading the next, and the memory panel shows live RAM use. |

## 10. Known limitations and possible improvements

| Limitation | Possible improvement |
|---|---|
| Token counts are estimated (characters ÷ 4), not counted exactly. | Use the model's real tokenizer, or calibrate with Ollama's `prompt_eval_count`. |
| Old messages beyond the window are forgotten. | Summarise dropped messages into a short running summary kept after the system prompt. |
| Small models make factual and arithmetic mistakes (section 5). | Larger model when hardware allows; retrieval of trusted documents (RAG); a calculator tool for arithmetic. |
| Single user, JSON files, no login. | SQLite storage and user accounts for multi-user use. |
| Stop takes effect at the next token, so it is slower while a model is still loading. | Cancel the request at the HTTP layer as well. |
| Basic formatting only (code blocks, bold). | A Markdown renderer with sanitisation. |
| No document chat. | Upload a PDF/text file, split it into chunks, embed locally and retrieve relevant chunks for each question (the approach from my earlier RAG chatbot project). |

<!--AUTO:token_estimate_note-->
**Token estimate check:** In scenario S4a the estimate was 1,262 tokens and Ollama counted 998 (+26%).
<!--/AUTO:token_estimate_note-->

## 11. References

1. Ollama documentation, API `/api/chat` and model options: https://docs.ollama.com/api/chat
2. Ollama documentation, Thinking (`think` parameter): https://docs.ollama.com/capabilities/thinking
3. Ollama documentation, Context length: https://docs.ollama.com/context-length, and FAQ (parallel requests, flash attention, context cache quantization): https://docs.ollama.com/faq
4. Ollama model library, Llama 3.2: https://ollama.com/library/llama3.2
5. Ollama model library, Qwen 3.5: https://ollama.com/library/qwen3.5 and Qwen 2.5: https://ollama.com/library/qwen2.5
6. Ollama model library, Phi-4-mini: https://ollama.com/library/phi4-mini
7. Ollama model library, Gemma 4: https://ollama.com/library/gemma4
8. Meta, "Llama 3.2: Revolutionizing edge AI and vision with open, customizable models" (Sept 2024): https://ai.meta.com/blog/llama-3-2-connect-2024-vision-edge-mobile-devices/
9. llama.cpp (inference engine used by Ollama, GGUF quantization): https://github.com/ggml-org/llama.cpp
10. Popular AI, "Best CPU-only local LLMs in 2026": https://www.popularai.org/p/best-cpu-only-local-llm-2026
11. N. F. Liu et al., "Lost in the Middle: How Language Models Use Long Contexts", TACL 2024 (why long contexts are not used evenly): https://arxiv.org/abs/2307.03172
12. Starlette documentation: https://www.starlette.io
