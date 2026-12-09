# Local LLM Chatbot: Research and Technical Documentation

Enyx Digital technical assessment, AI Engineering / Software Engineering Intern. Author: Jonayed Hossain.

## 1. Goal and constraints

Build a working chatbot whose language model runs on the local machine, without cloud inference APIs, that can run offline after setup, handles errors, remembers the conversation and reports its own performance. Hardware used for development and measurement: <!--AUTO:hardware_short-->_Filled automatically from the measured results by `scripts/update_docs.py`._<!--/AUTO:hardware_short-->.

## 2. Research

### 2.1 Lightweight models compared

| Model (Ollama tag) | Parameters | Download size (Ollama, 4-bit) | Context window | Inputs | Notes |
|---|---|---|---|---|---|
| **Llama 3.2 3B** (`llama3.2:3b`) | 3.2 B | 2.0 GB | 128K | text | Meta, Sept 2024. Mature, fast, small; no reasoning mode. Llama 3.2 Community License. |
| **Qwen 3.5 4B** (`qwen3.5:4b`) | 4 B | 3.3–4.0 GB | 256K | text, image | Alibaba, 2026. Stronger reasoning and multilingual ability; has a "thinking" mode that must be switched off for fast chat. |
| Phi-4-mini (`phi4-mini`) | 3.8 B | 2.5 GB | 128K | text | Microsoft, MIT licence. Good at reasoning and code for its size. |
| Gemma 4 E2B (`gemma4:e2b`) | 2 B "effective" | 4.6–7.5 GB | 128K | text, image (audio in the model card) | Google. The download is much larger than "2B" suggests because it includes vision/audio parts. |

**Hardware rule of thumb.** A model needs roughly its download size in RAM, plus memory for the context cache (grows with `num_ctx`), plus the operating system. A 16-bit 3B model would need about 6 GB for the weights alone; 4-bit quantization (Q4_K_M, Ollama's default) cuts that to about 2 GB with a small quality loss. On an 8 GB laptop, models up to about 4B parameters at 4-bit are comfortable; 7–9B models fit but leave little room.

**Expected performance.** Speed falls as parameter count grows, so the 3B model should generate faster than the 4B. Quality should run the other way, with Qwen 3.5 4B better at reasoning and non-English text. Both were measured on my machine (section 6).

**Selection: `llama3.2:3b` as the default model, `qwen3.5:4b` as the second model.**
Reasons for the default:
1. Smallest memory footprint of the candidates (2.0 GB), so it runs on almost any 8 GB laptop, including CPU-only machines.
2. Text-only: no vision encoder is loaded that a text chatbot would never use.
3. No reasoning mode, so the first word of the answer appears quickly and behaviour is predictable.
4. Long 128K context window and a very mature, widely tested Ollama build.

Qwen 3.5 4B stays selectable in the model menu for questions that need better reasoning or Bangla, because its quality advantage is real. Phi-4-mini was a close alternative; Gemma 4 E2B was ruled out by its large download size.
<!--AUTO:selection_confirmed-->
_Filled automatically from the measured results by `scripts/update_docs.py`._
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
_Filled automatically from the measured results by `scripts/update_docs.py`._
<!--/AUTO:prompt_experiment_summary-->

### Incorrect or unsatisfactory responses found

<!--AUTO:incorrect_examples-->
_Filled automatically from the measured results by `scripts/update_docs.py`._
<!--/AUTO:incorrect_examples-->

## 6. Performance

<!--AUTO:performance_summary-->
_Filled automatically from the measured results by `scripts/update_docs.py`._
<!--/AUTO:performance_summary-->

**Suggested improvement**

<!--AUTO:performance_improvement-->
_Filled automatically from the measured results by `scripts/update_docs.py`._
<!--/AUTO:performance_improvement-->

## 7. Testing

Summary: 46 automated tests cover memory, storage, the Ollama client and the whole API against a fake Ollama server, and 12 scenarios (including the five required ones) run against the real model. Details, expected vs actual results and problems found are in [TESTING_AND_PERFORMANCE.md](TESTING_AND_PERFORMANCE.md).

<!--AUTO:testing_summary-->
_Filled automatically from the measured results by `scripts/update_docs.py`._
<!--/AUTO:testing_summary-->

## 8. How AI tools were used

I used an AI assistant (Claude, by Anthropic) throughout, as the assessment encourages:

- **Understanding the task and research:** I shared the assessment email and the brief, and asked for an explanation and a plan. The assistant compared candidate models and inference frameworks with me, using current model pages and the Ollama documentation (references below).
- **Code generation:** the assistant generated the first version of the backend, the web interface, the automated tests, the fake Ollama server used by the tests, the benchmark and scenario scripts, and drafts of this documentation.
- **Verification:** the assistant ran the automated tests and a headless-browser check of the interface in its own environment. I then ran the project in VS Code on my MacBook with my local Ollama (`scripts/run_all.sh`), which produced every number in this document.
- **My part:** I ran and verified the application on my MacBook, reviewed the code and the generated results, made the final decisions on the model and design, and recorded the demo video. I can explain, debug and modify every part of it.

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
| 3 | Qwen 3.5 is a "thinking" model: by default it reasons before answering, which made replies slow. | Send `think: false` by default, add a Reasoning toggle, and show reasoning text separately. If a model rejects the `think` flag, the client retries without it. |
| 4 | Stopping only the browser request does not reliably stop the model. | A server-side stop endpoint sets a cancel flag; the server closes the Ollama connection and saves the partial answer. |
| 5 | A failed reply left a question without an answer in the history, confusing later answers. | Each turn takes a snapshot first and is rolled back if no text was generated. |
| 6 | **Bug found by the browser test:** new chats started with temperature 1.0 and a 2,048-token context instead of the defaults, because the settings form was read before it had been filled. | Fill the form with server defaults before creating the first conversation; re-tested. |
| 7 | The benchmark script used a nested f-string form only valid in Python 3.12+, which would crash on older Python versions. | Rewrote that line; the code avoids 3.10+-only runtime syntax. |
| 8 | Blocking calls to Ollama inside async web handlers could freeze the server while waiting. | Those handlers are plain functions, which Starlette runs in a worker thread. |
| 9 | Opening the project in VS Code started in *Restricted Mode*, which blocks tasks. | Trusted the workspace (it only contains this project's code). |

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
_Filled automatically from the measured results by `scripts/update_docs.py`._
<!--/AUTO:token_estimate_note-->

## 11. References

1. Ollama documentation, API `/api/chat` and model options: https://docs.ollama.com/api/chat
2. Ollama documentation, Thinking (`think` parameter): https://docs.ollama.com/capabilities/thinking
3. Ollama documentation, Context length: https://docs.ollama.com/context-length
4. Ollama model library, Llama 3.2: https://ollama.com/library/llama3.2
5. Ollama model library, Qwen 3.5: https://ollama.com/library/qwen3.5
6. Ollama model library, Phi-4-mini: https://ollama.com/library/phi4-mini
7. Ollama model library, Gemma 4: https://ollama.com/library/gemma4
8. Meta, "Llama 3.2: Revolutionizing edge AI and vision with open, customizable models" (Sept 2024): https://ai.meta.com/blog/llama-3-2-connect-2024-vision-edge-mobile-devices/
9. llama.cpp (inference engine used by Ollama, GGUF quantization): https://github.com/ggml-org/llama.cpp
10. Popular AI, "Best CPU-only local LLMs in 2026": https://www.popularai.org/p/best-cpu-only-local-llm-2026
11. N. F. Liu et al., "Lost in the Middle: How Language Models Use Long Contexts", TACL 2024 (why long contexts are not used evenly): https://arxiv.org/abs/2307.03172
12. Starlette documentation: https://www.starlette.io
