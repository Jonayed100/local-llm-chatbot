# Local LLM Chatbot

A chat application powered by a large language model that runs **entirely on your own computer** through [Ollama](https://ollama.com). No cloud AI API is used: after the one-time model download, the app works offline.

Built for the Enyx Digital AI Engineering / Software Engineering Intern technical assessment.

## Features

**Required**

- Send messages and receive AI-generated replies
- Conversation history, **New chat** and **Clear chat**
- Loading indicator ("Waiting for the model… 3s") while the model works
- Local inference only (Ollama on `127.0.0.1`); cloud models are filtered out and refused
- Clear errors for "Ollama not running", "model not installed", failures in the middle of a reply, empty and over-long messages
- Conversation memory: the model sees earlier messages, so follow-up questions work
- Long histories are trimmed with a token-budget sliding window (the system prompt is never lost)
- Customizable system prompt with 4 presets
- Per-reply performance numbers: response time, time to first token, tokens per second, token count

**Optional (also implemented)**

- Streaming replies (token by token)
- Conversations saved to disk and restored after restart
- Multiple local models (switch per conversation)
- Configurable temperature, top-p, max answer length and context window
- Stop and Regenerate
- Memory monitor (system RAM, model memory, app memory)
- Reasoning-mode toggle for models that support "thinking" (e.g. Qwen 3.5)

## Requirements

| | |
|---|---|
| OS | macOS, Linux or Windows |
| RAM | 8 GB recommended (the default model needs about 3 GB) |
| Python | 3.9 or newer (3.10+ recommended) |
| Ollama | 0.5 or newer from <https://ollama.com/download> (Qwen 3.5 needs a recent version) |
| Disk | 2 GB for `llama3.2:3b` (+ 1.9 GB for the optional `qwen2.5:3b`) |

No GPU or paid service is needed. On Apple Silicon Macs, Ollama uses the built-in GPU automatically.

## Installation

```bash
# 1. Install Ollama from https://ollama.com/download and start it (open the app, or run: ollama serve)

# 2. Download the model(s) - internet is needed only for this step
ollama pull llama3.2:3b
ollama pull qwen2.5:3b          # optional second model

# 3. Get the code and install the Python packages
git clone <this-repository-url> local-llm-chatbot
cd local-llm-chatbot
python3 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## Running

```bash
python -m app
```

Open <http://127.0.0.1:8000> in a browser. The status dot in the top-left corner turns green when Ollama is reachable.

To confirm offline operation, turn off Wi-Fi after the models are downloaded: the app keeps working.

**VS Code:** open `local-llm-chatbot.code-workspace`, then use **Terminal → Run Task…**. Task `0. Run everything` sets up the project and produces all test and performance results; task `5. Start the chatbot` runs the app.

### Configuration (optional)

Settings can be changed with environment variables, e.g. `DEFAULT_MODEL=qwen2.5:3b python -m app`.

| Variable | Default | Meaning |
|---|---|---|
| `OLLAMA_URL` | `http://127.0.0.1:11434` | Address of the local Ollama server |
| `DEFAULT_MODEL` | `llama3.2:3b` | Model used for new chats |
| `DEFAULT_NUM_CTX` | `4096` | Context window in tokens |
| `DEFAULT_MAX_TOKENS` | `1024` | Maximum tokens per answer |
| `DEFAULT_TEMPERATURE` | `0.7` | Sampling temperature |
| `MAX_MESSAGE_CHARS` | `20000` | Largest accepted user message |
| `OLLAMA_READ_TIMEOUT` | `300` | Seconds to wait for the next piece of a reply |
| `PORT` | `8000` | Web server port |
| `DATA_DIR` | `data/conversations` | Where chats are saved |

## Testing

```bash
python -m pytest -v                 # 46 automated tests, no model needed (uses a fake Ollama server)
python scripts/run_scenarios.py     # test scenarios against the real model -> docs/results/scenarios.md
python scripts/benchmark.py         # performance measurement           -> docs/results/benchmark.md
bash scripts/run_all.sh             # all of the above, plus setup
```

Results and explanations: [docs/TESTING_AND_PERFORMANCE.md](docs/TESTING_AND_PERFORMANCE.md).

## How it works

```
Browser (static/)  --HTTP/JSON-->  Web server (app/server.py)
                   <--streamed--         |
                                         v
                                  ChatService (app/chat_service.py)
                                   1. validate message
                                   2. build context window (app/memory.py)
                                   3. stream reply  --->  OllamaClient (app/llm_client.py)
                                   4. save + metrics            |  HTTP 127.0.0.1:11434
                                         |                      v
                          JSON files (app/storage.py)     Ollama -> local model (CPU / Apple GPU)
```

1. The browser sends the message to the app's own server; it never talks to Ollama directly.
2. The server validates it, adds it to the conversation and decides which earlier messages fit into the model's context window.
3. The system prompt and the selected messages are sent to Ollama's `/api/chat` endpoint with streaming on.
4. Each token is forwarded to the browser as a line of JSON and shown immediately.
5. When the reply finishes, it is saved with its metrics (tokens per second etc.).

Full explanation: [docs/TECHNICAL_DOCUMENTATION.md](docs/TECHNICAL_DOCUMENTATION.md).

## Project structure

```
local-llm-chatbot/
├── app/
│   ├── __main__.py        start the server (python -m app)
│   ├── server.py          HTTP API routes
│   ├── chat_service.py    one chat turn: validate, build context, stream, save
│   ├── memory.py          context window / conversation memory strategy
│   ├── llm_client.py      Ollama client and error handling
│   ├── storage.py         conversations saved as JSON files
│   ├── prompts.py         system prompt presets
│   ├── metrics.py         speed and memory measurements
│   ├── config.py          settings and limits
│   └── runner.py          run the app in a background thread (tests/scripts)
├── static/                chat page (HTML, CSS, JavaScript)
├── tests/                 pytest suite + fake Ollama server
├── scripts/               benchmark, real-model scenarios, run_all.sh
├── docs/                  technical documentation, testing and performance results
└── .vscode/tasks.json     one-click VS Code tasks
```

## Troubleshooting

| Problem | Fix |
|---|---|
| "Cannot connect to Ollama" | Open the Ollama app or run `ollama serve`, then reload the page. |
| "The model '…' is not installed" | Run `ollama pull <model>` or choose another model in the sidebar. |
| First answer is slow | The model is being loaded into memory (a few seconds). Later answers are faster. |
| Port 8000 already in use | `PORT=8001 python -m app` |
| `pip install` fails | Check `python3 --version` (3.9+ needed) and that the virtual environment is active. |

## Model licences

Models are downloaded by Ollama and are covered by their own licences. Llama 3.2 is under the Llama 3.2 Community License ("Built with Llama").
