# Performance results

Generated 2026-12-09 10:11 by `scripts/benchmark.py` (Ollama 0.5.12).

## Hardware

| Item | Value |
|---|---|
| Mac model | MacBookPro17,1 |
| Chip / CPU | Apple M1 |
| RAM (GB) | 8.6 |
| CPU cores | 8 |
| Operating system | macOS 26.0.1 |
| Python | 3.11.11 |

## Summary

| Model | Parameters | Quantization | Download size | Memory when loaded | Cold load time | Time to first token (warm) | Generation speed | Prompt processing |
|---|---|---|---|---|---|---|---|---|
| llama3.2:3b | 3.2B | Q4_K_M | 2.02 GB | 5.42 GB | 1.609 s | 0.12 s | **24.2 tokens/s** | 713.16 tokens/s |
| qwen2.5:3b | 3.1B | Q4_K_M | 1.93 GB | 3.71 GB | 2.086 s | 0.12 s | **24.28 tokens/s** | 870.35 tokens/s |

## Response time by prompt (warm, average of runs)

| Model | Prompt | Response time | Output tokens | Tokens/s |
|---|---|---|---|---|
| llama3.2:3b | short | 0.42 s | 9 | 26.13 |
| llama3.2:3b | medium | 5.04 s | 115 | 23.45 |
| llama3.2:3b | long | 14.67 s | 334 | 23.02 |
| qwen2.5:3b | short | 0.42 s | 9 | 26.43 |
| qwen2.5:3b | medium | 4.87 s | 111 | 23.43 |
| qwen2.5:3b | long | 19.76 s | 451 | 22.98 |

## Method

* Prompts: **short**: "What is the capital of Bangladesh? Answer in one sentence."; **medium**: "Explain what a REST API is to a beginner in about 100 words."; **long**: "Write a 250-word overview of how large language models generate text, token by token."
* Options: temperature 0, seed 42, context 4096, max 512 output tokens, reasoning mode off; 2 warm run(s) per prompt.
* *Cold load time* = Ollama `load_duration` on the first request after unloading all models.
* *Generation speed* = `eval_count / eval_duration` reported by Ollama (output tokens only).
* *Prompt processing* = `prompt_eval_count / prompt_eval_duration`.
* *Response time* = wall-clock time measured by the script from request to last token.
* *Memory when loaded* = `size` from Ollama `/api/ps` (weights + context cache).

## Sample outputs (first warm run)

* **llama3.2:3b / short:** The capital of Bangladesh is Dhaka.
* **llama3.2:3b / medium:** A REST (Representational State of Resource) API, or Application Programming Interface, is a way for different software systems to communicate with each other over the internet. It's like a set of rules that says how data can be sent and received between systems. Imagine you're at a restaurant and you want to order food. You would give your order to the waiter, who would take it to the kitchen staf…
* **llama3.2:3b / long:** Large language models (LLMs) generate text through a process called sequential decoding, where they predict one token at a time to create coherent and contextually relevant output. Here's an overview of the step-by-step process: 1. **Input Tokenization**: The input text is broken down into individual tokens, such as words or subwords. 2. **Contextualized Embeddings**: Each token is embedded into a…
* **qwen2.5:3b / short:** The capital of Bangladesh is Dhaka.
* **qwen2.5:3b / medium:** A REST (Representational State Transfer) API is like a set of instructions for how two different computer programs can communicate with each other over the internet. It uses standard HTTP methods (like GET, POST, PUT, DELETE) to send and receive data between a client (like your web browser or app) and a server. Think of it as sending messages using postcards where you write what you want to do on …
* **qwen2.5:3b / long:** Large Language Models (LLMs) like Qwen operate on the principle of processing input text and generating output text through a series of tokenization, encoding, decoding, and fine-tuning processes. Here’s an overview of how LLMs generate text, token by token: 1. **Tokenization**: The first step in this process is to break down the input text into smaller units called tokens. Tokens can be words, su…
