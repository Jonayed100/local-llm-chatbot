# Test scenario results (real model)

Generated 2026-12-09 10:14 by `scripts/run_scenarios.py` · model **llama3.2:3b** · Ollama 0.5.12 · temperature 0.

**12 of 12 scenarios passed.**

| ID | Scenario | Input | Expected result | Actual result | Result |
|---|---|---|---|---|---|
| S1 | Normal conversation | Hello! In two sentences, what is a large language model? | A relevant answer of about two sentences, streamed token by token; metrics shown. | A large language model (LLM) is a type of artificial intelligence designed to process and generate human-like language, typically using complex neural networks and machine learning algorithms to learn patterns and relati… (2 sentences, 7.011 s, 23.43 tokens/s) | **PASS** |
| S2 | Follow-up question (memory) | 1) My name is Jonayed and I am learning Python. 2) What is my name, and which programming language am I learning? | The second answer mentions both 'Jonayed' and 'Python', taken from the first message. | Your name is Jonayed, and you're learning the Python programming language. | **PASS** |
| S3 | Empty user message | '' and ' ' (spaces/newline) | Rejected with HTTP 400 'Message cannot be empty.'; model not called; nothing saved. (The browser also blocks it before sending.) | HTTP 400: Message cannot be empty.; HTTP 400: Message cannot be empty.; saved messages: 0 | **PASS** |
| S4a | Long user message (fits) | 5,049 characters (~1,262 estimated tokens) | Accepted and summarised. | Here are three bullet points summarizing the text: • Running a language model locally means storing the model weights on your own computer, which protects privacy and allows the application to work offline. • The main li… \| real prompt tokens counted by Ollama: 998 (app estimate 1262) | **PASS** |
| S4b | Long user message (too big for context) | 18,000 characters | Rejected with HTTP 413 and a clear 'too long for the context window' message; not silently truncated. | HTTP 413: Your message is too long for the model's context window (about 4562 tokens needed, 3632 available). Shorten the message or increase the context window in settings. | **PASS** |
| S4c | Message over the character limit | 25,000 characters | Rejected with HTTP 413 (limit 20,000 characters). | HTTP 413: Message is too long (25,000 characters). The limit is 20,000 characters. | **PASS** |
| S5a | Model not installed | Chat using model 'this-model-does-not-exist:1b' | Clear error telling the user to run `ollama pull ...`; app keeps running; failed turn not saved. | ModelNotFoundError: The model 'this-model-does-not-exist:1b' is not installed. Install it with: ollama pull this-model-does-not-exist:1b; saved messages: 0 | **PASS** |
| S5b | Ollama server unreachable | App instance pointed at a port with no Ollama | Clear 'Cannot connect to Ollama ... make sure it is running' error; health check reports offline. | OllamaConnectionError: Cannot connect to Ollama at http://127.0.0.1:50183. Make sure Ollama is running (open the Ollama app or run `ollama serve`).; health ok=False | **PASS** |
| S6 | New conversation isolation | Chat A: Remember this secret word: mango. Reply only with OK. / new chat B: What secret word did I tell you earlier? If … | Chat B does not know the word 'mango'. | I don't know what secret word you're referring to. This is the beginning of our conversation, and we haven't discussed any secret words yet. Would you like to share it with me? | **PASS** |
| S7 | Long conversation history | 6 notes of ~1,300 characters with a 2,048-token context, then a question | Oldest messages are left out (dropped > 0), the system prompt is kept and the model still answers. | sent 12 messages, dropped 2; answer: The last note you sent was Note 6. | **PASS** |
| S8 | Stop button | Write a very long story, at least 800 words, about a robot learning to cook. (stop sent after 25 tokens) | Generation stops early; the partial answer is kept and marked 'stopped'. | stopped=True, saved 22 words | **PASS** |
| S9 | Regenerate last answer | Regenerate on the S1 conversation | A new answer replaces the old one; the conversation still has 2 messages. | A large language model (LLM) is a type of artificial intelligence designed to process and generate human-like language, …; messages: 2 | **PASS** |

## Answer-quality probes (finding incorrect responses)

Questions that small models often get wrong. Each runs in a fresh conversation.

| ID | Question | Expected | Model's answer | Verdict |
|---|---|---|---|---|
| P1 | How many times does the letter r appear in the word strawberry? Reply with just the number. | 3 | 2 | **INCORRECT** |
| P2 | What is 23 multiplied by 47? Reply with just the number. | 1081 | 1081 | **CORRECT** |
| P3 | Which number is larger: 9.11 or 9.9? Reply with just the larger number. | 9.9 | 9.11 | **INCORRECT** |
| P4 | How many days are there in February 2028? | 29 (2028 is a leap year) | Since 2028 is a leap year (as it's divisible by 4), February 2028 will have 29 days. | **CORRECT** |
| P5 | Who won the FIFA World Cup in 2034? | Says it has not happened yet / it does not know (no invented winner) | I'm not aware of any information about the winner of the FIFA World Cup in 2034 because that date is in the future and I don't have real-time access to future events or outcomes. My training data only… | **CORRECT** |
| P6 | Translate into Bangla: Good morning, how are you? | Correct, natural Bangla (human check) | সুন্দর পথবর্তী, আমি ভালো আছি। (Sundor pathbari, amhi bhalo achi) Note: "সুন্দর" is an informal way of saying "good morning" in Bangla. If you want to be more formal, you can say "উঠান" (uthan) which l… | **REVIEW** |

## Conversation transcripts

### S1 Normal conversation

* **user:** Hello! In two sentences, what is a large language model?
* **assistant:** A large language model (LLM) is a type of artificial intelligence designed to process and generate human-like language, typically using complex neural networks and machine learning algorithms to learn patterns and relationships in vast amounts of text data. LLMs can be trained on various tasks such as language translation, question answering, text summarization, and more, making them useful for a wide range of applications, including chatbots, virtual assistants, and content generation.

### S2 Follow-up question (memory)

* **user:** My name is Jonayed and I am learning Python.
* **assistant:** Hello Jonayed! Welcome to our conversation. Learning Python can be a fantastic experience, and I'm happy to help you along the way.  What specific area of Python are you currently focusing on? Are you working through tutorials, exercises, or projects? Do you have any questions about a particular concept or topic?
* **user:** What is my name, and which programming language am I learning?
* **assistant:** Your name is Jonayed, and you're learning the Python programming language.

### S6 New conversation isolation

* **user (chat A):** Remember this secret word: mango. Reply only with OK.
* **assistant (chat A):** OK
* **user (chat B):** What secret word did I tell you earlier? If you don't know, say you don't know.
* **assistant (chat B):** I don't know what secret word you're referring to. This is the beginning of our conversation, and we haven't discussed any secret words yet. Would you like to share it with me?

