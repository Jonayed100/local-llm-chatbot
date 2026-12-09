// Local LLM Chat - browser side.
// Talks only to our own server (/api/...), never to Ollama directly.

const $ = (selector) => document.querySelector(selector);

const state = {
  config: null,          // defaults from /api/config
  presets: [],           // system prompt presets
  models: [],            // installed local models
  conversations: [],     // sidebar list
  current: null,         // the open conversation (with messages)
  generating: false,
  abort: null,           // AbortController for the running request
};

// ---------- Small helpers ----------

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  let data = null;
  try { data = await response.json(); } catch (_) { /* empty body */ }
  if (!response.ok) {
    throw new Error((data && data.error) || `Request failed (HTTP ${response.status})`);
  }
  return data;
}

function escapeHtml(text) {
  return text.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}

// Minimal, safe formatting for model output: ```code blocks```, `inline code`, **bold**, # headings.
// Text is HTML-escaped first, so model output can never inject HTML into the page.
function formatText(text) {
  return text.split("```").map((part, index) => {
    if (index % 2 === 1) {
      const newline = part.indexOf("\n");
      const firstLine = newline >= 0 ? part.slice(0, newline).trim() : "";
      const code = newline >= 0 && /^[\w+.-]*$/.test(firstLine) ? part.slice(newline + 1) : part;
      return `<pre><code>${escapeHtml(code.replace(/\n$/, ""))}</code></pre>`;
    }
    return escapeHtml(part)
      .replace(/`([^`\n]+)`/g, "<code>$1</code>")
      .replace(/\*\*([^*\n]+)\*\*/g, "<strong>$1</strong>")
      .replace(/^#{1,6}\s+(.+)$/gm, "<strong>$1</strong>");
  }).join("");
}

function estimateTokens(text) { return Math.ceil(text.length / 4); }

function showNotice(message, kind = "info") {
  $("#notice-text").textContent = message;
  $("#notice").className = `notice ${kind}`;
}
function hideNotice() { $("#notice").classList.add("hidden"); }

function scrollToBottom() {
  const box = $("#messages");
  box.scrollTop = box.scrollHeight;
}

function formatMetrics(m, model) {
  if (!m) return "";
  const parts = [model];
  if (m.response_time_s != null) parts.push(`${m.response_time_s.toFixed(1)} s`);
  if (m.tokens_per_second != null) parts.push(`${m.tokens_per_second} tok/s`);
  else if (m.tokens_per_second_estimated != null) parts.push(`~${m.tokens_per_second_estimated} tok/s`);
  if (m.output_tokens != null) parts.push(`${m.output_tokens} tokens`);
  if (m.time_to_first_token_s != null) parts.push(`first token ${m.time_to_first_token_s.toFixed(2)} s`);
  return parts.filter(Boolean).join(" · ");
}

// ---------- Rendering ----------

function renderConversationList() {
  const list = $("#conversation-list");
  list.innerHTML = "";
  if (!state.conversations.length) {
    list.innerHTML = '<li class="empty-list">No conversations yet</li>';
    return;
  }
  for (const conv of state.conversations) {
    const item = document.createElement("li");
    if (state.current && conv.id === state.current.id) item.classList.add("active");
    item.innerHTML = `<span class="conv-title"></span><button class="icon-btn delete" title="Delete conversation">×</button>`;
    item.querySelector(".conv-title").textContent = conv.title;
    item.addEventListener("click", () => openConversation(conv.id));
    item.querySelector(".delete").addEventListener("click", (event) => {
      event.stopPropagation();
      deleteConversation(conv.id);
    });
    list.appendChild(item);
  }
}

function renderWelcome() {
  const box = $("#messages");
  const model = state.current ? state.current.model : "";
  box.innerHTML = `
    <div class="welcome">
      <h2>Chat with a model running on this computer</h2>
      <p>Model: <strong>${escapeHtml(model)}</strong>. Nothing is sent to the internet.</p>
      <div class="examples">
        <button class="example">Explain what a large language model is in simple words.</button>
        <button class="example">Give me 3 tips for learning Python.</button>
        <button class="example">Write a Python function that reverses a string.</button>
      </div>
    </div>`;
  box.querySelectorAll(".example").forEach((button) =>
    button.addEventListener("click", () => sendMessage(button.textContent)));
}

function createMessageElement(role) {
  const wrapper = document.createElement("div");
  wrapper.className = `message ${role}`;
  wrapper.innerHTML = `<div class="bubble"><div class="content"></div></div><div class="meta"></div>`;
  return wrapper;
}

function renderMessage(message, isLast) {
  const element = createMessageElement(message.role);
  const content = element.querySelector(".content");
  if (message.role === "user") {
    content.textContent = message.content;
  } else {
    if (message.thinking) {
      const details = document.createElement("details");
      details.className = "thinking";
      details.innerHTML = "<summary>Show reasoning</summary><div></div>";
      details.querySelector("div").textContent = message.thinking;
      element.querySelector(".bubble").prepend(details);
    }
    content.innerHTML = formatText(message.content);
    const meta = element.querySelector(".meta");
    meta.innerHTML = `<span>${escapeHtml(formatMetrics(message.metrics, message.model || ""))}</span>`;
    if (message.stopped) meta.insertAdjacentHTML("beforeend", '<span class="tag warn">stopped</span>');
    if (message.incomplete) meta.insertAdjacentHTML("beforeend", '<span class="tag warn">incomplete</span>');
    meta.insertAdjacentHTML("beforeend", '<button class="link-btn copy">Copy</button>');
    meta.querySelector(".copy").addEventListener("click", () => navigator.clipboard.writeText(message.content));
    if (isLast) {
      meta.insertAdjacentHTML("beforeend", '<button class="link-btn regen">Regenerate</button>');
      meta.querySelector(".regen").addEventListener("click", () => sendMessage(null, { regenerate: true }));
    }
  }
  return element;
}

function renderMessages() {
  const box = $("#messages");
  const messages = state.current ? state.current.messages : [];
  if (!messages.length) return renderWelcome();
  box.innerHTML = "";
  messages.forEach((message, index) => box.appendChild(renderMessage(message, index === messages.length - 1)));
  scrollToBottom();
}

function renderHeader() {
  const conv = state.current;
  $("#chat-title").textContent = conv ? conv.title : "New chat";
  $("#model-badge").textContent = conv ? conv.model : "";
}

function renderModelOptions() {
  const select = $("#model-select");
  select.innerHTML = "";
  const names = state.models.map((m) => m.name);
  for (const model of state.models) {
    const option = document.createElement("option");
    option.value = model.name;
    option.textContent = `${model.name} (${model.parameter_size || "?"}, ${model.size_gb} GB)`;
    select.appendChild(option);
  }
  // Keep the conversation's model selectable even if it is not installed.
  if (state.current && !names.includes(state.current.model)) {
    const option = document.createElement("option");
    option.value = state.current.model;
    option.textContent = `${state.current.model} (not installed)`;
    select.appendChild(option);
  }
  if (state.current) select.value = state.current.model;
}

function renderSettings() {
  const s = state.current ? state.current.settings : state.config.generation;
  $("#temperature").value = s.temperature;
  $("#temperature-value").textContent = s.temperature;
  $("#top_p").value = s.top_p;
  $("#top_p-value").textContent = s.top_p;
  $("#max_tokens").value = s.max_tokens;
  $("#num_ctx").value = String(s.num_ctx);
  if ($("#num_ctx").value !== String(s.num_ctx)) {
    $("#num_ctx").insertAdjacentHTML("beforeend", `<option value="${s.num_ctx}">${s.num_ctx}</option>`);
    $("#num_ctx").value = String(s.num_ctx);
  }
  $("#think").checked = !!s.think;
  $("#system-prompt").value = state.current ? state.current.system_prompt : state.config.default_system_prompt;
  const preset = state.presets.find((p) => p.prompt === $("#system-prompt").value);
  $("#preset-select").value = preset ? preset.id : "custom";
  updateTokenCounter();
}

function renderAll() {
  renderHeader();
  renderModelOptions();
  renderSettings();
  renderMessages();
  renderConversationList();
}

// ---------- Loading data ----------

async function refreshModels() {
  try {
    const data = await api("/api/models");
    state.models = data.models;
    if (!state.models.length) {
      showNotice("Ollama is running but no models are installed. Run: ollama pull llama3.2:3b", "warn");
    }
  } catch (error) {
    state.models = [];
    showNotice(error.message, "error");
  }
}

async function refreshConversations() {
  state.conversations = (await api("/api/conversations")).conversations;
  renderConversationList();
}

async function openConversation(id) {
  if (state.generating) return;
  state.current = await api(`/api/conversations/${id}`);
  hideNotice();
  renderAll();
  $("#sidebar").classList.remove("open");
}

function pickDefaultModel() {
  const names = state.models.map((m) => m.name);
  if (state.current && names.includes(state.current.model)) return state.current.model;
  if (names.includes(state.config.default_model)) return state.config.default_model;
  return names[0] || state.config.default_model;
}

async function newConversation() {
  if (state.generating) return;
  const conv = await api("/api/conversations", {
    method: "POST",
    body: JSON.stringify({
      model: pickDefaultModel(),
      system_prompt: $("#system-prompt").value || state.config.default_system_prompt,
      settings: readSettingsForm(),
    }),
  });
  state.current = conv;
  await refreshConversations();
  hideNotice();
  renderAll();
  $("#input").focus();
}

async function deleteConversation(id) {
  if (!confirm("Delete this conversation?")) return;
  await api(`/api/conversations/${id}`, { method: "DELETE" });
  await refreshConversations();
  if (state.current && state.current.id === id) {
    if (state.conversations.length) await openConversation(state.conversations[0].id);
    else await newConversation();
  }
}

async function clearConversation() {
  if (!state.current || state.generating) return;
  if (!confirm("Clear all messages in this conversation?")) return;
  state.current = await api(`/api/conversations/${state.current.id}/clear`, { method: "POST" });
  renderAll();
}

// ---------- Settings ----------

function readSettingsForm() {
  return {
    temperature: parseFloat($("#temperature").value),
    top_p: parseFloat($("#top_p").value),
    max_tokens: parseInt($("#max_tokens").value, 10),
    num_ctx: parseInt($("#num_ctx").value, 10),
    think: $("#think").checked,
  };
}

let saveTimer = null;
function scheduleSettingsSave() {
  $("#temperature-value").textContent = $("#temperature").value;
  $("#top_p-value").textContent = $("#top_p").value;
  clearTimeout(saveTimer);
  saveTimer = setTimeout(saveSettings, 400);
}

async function saveSettings(extra = {}) {
  if (!state.current) return;
  const status = $("#settings-status");
  try {
    state.current = await api(`/api/conversations/${state.current.id}`, {
      method: "PATCH",
      body: JSON.stringify({ settings: readSettingsForm(), ...extra }),
    });
    status.className = "hint";
    status.textContent = "Saved";
    setTimeout(() => { status.textContent = ""; }, 1500);
    renderHeader();
    updateTokenCounter();
  } catch (error) {
    status.className = "hint error";
    status.textContent = error.message;
  }
}

async function applySystemPrompt() {
  if (!state.current) return;
  const status = $("#prompt-status");
  try {
    state.current = await api(`/api/conversations/${state.current.id}`, {
      method: "PATCH",
      body: JSON.stringify({ system_prompt: $("#system-prompt").value }),
    });
    status.className = "hint";
    status.textContent = "System prompt applied to this chat";
    setTimeout(() => { status.textContent = ""; }, 2000);
  } catch (error) {
    status.className = "hint error";
    status.textContent = error.message;
  }
}

function renderPresetOptions() {
  const select = $("#preset-select");
  select.innerHTML = state.presets.map((p) => `<option value="${p.id}">${escapeHtml(p.name)}</option>`).join("")
    + '<option value="custom">Custom</option>';
}

function updateTokenCounter() {
  const text = $("#input").value;
  const counter = $("#token-counter");
  if (!text) { counter.textContent = ""; return; }
  const s = state.current ? state.current.settings : state.config.generation;
  // Same budget rule as the server (app/memory.py).
  const budget = s.num_ctx - Math.min(s.max_tokens, Math.floor(s.num_ctx / 2)) - 64;
  const tokens = estimateTokens(text);
  counter.textContent = `~${tokens.toLocaleString()} tokens (limit ~${budget.toLocaleString()})`;
  counter.className = tokens > budget ? "hint over" : "hint";
}

// ---------- Sending and streaming ----------

function setGenerating(on) {
  state.generating = on;
  const button = $("#send-btn");
  button.textContent = on ? "Stop" : "Send";
  button.classList.toggle("btn-danger", on);
  button.classList.toggle("btn-primary", !on);
  $("#clear-chat").disabled = on;
  $("#new-chat").disabled = on;
}

function createPendingBubble() {
  const element = createMessageElement("assistant");
  element.querySelector(".content").innerHTML =
    '<div class="loader"><span class="typing"><span></span><span></span><span></span></span><span class="status">Sending…</span></div>';
  $("#messages").appendChild(element);
  scrollToBottom();
  return element;
}

async function sendMessage(text, { regenerate = false } = {}) {
  if (state.generating || !state.current) return;
  if (!regenerate && (!text || !text.trim())) {
    showNotice("Please type a message first.", "warn");
    return;
  }
  hideNotice();
  const box = $("#messages");
  if (box.querySelector(".welcome")) box.innerHTML = "";

  if (regenerate) {
    const last = box.lastElementChild;
    if (last && last.classList.contains("assistant")) last.remove();
  } else {
    const userElement = createMessageElement("user");
    userElement.querySelector(".content").textContent = text.trim();
    box.appendChild(userElement);
    $("#input").value = "";
    autoGrow();
    updateTokenCounter();
  }

  const pending = createPendingBubble();
  setGenerating(true);
  state.abort = new AbortController();
  let result = { error: null, done: null };

  try {
    const response = await fetch(`/api/conversations/${state.current.id}/messages`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(regenerate ? { regenerate: true } : { content: text }),
      signal: state.abort.signal,
    });
    if (!response.ok) {
      // Request rejected before generation (empty, too long, busy...).
      const data = await response.json().catch(() => ({}));
      result.error = { message: data.error || `HTTP ${response.status}`, rejected: true };
    } else {
      result = await readStream(response, pending);
    }
  } catch (error) {
    result.error = error.name === "AbortError"
      ? { message: "Stopped." }
      : { message: "Cannot reach the chatbot server. Is it still running?" };
  }

  setGenerating(false);
  state.abort = null;

  // Reload from the server so the screen matches exactly what was saved.
  try {
    state.current = await api(`/api/conversations/${state.current.id}`);
    await refreshConversations();
  } catch (_) { /* keep what we have */ }
  renderHeader();
  renderMessages();

  if (result.done && result.done.notice) showNotice(result.done.notice, "warn");
  if (result.error && !(result.done && result.done.message)) {
    showErrorBubble(result.error.message, text, regenerate);
    if (result.error.rejected && text) {
      $("#input").value = text;   // give the text back so it can be edited
      autoGrow();
      updateTokenCounter();
    }
  } else if (result.error) {
    showNotice(result.error.message, "error");
  }
}

// Read the newline-delimited JSON events coming from the server.
async function readStream(response, pending) {
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  const content = pending.querySelector(".content");
  const status = pending.querySelector(".status");
  const startedAt = performance.now();
  let buffer = "";
  let text = "";
  let thinking = "";
  let thinkingBox = null;
  let renderQueued = false;
  const result = { error: null, done: null };

  const timer = setInterval(() => {
    if (status && !text) {
      const seconds = ((performance.now() - startedAt) / 1000).toFixed(0);
      status.textContent = `${thinking ? "Reasoning" : "Waiting for the model"}… ${seconds}s`;
    }
  }, 500);

  const render = () => {
    renderQueued = false;
    content.innerHTML = formatText(text);
    scrollToBottom();
  };

  const handle = (event) => {
    if (event.type === "start") {
      status.textContent = "Waiting for the model…";
      if (event.dropped_messages > 0) {
        pending.querySelector(".bubble").insertAdjacentHTML("afterbegin",
          `<div class="context-note">${event.dropped_messages} older message(s) left out to fit the context window.</div>`);
      }
    } else if (event.type === "thinking") {
      thinking += event.content;
      if (!thinkingBox) {
        thinkingBox = document.createElement("details");
        thinkingBox.className = "thinking";
        thinkingBox.open = true;
        thinkingBox.innerHTML = "<summary>Reasoning</summary><div></div>";
        pending.querySelector(".bubble").prepend(thinkingBox);
      }
      thinkingBox.querySelector("div").textContent = thinking;
    } else if (event.type === "token") {
      text += event.content;
      if (!renderQueued) { renderQueued = true; requestAnimationFrame(render); }
    } else if (event.type === "error") {
      result.error = { message: event.message };
    } else if (event.type === "done") {
      result.done = event;
    }
  };

  try {
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      let newline;
      while ((newline = buffer.indexOf("\n")) >= 0) {
        const line = buffer.slice(0, newline).trim();
        buffer = buffer.slice(newline + 1);
        if (line) handle(JSON.parse(line));
      }
    }
  } finally {
    clearInterval(timer);
  }
  return result;
}

function showErrorBubble(message, text, regenerate) {
  const element = createMessageElement("error");
  element.querySelector(".content").textContent = message;
  const meta = element.querySelector(".meta");
  meta.innerHTML = '<button class="link-btn retry">Retry</button>';
  meta.querySelector(".retry").addEventListener("click", () => {
    element.remove();
    if (regenerate) sendMessage(null, { regenerate: true });
    else if (text) {
      $("#input").value = "";
      sendMessage(text);
    }
  });
  $("#messages").appendChild(element);
  scrollToBottom();
}

async function stopGeneration() {
  if (!state.generating || !state.current) return;
  try {
    // Ask the server to stop: it closes the connection to Ollama and saves the partial answer.
    await api(`/api/conversations/${state.current.id}/stop`, { method: "POST" });
  } catch (_) { /* fall through to abort */ }
  // Safety net: if the stream has not finished after 5 seconds, drop it.
  const controller = state.abort;
  setTimeout(() => { if (controller && state.abort === controller) controller.abort(); }, 5000);
}

// ---------- Status polling ----------

async function checkHealth() {
  try {
    const health = await api("/api/health");
    $("#health-dot").className = `dot ${health.ok ? "ok" : "bad"}`;
    $("#health-text").textContent = health.ok ? `Ollama ${health.version}` : "Ollama offline";
    $("#health").title = health.ok ? `Connected to ${health.url}` : health.error;
  } catch (_) {
    $("#health-dot").className = "dot bad";
    $("#health-text").textContent = "Server offline";
  }
}

async function refreshMemory() {
  try {
    const m = await api("/api/system");
    $("#ram-bar").style.width = `${m.system_percent}%`;
    $("#ram-bar").classList.toggle("high", m.system_percent > 85);
    $("#ram-text").textContent = `System RAM: ${m.system_used_gb} / ${m.system_total_gb} GB (${m.system_percent}%)`;
    $("#model-mem-text").textContent = m.loaded_models.length
      ? "Loaded: " + m.loaded_models.map((x) => `${x.name} ${x.size_gb} GB`).join(", ")
      : (m.ollama_reachable === false ? "Ollama not reachable" : "No model loaded yet");
    $("#app-mem-text").textContent = `This app: ${m.app_rss_mb} MB`;
  } catch (_) { /* ignore */ }
}

// ---------- Events ----------

function autoGrow() {
  const input = $("#input");
  input.style.height = "auto";
  input.style.height = `${Math.min(input.scrollHeight, 220)}px`;
}

function bindEvents() {
  $("#composer").addEventListener("submit", (event) => {
    event.preventDefault();
    if (state.generating) stopGeneration();
    else sendMessage($("#input").value);
  });
  $("#input").addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!state.generating) sendMessage($("#input").value);
    }
    if (event.key === "Escape") stopGeneration();
  });
  $("#input").addEventListener("input", () => { autoGrow(); updateTokenCounter(); });
  $("#new-chat").addEventListener("click", newConversation);
  $("#clear-chat").addEventListener("click", clearConversation);
  $("#notice-close").addEventListener("click", hideNotice);
  $("#menu-btn").addEventListener("click", () => $("#sidebar").classList.toggle("open"));

  ["#temperature", "#top_p", "#max_tokens", "#num_ctx", "#think"].forEach((id) =>
    $(id).addEventListener("input", scheduleSettingsSave));
  $("#model-select").addEventListener("change", () => saveSettings({ model: $("#model-select").value }));
  $("#preset-select").addEventListener("change", () => {
    const preset = state.presets.find((p) => p.id === $("#preset-select").value);
    if (preset) {
      $("#system-prompt").value = preset.prompt;
      applySystemPrompt();
    }
  });
  $("#apply-prompt").addEventListener("click", applySystemPrompt);
}

// ---------- Start ----------

async function init() {
  bindEvents();
  try {
    state.config = await api("/api/config");
    state.presets = (await api("/api/prompts")).presets;
    renderPresetOptions();
    renderSettings();          // fill the form with server defaults before any chat is created
    await refreshModels();
    await refreshConversations();
    if (state.conversations.length) await openConversation(state.conversations[0].id);
    else await newConversation();
  } catch (error) {
    showNotice(`Could not start: ${error.message}`, "error");
  }
  checkHealth();
  refreshMemory();
  setInterval(checkHealth, 10000);
  setInterval(refreshMemory, 5000);
}

init();
