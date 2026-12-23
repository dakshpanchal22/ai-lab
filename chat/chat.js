/*
 * Arrax chat: a chat front end for a model we trained ourselves.
 *
 * There is no server here. The weights are downloaded once (a few MB of
 * float16) and every token is produced in this tab by demo.js, the same
 * hand-written inference engine the experiment page uses.
 *
 * The conversation lives in localStorage, so a reload keeps the history.
 */
(function () {
  "use strict";

  const WEIGHTS = "../experiments/003-arrax-chat/results/";
  const MAX_CONTEXT_CHARS = 240; // must stay under the model block_size of 256
  const STORE_KEY = "arrax-chat-v1";

  const el = (id) => document.getElementById(id);
  const listEl = el("messages");
  const inputEl = el("input");
  const sendEl = el("send");
  const stopEl = el("stop");
  const tempEl = el("temp");
  const tempVal = el("tempval");
  const statusEl = el("status");
  const clearEl = el("clear");

  let model = null;
  let busy = false;
  let history = [];
  let stopRequested = false;

  function save() {
    try { localStorage.setItem(STORE_KEY, JSON.stringify(history)); } catch (e) {}
  }
  function load() {
    try {
      const raw = localStorage.getItem(STORE_KEY);
      if (raw) history = JSON.parse(raw) || [];
    } catch (e) { history = []; }
  }

  function bubble(role, text) {
    const wrap = document.createElement("div");
    wrap.className = "msg " + role;
    const who = document.createElement("div");
    who.className = "who";
    who.textContent = role === "user" ? "you" : "arrax chat";
    const body = document.createElement("div");
    body.className = "body";
    body.textContent = text;
    wrap.appendChild(who);
    wrap.appendChild(body);
    listEl.appendChild(wrap);
    listEl.scrollTop = listEl.scrollHeight;
    return body;
  }

  function render() {
    listEl.innerHTML = "";
    if (history.length === 0) {
      const hint = document.createElement("div");
      hint.className = "hint";
      hint.textContent = "Nothing here yet. Type something and Arrax will continue the text.";
      listEl.appendChild(hint);
      return;
    }
    for (const m of history) bubble(m.role, m.text);
  }

  function buildPrompt() {
    let text = "";
    for (const m of history) {
      text += (m.role === "user" ? "\n" : "") + m.text + "\n";
    }
    return text.slice(-MAX_CONTEXT_CHARS);
  }

  async function respond() {
    if (!model || busy) return;
    const prompt = buildPrompt();
    if (!prompt.trim()) return;

    busy = true;
    stopRequested = false;
    sendEl.disabled = true;
    stopEl.hidden = false;
    statusEl.textContent = "generating at temperature " + tempEl.value + "...";

    const body = bubble("model", "");
    let text = "";
    try {
      await Arrax.generate(model, prompt, 220, parseFloat(tempEl.value), (partial) => {
        text = partial;
        body.textContent = text;
        listEl.scrollTop = listEl.scrollHeight;
      }, () => stopRequested);
      history.push({ role: "model", text: text });
      save();
      statusEl.textContent = "done, " + text.length + " characters.";
    } catch (e) {
      body.textContent = "generation failed: " + e;
      statusEl.textContent = "error";
    }
    busy = false;
    stopRequested = false;
    sendEl.disabled = false;
    stopEl.hidden = true;
    inputEl.focus();
  }

  sendEl.addEventListener("click", () => {
    const text = inputEl.value.trim();
    if (!text || busy) return;
    history.push({ role: "user", text: text });
    save();
    render();
    inputEl.value = "";
    inputEl.style.height = "auto";
    respond();
  });

  inputEl.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey) { e.preventDefault(); sendEl.click(); }
  });

  inputEl.addEventListener("input", () => {
    inputEl.style.height = "auto";
    inputEl.style.height = Math.min(inputEl.scrollHeight, 140) + "px";
  });

  tempEl.addEventListener("input", () => { tempVal.textContent = tempEl.value; });
  stopEl.addEventListener("click", () => { stopRequested = true; statusEl.textContent = "stopping..."; });
  clearEl.addEventListener("click", () => {
    if (busy) return;
    history = [];
    save();
    render();
    statusEl.textContent = "cleared.";
  });

  load();
  render();
  statusEl.textContent = "loading weights...";
  Arrax.load(WEIGHTS).then((m) => {
    model = m;
    sendEl.disabled = false;
    statusEl.textContent = "ready. running in your browser, no server involved.";
  }).catch((e) => {
    statusEl.textContent = "could not load the weights: " + e;
  });
})();
