(() => {
  "use strict";

  if (window.__nodInitialized) return;
  window.__nodInitialized = true;

  const $ = (selector) => document.querySelector(selector);
  const elements = {
    body: document.body,
    shell: $("#shell"),
    fileInput: $("#file-input"),
    dropZone: $("#drop-zone"),
    documentList: $("#document-list"),
    documentSummary: $("#document-summary"),
    clearDocuments: $("#clear-documents"),
    headerStatus: $("#header-status"),
    headerStatusText: $("#header-status-text"),
    chatFeed: $("#chat-feed"),
    welcomeCard: $("#welcome-card"),
    chatForm: $("#chat-form"),
    messageInput: $("#message-input"),
    sendButton: $("#send-button"),
    attachButton: $("#attach-button"),
    themeToggle: $("#theme-toggle"),
    settingsButton: $("#settings-button"),
    settingsDialog: $("#settings-dialog"),
    settingsForm: $("#settings-form"),
    downloadChat: $("#download-chat"),
    clearChat: $("#clear-chat"),
    mobileMenu: $("#mobile-menu"),
    closeSidebar: $("#close-sidebar"),
    backdrop: $("#backdrop"),
    toastStack: $("#toast-stack"),
  };

  const defaults = { temperature: 0.1, topK: 4, chunkSize: 900, chunkOverlap: 160 };
  const state = {
    documents: [],
    messages: [],
    sending: false,
    uploading: false,
    settings: { ...defaults, ...readStorage("nod-settings", {}) },
  };
  const maxUploadBytes = 25 * 1024 * 1024;
  const welcomeTemplate = elements.welcomeCard.outerHTML;
  const settingFields = [
    ["temperature", "temperature", "temperature-value"], ["topK", "top-k", "top-k-value"],
    ["chunkSize", "chunk-size", "chunk-size-value"], ["chunkOverlap", "chunk-overlap", "chunk-overlap-value"],
  ];

  function readStorage(key, fallback) {
    try { return JSON.parse(localStorage.getItem(key)) ?? fallback; } catch { return fallback; }
  }

  function saveStorage(key, value) {
    localStorage.setItem(key, JSON.stringify(value));
  }

  function escapeHtml(value) {
    return String(value).replace(/[&<>'"]/g, (character) => ({
      "&": "&amp;", "<": "&lt;", ">": "&gt;", "'": "&#39;", '"': "&quot;",
    }[character]));
  }

  function highlightCode(value) {
    return escapeHtml(value)
      .replace(/\b(const|let|var|function|return|class|def|import|from|if|else|for|while|true|false|None|async|await)\b/g, '<span class="code-keyword">$1</span>')
      .replace(/(&quot;.*?&quot;|&#39;.*?&#39;)/g, '<span class="code-string">$1</span>');
  }

  function renderMarkdown(value) {
    const codeBlocks = [];
    let content = String(value).replace(/```([\w+-]*)\n?([\s\S]*?)```/g, (_match, language, code) => {
      const token = `%%CODEBLOCK${codeBlocks.length}%%`;
      codeBlocks.push(`<pre><code class="language-${escapeHtml(language || "text")}">${highlightCode(code.trim())}</code></pre>`);
      return token;
    });
    content = escapeHtml(content)
      .replace(/^### (.*)$/gm, "<h4>$1</h4>")
      .replace(/^## (.*)$/gm, "<h3>$1</h3>")
      .replace(/^# (.*)$/gm, "<h2>$1</h2>")
      .replace(/\*\*(.*?)\*\*/g, "<strong>$1</strong>")
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/^[-*] (.*)$/gm, "<li>$1</li>")
      .replace(/((?:<li>.*<\/li>\n?)+)/g, "<ul>$1</ul>")
      .replace(/\n{2,}/g, "</p><p>")
      .replace(/\n/g, "<br>");
    content = `<p>${content}</p>`;
    content = content.replace(/<p>\s*(<h[234]>)/g, "$1").replace(/(<\/h[234]>)\s*<\/p>/g, "$1");
    codeBlocks.forEach((block, index) => { content = content.replace(`%%CODEBLOCK${index}%%`, block); });
    return content;
  }

  function formatSize(bytes) {
    if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function showToast(message, kind = "success") {
    const toast = document.createElement("div");
    toast.className = `toast ${kind === "error" ? "error" : ""}`;
    toast.textContent = message;
    elements.toastStack.append(toast);
    window.setTimeout(() => { toast.style.opacity = "0"; window.setTimeout(() => toast.remove(), 250); }, 4200);
  }

  function updateStatus() {
    const count = state.documents.length;
    const chunks = state.documents.reduce((total, document) => total + (document.chunks || 0), 0);
    elements.documentSummary.textContent = count ? `${count} file${count === 1 ? "" : "s"} · ${chunks} passages` : "No documents yet";
    elements.headerStatusText.textContent = count ? `${count} document${count === 1 ? "" : "s"} ready` : "Waiting for documents";
    elements.headerStatus.classList.toggle("ready", count > 0);
    elements.documentList.parentElement.classList.toggle("has-documents", count > 0);
    elements.clearDocuments.disabled = !count;
  }

  function renderDocuments() {
    elements.documentList.innerHTML = "";
    if (!state.documents.length) {
      elements.documentList.innerHTML = '<div class="empty-documents">Your uploaded PDFs will appear here. Nod keeps each answer tied to these files.</div>';
      updateStatus();
      return;
    }
    state.documents.forEach((document) => {
      const card = document.createElement("article");
      card.className = "document-card";
      card.innerHTML = `
        <div class="pdf-badge">PDF</div>
        <div><p class="document-name" title="${escapeHtml(document.filename)}">${escapeHtml(document.filename)}</p>
        <span class="document-meta">${document.pages} pg · ${document.chunks} chunks · ${formatSize(document.size_bytes)}</span></div>
        <button class="remove-document" title="Remove ${escapeHtml(document.filename)}" aria-label="Remove ${escapeHtml(document.filename)}">×</button>`;
      card.querySelector("button").addEventListener("click", () => removeDocument(document.id, document.filename));
      elements.documentList.append(card);
    });
    updateStatus();
  }

  async function fetchDocuments() {
    const response = await fetch("/documents");
    if (!response.ok) throw new Error("Could not load documents.");
    const payload = await response.json();
    state.documents = payload.documents || [];
    renderDocuments();
  }

  async function uploadFiles(fileList) {
    if (state.uploading) return;
    const selectedFiles = Array.from(fileList || []);
    const files = selectedFiles.filter((file) => file.name.toLowerCase().endsWith(".pdf"));
    if (!files.length) { showToast("Choose one or more PDF files.", "error"); return; }
    const invalid = selectedFiles.length - files.length;
    if (invalid) showToast("Only PDF files were selected for upload.", "error");
    const oversized = files.filter((file) => file.size > maxUploadBytes);
    if (oversized.length) {
      showToast(`Each PDF must be smaller than ${maxUploadBytes / 1024 / 1024} MB.`, "error");
    }
    const uploadableFiles = files.filter((file) => file.size <= maxUploadBytes);
    if (!uploadableFiles.length) return;
    const data = new FormData();
    // The backend expects repeated multipart fields named exactly "files".
    // Do not set Content-Type: the browser supplies the required boundary.
    uploadableFiles.forEach((file) => data.append("files", file, file.name));
    data.append("chunk_size", state.settings.chunkSize);
    data.append("chunk_overlap", Math.min(state.settings.chunkOverlap, state.settings.chunkSize - 1));
    state.uploading = true;
    elements.dropZone.classList.add("dragging");
    elements.fileInput.disabled = true;
    let payload;
    try {
      const response = await fetch("/upload", {
        method: "POST",
        body: data,
        headers: { Accept: "application/json" },
      });
      const isJson = response.headers.get("content-type")?.includes("application/json");
      payload = isJson ? await response.json() : { detail: await response.text() };
      if (!response.ok) {
        const details = typeof payload.detail === "object"
          ? payload.detail.results?.map((item) => item.message).filter(Boolean).join(" ")
          : payload.detail;
        throw new Error(details || `Upload failed (${response.status}). Please try again.`);
      }
    } catch (error) {
      const message = error.name === "TypeError"
        ? "Upload service is unavailable. Start Nod and try again."
        : error.message || "Upload failed. Please try again.";
      showToast(message, "error");
      return;
    } finally {
      state.uploading = false;
      elements.dropZone.classList.remove("dragging");
      elements.fileInput.disabled = false;
      elements.fileInput.value = "";
    }

    const results = Array.isArray(payload?.results) ? payload.results : [];
    const added = results.filter((item) => item.status === "added");
    const duplicates = results.filter((item) => item.status === "duplicate");
    const failures = results.filter((item) => item.status === "error");
    if (added.length) {
      showToast(`${added.length} PDF${added.length === 1 ? "" : "s"} added to your knowledge base.`);
    }
    duplicates.forEach((item) => showToast(`${item.filename} is already uploaded.`));
    failures.forEach((item) => showToast(item.message || `Could not process ${item.filename}.`, "error"));
    if (!results.length) {
      console.error("Upload succeeded without a results payload.", payload);
      showToast("Upload completed.");
      return;
    }
    if (Array.isArray(payload.documents)) {
      state.documents = payload.documents;
      try {
        renderDocuments();
      } catch (error) {
        console.error("Upload succeeded but document rendering failed.", error);
      }
    }
  }

  async function removeDocument(id, name) {
    if (!window.confirm(`Remove “${name}” and rebuild the knowledge base?`)) return;
    try {
      const response = await fetch(`/documents/${encodeURIComponent(id)}`, { method: "DELETE" });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || "Could not remove document.");
      state.documents = payload.documents || [];
      renderDocuments();
      showToast("Document removed and index rebuilt.");
    } catch (error) { showToast(error.message, "error"); }
  }

  function addMessage(role, text, citations = [], timing = null, temporary = false) {
    elements.welcomeCard?.remove();
    const row = document.createElement("article");
    row.className = `message-row ${role}${temporary ? " temporary" : ""}`;
    const displayName = role === "assistant" ? "Nod" : "You";
    const avatar = role === "assistant" ? "N" : "Y";
    const citationsMarkup = citations.length ? `<div class="citation-list">${citations.map((citation) => `<span class="citation">${escapeHtml(citation.filename)} · p. ${citation.page}</span>`).join("")}</div>` : "";
    const timingMarkup = timing ? `<div class="timing">search ${timing.search_ms}ms · response ${timing.response_ms}ms</div>` : "";
    const bubble = temporary ? '<div class="message-bubble typing-bubble"><span></span><span></span><span></span></div>' : `<div class="message-bubble">${renderMarkdown(text)}${citationsMarkup}${timingMarkup}</div>`;
    row.innerHTML = `<div class="avatar">${avatar}</div><div class="message-content"><div class="message-meta"><span>${displayName}</span><span>${new Date().toLocaleTimeString([], { hour: "2-digit", minute: "2-digit" })}</span></div>${bubble}</div>`;
    elements.chatFeed.append(row);
    elements.chatFeed.scrollTop = elements.chatFeed.scrollHeight;
    if (!temporary) state.messages.push({ role, text, citations, timestamp: new Date().toISOString() });
    return row;
  }

  function autoResize() {
    elements.messageInput.style.height = "auto";
    elements.messageInput.style.height = `${Math.min(elements.messageInput.scrollHeight, 130)}px`;
  }

  async function sendMessage(event) {
    event.preventDefault();
    const message = elements.messageInput.value.trim();
    if (!message || state.sending) return;
    if (!state.documents.length) { showToast("Upload a PDF before asking Nod a question.", "error"); return; }
    state.sending = true;
    elements.sendButton.disabled = true;
    addMessage("user", message);
    elements.messageInput.value = "";
    autoResize();
    const typing = addMessage("assistant", "", [], null, true);
    try {
      const response = await fetch("/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message, temperature: state.settings.temperature, top_k: state.settings.topK }),
      });
      const payload = await response.json();
      if (!response.ok) throw new Error(payload.detail || "Nod could not answer right now.");
      typing.remove();
      addMessage("assistant", payload.answer, payload.citations || [], { search_ms: payload.search_ms, response_ms: payload.response_ms });
    } catch (error) {
      typing.remove();
      addMessage("assistant", "I couldn't generate a response right now. Please check the API configuration and try again.");
      showToast(error.message, "error");
    } finally {
      state.sending = false;
      elements.sendButton.disabled = false;
      elements.messageInput.focus();
    }
  }

  function setRangeProgress(input) {
    const progress = ((Number(input.value) - Number(input.min)) / (Number(input.max) - Number(input.min))) * 100;
    input.style.setProperty("--range-progress", `${progress}%`);
  }

  function configureSettings() {
    settingFields.forEach(([key, inputId, outputId]) => {
      const input = document.getElementById(inputId);
      input.addEventListener("input", () => { document.getElementById(outputId).textContent = input.value; setRangeProgress(input); });
    });
    syncSettingsInputs();
    elements.settingsForm.addEventListener("submit", (event) => {
      if (event.submitter?.id !== "save-settings") return;
      state.settings = {
        temperature: Number($("#temperature").value), topK: Number($("#top-k").value),
        chunkSize: Number($("#chunk-size").value), chunkOverlap: Number($("#chunk-overlap").value),
      };
      if (state.settings.chunkOverlap >= state.settings.chunkSize) state.settings.chunkOverlap = state.settings.chunkSize - 1;
      saveStorage("nod-settings", state.settings);
      showToast("Settings saved. Chunk settings apply to future uploads.");
    });
  }

  function syncSettingsInputs() {
    settingFields.forEach(([key, inputId, outputId]) => {
      const input = document.getElementById(inputId);
      input.value = state.settings[key];
      document.getElementById(outputId).textContent = state.settings[key];
      setRangeProgress(input);
    });
  }

  function initializeTheme() {
    const theme = localStorage.getItem("nod-theme") || (window.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    elements.body.classList.toggle("dark", theme === "dark");
    elements.themeToggle.addEventListener("click", () => {
      const next = elements.body.classList.toggle("dark") ? "dark" : "light";
      localStorage.setItem("nod-theme", next);
    });
  }

  function clearChat() {
    state.messages = [];
    elements.chatFeed.innerHTML = welcomeTemplate;
    elements.welcomeCard = $("#welcome-card");
  }

  function downloadChat() {
    const transcript = state.messages.map((item) => `[${new Date(item.timestamp).toLocaleString()}] ${item.role === "assistant" ? "Nod" : "You"}:\n${item.text}\n${item.citations.map((citation) => `Source: ${citation.filename}, page ${citation.page}`).join("\n")}`).join("\n\n");
    const blob = new Blob([transcript || "No chat messages yet."], { type: "text/plain" });
    const link = document.createElement("a");
    link.href = URL.createObjectURL(blob); link.download = "nod-chat.txt"; link.click(); URL.revokeObjectURL(link.href);
  }

  function attachListeners() {
    elements.fileInput.addEventListener("change", (event) => uploadFiles(event.target.files));
    elements.attachButton.addEventListener("click", () => elements.fileInput.click());
    ["dragenter", "dragover"].forEach((type) => elements.dropZone.addEventListener(type, (event) => { event.preventDefault(); elements.dropZone.classList.add("dragging"); }));
    ["dragleave", "drop"].forEach((type) => elements.dropZone.addEventListener(type, (event) => { event.preventDefault(); elements.dropZone.classList.remove("dragging"); }));
    elements.dropZone.addEventListener("drop", (event) => uploadFiles(event.dataTransfer.files));
    elements.chatForm.addEventListener("submit", sendMessage);
    elements.messageInput.addEventListener("input", autoResize);
    elements.messageInput.addEventListener("keydown", (event) => { if (event.key === "Enter" && !event.shiftKey) { event.preventDefault(); elements.chatForm.requestSubmit(); } });
    elements.settingsButton.addEventListener("click", () => { syncSettingsInputs(); elements.settingsDialog.showModal(); });
    elements.downloadChat.addEventListener("click", downloadChat);
    elements.clearChat.addEventListener("click", () => {
      if (!state.messages.length) return;
      if (window.confirm("Clear this chat history? Your documents will remain available.")) {
        clearChat();
        showToast("Chat history cleared.");
      }
    });
    elements.mobileMenu.addEventListener("click", () => elements.shell.classList.add("sidebar-open"));
    [elements.closeSidebar, elements.backdrop].forEach((element) => element.addEventListener("click", () => elements.shell.classList.remove("sidebar-open")));
    elements.clearDocuments.addEventListener("click", async () => {
      if (!window.confirm("Clear every uploaded PDF and its vector data?")) return;
      try { const response = await fetch("/clear", { method: "POST" }); if (!response.ok) throw new Error("Could not clear knowledge base."); state.documents = []; renderDocuments(); clearChat(); showToast("Knowledge base cleared."); } catch (error) { showToast(error.message, "error"); }
    });
    window.addEventListener("keydown", (event) => {
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "k") { event.preventDefault(); elements.messageInput.focus(); }
      if ((event.ctrlKey || event.metaKey) && event.key.toLowerCase() === "d") { event.preventDefault(); downloadChat(); }
    });
  }

  async function start() {
    initializeTheme(); configureSettings(); attachListeners(); autoResize(); renderDocuments();
    try { await fetchDocuments(); } catch { showToast("Nod started, but the document list is unavailable.", "error"); }
  }

  start();
})();
