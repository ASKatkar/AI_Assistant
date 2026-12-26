(() => {
  const body = document.body;
  const stateLabel = document.getElementById("state-label");
  const orbBtn = document.getElementById("orb-btn");
  const chatForm = document.getElementById("chat-form");
  const chatInput = document.getElementById("chat-input");
  const micBtn = document.getElementById("mic-btn");
  const sendBtn = document.getElementById("send-btn");
  const stopBtn = document.getElementById("stop-btn");
  const barHint = document.getElementById("bar-hint");

  const answerCard = document.getElementById("answer-card");
  const answerQuestion = document.getElementById("answer-question");
  const answerBody = document.getElementById("answer-body");
  const answerPrompts = document.getElementById("answer-prompts");
  const answerSources = document.getElementById("answer-sources");
  const evidencePreview = document.getElementById("evidence-preview");
  const clearAnswerBtn = document.getElementById("clear-answer");

  const offlineToggle = document.getElementById("offline-toggle");
  const networkLabel = document.getElementById("network-label");
  const modelBadge = document.getElementById("model-badge");
  const ttsToggle = document.getElementById("tts-toggle");
  const ttsLabel = document.getElementById("tts-label");

  const drawer = document.getElementById("drawer");
  const drawerTitle = document.getElementById("drawer-title");
  const drawerContent = document.getElementById("drawer-content");
  const closeDrawerBtn = document.getElementById("close-drawer");

  let conversationId = null;
  let offlineMode = false;
  let ttsEnabled = false;
  let piperReady = false;
  let activeAudio = null;
  let activeAudioUrl = null;
  let idleTimer = null;
  let activeAbortController = null;
  let isStreaming = false;

  // Voice recording state
  let isRecording = false;
  let mediaRecorder = null;
  let audioChunks = [];
  let activeStream = null;
  let spaceDownAt = 0;
  let spaceHoldMode = false;

  const STATE_LABELS = {
    standby: "STANDBY",
    listening: "LISTENING",
    thinking: "THINKING",
    speaking: "SPEAKING",
    helpful: "HELPFUL",
    confused: "CONFUSED",
  };

  function setOrbState(state, autoResetMs = 0) {
    if (idleTimer) {
      clearTimeout(idleTimer);
      idleTimer = null;
    }
    body.setAttribute("data-state", state);
    stateLabel.textContent = STATE_LABELS[state] || state.toUpperCase();
    if (autoResetMs > 0) {
      idleTimer = setTimeout(() => setOrbState("standby"), autoResetMs);
    }
  }

  function escapeHtml(str) {
    return str
      .replaceAll("&", "&amp;")
      .replaceAll("<", "&lt;")
      .replaceAll(">", "&gt;")
      .replaceAll('"', "&quot;");
  }

  function renderMarkdown(text) {
    const escaped = escapeHtml(text);
    const codeBlocks = [];
    const withPlaceholders = escaped.replace(/```([\s\S]*?)```/g, (_, code) => {
      const idx = codeBlocks.length;
      codeBlocks.push(`<pre><code>${code.trim()}</code></pre>`);
      return `@@CODEBLOCK_${idx}@@`;
    });

    function formatInline(str) {
      return str
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(/\*([^*\n]+)\*/g, "<em>$1</em>")
        .replace(
          /\[([^\]]+)\]\((https?:\/\/[^\s)]+)\)/g,
          '<a href="$2" target="_blank" rel="noopener noreferrer" class="md-link">$1</a>'
        );
    }

    const lines = withPlaceholders.split("\n");
    const out = [];
    let listType = null; // "ul" or "ol"
    let paraBuf = [];

    function flushPara() {
      if (paraBuf.length) {
        out.push(`<p>${paraBuf.map(formatInline).join("<br>")}</p>`);
        paraBuf = [];
      }
    }

    function closeList() {
      if (listType) {
        out.push(`</${listType}>`);
        listType = null;
      }
    }

    for (const rawLine of lines) {
      const line = rawLine.trimEnd();
      const trimmed = line.trim();

      if (!trimmed) {
        flushPara();
        closeList();
        continue;
      }

      const codeMatch = trimmed.match(/^@@CODEBLOCK_(\d+)@@$/);
      if (codeMatch) {
        flushPara();
        closeList();
        out.push(codeBlocks[Number(codeMatch[1])]);
        continue;
      }

      const headingMatch = trimmed.match(/^(#{1,4})\s+(.+)$/);
      if (headingMatch) {
        flushPara();
        closeList();
        const level = Math.min(4, headingMatch[1].length + 1); // # -> h2, ### -> h4
        out.push(`<h${level} class="md-heading">${formatInline(headingMatch[2])}</h${level}>`);
        continue;
      }

      const ulMatch = trimmed.match(/^[-*]\s+(.+)$/);
      if (ulMatch) {
        flushPara();
        if (listType !== "ul") {
          closeList();
          listType = "ul";
          out.push("<ul>");
        }
        out.push(`<li>${formatInline(ulMatch[1])}</li>`);
        continue;
      }

      const olMatch = trimmed.match(/^\d+\.\s+(.+)$/);
      if (olMatch) {
        flushPara();
        if (listType !== "ol") {
          closeList();
          listType = "ol";
          out.push("<ol>");
        }
        out.push(`<li>${formatInline(olMatch[1])}</li>`);
        continue;
      }

      closeList();
      paraBuf.push(trimmed);
    }

    flushPara();
    closeList();
    return out.join("");
  }

  function showAnswerPanel(questionText) {
    body.classList.add("has-answer");
    answerCard.classList.remove("hidden");
    answerQuestion.textContent = questionText;
    answerPrompts.innerHTML = "";
    answerSources.innerHTML = "";
    evidencePreview.innerHTML = "";
    evidencePreview.classList.add("hidden");
  }

  function clearAnswerPanel() {
    conversationId = null;
    body.classList.remove("has-answer");
    answerCard.classList.add("hidden");
    answerBody.innerHTML = "";
    answerPrompts.innerHTML = "";
    answerSources.innerHTML = "";
    evidencePreview.innerHTML = "";
    evidencePreview.classList.add("hidden");
    setOrbState("standby");
  }

  clearAnswerBtn.addEventListener("click", clearAnswerPanel);

  function stopSpeechPlayback() {
    if (activeAudio) {
      activeAudio.pause();
      activeAudio = null;
    }
    if (activeAudioUrl) {
      URL.revokeObjectURL(activeAudioUrl);
      activeAudioUrl = null;
    }
    if ("speechSynthesis" in window) {
      window.speechSynthesis.cancel();
    }
  }

  function speakBrowserFallback(text) {
    if (!("speechSynthesis" in window)) return;
    const cleaned = text.replace(/https?:\/\/\S+/g, "").slice(0, 600);
    if (!cleaned.trim()) return;
    const utter = new SpeechSynthesisUtterance(cleaned);
    utter.rate = 1.03;
    utter.onstart = () => setOrbState("speaking");
    utter.onend = () => setOrbState("helpful", 3500);
    window.speechSynthesis.speak(utter);
  }

  async function speakText(text) {
    if (!ttsEnabled) return;
    stopSpeechPlayback();
    const cleaned = text.replace(/https?:\/\/\S+/g, "").trim();
    if (!cleaned) return;

    if (piperReady) {
      try {
        setOrbState("speaking");
        const resp = await fetch("/api/voice/speak", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ text: cleaned }),
        });
        if (!resp.ok) throw new Error(`TTS HTTP ${resp.status}`);
        const blob = await resp.blob();
        if (!ttsEnabled) return;
        activeAudioUrl = URL.createObjectURL(blob);
        activeAudio = new Audio(activeAudioUrl);
        activeAudio.onended = () => {
          stopSpeechPlayback();
          setOrbState("helpful", 3500);
        };
        activeAudio.onerror = () => {
          stopSpeechPlayback();
          setOrbState("standby");
        };
        await activeAudio.play();
        return;
      } catch {
        stopSpeechPlayback();
      }
    }

    speakBrowserFallback(cleaned);
  }

  function renderSources(sources, originalPrompt) {
    answerSources.innerHTML = "";
    answerPrompts.innerHTML = "";
    evidencePreview.innerHTML = "";
    evidencePreview.classList.add("hidden");
    if (!sources) return;

    const evidenceItems = sources.local_evidence || [];
    if (evidenceItems.length > 0) {
      evidenceItems.forEach((ev, idx) => {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "source-chip local";
        chip.textContent = `Local: ${ev.filename} · ${ev.heading}`;
        chip.title = `${ev.file_path} (score ${ev.score})`;
        chip.onclick = () => {
          const alreadyActive = chip.classList.contains("active");
          answerSources.querySelectorAll(".source-chip.local").forEach((c) => c.classList.remove("active"));
          if (alreadyActive) {
            evidencePreview.classList.add("hidden");
            evidencePreview.innerHTML = "";
            return;
          }
          chip.classList.add("active");
          evidencePreview.innerHTML =
            `<div class="evidence-meta">${escapeHtml(ev.filename)} · ${escapeHtml(ev.heading)} (match #${idx + 1})</div>` +
            `<div>${escapeHtml(ev.snippet)}</div>`;
          evidencePreview.classList.remove("hidden");
        };
        answerSources.appendChild(chip);
      });
    } else {
      (sources.local_files || []).forEach((fp) => {
        const chip = document.createElement("span");
        chip.className = "source-chip local";
        const name = fp.split(/[\\/]/).pop();
        chip.textContent = `Local: ${name}`;
        chip.title = fp;
        answerSources.appendChild(chip);
      });
    }

    (sources.web_urls || []).forEach((item) => {
      const link = document.createElement("a");
      link.className = "source-chip web";
      link.href = item.url;
      link.target = "_blank";
      link.rel = "noopener noreferrer";
      link.textContent = `Web: ${item.title || item.url}`;
      answerSources.appendChild(link);
    });

    if (sources.cached) {
      const chip = document.createElement("span");
      chip.className = "source-chip web";
      chip.textContent = "Instant Cache";
      answerSources.appendChild(chip);
    }

    if (sources.web_notice && !offlineMode) {
      const banner = document.createElement("div");
      banner.className = "action-banner";
      const msg = document.createElement("span");
      msg.textContent = sources.web_notice;

      const btns = document.createElement("div");
      btns.className = "action-btns";

      const allowBtn = document.createElement("button");
      allowBtn.className = "btn-sm primary";
      allowBtn.textContent = "Allow Search";
      allowBtn.onclick = () => sendMessage(originalPrompt, true);

      const skipBtn = document.createElement("button");
      skipBtn.className = "btn-sm";
      skipBtn.textContent = "Keep Offline";
      skipBtn.onclick = () => banner.remove();

      btns.appendChild(allowBtn);
      btns.appendChild(skipBtn);
      banner.appendChild(msg);
      banner.appendChild(btns);
      answerPrompts.appendChild(banner);
    }
  }

  function renderPendingActionBanner(pendingAction) {
    setOrbState("confused");
    const banner = document.createElement("div");
    banner.className = "action-banner";
    const span = document.createElement("span");
    span.textContent = pendingAction.summary;
    const btns = document.createElement("div");
    btns.className = "action-btns";

    const yesBtn = document.createElement("button");
    yesBtn.className = "btn-sm danger";
    yesBtn.textContent = "Confirm";
    yesBtn.onclick = async () => {
      const c = await fetch(`/api/actions/${pendingAction.id}/confirm`, { method: "POST" });
      const res = await c.json();
      answerPrompts.innerHTML = "";
      answerBody.innerHTML = renderMarkdown(`Deleted: \`${JSON.stringify(res.result)}\``);
      setOrbState("helpful", 3500);
    };

    const noBtn = document.createElement("button");
    noBtn.className = "btn-sm";
    noBtn.textContent = "Cancel";
    noBtn.onclick = async () => {
      await fetch(`/api/actions/${pendingAction.id}/reject`, { method: "POST" });
      answerPrompts.innerHTML = "";
      answerBody.innerHTML = renderMarkdown("Cancelled. Nothing was deleted.");
      setOrbState("standby");
    };

    btns.appendChild(yesBtn);
    btns.appendChild(noBtn);
    banner.appendChild(span);
    banner.appendChild(btns);
    answerPrompts.appendChild(banner);
  }

  async function handleSlashCommands(text) {
    if (text.startsWith("/remember ")) {
      const fact = text.slice("/remember ".length).trim();
      setOrbState("thinking");
      const resp = await fetch("/api/memories", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ content: fact, category: "fact" }),
      });
      const data = await resp.json();
      showAnswerPanel(text);
      answerBody.innerHTML = renderMarkdown(`Saved memory **#${data.id}**: ${fact}`);
      setOrbState("helpful", 3500);
      return true;
    }

    if (text.startsWith("/forget ")) {
      const q = text.slice("/forget ".length).trim();
      setOrbState("thinking");
      const resp = await fetch("/api/memories/forget", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ query: q }),
      });
      const data = await resp.json();
      showAnswerPanel(text);
      if (data.status === "confirmation_required") {
        answerBody.innerHTML = renderMarkdown("Confirmation required before deleting memory or indexed files.");
        renderPendingActionBanner(data.pending_action);
      }
      return true;
    }

    return false;
  }

  function setStreaming(active) {
    isStreaming = active;
    sendBtn.classList.toggle("hidden", active);
    stopBtn.classList.toggle("hidden", !active);
    if (active) {
      barHint.innerHTML = "<strong>Generating...</strong> Click <strong>Stop</strong> or press <strong>Esc</strong> to cancel";
    } else {
      barHint.innerHTML = "Press <strong>Space</strong> to speak · Type and press <strong>Enter</strong>";
    }
  }

  function stopGeneration() {
    if (activeAbortController) {
      activeAbortController.abort();
      activeAbortController = null;
    }
    stopSpeechPlayback();
    setStreaming(false);
    setOrbState("standby");
  }

  stopBtn.addEventListener("click", stopGeneration);

  async function sendMessage(rawText, allowWeb = null) {
    const text = rawText.trim();
    if (!text) return;

    if (isStreaming) {
      stopGeneration();
    }

    chatInput.value = "";
    chatInput.blur();

    try {
      if (await handleSlashCommands(text)) return;
    } catch (err) {
      showAnswerPanel(text);
      answerBody.innerHTML = renderMarkdown(`Error: ${err.message}`);
      setOrbState("confused", 4000);
      return;
    }

    showAnswerPanel(text);
    answerBody.innerHTML = '<span style="color:#8a93ab;">Thinking...</span>';
    setOrbState("thinking");
    activeAbortController = new AbortController();
    setStreaming(true);

    let accumulated = "";
    try {
      const resp = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        signal: activeAbortController.signal,
        body: JSON.stringify({
          message: text,
          conversation_id: conversationId,
          allow_web: allowWeb,
        }),
      });

      if (!resp.ok) {
        throw new Error(`Server returned ${resp.status}`);
      }

      const reader = resp.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";
      let latestSources = null;

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() || "";

        for (const ev of events) {
          if (!ev.startsWith("data: ")) continue;
          const payload = JSON.parse(ev.slice(6));
          if (payload.type === "meta") {
            conversationId = payload.conversation_id;
            latestSources = payload.sources;
            renderSources(latestSources, text);
          } else if (payload.type === "pending_action") {
            renderPendingActionBanner(payload.pending_action);
          } else if (payload.type === "token") {
            if (!accumulated) setOrbState("speaking");
            accumulated += payload.token;
            answerBody.innerHTML = renderMarkdown(accumulated);
            answerBody.scrollTop = answerBody.scrollHeight;
          } else if (payload.type === "done") {
            if (accumulated.startsWith("[Offline/LLM Notice]")) {
              setOrbState("confused", 5000);
            } else if (body.getAttribute("data-state") !== "confused") {
              setOrbState("helpful", 3500);
              speakText(accumulated);
            }
          }
        }
      }
    } catch (err) {
      if (err.name === "AbortError") {
        answerBody.innerHTML = accumulated
          ? renderMarkdown(`${accumulated}\n\n*(Stopped)*`)
          : '<span style="color:#8a93ab;">Stopped.</span>';
        setOrbState("standby");
      } else {
        answerBody.innerHTML = renderMarkdown(`Connection error: ${err.message}`);
        setOrbState("confused", 4500);
      }
    } finally {
      activeAbortController = null;
      setStreaming(false);
    }
  }

  chatForm.addEventListener("submit", (e) => {
    e.preventDefault();
    sendMessage(chatInput.value);
  });

  chatInput.addEventListener("focus", () => {
    if (!isRecording && body.getAttribute("data-state") === "standby") {
      setOrbState("listening");
    }
  });

  chatInput.addEventListener("blur", () => {
    if (!isRecording && body.getAttribute("data-state") === "listening") {
      setOrbState("standby");
    }
  });

  // Voice recording (Hold Space or Tap Space / Click Orb or Mic)
  async function startVoiceCapture() {
    if (isRecording) return;
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      showAnswerPanel("Voice Input");
      answerBody.innerHTML = renderMarkdown("Browser microphone access is not available here. You can type in the bar below.");
      setOrbState("confused", 4000);
      return;
    }

    try {
      activeStream = await navigator.mediaDevices.getUserMedia({ audio: true });
      audioChunks = [];
      mediaRecorder = new MediaRecorder(activeStream);
      mediaRecorder.ondataavailable = (ev) => {
        if (ev.data.size > 0) audioChunks.push(ev.data);
      };
      mediaRecorder.onstop = async () => {
        const blob = new Blob(audioChunks, { type: mediaRecorder.mimeType || "audio/webm" });
        if (activeStream) {
          activeStream.getTracks().forEach((t) => t.stop());
          activeStream = null;
        }
        await transcribeAndSend(blob);
      };

      mediaRecorder.start();
      isRecording = true;
      micBtn.classList.add("recording");
      setOrbState("listening");
      barHint.innerHTML = "<strong>Listening...</strong> Release or press <strong>Space</strong> to send";
    } catch (err) {
      setOrbState("confused", 4000);
      showAnswerPanel("Microphone Error");
      answerBody.innerHTML = renderMarkdown(`Could not access microphone: ${err.message}`);
    }
  }

  function stopVoiceCapture() {
    if (!isRecording || !mediaRecorder) return;
    isRecording = false;
    micBtn.classList.remove("recording");
    barHint.innerHTML = "Press <strong>Space</strong> to speak · Type and press <strong>Enter</strong>";
    mediaRecorder.stop();
  }

  async function transcribeAndSend(blob) {
    setOrbState("thinking");
    const formData = new FormData();
    formData.append("audio", blob, "voice.webm");

    try {
      const resp = await fetch("/api/voice/transcribe", { method: "POST", body: formData });
      const data = await resp.json();
      if (!resp.ok) {
        throw new Error(data.detail || `HTTP ${resp.status}`);
      }
      if (!data.text) {
        setOrbState("confused", 2500);
        return;
      }
      chatInput.value = data.text;
      await sendMessage(data.text);
    } catch (err) {
      showAnswerPanel("Voice Transcription");
      answerBody.innerHTML = renderMarkdown(`Voice unavailable: ${err.message}`);
      setOrbState("confused", 4500);
    }
  }

  micBtn.addEventListener("click", () => {
    if (isRecording) stopVoiceCapture();
    else startVoiceCapture();
  });

  orbBtn.addEventListener("click", () => {
    if (isRecording) stopVoiceCapture();
    else startVoiceCapture();
  });

  window.addEventListener("keydown", (e) => {
    if (e.code === "Escape") {
      chatInput.blur();
      if (isStreaming) stopGeneration();
      if (isRecording) stopVoiceCapture();
      drawer.classList.add("hidden");
      return;
    }

    const activeTag = document.activeElement?.tagName;
    if (e.code === "Space" && activeTag !== "INPUT" && activeTag !== "TEXTAREA") {
      e.preventDefault();
      if (e.repeat) return;
      if (!isRecording) {
        spaceDownAt = Date.now();
        spaceHoldMode = true;
        startVoiceCapture();
      } else {
        spaceHoldMode = false;
        stopVoiceCapture();
      }
    }
  });

  window.addEventListener("keyup", (e) => {
    if (e.code === "Space" && isRecording && spaceHoldMode) {
      const heldMs = Date.now() - spaceDownAt;
      // If user held Space (>280ms), releasing sends immediately; quick tap lets them speak & tap Space again
      if (heldMs > 280) {
        e.preventDefault();
        stopVoiceCapture();
      }
      spaceHoldMode = false;
    }
  });

  // Top status & toggles
  async function refreshStatus() {
    try {
      const resp = await fetch("/api/health");
      const data = await resp.json();
      offlineMode = Boolean(data.offline_mode);
      piperReady = Boolean(data.voice?.tts_ready);
      body.classList.toggle("is-offline", offlineMode);
      networkLabel.textContent = offlineMode ? "Offline Lock" : "Online Mode";
      modelBadge.textContent = data.ollama?.running ? data.chat_model : `${data.chat_model} (Ollama off)`;
      updateTtsLabel();
    } catch {
      modelBadge.textContent = "Disconnected";
    }
  }

  function updateTtsLabel() {
    if (!ttsEnabled) {
      ttsLabel.textContent = "Voice Reply: Off";
      return;
    }
    ttsLabel.textContent = piperReady ? "Voice Reply: Piper" : "Voice Reply: On";
  }

  offlineToggle.addEventListener("click", async () => {
    const resp = await fetch("/api/settings/offline", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ offline_mode: !offlineMode }),
    });
    const data = await resp.json();
    offlineMode = data.offline_mode;
    body.classList.toggle("is-offline", offlineMode);
    networkLabel.textContent = offlineMode ? "Offline Lock" : "Online Mode";
  });

  ttsToggle.addEventListener("click", () => {
    ttsEnabled = !ttsEnabled;
    updateTtsLabel();
    if (!ttsEnabled) {
      stopSpeechPlayback();
    }
  });

  // Slide-over Drawer
  closeDrawerBtn.addEventListener("click", () => drawer.classList.add("hidden"));

  async function openDrawer(tab) {
    drawer.classList.remove("hidden");
    drawerTitle.textContent = tab.charAt(0).toUpperCase() + tab.slice(1);
    drawerContent.innerHTML = '<div style="color:#8a93ab;">Loading...</div>';

    if (tab === "memories") {
      const data = await (await fetch("/api/memories")).json();
      drawerContent.innerHTML = "";
      const form = document.createElement("form");
      form.className = "drawer-form";
      form.innerHTML = '<input class="drawer-input" placeholder="Remember a fact..." required /><button class="btn-sm primary" type="submit">Save</button>';
      form.onsubmit = async (e) => {
        e.preventDefault();
        const val = form.querySelector("input").value.trim();
        if (!val) return;
        await fetch("/api/memories", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ content: val, category: "fact" }),
        });
        openDrawer("memories");
      };
      drawerContent.appendChild(form);

      (data.memories || []).forEach((m) => {
        const el = document.createElement("div");
        el.className = "drawer-item";
        el.innerHTML = `<div><div>${escapeHtml(m.content)}</div><div class="drawer-meta">#${m.id} · ${escapeHtml(m.category)}</div></div>`;
        const del = document.createElement("button");
        del.className = "btn-sm danger";
        del.textContent = "Forget";
        del.onclick = async () => {
          await fetch("/api/memories/forget?confirm=true", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ memory_id: m.id }),
          });
          openDrawer("memories");
        };
        el.appendChild(del);
        drawerContent.appendChild(el);
      });
    } else if (tab === "tasks") {
      drawerTitle.textContent = "Planner & Habits";
      const [tasksRes, habitsRes] = await Promise.all([
        (await fetch("/api/tasks")).json(),
        (await fetch("/api/habits")).json(),
      ]);
      drawerContent.innerHTML = "";

      const toolbar = document.createElement("div");
      toolbar.className = "drawer-row";

      const planBtn = document.createElement("button");
      planBtn.className = "btn-sm primary";
      planBtn.textContent = "Today's Plan";
      planBtn.onclick = async () => {
        const plan = await (await fetch("/api/planner/today")).json();
        showAnswerPanel("Today's Plan");
        answerBody.innerHTML = renderMarkdown(plan.markdown);
        setOrbState("helpful", 3500);
      };

      const icsLink = document.createElement("a");
      icsLink.className = "btn-sm";
      icsLink.href = "/api/tasks/export.ics";
      icsLink.download = "personal_ai_schedule.ics";
      icsLink.textContent = "Export .ics";
      icsLink.style.textDecoration = "none";

      toolbar.appendChild(planBtn);
      toolbar.appendChild(icsLink);
      drawerContent.appendChild(toolbar);

      const taskForm = document.createElement("form");
      taskForm.className = "drawer-form-stack";
      taskForm.innerHTML =
        '<div class="drawer-row">' +
        '<input class="drawer-input" placeholder="New task..." required />' +
        '<button class="btn-sm primary" type="submit">Add</button>' +
        '</div>' +
        '<div class="drawer-row">' +
        '<input class="drawer-input" type="date" title="Due date" />' +
        '<select class="drawer-select" title="Priority">' +
        '<option value="1">High</option><option value="2" selected>Medium</option><option value="3">Low</option>' +
        '</select></div>';
      taskForm.onsubmit = async (e) => {
        e.preventDefault();
        const inputs = taskForm.querySelectorAll("input");
        const title = inputs[0].value.trim();
        const dueDate = inputs[1].value || null;
        const prio = Number(taskForm.querySelector("select").value);
        if (!title) return;
        await fetch("/api/tasks", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ title, due_date: dueDate, priority: prio }),
        });
        openDrawer("tasks");
      };
      drawerContent.appendChild(taskForm);

      const taskHeading = document.createElement("div");
      taskHeading.className = "drawer-section-title";
      taskHeading.textContent = "Tasks";
      drawerContent.appendChild(taskHeading);

      (tasksRes.tasks || []).forEach((t) => {
        const el = document.createElement("div");
        el.className = "drawer-item";
        const dueStr = t.due_date ? ` · due ${escapeHtml(t.due_date)}` : "";
        el.innerHTML = `<div><div>${escapeHtml(t.title)}</div><div class="drawer-meta">#${t.id} · ${escapeHtml(t.status)} · p${t.priority}${dueStr}</div></div>`;
        const btns = document.createElement("div");
        btns.className = "action-btns";
        const btn = document.createElement("button");
        btn.className = "btn-sm";
        btn.textContent = t.status === "done" ? "Reopen" : "Done";
        btn.onclick = async () => {
          await fetch(`/api/tasks/${t.id}`, {
            method: "PATCH",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ status: t.status === "done" ? "todo" : "done" }),
          });
          openDrawer("tasks");
        };
        const del = document.createElement("button");
        del.className = "btn-sm danger";
        del.textContent = "Del";
        del.onclick = async () => {
          const d = await (await fetch(`/api/tasks/${t.id}`, { method: "DELETE" })).json();
          if (d.status === "confirmation_required") {
            showAnswerPanel(`Delete task #${t.id}`);
            answerBody.innerHTML = renderMarkdown("Confirm task deletion below.");
            renderPendingActionBanner(d.pending_action);
            drawer.classList.add("hidden");
          }
        };
        btns.appendChild(btn);
        btns.appendChild(del);
        el.appendChild(btns);
        drawerContent.appendChild(el);
      });

      const habitHeading = document.createElement("div");
      habitHeading.className = "drawer-section-title";
      habitHeading.textContent = "Habits & Streaks";
      drawerContent.appendChild(habitHeading);

      const habitForm = document.createElement("form");
      habitForm.className = "drawer-form";
      habitForm.innerHTML =
        '<input class="drawer-input" placeholder="New habit (e.g. DSA practice)..." required />' +
        '<select class="drawer-select"><option value="daily">Daily</option><option value="weekly">Weekly</option></select>' +
        '<button class="btn-sm primary" type="submit">Add</button>';
      habitForm.onsubmit = async (e) => {
        e.preventDefault();
        const title = habitForm.querySelector("input").value.trim();
        const freq = habitForm.querySelector("select").value;
        if (!title) return;
        await fetch("/api/habits", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ title, frequency: freq }),
        });
        openDrawer("tasks");
      };
      drawerContent.appendChild(habitForm);

      (habitsRes.habits || []).forEach((h) => {
        const el = document.createElement("div");
        el.className = "drawer-item";
        el.innerHTML =
          `<div><div>${escapeHtml(h.title)}<span class="streak-pill">${h.streak}d streak</span></div>` +
          `<div class="drawer-meta">#${h.id} · ${escapeHtml(h.frequency)} · ${h.done_today ? "Done today" : "Pending"}</div></div>`;
        const btns = document.createElement("div");
        btns.className = "action-btns";
        const chk = document.createElement("button");
        chk.className = "btn-sm primary";
        chk.textContent = h.done_today ? "Checked" : "Check in";
        chk.disabled = Boolean(h.done_today);
        chk.onclick = async () => {
          await fetch(`/api/habits/${h.id}/checkin`, { method: "POST" });
          openDrawer("tasks");
        };
        const del = document.createElement("button");
        del.className = "btn-sm danger";
        del.textContent = "Del";
        del.onclick = async () => {
          const d = await (await fetch(`/api/habits/${h.id}`, { method: "DELETE" })).json();
          if (d.status === "confirmation_required") {
            showAnswerPanel(`Delete habit #${h.id}`);
            answerBody.innerHTML = renderMarkdown("Confirm habit deletion below.");
            renderPendingActionBanner(d.pending_action);
            drawer.classList.add("hidden");
          }
        };
        btns.appendChild(chk);
        btns.appendChild(del);
        el.appendChild(btns);
        drawerContent.appendChild(el);
      });
    } else if (tab === "notes") {
      const data = await (await fetch("/api/documents")).json();
      drawerContent.innerHTML = "";

      const toolbar = document.createElement("div");
      toolbar.className = "notes-toolbar";

      const reindex = document.createElement("button");
      reindex.className = "btn-sm primary";
      reindex.textContent = "Re-index Local Notes";
      reindex.onclick = async () => {
        reindex.textContent = "Indexing...";
        await fetch("/api/documents/index", { method: "POST" });
        openDrawer("notes");
      };

      const fileInput = document.createElement("input");
      fileInput.type = "file";
      fileInput.accept = ".md,.txt,.pdf,.docx,.py,.ipynb,.json,.csv";
      fileInput.hidden = true;

      const uploadBtn = document.createElement("button");
      uploadBtn.className = "btn-sm";
      uploadBtn.textContent = "+ Upload Doc";
      uploadBtn.onclick = () => fileInput.click();

      const statusMsg = document.createElement("span");
      statusMsg.className = "drawer-meta";

      fileInput.onchange = async () => {
        const picked = fileInput.files?.[0];
        if (!picked) return;
        uploadBtn.textContent = "Uploading...";
        uploadBtn.disabled = true;
        const form = new FormData();
        form.append("file", picked);
        try {
          const resp = await fetch("/api/documents/upload", { method: "POST", body: form });
          const res = await resp.json();
          if (!resp.ok) {
            statusMsg.textContent = res.detail || "Upload failed";
          } else {
            openDrawer("notes");
          }
        } catch (err) {
          statusMsg.textContent = `Upload error: ${err.message}`;
        } finally {
          uploadBtn.textContent = "+ Upload Doc";
          uploadBtn.disabled = false;
        }
      };

      toolbar.appendChild(reindex);
      toolbar.appendChild(uploadBtn);
      toolbar.appendChild(fileInput);
      toolbar.appendChild(statusMsg);
      drawerContent.appendChild(toolbar);

      (data.documents || []).forEach((d) => {
        const el = document.createElement("div");
        el.className = "drawer-item";
        el.innerHTML = `<div><div>${escapeHtml(d.title || d.file_path)}</div><div class="drawer-meta">${escapeHtml(d.file_path)} · ${d.chunk_count} chunks</div></div>`;
        drawerContent.appendChild(el);
      });
    } else if (tab === "audit") {
      const data = await (await fetch("/api/audit?limit=30")).json();
      drawerContent.innerHTML = "";
      (data.events || []).forEach((ev) => {
        const el = document.createElement("div");
        el.className = "drawer-item";
        el.innerHTML = `<div><div><strong>${escapeHtml(ev.event_type)}</strong></div><div class="drawer-meta">${escapeHtml(ev.detail)}</div><div class="drawer-meta">${escapeHtml(ev.created_at)}</div></div>`;
        drawerContent.appendChild(el);
      });
    }
  }

  document.querySelectorAll(".drawer-trigger").forEach((btn) => {
    btn.addEventListener("click", () => openDrawer(btn.dataset.tab));
  });

  refreshStatus();
})();
