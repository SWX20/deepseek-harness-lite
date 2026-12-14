"use strict";

const elements = {
  connectionStatus: document.querySelector("#connectionStatus"),
  providerStatus: document.querySelector("#providerStatus"),
  modeBadge: document.querySelector("#modeBadge"),
  authToggle: document.querySelector("#authToggle"),
  authPanel: document.querySelector("#authPanel"),
  apiToken: document.querySelector("#apiToken"),
  saveToken: document.querySelector("#saveToken"),
  presets: Array.from(document.querySelectorAll(".preset")),
  taskInput: document.querySelector("#taskInput"),
  runButton: document.querySelector("#runButton"),
  runButtonLabel: document.querySelector("#runButtonLabel"),
  runStatus: document.querySelector("#runStatus"),
  liveIndicator: document.querySelector("#liveIndicator"),
  timeline: document.querySelector("#timeline"),
  emptyTrace: document.querySelector("#emptyTrace"),
  metricIterations: document.querySelector("#metricIterations"),
  metricTools: document.querySelector("#metricTools"),
  metricElapsed: document.querySelector("#metricElapsed"),
  metricState: document.querySelector("#metricState"),
  answerEmpty: document.querySelector("#answerEmpty"),
  answerContent: document.querySelector("#answerContent"),
  resultBanner: document.querySelector("#resultBanner"),
  resultState: document.querySelector("#resultState"),
  traceSnippet: document.querySelector("#traceSnippet"),
  answerText: document.querySelector("#answerText"),
  sourcesSection: document.querySelector("#sourcesSection"),
  sourceCount: document.querySelector("#sourceCount"),
  sourceList: document.querySelector("#sourceList"),
  copyTrace: document.querySelector("#copyTrace"),
};

const state = {
  provider: "unknown",
  model: "",
  running: false,
  controller: null,
  startedAt: 0,
  timer: null,
  sessionId: "",
  activePreset: null,
};

const providerNames = {
  deepseek: "DeepSeek",
  openai_compatible: "OpenAI Compatible",
  mock: "Mock",
};

function setStatus(message, isError = false) {
  elements.runStatus.textContent = message;
  elements.runStatus.classList.toggle("is-error", isError);
}

function setConnection(label, stateName = "") {
  const labelNode = elements.connectionStatus.querySelector("span:last-child");
  labelNode.textContent = label;
  elements.connectionStatus.classList.toggle("is-online", stateName === "online");
  elements.connectionStatus.classList.toggle("is-error", stateName === "error");
}

function formatElapsed(milliseconds) {
  if (!Number.isFinite(milliseconds)) {
    return "—";
  }
  if (milliseconds < 1000) {
    return `${Math.max(0, Math.round(milliseconds))} ms`;
  }
  return `${(milliseconds / 1000).toFixed(2)} s`;
}

function formatClock(timestamp) {
  if (!timestamp) {
    return "";
  }
  const date = new Date(timestamp);
  if (Number.isNaN(date.getTime())) {
    return "";
  }
  return date.toLocaleTimeString("zh-CN", {
    hour12: false,
    hour: "2-digit",
    minute: "2-digit",
    second: "2-digit",
  });
}

function setRunning(running) {
  state.running = running;
  elements.runButton.classList.toggle("is-running", running);
  elements.runButtonLabel.textContent = running ? "停止任务" : "运行调研";
  elements.liveIndicator.classList.toggle("is-running", running);
  elements.liveIndicator.lastChild.textContent = running ? " Live" : " Idle";

  if (running) {
    elements.metricState.textContent = "Running";
    window.clearInterval(state.timer);
    state.startedAt = performance.now();
    elements.metricElapsed.textContent = "0 ms";
    state.timer = window.setInterval(() => {
      elements.metricElapsed.textContent = formatElapsed(performance.now() - state.startedAt);
    }, 120);
  } else {
    window.clearInterval(state.timer);
    state.timer = null;
  }
}

function updateProvider(provider, model) {
  state.provider = provider || "unknown";
  state.model = model || "";
  const label = providerNames[state.provider] || state.provider;
  elements.providerStatus.textContent = `${label}${state.model ? ` · ${state.model}` : ""}`;
  elements.modeBadge.textContent = state.provider === "mock" ? "MOCK 稳定链路" : "实时调研";
  elements.presets.forEach((preset) => {
    const required = preset.dataset.provider;
    preset.disabled = required === "real" && state.provider === "mock";
  });
  if (state.provider === "mock") {
    const sample = elements.presets[0];
    selectPreset(sample);
  }
}

function selectPreset(preset) {
  if (!preset || preset.disabled) {
    return;
  }
  state.activePreset = preset;
  elements.presets.forEach((item) => item.classList.toggle("is-active", item === preset));
  elements.taskInput.value = preset.dataset.task;
  elements.taskInput.focus();
  elements.taskInput.setSelectionRange(
    elements.taskInput.value.length,
    elements.taskInput.value.length,
  );
}

function resetTimeline() {
  elements.timeline.replaceChildren();
  elements.metricIterations.textContent = "—";
  elements.metricTools.textContent = "—";
  elements.metricElapsed.textContent = "0 ms";
  elements.metricState.textContent = "Running";
}

function addTimelineEvent({
  kind = "default",
  title,
  detail = "",
  timestamp = "",
  meta = [],
}) {
  const item = document.createElement("div");
  item.className = "timeline-item";
  item.dataset.kind = kind;

  const rail = document.createElement("div");
  rail.className = "event-rail";
  const dot = document.createElement("span");
  dot.className = "event-dot";
  rail.append(dot);

  const body = document.createElement("div");
  body.className = "event-body";

  const top = document.createElement("div");
  top.className = "event-top";
  const strong = document.createElement("strong");
  strong.textContent = title;
  const time = document.createElement("time");
  time.textContent = formatClock(timestamp) || new Date().toLocaleTimeString("zh-CN", { hour12: false });
  top.append(strong, time);
  body.append(top);

  if (detail) {
    const paragraph = document.createElement("p");
    paragraph.className = "event-detail";
    paragraph.textContent = detail;
    body.append(paragraph);
  }

  if (meta.length) {
    const metaRow = document.createElement("div");
    metaRow.className = "event-meta";
    meta.forEach((value) => {
      if (!value) {
        return;
      }
      const tag = document.createElement("span");
      tag.textContent = value;
      metaRow.append(tag);
    });
    body.append(metaRow);
  }

  item.append(rail, body);
  elements.timeline.append(item);
  elements.timeline.parentElement.scrollTop = elements.timeline.parentElement.scrollHeight;
}

function renderToolEvent(event) {
  if (event.type === "tool_start") {
    addTimelineEvent({
      kind: "tool-running",
      title: `调用 ${event.tool || "tool"}`,
      detail: event.detail || "",
      timestamp: event.timestamp,
      meta: event.iteration ? [`round ${event.iteration}`] : [],
    });
    return;
  }
  if (event.type === "tool_result") {
    addTimelineEvent({
      kind: event.success ? "tool-ok" : "tool-failed",
      title: `${event.tool || "tool"} ${event.success ? "已完成" : "执行失败"}`,
      detail: event.detail || "",
      timestamp: event.timestamp,
      meta: [
        formatElapsed(Number(event.elapsed_ms) || 0),
        `${event.sources?.length || 0} sources`,
      ],
    });
    return;
  }
  addTimelineEvent({
    kind: "notice",
    title: `${event.tool || "tool"} 已跳过`,
    detail: event.detail || "",
    timestamp: event.timestamp,
  });
}

function handleStreamEvent(event) {
  if (event.type === "accepted") {
    updateProvider(event.provider, event.model);
    setStatus(`已连接 ${providerNames[event.provider] || event.provider}`);
    return;
  }
  if (event.type === "started") {
    addTimelineEvent({
      kind: "start",
      title: "Agent 开始执行",
      detail: `${event.model || state.model} · ${event.tools?.length || 0} tools available`,
      timestamp: event.timestamp,
    });
    return;
  }
  if (event.type === "model") {
    const toolNames = event.tool_calls || [];
    addTimelineEvent({
      kind: "model",
      title: `模型决策 · 第 ${event.iteration || "?"} 轮`,
      detail: toolNames.length ? `请求工具：${toolNames.join(", ")}` : "生成最终回答",
      timestamp: event.timestamp,
      meta: [
        event.finish_reason ? `finish ${event.finish_reason}` : "",
        event.usage?.total_tokens ? `${event.usage.total_tokens} tokens` : "",
      ],
    });
    elements.metricIterations.textContent = String(event.iteration || "—");
    return;
  }
  if (["tool_start", "tool_result", "tool_skipped"].includes(event.type)) {
    renderToolEvent(event);
    return;
  }
  if (event.type === "verification") {
    addTimelineEvent({
      kind: "verification",
      title: `结果核验 · ${event.stage || "checking"}`,
      detail: event.detail || "",
      timestamp: event.timestamp,
    });
    return;
  }
  if (event.type === "notice") {
    addTimelineEvent({
      kind: "notice",
      title: "执行策略调整",
      detail: event.detail || "",
      timestamp: event.timestamp,
    });
    return;
  }
  if (event.type === "error") {
    addTimelineEvent({
      kind: "error",
      title: "Agent 执行异常",
      detail: event.detail || "",
      timestamp: event.timestamp,
    });
    setStatus(event.detail || "Agent 执行异常", true);
    return;
  }
  if (event.type === "fatal") {
    finishWithError(event.detail || "任务异常");
    return;
  }
  if (event.type === "result") {
    finishWithResult(event);
  }
}

function clearSources() {
  elements.sourceList.replaceChildren();
  elements.sourcesSection.hidden = true;
  elements.sourceCount.textContent = "0";
}

function appendInlineMarkdown(parent, text) {
  const pattern = /(\*\*[^*]+\*\*|`[^`]+`)/g;
  let cursor = 0;
  for (const match of text.matchAll(pattern)) {
    if (match.index > cursor) {
      parent.append(document.createTextNode(text.slice(cursor, match.index)));
    }
    const token = match[0];
    const node = document.createElement(token.startsWith("**") ? "strong" : "code");
    node.textContent = token.startsWith("**")
      ? token.slice(2, -2)
      : token.slice(1, -1);
    parent.append(node);
    cursor = match.index + token.length;
  }
  if (cursor < text.length) {
    parent.append(document.createTextNode(text.slice(cursor)));
  }
}

function parseTableRow(line) {
  return line
    .trim()
    .replace(/^\|/, "")
    .replace(/\|$/, "")
    .split("|")
    .map((cell) => cell.trim());
}

function isTableSeparator(line) {
  return /^\|?[\s:|-]+\|[\s:|-]*$/.test(line) && line.includes("---");
}

function renderMarkdown(text, container) {
  const lines = String(text || "").split(/\r?\n/);
  const fragment = document.createDocumentFragment();
  let index = 0;

  while (index < lines.length) {
    const line = lines[index];
    if (!line.trim()) {
      index += 1;
      continue;
    }

    const heading = line.match(/^(#{1,3})\s+(.+)$/);
    if (heading) {
      const node = document.createElement(`h${heading[1].length + 1}`);
      appendInlineMarkdown(node, heading[2]);
      fragment.append(node);
      index += 1;
      continue;
    }

    if (line.startsWith("|") && isTableSeparator(lines[index + 1] || "")) {
      const table = document.createElement("table");
      const thead = document.createElement("thead");
      const headerRow = document.createElement("tr");
      parseTableRow(line).forEach((cell) => {
        const th = document.createElement("th");
        appendInlineMarkdown(th, cell);
        headerRow.append(th);
      });
      thead.append(headerRow);
      table.append(thead);
      index += 2;

      const body = document.createElement("tbody");
      while (index < lines.length && lines[index].trim().startsWith("|")) {
        const row = document.createElement("tr");
        parseTableRow(lines[index]).forEach((cell) => {
          const td = document.createElement("td");
          appendInlineMarkdown(td, cell);
          row.append(td);
        });
        body.append(row);
        index += 1;
      }
      table.append(body);
      fragment.append(table);
      continue;
    }

    const ordered = line.match(/^\d+\.\s+(.+)$/);
    const unordered = line.match(/^-\s+(.+)$/);
    if (ordered || unordered) {
      const list = document.createElement(ordered ? "ol" : "ul");
      while (index < lines.length) {
        const item = ordered
          ? lines[index].match(/^\d+\.\s+(.+)$/)
          : lines[index].match(/^-\s+(.+)$/);
        if (!item) {
          break;
        }
        const li = document.createElement("li");
        appendInlineMarkdown(li, item[1]);
        list.append(li);
        index += 1;
      }
      fragment.append(list);
      continue;
    }

    const paragraphLines = [line.trim()];
    index += 1;
    while (
      index < lines.length &&
      lines[index].trim() &&
      !/^(#{1,3})\s+/.test(lines[index]) &&
      !/^\d+\.\s+/.test(lines[index]) &&
      !/^-\s+/.test(lines[index]) &&
      !lines[index].startsWith("|")
    ) {
      paragraphLines.push(lines[index].trim());
      index += 1;
    }
    const paragraph = document.createElement("p");
    appendInlineMarkdown(paragraph, paragraphLines.join(" "));
    fragment.append(paragraph);
  }

  container.replaceChildren(fragment);
}

function renderSources(sources) {
  clearSources();
  if (!sources?.length) {
    return;
  }
  const seen = new Set();
  const unique = sources.filter((source) => {
    if (!source?.url || seen.has(source.url)) {
      return false;
    }
    seen.add(source.url);
    return true;
  });
  if (!unique.length) {
    return;
  }

  unique.forEach((source) => {
    let sourceUrl = source.url;
    try {
      const parsed = new URL(source.url);
      if (parsed.pathname === "/demo/sample") {
        sourceUrl = new URL(parsed.pathname, window.location.origin).href;
      }
    } catch {
      sourceUrl = source.url;
    }
    const anchor = document.createElement("a");
    anchor.className = "source-link";
    anchor.href = sourceUrl;
    anchor.target = "_blank";
    anchor.rel = "noopener noreferrer";

    const copy = document.createElement("span");
    copy.className = "source-copy";
    const title = document.createElement("strong");
    title.textContent = source.title || source.url;
    const host = document.createElement("small");
    try {
      host.textContent = new URL(sourceUrl).hostname;
    } catch {
      host.textContent = sourceUrl;
    }
    copy.append(title, host);

    const kind = document.createElement("span");
    kind.className = "source-kind";
    kind.textContent = source.kind || "来源";
    anchor.append(copy, kind);
    elements.sourceList.append(anchor);
  });

  elements.sourceCount.textContent = String(unique.length);
  elements.sourcesSection.hidden = false;
}

function finishWithResult(event) {
  const result = event.result || {};
  const success = Boolean(result.success);
  state.sessionId = result.session_id || "";
  elements.answerEmpty.hidden = true;
  elements.answerContent.hidden = false;
  elements.resultBanner.classList.toggle("is-failed", !success);
  elements.resultState.textContent = success ? "Completed" : "Failed";
  elements.traceSnippet.textContent = state.sessionId ? `Trace ${state.sessionId.slice(0, 10)}` : "Trace —";
  renderMarkdown(result.answer || result.error || "任务未返回内容", elements.answerText);
  elements.metricIterations.textContent = String(result.iterations ?? "—");
  elements.metricTools.textContent = String(result.tool_call_count ?? "—");
  elements.metricElapsed.textContent = formatElapsed(Number(result.elapsed_ms) || 0);
  elements.metricState.textContent = success ? "Completed" : "Failed";
  elements.copyTrace.disabled = !state.sessionId;
  renderSources(event.sources || []);
  setRunning(false);
  setStatus(success ? "任务完成" : (result.error || "任务执行失败"), !success);
  elements.liveIndicator.classList.remove("is-running");
  elements.liveIndicator.lastChild.textContent = " Idle";
}

function finishWithError(message) {
  setRunning(false);
  setStatus(message, true);
  elements.metricState.textContent = "Failed";
  addTimelineEvent({
    kind: "error",
    title: "任务中止",
    detail: message,
  });
}

async function consumeStream(response) {
  if (!response.body) {
    throw new Error("浏览器不支持流式响应");
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  let buffer = "";

  while (true) {
    const { value, done } = await reader.read();
    buffer += decoder.decode(value || new Uint8Array(), { stream: !done });
    let lineEnd = buffer.indexOf("\n");
    while (lineEnd >= 0) {
      const line = buffer.slice(0, lineEnd).trim();
      buffer = buffer.slice(lineEnd + 1);
      if (line) {
        handleStreamEvent(JSON.parse(line));
      }
      lineEnd = buffer.indexOf("\n");
    }
    if (done) {
      break;
    }
  }

  if (buffer.trim()) {
    handleStreamEvent(JSON.parse(buffer));
  }
}

async function runTask() {
  const task = elements.taskInput.value.trim();
  if (!task) {
    setStatus("请输入任务描述", true);
    elements.taskInput.focus();
    return;
  }

  resetTimeline();
  clearSources();
  elements.answerEmpty.hidden = false;
  elements.answerContent.hidden = true;
  elements.copyTrace.disabled = true;
  setStatus("正在连接 Agent...");
  setRunning(true);

  const headers = { "Content-Type": "application/json" };
  const token = sessionStorage.getItem("demoApiToken") || "";
  if (token) {
    headers.Authorization = `Bearer ${token}`;
  }

  state.controller = new AbortController();
  try {
    const response = await fetch("/demo/tasks/stream", {
      method: "POST",
      headers,
      body: JSON.stringify({
        task,
        use_sample: state.activePreset?.dataset.sample === "true",
      }),
      signal: state.controller.signal,
    });

    if (response.status === 401) {
      elements.authPanel.hidden = false;
      elements.authToggle.setAttribute("aria-expanded", "true");
      elements.apiToken.focus();
      throw new Error("API 凭证无效或缺失");
    }
    if (!response.ok) {
      const payload = await response.json().catch(() => ({}));
      throw new Error(payload.detail || `HTTP ${response.status}`);
    }

    await consumeStream(response);
  } catch (error) {
    if (error.name === "AbortError") {
      finishWithError("任务已停止");
    } else {
      finishWithError(error.message || "网络请求失败");
    }
  } finally {
    state.controller = null;
    if (state.running) {
      setRunning(false);
    }
  }
}

function stopTask() {
  state.controller?.abort();
}

async function loadHealth() {
  try {
    const response = await fetch("/health", { cache: "no-store" });
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }
    const health = await response.json();
    setConnection("API 在线", "online");
    updateProvider(health.provider, health.model);
    if (!state.activePreset) {
      selectPreset(elements.presets[0]);
    }
  } catch (error) {
    setConnection("API 离线", "error");
    elements.providerStatus.textContent = "无法连接";
    elements.modeBadge.textContent = "Offline";
    setStatus(`无法连接服务：${error.message}`, true);
  }
}

elements.presets.forEach((preset) => {
  preset.addEventListener("click", () => selectPreset(preset));
});

elements.runButton.addEventListener("click", () => {
  if (state.running) {
    stopTask();
  } else {
    runTask();
  }
});

elements.taskInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey)) {
    event.preventDefault();
    if (!state.running) {
      runTask();
    }
  }
});

elements.authToggle.addEventListener("click", () => {
  const willOpen = elements.authPanel.hidden;
  elements.authPanel.hidden = !willOpen;
  elements.authToggle.setAttribute("aria-expanded", String(willOpen));
  if (willOpen) {
    elements.apiToken.focus();
  }
});

elements.saveToken.addEventListener("click", () => {
  const token = elements.apiToken.value.trim();
  if (token) {
    sessionStorage.setItem("demoApiToken", token);
  } else {
    sessionStorage.removeItem("demoApiToken");
  }
  elements.authPanel.hidden = true;
  elements.authToggle.setAttribute("aria-expanded", "false");
  setStatus(token ? "API 凭证已保存" : "API 凭证已清除");
});

elements.copyTrace.addEventListener("click", async () => {
  if (!state.sessionId) {
    return;
  }
  try {
    await navigator.clipboard.writeText(state.sessionId);
    setStatus("Trace ID 已复制");
  } catch {
    const input = document.createElement("textarea");
    input.value = state.sessionId;
    input.style.position = "fixed";
    input.style.opacity = "0";
    document.body.append(input);
    input.select();
    document.execCommand("copy");
    input.remove();
    setStatus("Trace ID 已复制");
  }
});

elements.apiToken.value = sessionStorage.getItem("demoApiToken") || "";
loadHealth();
