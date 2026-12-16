(() => {
  "use strict";

  // ------------------------------------------------------------------ DOM
  const messagesEl = document.getElementById("messages");
  const composer = document.getElementById("composer");
  const input = document.getElementById("messageInput");
  const sendBtn = document.getElementById("sendBtn");
  const newChatBtn = document.getElementById("newChatBtn");
  const badgesEl = document.getElementById("badges");
  const configListEl = document.getElementById("configList");
  const kbFileList = document.getElementById("kbFileList");
  const kbUploadForm = document.getElementById("kbUploadForm");
  const kbUploadInput = document.getElementById("kbUploadInput");
  const kbUploadStatus = document.getElementById("kbUploadStatus");
  const inputNote = document.getElementById("inputNote");
  const serviceState = document.getElementById("serviceState");
  const statusDot = document.getElementById("statusDot");
  const profileBadge = document.getElementById("profileBadge");

  const chatView = document.getElementById("chatView");
  const graphView = document.getElementById("graphView");
  const tabChat = document.getElementById("tabChat");
  const tabGraph = document.getElementById("tabGraph");
  const graphCanvas = document.getElementById("graphCanvas");
  const graphHint = document.getElementById("graphHint");
  const graphDetailBody = document.getElementById("graphDetailBody");
  const graphStatsEl = document.getElementById("graphStats");
  const graphSubtitle = document.getElementById("graphSubtitle");
  const graphSearch = document.getElementById("graphSearch");
  const graphSearchResults = document.getElementById("graphSearchResults");
  const graphOverviewBtn = document.getElementById("graphOverviewBtn");
  const graphRefreshBtn = document.getElementById("graphRefreshBtn");
  const sourceModal = document.getElementById("sourceModal");
  const sourceModalTitle = document.getElementById("sourceModalTitle");
  const sourceModalBody = document.getElementById("sourceModalBody");
  const sourceModalClose = document.getElementById("sourceModalClose");

  const defaultPlaceholder = input.placeholder;
  const defaultNote = inputNote.textContent;
  const emptyStateMarkup = document.getElementById("emptyState")?.outerHTML || "";

  const SOURCE_LABEL = {
    graph: "知识图谱",
    document: "文档库",
  };
  const REFUSAL_LABEL = {
    no_symptom_match: "知识库中未匹配到条目",
    clarify_limit_reached: "追问达到上限",
    insufficient_evidence: "证据不足",
    grounding_failed: "证据校验未通过",
    llm_error: "大模型调用失败",
  };
  const NODE_TYPE_LABEL = {
    section: "分类",
    disease: "病症",
    care: "护理 / 支持条目",
    symptom: "症状",
    drug: "药物",
  };
  const NODE_COLORS = {
    section: "#8b5cf6",
    disease: "#0d9488",
    care: "#64748b",
    symptom: "#f59e0b",
    drug: "#3b82f6",
  };
  const EDGE_COLORS = {
    CONTAINS: "#cbd5e1",
    HAS_SYMPTOM: "#fbbf24",
    TREATED_BY: "#93c5fd",
  };
  const TYPE_ORDER = {
    section: 0,
    disease: 1,
    care: 2,
    symptom: 3,
    drug: 4,
  };

  // ---------------------------------------------------------------- state
  let pendingToken = null;
  let busy = false;
  let profile = null;
  let messageSeq = 0;
  let lastDiagnosedEntryNumber = null;
  let pendingGraphFocusEntry = null;

  let graphData = null;
  let graphLoading = null;
  let graphNodesById = new Map();
  let graphCurrent = null;
  let graphTransform = { scale: 1, offsetX: 0, offsetY: 0 };
  let graphHoverId = null;
  let graphPointer = null;
  let graphBaseHint = "点击节点查看详情";

  // ------------------------------------------------------------- chat utils
  function nextId(prefix) {
    messageSeq += 1;
    return `${prefix}-${messageSeq}`;
  }

  function scrollToBottom() {
    messagesEl.scrollTop = messagesEl.scrollHeight;
  }

  function removeEmptyState() {
    const empty = document.getElementById("emptyState");
    if (empty) empty.remove();
  }

  function resizeInput() {
    input.style.height = "auto";
    input.style.height = `${Math.max(Math.min(input.scrollHeight, 120), 42)}px`;
  }

  function syncComposer() {
    const locked = busy || !profile;
    input.disabled = locked;
    sendBtn.disabled = locked;
    newChatBtn.disabled = busy;
    if (!profile) {
      input.placeholder = "请先选择性别和年龄";
      inputNote.textContent = "请先完成上方性别和年龄选择";
    } else if (busy) {
      input.placeholder = pendingToken
        ? "请点击下方选项，或输入 1/2/3"
        : defaultPlaceholder;
      inputNote.textContent = pendingToken
        ? "正在根据您的回答缩小范围…"
        : "正在匹配知识库…";
    } else {
      input.placeholder = pendingToken
        ? "请点击下方选项，或输入 1/2/3"
        : defaultPlaceholder;
      inputNote.textContent = pendingToken
        ? "请点击“是 / 否 / 不确定”，或输入 1/2/3 后发送"
        : defaultNote;
    }
  }

  function setBusy(state) {
    busy = state;
    syncComposer();
  }

  function addMessageRow(role) {
    const row = document.createElement("div");
    row.className = `message ${role}`;
    if (role === "assistant") {
      const avatar = document.createElement("div");
      avatar.className = "avatar";
      avatar.setAttribute("aria-hidden", "true");
      avatar.textContent = "医";
      row.appendChild(avatar);
    }
    const bubble = document.createElement("div");
    bubble.className = `bubble ${role}`;
    row.appendChild(bubble);
    messagesEl.appendChild(row);
    return bubble;
  }

  function addUserMessage(text) {
    removeEmptyState();
    const bubble = addMessageRow("user");
    bubble.textContent = text;
    scrollToBottom();
  }

  function createAssistantBubble() {
    const bubble = addMessageRow("assistant");
    scrollToBottom();
    return bubble;
  }

  function appendMeta(bubble, traceId, label) {
    const meta = document.createElement("div");
    meta.className = "msg-meta";
    const span = document.createElement("span");
    span.textContent = traceId
      ? `${label} · trace ${traceId.slice(0, 8)}`
      : label;
    if (traceId) span.title = traceId;
    meta.appendChild(span);
    bubble.appendChild(meta);
  }

  function revealCitation(messageId, citeId) {
    const card = document.getElementById(`${messageId}-cite-${citeId}`);
    if (!card) return;
    const details = card.closest("details");
    if (details) details.open = true;
    card.scrollIntoView({ behavior: "smooth", block: "center" });
    card.classList.add("highlight");
    window.setTimeout(() => card.classList.remove("highlight"), 1600);
  }

  function appendAnswerText(container, text, messageId, citations) {
    const citationById = new Map(
      (citations || []).map((citation) => [citation.id, citation])
    );
    const parts = String(text || "").split(/(\[E\d+\])/g);
    for (const part of parts) {
      if (!part) continue;
      const match = /^\[(E\d+)\]$/.exec(part);
      if (!match) {
        container.appendChild(document.createTextNode(part));
        continue;
      }
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "cite-chip";
      chip.dataset.citeId = match[1];
      chip.textContent = match[1];
      chip.title = `查看引用 ${match[1]}`;
      chip.setAttribute("aria-label", `查看引用 ${match[1]}`);
      chip.addEventListener("click", () => {
        const citation = citationById.get(match[1]);
        if (citation && citation.entry_number != null) {
          openSourceModal(citation.entry_number);
        } else {
          revealCitation(messageId, match[1]);
        }
      });
      container.appendChild(chip);
    }
  }

  function renderAnswer(bubble, data) {
    const messageId = nextId("msg");
    const citations = Array.isArray(data.citations) ? data.citations : [];
    bubble.classList.add("answer");
    if (data.extra && data.extra.urgent) {
      bubble.classList.add("urgent");
    }
    const sections =
      data.extra && Array.isArray(data.extra.answer_sections)
        ? data.extra.answer_sections
        : [];
    if (sections.length) {
      const container = document.createElement("div");
      container.className = "answer-sections";
      for (const section of sections) {
        if (!section || typeof section !== "object") continue;
        const card = document.createElement("div");
        const kind = String(section.kind || "info").toLowerCase();
        card.className = `answer-section section-${kind}`;
        const title = String(section.title || "").trim();
        if (title) {
          const titleEl = document.createElement("div");
          titleEl.className = "section-title";
          titleEl.textContent = title;
          card.appendChild(titleEl);
        }
        const contentEl = document.createElement("div");
        contentEl.className = "section-content";
        appendAnswerText(contentEl, section.content || "", messageId, citations);
        card.appendChild(contentEl);
        container.appendChild(card);
      }
      bubble.appendChild(container);
    } else {
      const textEl = document.createElement("div");
      textEl.className = "answer-text";
      appendAnswerText(textEl, data.answer || "", messageId, citations);
      bubble.appendChild(textEl);
    }

    if (citations.length > 0) {
      const details = document.createElement("details");
      details.className = "citations";
      details.open = true;
      const summary = document.createElement("summary");
      summary.textContent = `知识库出处（${citations.length}）`;
      details.appendChild(summary);
      const list = document.createElement("div");
      list.className = "citation-list";
      for (const citation of citations) {
        const card = document.createElement("div");
        card.className = "citation-card";
        card.id = `${messageId}-cite-${citation.id}`;
        const head = document.createElement("div");
        head.className = "citation-head";
        const idEl = document.createElement("span");
        idEl.className = "citation-id";
        idEl.textContent = `[${citation.id}]`;
        const titleEl = document.createElement("span");
        titleEl.className = "citation-title";
        titleEl.textContent = citation.title || "未命名来源";
        const metaEl = document.createElement("span");
        metaEl.className = "citation-meta";
        const sourceLabel =
          SOURCE_LABEL[citation.source] || citation.source || "来源";
        const kindLabel = citation.kind || "证据";
        metaEl.textContent =
          citation.entry_number != null
            ? `${sourceLabel} · ${kindLabel} · 点击查看原文`
            : `${sourceLabel} · ${kindLabel}`;
        head.append(idEl, titleEl, metaEl);
        const snippetEl = document.createElement("div");
        snippetEl.className = "citation-snippet";
        snippetEl.textContent = citation.snippet || "";
        card.append(head, snippetEl);
        if (citation.entry_number != null) {
          card.classList.add("clickable");
          card.setAttribute("role", "button");
          card.setAttribute("tabindex", "0");
          card.addEventListener("click", () =>
            openSourceModal(citation.entry_number)
          );
          card.addEventListener("keydown", (event) => {
            if (event.key === "Enter" || event.key === " ") {
              event.preventDefault();
              openSourceModal(citation.entry_number);
            }
          });
        }
        list.appendChild(card);
      }
      details.appendChild(list);
      bubble.appendChild(details);
    }

    if (data.extra && data.extra.entry_number != null) {
      lastDiagnosedEntryNumber = data.extra.entry_number;
      pendingGraphFocusEntry = data.extra.entry_number;
      const graphBtn = document.createElement("button");
      graphBtn.type = "button";
      graphBtn.className = "graph-link-btn";
      graphBtn.textContent = "在知识图谱中查看该条目";
      graphBtn.addEventListener("click", () =>
        enterGraphAtEntry(data.extra.entry_number)
      );
      bubble.appendChild(graphBtn);
    }

    if (data.disclaimer) {
      const disclaimer = document.createElement("div");
      disclaimer.className = "disclaimer";
      disclaimer.textContent = data.disclaimer;
      bubble.appendChild(disclaimer);
    }
    appendMeta(bubble, data.trace_id, data.extra?.urgent ? "紧急提示" : "已回答");
  }

  function renderClarify(bubble, data) {
    const question = document.createElement("div");
    question.className = "clarify-question";
    question.textContent = data.question || "请确认您的症状";
    bubble.appendChild(question);
    if (data.clarify_round) {
      const round = document.createElement("div");
      round.className = "clarify-round";
      round.textContent = `第 ${data.clarify_round} 轮确认`;
      bubble.appendChild(round);
    }
    const grid = document.createElement("div");
    grid.className = "option-grid";
    const options = Array.isArray(data.options) ? data.options : [];
    options.forEach((option, index) => {
      const button = document.createElement("button");
      button.type = "button";
      button.className = "option-btn";
      button.textContent = `${index + 1}. ${option}`;
      button.addEventListener("click", () => sendMessage(option));
      grid.appendChild(button);
    });
    bubble.appendChild(grid);
    const free = document.createElement("div");
    free.className = "clarify-free";
    free.textContent = "也可以直接输入“是 / 否 / 不确定”，或补充新的症状。";
    bubble.appendChild(free);
    appendMeta(bubble, data.trace_id, "等待确认");
  }

  function renderRefusal(bubble, data) {
    bubble.classList.add("refused");
    const title = document.createElement("div");
    title.className = "refusal-title";
    title.textContent = "暂无法判断";
    bubble.appendChild(title);
    const message = document.createElement("div");
    message.textContent = data.refusal_message || "本次无法可靠判断。";
    bubble.appendChild(message);
    const reason = document.createElement("span");
    reason.className = "refusal-reason";
    const reasonLabel = REFUSAL_LABEL[data.refusal_reason] || "不可靠";
    reason.textContent = `${reasonLabel} · ${data.refusal_reason || "unknown"}`;
    bubble.appendChild(reason);
    appendMeta(bubble, data.trace_id, "拒答");
  }

  function renderError(bubble, message) {
    bubble.classList.add("error");
    bubble.textContent = message;
  }

  async function sendMessage(rawText) {
    const text = String(rawText || "").trim();
    if (!text || busy || !profile) return;

    messagesEl.querySelectorAll(".option-btn").forEach((button) => {
      button.disabled = true;
    });

    addUserMessage(text);
    input.value = "";
    resizeInput();
    setBusy(true);

    const bubble = createAssistantBubble();
    bubble.classList.add("typing");
    bubble.innerHTML =
      '<span class="typing-dots" aria-label="正在分析"><span></span><span></span><span></span></span>';
    scrollToBottom();

    const tokenToUse = pendingToken;
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          message: text,
          state_token: tokenToUse,
          sex: profile?.sex || null,
          age_group: profile?.ageGroup || null,
        }),
      });
      let data = null;
      try {
        data = await response.json();
      } catch (_error) {
        data = null;
      }
      if (!response.ok) {
        if (response.status === 410) pendingToken = null;
        const detail =
          (data && (data.detail || data.message)) ||
          `请求失败（HTTP ${response.status}）`;
        bubble.classList.remove("typing");
        bubble.innerHTML = "";
        renderError(bubble, detail);
        return;
      }
      if (!data || typeof data !== "object") {
        bubble.classList.remove("typing");
        bubble.innerHTML = "";
        renderError(bubble, "服务返回格式异常，请稍后重试。");
        return;
      }

      pendingToken = null;
      bubble.classList.remove("typing");
      bubble.innerHTML = "";
      if (data.status === "answered") {
        renderAnswer(bubble, data);
      } else if (data.status === "refused") {
        renderRefusal(bubble, data);
      } else if (data.status === "need_user_input") {
        renderClarify(bubble, data);
        pendingToken = data.state_token || null;
      } else {
        renderError(bubble, "收到未知响应，请刷新页面后重试。");
      }
    } catch (_error) {
      bubble.classList.remove("typing");
      bubble.innerHTML = "";
      renderError(bubble, "无法连接服务，请确认后端服务正在运行后重试。");
    } finally {
      setBusy(false);
      scrollToBottom();
      input.focus();
    }
  }

  // --------------------------------------------------------------- meta UI
  function addBadge(text) {
    const badge = document.createElement("span");
    badge.className = "badge";
    const dot = document.createElement("span");
    dot.className = "badge-dot";
    dot.setAttribute("aria-hidden", "true");
    badge.append(dot, document.createTextNode(text));
    badgesEl.appendChild(badge);
  }

  function renderMeta(meta) {
    badgesEl.innerHTML = "";
    const files = Array.isArray(meta.kb_files) && meta.kb_files.length
      ? meta.kb_files.map(String)
      : (meta.kb_file ? [String(meta.kb_file)] : []);
    const fileNames = files.map((file) => file.split(/[\\/]/).pop() || file);
    const graph = meta.graph || {};
    addBadge(`知识库：${fileNames.length > 1 ? `${fileNames.length} 个文件` : (fileNames[0] || "-")}`);
    addBadge(`病症：${meta.condition_count ?? "-"}`);
    addBadge(`症状：${graph.symptoms ?? "-"}`);
    addBadge(`药物：${graph.drugs ?? "-"}`);
    addBadge(`大模型：${meta.llm_model || "-"}`);

    if (kbFileList) {
      kbFileList.innerHTML = "";
      if (!fileNames.length) {
        const item = document.createElement("li");
        item.className = "muted";
        item.textContent = "尚未加载知识库文件";
        kbFileList.appendChild(item);
      } else {
        fileNames.forEach((name, index) => {
          const item = document.createElement("li");
          item.textContent = name;
          item.title = files[index] || name;
          kbFileList.appendChild(item);
        });
      }
    }

    const rows = [
      ["知识库文件", files.join("；") || "-"],
      ["病症条目", `${meta.condition_count ?? "-"} 条`],
      ["护理 / 支持", `${meta.care_count ?? "-"} 条`],
      ["图谱节点", `${graph.nodes ?? "-"} 个`],
      ["图谱关系", `${graph.edges ?? "-"} 条`],
      ["最多追问", `${meta.max_rounds ?? "-"} 轮`],
      [
        "问诊引擎",
        `大模型（${meta.llm_model || "-"}）`,
      ],
      ["审计日志", meta.audit_log || "-"],
    ];
    configListEl.innerHTML = "";
    for (const [label, value] of rows) {
      const dt = document.createElement("dt");
      dt.textContent = label;
      const dd = document.createElement("dd");
      dd.textContent = value;
      dd.title = value;
      configListEl.append(dt, dd);
    }
  }

  async function loadMeta() {
    try {
      const response = await fetch("/api/meta");
      if (!response.ok) throw new Error("meta failed");
      renderMeta(await response.json());
      serviceState.textContent = "在线";
      statusDot.classList.remove("offline");
    } catch (_error) {
      badgesEl.innerHTML = "";
      addBadge("服务未连接");
      serviceState.textContent = "服务未连接";
      statusDot.classList.add("offline");
      configListEl.innerHTML = "<dt>状态</dt><dd>无法读取配置</dd>";
    }
  }

  function updateProfileBadge() {
    if (!profileBadge) return;
    if (profile) {
      profileBadge.hidden = false;
      profileBadge.textContent = `就诊人：${profile.sex} · ${profile.ageGroup}`;
    } else {
      profileBadge.hidden = true;
      profileBadge.textContent = "";
    }
  }

  function startProfileForm(sex, ageGroup) {
    profile = { sex, ageGroup };
    removeEmptyState();
    const bubble = createAssistantBubble();
    const intro = document.createElement("div");
    intro.className = "answer-text";
    intro.textContent = `已确认就诊人信息：${sex} · ${ageGroup}。请用口语描述症状，我会先检索知识库中的候选病症，再逐轮追问。`;
    bubble.appendChild(intro);
    const examples = document.createElement("div");
    examples.className = "examples";
    examples.style.justifyContent = "flex-start";
    for (const text of ["头疼", "有点发烧还咳嗽", "拉肚子", "眼睛痒"]) {
      const chip = document.createElement("button");
      chip.type = "button";
      chip.className = "example-chip";
      chip.dataset.example = text;
      chip.textContent = text;
      examples.appendChild(chip);
    }
    bubble.appendChild(examples);
    updateProfileBadge();
    syncComposer();
    input.focus();
  }

  async function openSourceModal(entryNumber) {
    if (!sourceModal || !sourceModalBody) return;
    sourceModal.hidden = false;
    if (sourceModalTitle) sourceModalTitle.textContent = "知识库原文";
    sourceModalBody.textContent = "正在加载原文…";
    try {
      const response = await fetch(`/api/entry/${entryNumber}`);
      if (!response.ok) throw new Error("原文加载失败");
      const data = await response.json();
      if (sourceModalTitle) {
        sourceModalTitle.textContent = `第${data.number}条 · ${data.title}`;
      }
      sourceModalBody.textContent = data.raw_text || "该条目暂无原文。";
    } catch (_error) {
      sourceModalBody.textContent = "原文加载失败，请稍后重试。";
    }
  }

  function closeSourceModal() {
    if (sourceModal) sourceModal.hidden = true;
  }

  function newChat() {
    if (busy) return;
    pendingToken = null;
    profile = null;
    lastDiagnosedEntryNumber = null;
    pendingGraphFocusEntry = null;
    messagesEl.innerHTML = emptyStateMarkup;
    input.value = "";
    resizeInput();
    updateProfileBadge();
    setBusy(false);
    const sexSelect = document.getElementById("profileSex");
    if (sexSelect) sexSelect.focus();
  }

  // ---------------------------------------------------------------- views
  function switchView(view) {
    const showGraph = view === "graph";
    chatView.hidden = showGraph;
    graphView.hidden = !showGraph;
    tabChat.classList.toggle("active", !showGraph);
    tabGraph.classList.toggle("active", showGraph);
    if (showGraph) openGraphView();
  }

  function enterGraphAtEntry(entryNumber) {
    lastDiagnosedEntryNumber = entryNumber;
    pendingGraphFocusEntry = entryNumber;
    switchView("graph");
  }

  // --------------------------------------------------------------- graph API
  function graphTypeLabel(type) {
    return NODE_TYPE_LABEL[type] || type;
  }

  function renderGraphStats(data) {
    const counts = (data.meta && data.meta.counts) || {};
    graphStatsEl.innerHTML = "";
    const items = [
      ["病症", counts.diseases ?? 0],
      ["症状", counts.symptoms ?? 0],
      ["药物", counts.drugs ?? 0],
      ["关系", counts.edges ?? 0],
    ];
    for (const [label, value] of items) {
      const span = document.createElement("span");
      span.className = "graph-stat";
      span.textContent = `${label} ${value}`;
      graphStatsEl.appendChild(span);
    }
    const fileName = String(data.meta?.source_file || "").split(/[\\/]/).pop();
    graphSubtitle.textContent = `由 ${
      fileName || "知识库"
    } 自动抽取：分类 → 病症 → 症状 / 药物`;
  }

  function ensureGraph() {
    if (graphData) return Promise.resolve(graphData);
    if (graphLoading) return graphLoading;
    graphLoading = fetch("/api/graph")
      .then((response) => {
        if (!response.ok) {
          throw new Error(`图谱加载失败（HTTP ${response.status}）`);
        }
        return response.json();
      })
      .then((data) => {
        graphData = data;
        graphNodesById = new Map(data.nodes.map((node) => [node.id, node]));
        renderGraphStats(data);
        return data;
      })
      .finally(() => {
        graphLoading = null;
      });
    return graphLoading;
  }

  async function refreshGraph() {
    if (graphRefreshBtn) graphRefreshBtn.disabled = true;
    graphHint.textContent = "正在刷新图谱…";
    const previousFocusId = graphCurrent ? graphCurrent.focusId : null;
    try {
      const response = await fetch("/api/graph");
      if (!response.ok) {
        throw new Error(`图谱刷新失败（HTTP ${response.status}）`);
      }
      graphData = await response.json();
      graphNodesById = new Map(graphData.nodes.map((node) => [node.id, node]));
      renderGraphStats(graphData);
      graphCurrent = null;
      pendingGraphFocusEntry = null;
      graphHoverId = null;
      if (previousFocusId && graphNodesById.has(previousFocusId)) {
        focusNode(previousFocusId);
      } else {
        handleGraphReady();
      }
      await loadMeta();
    } catch (error) {
      graphHint.textContent = error.message || "图谱刷新失败";
    } finally {
      if (graphRefreshBtn) graphRefreshBtn.disabled = false;
    }
  }

  function openGraphView() {
    if (!graphData) {
      ensureGraph()
        .then(() => handleGraphReady())
        .catch((error) => {
          graphHint.textContent = error.message || "图谱加载失败";
          graphDetailBody.innerHTML =
            '<p class="muted">无法加载知识图谱，请确认后端服务正常。</p>';
        });
      return;
    }
    handleGraphReady();
  }

  function handleGraphReady() {
    if (pendingGraphFocusEntry != null) {
      const number = pendingGraphFocusEntry;
      pendingGraphFocusEntry = null;
      focusEntryNumber(number);
      return;
    }
    if (!graphCurrent) {
      const entryNumber =
        lastDiagnosedEntryNumber != null
          ? lastDiagnosedEntryNumber
          : defaultFocusEntryNumber();
      if (entryNumber != null) focusEntryNumber(entryNumber);
      else showGraphOverview();
      return;
    }
    resizeCanvas();
    drawGraph();
  }

  function defaultFocusEntryNumber() {
    if (!graphData) return null;
    const entries = graphData.nodes
      .filter((node) => node.type === "disease" || node.type === "care")
      .sort(
        (a, b) =>
          (a.properties?.number ?? Number.MAX_SAFE_INTEGER) -
          (b.properties?.number ?? Number.MAX_SAFE_INTEGER)
      );
    return entries.length ? entries[0].properties.number : null;
  }

  function neighborsOf(nodeId) {
    const result = new Map();
    for (const edge of graphData.edges) {
      let otherId = null;
      if (edge.source === nodeId) otherId = edge.target;
      else if (edge.target === nodeId) otherId = edge.source;
      else continue;
      if (!graphNodesById.has(otherId)) continue;
      if (!result.has(otherId)) result.set(otherId, edge.type);
    }
    return Array.from(result.keys()).map((id) => graphNodesById.get(id));
  }

  function focusEntryNumber(entryNumber) {
    if (!graphData) return;
    const entryNode = graphData.nodes.find(
      (node) =>
        (node.type === "disease" || node.type === "care") &&
        node.properties &&
        node.properties.number === entryNumber
    );
    if (entryNode) focusNode(entryNode.id);
  }

  function showGraphOverview() {
    if (!graphData) return;
    const nodes = graphData.nodes.filter((node) =>
      ["section", "disease", "care"].includes(node.type)
    );
    const ids = new Set(nodes.map((node) => node.id));
    const edges = graphData.edges.filter(
      (edge) =>
        edge.type === "CONTAINS" &&
        ids.has(edge.source) &&
        ids.has(edge.target)
    );
    setGraphView("overview", nodes, edges, null);
    graphBaseHint =
      "病症概览：点击病症查看症状 / 药物；滚轮缩放，拖动平移";
    graphHint.textContent = graphBaseHint;
    graphDetailBody.innerHTML =
      '<p class="muted">点击图谱中的病症节点，查看它的症状、建议用药和注意事项。</p>';
  }

  function setGraphView(mode, nodes, edges, focusId) {
    const idMap = new Map(nodes.map((node) => [node.id, node]));
    const viewNodes = nodes.map((node) => ({
      ref: node,
      x: 0,
      y: 0,
      vx: 0,
      vy: 0,
    }));
    const viewEdges = edges
      .filter((edge) => idMap.has(edge.source) && idMap.has(edge.target))
      .map((edge) => ({
        source: edge.source,
        target: edge.target,
        type: edge.type,
      }));
    if (mode === "overview") {
      layoutOverview(viewNodes, viewEdges);
    } else {
      layoutFocus(viewNodes, focusId);
    }
    graphCurrent = {
      mode,
      focusId,
      nodes: viewNodes,
      edges: viewEdges,
    };
    graphHoverId = null;
    fitTransform();
    drawGraph();
  }

  function focusNode(nodeId) {
    if (!graphData) return;
    const center = graphNodesById.get(nodeId);
    if (!center) return;
    const neighborNodes = new Map();
    for (const neighbor of neighborsOf(nodeId)) {
      neighborNodes.set(neighbor.id, neighbor);
    }
    const nodes = [center, ...neighborNodes.values()];
    const idSet = new Set(nodes.map((node) => node.id));
    const edges = graphData.edges.filter(
      (edge) =>
        idSet.has(edge.source) &&
        idSet.has(edge.target) &&
        (edge.source === nodeId || edge.target === nodeId)
    );
    setGraphView("focus", nodes, edges, nodeId);
    graphBaseHint = `已聚焦：${center.label}（${graphTypeLabel(
      center.type
    )}） · 点击相邻节点继续展开`;
    graphHint.textContent = graphBaseHint;
    renderNodeDetail(center);
  }

  // ---------------------------------------------------------- graph layout
  function layoutFocus(viewNodes, focusId) {
    const center = viewNodes.find((node) => node.ref.id === focusId);
    if (!center) return;
    center.x = 0;
    center.y = 0;
    const others = viewNodes
      .filter((node) => node !== center)
      .sort((a, b) => {
        const orderA = TYPE_ORDER[a.ref.type] ?? 9;
        const orderB = TYPE_ORDER[b.ref.type] ?? 9;
        if (orderA !== orderB) return orderA - orderB;
        return a.ref.label.localeCompare(b.ref.label, "zh-CN");
      });
    const placeRing = (list, radiusX, radiusY, startAngle) => {
      const count = list.length;
      list.forEach((node, index) => {
        const angle = startAngle + (index / Math.max(count, 1)) * Math.PI * 2;
        node.x = Math.cos(angle) * radiusX;
        node.y = Math.sin(angle) * radiusY;
        node.vx = 0;
        node.vy = 0;
      });
    };
    if (others.length <= 16) {
      placeRing(others, 270, 210, -Math.PI / 2);
    } else {
      const innerCount = 12;
      placeRing(others.slice(0, innerCount), 180, 140, -Math.PI / 2);
      placeRing(others.slice(innerCount), 360, 270, -Math.PI / 2);
    }
  }

  function layoutOverview(viewNodes, viewEdges) {
    const count = viewNodes.length;
    if (!count) return;
    viewNodes.forEach((node, index) => {
      const angle = (index / count) * Math.PI * 2;
      const section = node.ref.type === "section";
      const radius = section ? 180 : 330;
      node.x = Math.cos(angle) * radius;
      node.y = Math.sin(angle) * radius * 0.72;
      node.vx = 0;
      node.vy = 0;
    });
    const nodeMap = new Map(viewNodes.map((node) => [node.ref.id, node]));
    const links = viewEdges
      .map((edge) => ({
        source: nodeMap.get(edge.source),
        target: nodeMap.get(edge.target),
        type: edge.type,
      }))
      .filter((link) => link.source && link.target);
    const iterations = 170;
    const repulsion = 1300;
    const spring = 0.018;
    for (let iter = 0; iter < iterations; iter++) {
      const cooling = 1 - iter / iterations;
      for (let i = 0; i < count; i++) {
        const a = viewNodes[i];
        for (let j = i + 1; j < count; j++) {
          const b = viewNodes[j];
          let dx = b.x - a.x;
          let dy = b.y - a.y;
          let dist2 = dx * dx + dy * dy;
          if (dist2 < 4) {
            dx = (i - j) * 0.05 + 0.1;
            dy = (j - i) * 0.05 + 0.1;
            dist2 = dx * dx + dy * dy;
          }
          const dist = Math.sqrt(dist2);
          const force = (repulsion * cooling) / dist2;
          const fx = (dx / dist) * force;
          const fy = (dy / dist) * force;
          a.vx -= fx;
          a.vy -= fy;
          b.vx += fx;
          b.vy += fy;
        }
      }
      for (const link of links) {
        const a = link.source;
        const b = link.target;
        let dx = b.x - a.x;
        let dy = b.y - a.y;
        const dist = Math.sqrt(dx * dx + dy * dy) || 1;
        const desired = link.type === "CONTAINS" ? 68 : 100;
        const force = (dist - desired) * spring * cooling;
        const fx = (dx / dist) * force;
        const fy = (dy / dist) * force;
        a.vx += fx;
        a.vy += fy;
        b.vx -= fx;
        b.vy -= fy;
      }
      for (const node of viewNodes) {
        node.vx -= node.x * 0.0025 * cooling;
        node.vy -= node.y * 0.0025 * cooling;
        node.vx *= 0.82;
        node.vy *= 0.82;
        const speed = Math.hypot(node.vx, node.vy);
        if (speed > 30) {
          node.vx = (node.vx / speed) * 30;
          node.vy = (node.vy / speed) * 30;
        }
        node.x += node.vx;
        node.y += node.vy;
      }
    }
  }

  function layoutBounds(nodes) {
    let minX = Infinity;
    let maxX = -Infinity;
    let minY = Infinity;
    let maxY = -Infinity;
    for (const node of nodes) {
      minX = Math.min(minX, node.x);
      maxX = Math.max(maxX, node.x);
      minY = Math.min(minY, node.y);
      maxY = Math.max(maxY, node.y);
    }
    return {
      minX,
      maxX,
      minY,
      maxY,
      width: Math.max(maxX - minX, 1),
      height: Math.max(maxY - minY, 1),
    };
  }

  function fitTransform() {
    if (!graphCurrent) return;
    const width = graphCanvas.clientWidth;
    const height = graphCanvas.clientHeight;
    if (!width || !height) return;
    const bounds = layoutBounds(graphCurrent.nodes);
    const padding = 54;
    const fitScale = Math.min(
      (width - padding * 2) / bounds.width,
      (height - padding * 2) / bounds.height
    );
    const scale = Math.max(0.18, Math.min(fitScale, 2.4));
    graphTransform = {
      scale,
      offsetX: width / 2 - ((bounds.minX + bounds.maxX) / 2) * scale,
      offsetY: height / 2 - ((bounds.minY + bounds.maxY) / 2) * scale,
    };
  }

  // ------------------------------------------------------------ graph draw
  function resizeCanvas() {
    const dpr = window.devicePixelRatio || 1;
    const width = graphCanvas.clientWidth;
    const height = graphCanvas.clientHeight;
    if (!width || !height) return false;
    const pixelWidth = Math.round(width * dpr);
    const pixelHeight = Math.round(height * dpr);
    if (
      graphCanvas.width !== pixelWidth ||
      graphCanvas.height !== pixelHeight
    ) {
      graphCanvas.width = pixelWidth;
      graphCanvas.height = pixelHeight;
    }
    return true;
  }

  function nodeRadius(node) {
    const base = {
      section: 14,
      disease: 9,
      care: 8,
      symptom: 7,
      drug: 7,
    }[node.ref.type] || 8;
    return node.ref.id === graphCurrent?.focusId ? base + 3 : base;
  }

  function drawGraph() {
    if (!graphCurrent) return;
    if (!resizeCanvas()) return;
    const width = graphCanvas.clientWidth;
    const height = graphCanvas.clientHeight;
    const dpr = window.devicePixelRatio || 1;
    const ctx = graphCanvas.getContext("2d");
    if (!ctx) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, width, height);

    const nodeMap = new Map(
      graphCurrent.nodes.map((node) => [node.ref.id, node])
    );
    const activeId = graphHoverId || graphCurrent.focusId;

    ctx.save();
    ctx.translate(graphTransform.offsetX, graphTransform.offsetY);
    ctx.scale(graphTransform.scale, graphTransform.scale);

    for (const edge of graphCurrent.edges) {
      const source = nodeMap.get(edge.source);
      const target = nodeMap.get(edge.target);
      if (!source || !target) continue;
      const active =
        activeId && (edge.source === activeId || edge.target === activeId);
      ctx.beginPath();
      ctx.moveTo(source.x, source.y);
      ctx.lineTo(target.x, target.y);
      ctx.strokeStyle = active
        ? "#64748b"
        : EDGE_COLORS[edge.type] || "#cbd5e1";
      ctx.globalAlpha = active ? 0.95 : graphCurrent.mode === "focus" ? 0.8 : 0.55;
      ctx.lineWidth = (active ? 2.2 : 1.1) / graphTransform.scale;
      ctx.stroke();
      ctx.globalAlpha = 1;
    }

    for (const node of graphCurrent.nodes) {
      const radius = nodeRadius(node);
      const isFocus = node.ref.id === graphCurrent.focusId;
      const isHover = node.ref.id === graphHoverId;
      ctx.beginPath();
      ctx.arc(node.x, node.y, radius, 0, Math.PI * 2);
      ctx.fillStyle = NODE_COLORS[node.ref.type] || "#94a3b8";
      ctx.fill();
      ctx.lineWidth = (isFocus ? 3 : 1.5) / graphTransform.scale;
      ctx.strokeStyle = isHover ? "#0f172a" : "#ffffff";
      ctx.stroke();
      if (isHover) {
        ctx.beginPath();
        ctx.arc(node.x, node.y, radius + 3 / graphTransform.scale, 0, Math.PI * 2);
        ctx.strokeStyle = "rgba(15, 23, 42, 0.35)";
        ctx.lineWidth = 1.2 / graphTransform.scale;
        ctx.stroke();
      }
    }
    ctx.restore();

    // 标签在屏幕空间绘制，保持可读字号
    const labelThreshold = graphCurrent.mode === "focus" ? 0 : 0.8;
    for (const node of graphCurrent.nodes) {
      const isFocus = node.ref.id === graphCurrent.focusId;
      const isHover = node.ref.id === graphHoverId;
      const isSection = node.ref.type === "section";
      if (
        graphCurrent.mode === "overview" &&
        !isSection &&
        !isFocus &&
        !isHover &&
        graphTransform.scale < labelThreshold
      ) {
        continue;
      }
      const sx = node.x * graphTransform.scale + graphTransform.offsetX;
      const sy = node.y * graphTransform.scale + graphTransform.offsetY;
      const radius = nodeRadius(node) * graphTransform.scale;
      drawLabel(
        ctx,
        node.ref.label,
        sx,
        sy + radius + 8,
        isSection ? 12 : isFocus || isHover ? 11.5 : 10.5,
        isSection ? "#5b21b6" : "#334155",
        isFocus || isHover
      );
    }
  }

  function drawLabel(ctx, text, x, y, fontSize, color, emphasized) {
    const raw = String(text || "");
    const shown = raw.length > 14 ? `${raw.slice(0, 13)}…` : raw;
    ctx.font = `${emphasized ? "700" : "500"} ${fontSize}px "Microsoft YaHei", "PingFang SC", sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const metrics = ctx.measureText(shown);
    const paddingX = 3;
    const height = fontSize + 4;
    ctx.fillStyle = "rgba(255, 255, 255, 0.86)";
    ctx.fillRect(
      x - metrics.width / 2 - paddingX,
      y - height / 2,
      metrics.width + paddingX * 2,
      height
    );
    ctx.fillStyle = color;
    ctx.fillText(shown, x, y + 0.5);
  }

  function worldPointFromEvent(event) {
    const rect = graphCanvas.getBoundingClientRect();
    const sx = event.clientX - rect.left;
    const sy = event.clientY - rect.top;
    return {
      sx,
      sy,
      x: (sx - graphTransform.offsetX) / graphTransform.scale,
      y: (sy - graphTransform.offsetY) / graphTransform.scale,
    };
  }

  function nodeAtPoint(point) {
    if (!graphCurrent) return null;
    for (let index = graphCurrent.nodes.length - 1; index >= 0; index--) {
      const node = graphCurrent.nodes[index];
      const radius = nodeRadius(node) + 6 / graphTransform.scale;
      const dx = node.x - point.x;
      const dy = node.y - point.y;
      if (dx * dx + dy * dy <= radius * radius) return node.ref;
    }
    return null;
  }

  // ---------------------------------------------------------- graph detail
  function detailEl(tag, className, text) {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  }

  function addDetailBlock(container, label, text) {
    const block = detailEl("div", "detail-block");
    block.appendChild(detailEl("div", "detail-label", label));
    block.appendChild(detailEl("div", "detail-text", text || "—"));
    container.appendChild(block);
  }

  function addDetailChips(container, label, nodes) {
    if (!nodes.length) return;
    const block = detailEl("div", "detail-block");
    block.appendChild(detailEl("div", "detail-label", label));
    const chips = detailEl("div", "detail-chips");
    for (const node of nodes) {
      const chip = detailEl("button", "detail-chip", node.label);
      chip.type = "button";
      chip.addEventListener("click", () => focusNode(node.id));
      chips.appendChild(chip);
    }
    block.appendChild(chips);
    container.appendChild(block);
  }

  function renderNodeDetail(node) {
    graphDetailBody.innerHTML = "";
    graphDetailBody.appendChild(detailEl("h4", "detail-title", node.label));
    const meta = detailEl("div", "detail-meta");
    const typeBadge = detailEl("span", "detail-badge", graphTypeLabel(node.type));
    meta.appendChild(typeBadge);
    if (node.properties && node.properties.number != null) {
      meta.appendChild(
        detailEl("span", "detail-badge", `第 ${node.properties.number} 条`)
      );
    }
    if (node.type === "disease" || node.type === "care") {
      if (node.properties.urgent) {
        meta.appendChild(detailEl("span", "detail-badge danger", "红线 / 紧急"));
      } else if (node.properties.otc_blocked) {
        meta.appendChild(detailEl("span", "detail-badge warn", "需就医 / 非OTC"));
      } else {
        meta.appendChild(detailEl("span", "detail-badge", "OTC 参考"));
      }
      if (node.properties.is_child) {
        meta.appendChild(detailEl("span", "detail-badge", "儿童"));
      }
      if (node.properties.section) {
        meta.appendChild(
          detailEl("span", "detail-badge", node.properties.section)
        );
      }
    }
    graphDetailBody.appendChild(meta);

    if (node.type === "disease" || node.type === "care") {
      addDetailBlock(graphDetailBody, "疾病名称", node.properties.disease_name);
      addDetailBlock(graphDetailBody, "常见症状", node.properties.symptoms_text);
      addDetailBlock(graphDetailBody, "建议用药", node.properties.medication_text);
      addDetailBlock(
        graphDetailBody,
        node.properties.otc_blocked ? "药物注意事项（需就医）" : "药物注意事项",
        node.properties.precautions_text
      );
      addDetailBlock(graphDetailBody, "使用说明 / 何时就医", node.properties.usage_text);
      if (node.properties.symptoms_text) {
        addDetailChips(
          graphDetailBody,
          "关联节点",
          neighborsOf(node.id)
            .filter((item) => ["section", "symptom", "drug"].includes(item.type))
            .slice(0, 18)
        );
      }
    } else if (node.type === "section") {
      const entries = neighborsOf(node.id).filter((item) =>
        ["disease", "care"].includes(item.type)
      );
      addDetailBlock(
        graphDetailBody,
        "包含条目",
        `${entries.length} 个病症 / 护理条目`
      );
      addDetailChips(graphDetailBody, "点击进入", entries);
    } else {
      const entries = neighborsOf(node.id).filter((item) =>
        ["disease", "care"].includes(item.type)
      );
      addDetailBlock(
        graphDetailBody,
        node.type === "symptom" ? "相关病症" : "关联病症",
        `${entries.length} 个条目`
      );
      addDetailChips(graphDetailBody, "点击继续展开", entries);
    }
  }

  // ------------------------------------------------------------- graph search
  function renderSearchResults() {
    const query = graphSearch.value.trim().toLowerCase();
    if (!query || !graphData) {
      graphSearchResults.hidden = true;
      graphSearchResults.innerHTML = "";
      return;
    }
    const matches = graphData.nodes
      .filter((node) => {
        const props = node.properties || {};
        const haystack = [
          node.label,
          props.condition,
          props.title,
          ...(props.aliases || []),
        ]
          .filter(Boolean)
          .join(" ")
          .toLowerCase();
        return haystack.includes(query);
      })
      .sort((a, b) => {
        const orderA = TYPE_ORDER[a.type] ?? 9;
        const orderB = TYPE_ORDER[b.type] ?? 9;
        if (orderA !== orderB) return orderA - orderB;
        return a.label.localeCompare(b.label, "zh-CN");
      })
      .slice(0, 14);
    graphSearchResults.innerHTML = "";
    if (!matches.length) {
      graphSearchResults.appendChild(
        detailEl("div", "search-empty", "没有找到匹配节点")
      );
      graphSearchResults.hidden = false;
      return;
    }
    for (const node of matches) {
      const button = detailEl("button", "search-result", node.label);
      button.type = "button";
      const type = detailEl("span", "type", graphTypeLabel(node.type));
      button.appendChild(type);
      button.addEventListener("click", () => {
        graphSearch.value = node.label;
        graphSearchResults.hidden = true;
        focusNode(node.id);
      });
      graphSearchResults.appendChild(button);
    }
    graphSearchResults.hidden = false;
  }

  // -------------------------------------------------------------- graph events
  function updateHover(point) {
    const target = nodeAtPoint(point);
    const nextId = target ? target.id : null;
    if (nextId === graphHoverId) return;
    graphHoverId = nextId;
    graphHint.textContent = target
      ? `${target.label} · ${graphTypeLabel(target.type)}（点击展开）`
      : graphBaseHint;
    drawGraph();
  }

  graphCanvas.addEventListener("pointerdown", (event) => {
    if (!graphCurrent) return;
    graphCanvas.setPointerCapture(event.pointerId);
    graphPointer = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      offsetX: graphTransform.offsetX,
      offsetY: graphTransform.offsetY,
      moved: false,
    };
  });

  graphCanvas.addEventListener("pointermove", (event) => {
    if (!graphCurrent) return;
    if (graphPointer && graphPointer.pointerId === event.pointerId) {
      const dx = event.clientX - graphPointer.startX;
      const dy = event.clientY - graphPointer.startY;
      if (!graphPointer.moved && Math.hypot(dx, dy) > 3) {
        graphPointer.moved = true;
      }
      if (graphPointer.moved) {
        graphTransform.offsetX = graphPointer.offsetX + dx;
        graphTransform.offsetY = graphPointer.offsetY + dy;
        graphCanvas.style.cursor = "grabbing";
        drawGraph();
        return;
      }
    }
    updateHover(worldPointFromEvent(event));
  });

  graphCanvas.addEventListener("pointerup", (event) => {
    if (!graphPointer || graphPointer.pointerId !== event.pointerId) return;
    const wasClick = !graphPointer.moved;
    graphPointer = null;
    graphCanvas.style.cursor = "";
    if (wasClick) {
      const target = nodeAtPoint(worldPointFromEvent(event));
      if (target) focusNode(target.id);
    }
  });

  graphCanvas.addEventListener("pointercancel", () => {
    graphPointer = null;
    graphCanvas.style.cursor = "";
  });

  graphCanvas.addEventListener("pointerleave", () => {
    if (!graphPointer && graphHoverId) {
      graphHoverId = null;
      graphHint.textContent = graphBaseHint;
      drawGraph();
    }
  });

  graphCanvas.addEventListener(
    "wheel",
    (event) => {
      if (!graphCurrent) return;
      event.preventDefault();
      const rect = graphCanvas.getBoundingClientRect();
      const sx = event.clientX - rect.left;
      const sy = event.clientY - rect.top;
      const factor = Math.exp(-event.deltaY * 0.0014);
      const newScale = Math.min(
        4.5,
        Math.max(0.15, graphTransform.scale * factor)
      );
      const worldX = (sx - graphTransform.offsetX) / graphTransform.scale;
      const worldY = (sy - graphTransform.offsetY) / graphTransform.scale;
      graphTransform.scale = newScale;
      graphTransform.offsetX = sx - worldX * newScale;
      graphTransform.offsetY = sy - worldY * newScale;
      drawGraph();
    },
    { passive: false }
  );

  graphSearch.addEventListener("input", renderSearchResults);
  graphSearch.addEventListener("keydown", (event) => {
    if (event.key === "Escape") {
      graphSearchResults.hidden = true;
    }
  });
  document.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof Element)) return;
    if (!target.closest(".graph-search")) {
      graphSearchResults.hidden = true;
    }
  });
  graphOverviewBtn.addEventListener("click", () => {
    pendingGraphFocusEntry = null;
    showGraphOverview();
  });
  graphRefreshBtn.addEventListener("click", refreshGraph);

  tabChat.addEventListener("click", () => switchView("chat"));
  tabGraph.addEventListener("click", () => switchView("graph"));

  window.addEventListener("resize", () => {
    if (!graphView.hidden && graphCurrent) {
      fitTransform();
      drawGraph();
    }
  });

  messagesEl.addEventListener("click", (event) => {
    const target = event.target;
    if (!(target instanceof Element)) return;
    const chip = target.closest(".example-chip");
    if (chip) {
      sendMessage(chip.dataset.example || chip.textContent || "");
    }
  });

  messagesEl.addEventListener("submit", (event) => {
    const form = event.target;
    if (!(form instanceof HTMLFormElement) || form.id !== "profileForm") return;
    event.preventDefault();
    const sexEl = document.getElementById("profileSex");
    const ageEl = document.getElementById("profileAge");
    const errorEl = document.getElementById("profileError");
    const sex = sexEl ? sexEl.value : "";
    const ageGroup = ageEl ? ageEl.value : "";
    if ((sex !== "男" && sex !== "女") || !ageGroup) {
      if (errorEl) {
        errorEl.hidden = false;
        errorEl.textContent = "请选择性别和年龄。";
      }
      return;
    }
    if (errorEl) errorEl.hidden = true;
    startProfileForm(sex, ageGroup);
  });

  composer.addEventListener("submit", (event) => {
    event.preventDefault();
    if (busy) return;
    sendMessage(input.value);
  });

  input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
      event.preventDefault();
      if (!busy) sendMessage(input.value);
    }
  });

  input.addEventListener("input", resizeInput);
  newChatBtn.addEventListener("click", newChat);

  if (kbUploadInput) {
    kbUploadInput.addEventListener("change", () => {
      if (!kbUploadStatus) return;
      const names = Array.from(kbUploadInput.files || []).map((file) => file.name);
      kbUploadStatus.hidden = !names.length;
      kbUploadStatus.textContent = names.length ? `已选择：${names.join("、")}` : "";
    });
  }
  if (kbUploadForm) {
    kbUploadForm.addEventListener("submit", async (event) => {
      event.preventDefault();
      const files = Array.from(kbUploadInput?.files || []);
      if (!files.length) {
        if (kbUploadStatus) {
          kbUploadStatus.hidden = false;
          kbUploadStatus.textContent = "请先选择 .docx / .md / .txt 知识库文件。";
        }
        return;
      }
      const uploadBtn = document.getElementById("kbUploadBtn");
      if (uploadBtn) uploadBtn.disabled = true;
      if (kbUploadStatus) {
        kbUploadStatus.hidden = false;
        kbUploadStatus.textContent = "上传并重建知识库中…";
      }
      try {
        const formData = new FormData();
        files.forEach((file) => formData.append("files", file));
        const response = await fetch("/api/kb/upload", { method: "POST", body: formData });
        const data = await response.json().catch(() => ({}));
        if (!response.ok) throw new Error(data.detail || "上传失败");
        pendingToken = null;
        if (kbUploadStatus) {
          kbUploadStatus.textContent = `已上传 ${data.uploaded?.length || files.length} 个文件，当前知识库共 ${data.entry_count ?? "-"} 条。知识库已重建，当前对话如需继续请点“新对话”。`;
        }
        kbUploadInput.value = "";
        await loadMeta();
      } catch (error) {
        if (kbUploadStatus) {
          kbUploadStatus.textContent = error instanceof Error ? error.message : "上传失败";
        }
      } finally {
        if (uploadBtn) uploadBtn.disabled = false;
      }
    });
  }

  if (sourceModalClose) {
    sourceModalClose.addEventListener("click", closeSourceModal);
  }
  if (sourceModal) {
    sourceModal.addEventListener("click", (event) => {
      if (event.target === sourceModal) closeSourceModal();
    });
  }
  document.addEventListener("keydown", (event) => {
    if (event.key === "Escape" && sourceModal && !sourceModal.hidden) {
      closeSourceModal();
    }
  });

  loadMeta();
  syncComposer();
  resizeInput();
  const initialSex = document.getElementById("profileSex");
  if (initialSex) initialSex.focus();
})();
