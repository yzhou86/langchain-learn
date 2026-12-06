const $ = (sel) => document.querySelector(sel);
const state = { config: null, currentTraceId: null, selectedTraceId: null, traces: [], metrics: null, evalResults: [], selectedEvalId: null };

const SAMPLE_PROMPTS = [
  "列出所有可运行的仿真实验",
  "查看 exp-001 的实验配置参数",
  "运行 exp-002 仿真，对比基线效果",
  "先运行港口和无人机实验，再按吞吐量对比",
  "解释一下 P95 尾延迟指标的含义",
  "用 LangGraph 工作流分析 exp-003 的风险",
];

function escapeHtml(value) {
  return String(value).replace(/[&<>"']/g, (ch) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[ch]));
}

function richText(value) {
  return escapeHtml(value).replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");
}

function pretty(value) {
  if (value === undefined || value === null) return "—";
  if (typeof value === "string") {
    try { return JSON.stringify(JSON.parse(value), null, 2); } catch (_) { return value; }
  }
  return JSON.stringify(value, null, 2);
}

function shortId(id) { return id ? id.slice(0, 12) + "…" : "—"; }
function fmtTime(ms) { return new Date(ms).toLocaleString("zh-CN", { hour12: false }); }
function fmtNum(value) { return Number(value || 0).toLocaleString("zh-CN"); }

async function api(path, options = {}) {
  const response = await fetch(path, {
    headers: { "Content-Type": "application/json" },
    ...options,
  });
  const data = await response.json().catch(() => ({}));
  if (!response.ok) throw new Error(data.detail || `请求失败 ${response.status}`);
  return data;
}

function toast(message) {
  const el = $("#toast");
  el.textContent = message;
  el.classList.add("show");
  clearTimeout(toast.timer);
  toast.timer = setTimeout(() => el.classList.remove("show"), 2800);
}

function navigate(path) {
  history.pushState({}, "", path);
  renderPage();
}

function renderPage() {
  const path = location.pathname;
  const page = path.startsWith("/observability") ? "observability" : path.startsWith("/evals") ? "evals" : path.startsWith("/tools") ? "tools" : path.startsWith("/docs") ? "docs" : "demo";
  document.querySelectorAll(".page").forEach((el) => { el.hidden = el.id !== `page-${page}`; });
  document.querySelectorAll(".nav a").forEach((a) => a.classList.toggle("active", a.dataset.page === page));
  $("#page-title").textContent = { demo: "实验台 Demo", observability: "可观测性 / Langfuse", evals: "Agent 验证", tools: "工具与数据", docs: "架构说明" }[page];
  if (page === "observability") loadObservability();
  if (page === "evals") loadEvals();
  if (page === "tools") renderToolsPage();
}

async function loadConfig() {
  state.config = await api("/api/config");
  $("#model-pill").textContent = `模型：${state.config.model}`;
  const enabled = state.config.langfuse_enabled;
  $("#lf-dot").className = `dot ${enabled ? "ok" : ""}`;
  $("#lf-pill").textContent = enabled ? "Langfuse：已连接" : "Langfuse：本地镜像模式";
  $("#lf-notice").innerHTML = enabled
    ? `Langfuse 已连接：<code>${escapeHtml(state.config.langfuse_host)}</code>。本次所有 span 同时写入远端项目与本地镜像。`
    : `未检测到 LANGFUSE_PUBLIC_KEY / LANGFUSE_SECRET_KEY：追踪写入本地 SQLite 镜像，页面可查看完整链路；配置密钥后自动上报远端并生成跳转链接。`;
  renderQuickPrompts();
}

function renderQuickPrompts() {
  $("#quick-prompts").innerHTML = SAMPLE_PROMPTS.slice(0, 5).map((p) => `<button class="chip" data-prompt="${escapeHtml(p)}">${escapeHtml(p)}</button>`).join("");
  $("#sample-prompts").innerHTML = SAMPLE_PROMPTS.map((p) => `<div class="prompt-item" data-prompt="${escapeHtml(p)}"><span>${escapeHtml(p)}</span><span>点击试跑 →</span></div>`).join("");
  document.querySelectorAll("[data-prompt]").forEach((el) => el.addEventListener("click", () => {
    if (location.pathname !== "/") navigate("/");
    $("#prompt-input").value = el.dataset.prompt;
    sendMessage();
  }));
}

function renderToolsPage() {
  if (!state.config) return;
  $("#tools-grid").innerHTML = state.config.tools.map((tool) => {
    const params = (tool.description.match(/参数:\s*([\s\S]*)/) || [])[1] || "";
    return `<div class="tool-card"><code>@tool ${escapeHtml(tool.name)}</code>
      <p>${escapeHtml(tool.description.split("参数:")[0].trim())}</p>
      ${params ? `<div class="param-list">${escapeHtml(params.trim()).split("\n").filter(Boolean).map((line) => `<div>· ${line}</div>`).join("")}</div>` : ""}</div>`;
  }).join("");
  $("#experiments-grid").innerHTML = state.config.experiments.map((exp) => `
    <div class="exp-card"><code>${escapeHtml(exp.id)}</code> <strong>${escapeHtml(exp.name)}</strong>
      <p>${escapeHtml(exp.description)}</p>
      <div>${exp.aliases.map((a) => `<span class="tag">${escapeHtml(a)}</span>`).join("")}</div>
      <div class="metric-list">${Object.entries(exp.baseline).map(([k, v]) => `<span>${escapeHtml(k)}=${escapeHtml(v)}</span>`).join("")}</div>
    </div>`).join("");
}

function addMessage(html, cls) {
  const wrapper = document.createElement("div");
  wrapper.className = `msg ${cls}`;
  wrapper.innerHTML = html;
  $("#message-list").appendChild(wrapper);
  $("#message-list").scrollTop = $("#message-list").scrollHeight;
  return wrapper;
}

function renderSteps(steps) {
  for (const step of steps) {
    if (step.role === "assistant") {
      if (step.content) addMessage(`<div class="msg-head">ASSISTANT · 推理</div><div class="msg-body">${richText(step.content)}</div>`, "msg-assistant");
      for (const call of step.tool_calls || []) {
        addMessage(`<div class="tool-step"><div class="tool-head"><span>TOOL CALL · ${escapeHtml(call.name)}</span><span>→</span></div><pre>${escapeHtml(pretty(call.args))}</pre></div>`, "msg-assistant");
      }
    } else {
      addMessage(`<div class="tool-step"><div class="tool-head"><span>TOOL RESULT · ${escapeHtml(step.name)}</span><span>✓</span></div><pre>${escapeHtml(pretty(step.content)).slice(0, 4000)}</pre></div>`, "msg-assistant");
    }
  }
}

function updateSummary(data) {
  state.currentTraceId = data.trace_id;
  $("#summary-placeholder").hidden = true;
  $("#run-summary").hidden = false;
  $("#summary-trace").textContent = shortId(data.trace_id);
  $("#summary-trace").title = data.trace_id;
  $("#summary-status").textContent = data.trace.status;
  $("#summary-tools").textContent = data.trace.tool_calls;
  $("#summary-llm").textContent = data.trace.llm_calls;
  $("#summary-tokens").textContent = fmtNum(data.trace.tokens_in + data.trace.tokens_out);
  $("#summary-ms").textContent = Math.round(data.trace.duration_ms);
  $("#trace-link").href = `/observability?trace=${data.trace_id}`;
  const lf = $("#langfuse-link");
  if (data.langfuse_url) { lf.hidden = false; lf.href = data.langfuse_url; } else { lf.hidden = true; }
}

async function sendMessage() {
  const input = $("#prompt-input");
  const message = input.value.trim();
  if (!message || $("#send-btn").disabled) return;
  input.value = "";
  $("#send-btn").disabled = true;
  $("#run-badge").textContent = "RUNNING";
  addMessage(`<div class="msg-head">YOU</div><div class="msg-body">${escapeHtml(message)}</div>`, "msg-user msg");
  const thinking = document.createElement("div");
  thinking.className = "thinking";
  thinking.textContent = "Agent 正在规划工具调用…";
  $("#message-list").appendChild(thinking);
  try {
    const data = await api("/api/agent/invoke", { method: "POST", body: JSON.stringify({ message }) });
    thinking.remove();
    renderSteps(data.steps);
    updateSummary(data);
    $("#run-badge").textContent = "DONE";
    toast(`完成：${data.trace.tool_calls} 次工具调用 / ${data.trace.llm_calls} 次 LLM 调用`);
  } catch (error) {
    thinking.remove();
    $("#run-badge").textContent = "ERROR";
    addMessage(`<div class="msg-head">ERROR</div><div class="msg-body">${escapeHtml(error.message)}</div>`, "msg-assistant");
  } finally {
    $("#send-btn").disabled = false;
    $("#message-list").scrollTop = $("#message-list").scrollHeight;
  }
}

function renderMetrics(metrics) {
  const cards = [
    ["Trace 总数", metrics.total_traces, ""],
    ["成功率", metrics.total_traces ? Math.round(metrics.successful_traces / metrics.total_traces * 100) + "%" : "—", ""],
    ["工具调用", fmtNum(metrics.tool_calls), "次"],
    ["LLM 调用", fmtNum(metrics.llm_calls), "次"],
    ["Token 总量", fmtNum(metrics.tokens_in + metrics.tokens_out), ""],
    ["平均耗时", fmtNum(metrics.avg_duration_ms), "ms"],
    ["P95 耗时", fmtNum(metrics.p95_duration_ms), "ms"],
    ["用户反馈", metrics.avg_feedback ?? "—", "/ 5"],
  ];
  $("#metrics-grid").innerHTML = cards.map(([label, value, unit]) => `<div class="metric-card"><span>${label}</span><strong>${value}</strong><small>${unit}</small></div>`).join("");
  const max = Math.max(1, ...metrics.tool_breakdown.map((t) => t.count));
  $("#tool-chart").innerHTML = metrics.tool_breakdown.length
    ? metrics.tool_breakdown.map((t) => `<div class="bar-row"><span class="bar-label">${escapeHtml(t.name)}</span><div class="bar-track"><div class="bar-fill" style="width:${t.count / max * 100}%"></div></div><span class="bar-value">${t.count}</span></div>`).join("")
    : `<div class="empty-state">暂无工具调用数据，去实验台发送一条消息试试。</div>`;
}

function renderTraces() {
  const keyword = $("#trace-search").value.trim().toLowerCase();
  const rows = state.traces.filter((t) => !keyword || t.trace_id.toLowerCase().includes(keyword) || JSON.stringify(t.input).toLowerCase().includes(keyword));
  $("#trace-list").innerHTML = rows.length ? rows.map((t) => `
    <tr data-trace="${t.trace_id}" class="${state.selectedTraceId === t.trace_id ? "selected" : ""}">
      <td class="mono">${fmtTime(t.created_at)}</td>
      <td>${escapeHtml(typeof t.input === "string" ? t.input : (t.input?.messages?.[0]?.content || JSON.stringify(t.input)).slice(0, 70))}</td>
      <td><span class="status-pill status-${t.status}">${t.status}</span></td>
      <td class="mono">${t.tool_calls} / ${t.llm_calls}</td>
      <td class="mono">${Math.round(t.duration_ms)}ms</td>
      <td>${t.feedback_score ?? "—"}</td>
    </tr>`).join("") : `<tr><td colspan="6"><div class="empty-state">没有匹配的 Trace</div></td></tr>`;
  document.querySelectorAll("#trace-list tr[data-trace]").forEach((row) => row.addEventListener("click", () => selectTrace(row.dataset.trace)));
}

async function selectTrace(traceId) {
  state.selectedTraceId = traceId;
  renderTraces();
  $("#detail-sub").textContent = shortId(traceId);
  const trace = await api(`/api/traces/${traceId}`);
  renderTraceDetail(trace);
}

function renderTraceDetail(trace) {
  const obsById = new Map(trace.observations.map((o) => [o.obs_id, o]));
  const depth = (obs) => { let d = 0, node = obs; while (node?.parent_obs_id && obsById.has(node.parent_obs_id) && d < 8) { node = obsById.get(node.parent_obs_id); d++; } return d; };
  const spans = trace.observations.map((obs) => `
    <div class="span-row" data-type="${obs.type}" data-level="${obs.level}" style="margin-left:${depth(obs) * 6}px">
      <div class="span-top"><span class="span-kind">${obs.type}</span><span class="span-name">${escapeHtml(obs.name)}</span>
      ${obs.model ? `<span class="span-kind">${escapeHtml(obs.model)}</span>` : ""}
      ${obs.level === "ERROR" ? `<span class="status-pill status-error">ERROR</span>` : ""}
      <span class="span-ms">${Math.round(obs.duration_ms)}ms · in ${obs.tokens_in} / out ${obs.tokens_out}</span></div>
      ${obs.input != null ? `<pre class="json">INPUT\n${escapeHtml(pretty(obs.input)).slice(0, 2500)}</pre>` : ""}
      ${obs.output != null ? `<pre class="json">OUTPUT\n${escapeHtml(pretty(obs.output)).slice(0, 2500)}</pre>` : ""}
    </div>`).join("");
  $("#trace-detail").innerHTML = `
    <div class="detail-head"><div><strong>${escapeHtml(trace.name)}</strong><div><code title="${trace.trace_id}">${trace.trace_id}</code></div></div>
      <span class="status-pill status-${trace.status}">${trace.status}</span></div>
    <div class="detail-head"><span class="span-kind">用户输入</span><span style="font-size:12px">${escapeHtml(typeof trace.input === "string" ? trace.input : JSON.stringify(trace.input))}</span></div>
    <div class="score-box"><span>用户反馈：</span>
      <button data-score="5">好评 (5)</button><button data-score="1">待改进 (1)</button>
      ${trace.feedback_score != null ? `<span class="feedback">当前 ${trace.feedback_score} 分</span>` : ""}
      ${trace.langfuse_url ? `<a class="ghost-btn" href="${trace.langfuse_url}" target="_blank" rel="noreferrer">在 Langfuse 打开 →</a>` : ""}
    </div>
    <div class="timeline">${spans || `<div class="empty-state">暂无 observation</div>`}</div>`;
  $("#trace-detail").querySelectorAll("[data-score]").forEach((button) => button.addEventListener("click", async () => {
    try {
      await api(`/api/traces/${trace.trace_id}/score`, { method: "POST", body: JSON.stringify({ value: Number(button.dataset.score), comment: "web-demo" }) });
      toast("反馈已写入本地记录与 Langfuse score");
      await selectTrace(trace.trace_id);
    } catch (error) { toast(error.message); }
  }));
}

async function loadObservability() {
  try {
    const [metrics, traceData] = await Promise.all([api("/api/metrics"), api("/api/traces?limit=100")]);
    state.metrics = metrics;
    state.traces = traceData.traces;
    renderMetrics(metrics);
    renderTraces();
    const fromUrl = new URLSearchParams(location.search).get("trace");
    if (fromUrl && state.traces.some((t) => t.trace_id === fromUrl) && state.selectedTraceId !== fromUrl) await selectTrace(fromUrl);
  } catch (error) { toast(error.message); }
}

async function loadEvalConfig() {
  try {
    const data = await api("/api/evals/cases");
    const c = data.config;
    $("#eval-config").innerHTML = `基于 <code>${escapeHtml(c.library)}</code> 的轨迹评测：匹配模式 <code>${escapeHtml(c.match_mode)}</code>，参数模式 <code>${escapeHtml(c.args_match_mode)}</code>，延迟预算 <code>${c.latency_budget_ms}ms</code>；共 ${data.cases.length} 条用例。`;
  } catch (error) { toast(error.message); }
}

function renderEvalMetrics(summary) {
  const cards = [
    ["通过率", summary.total ? Math.round(summary.pass_rate * 100) + "%" : "—", ""],
    ["通过 / 总数", `${summary.passed} / ${summary.total}`, ""],
    ["平均得分", summary.avg_score || "—", "/ 1"],
    ["轨迹匹配", summary.trajectory_passed, "条"],
    ["回答命中", summary.answer_passed, "条"],
    ["平均耗时", fmtNum(summary.avg_latency_ms), "ms"],
  ];
  $("#eval-metrics").innerHTML = cards.map(([label, value, unit]) => `<div class="metric-card"><span>${label}</span><strong>${value}</strong><small>${unit}</small></div>`).join("");
  $("#eval-last-run").textContent = summary.last_run_at ? `最近运行 ${fmtTime(summary.last_run_at)}` : "尚未运行";
}

function renderEvalList() {
  $("#eval-list").innerHTML = state.evalResults.length ? state.evalResults.map((item) => `
    <tr data-eval="${item.id}" class="${state.selectedEvalId === item.id ? "selected" : ""}">
      <td class="mono">${escapeHtml(item.case_id)}</td>
      <td>${escapeHtml(item.category)}</td>
      <td>${escapeHtml(item.prompt)}</td>
      <td><span class="status-pill status-${item.status === "pass" ? "pass" : "fail"}">${item.status}</span></td>
      <td class="mono">${item.score.toFixed(2)}</td>
      <td><span class="status-pill status-${item.trajectory_pass ? "pass" : "fail"}">轨迹</span>
          <span class="status-pill status-${item.answer_pass ? "pass" : "fail"}">回答</span>
          <span class="status-pill status-${item.latency_pass ? "pass" : "fail"}">延迟</span></td>
      <td class="mono">${Math.round(item.latency_ms)}ms</td>
    </tr>`).join("") : `<tr><td colspan="7"><div class="empty-state">还没有评测结果，点击右上角「运行全部评测」。</div></td></tr>`;
  document.querySelectorAll("#eval-list tr[data-eval]").forEach((row) => row.addEventListener("click", () => selectEval(row.dataset.eval)));
}

function selectEval(id) {
  const item = state.evalResults.find((r) => r.id === id);
  if (!item) return;
  state.selectedEvalId = id;
  renderEvalList();
  const detail = item.trajectory_detail || {};
  const answer = item.answer_detail || {};
  $("#eval-detail").innerHTML = `
    <div class="detail-head"><div><strong>${escapeHtml(item.case_id)} · ${escapeHtml(item.category)}</strong>
      <div>${escapeHtml(item.description || item.prompt)}</div></div>
      <span class="status-pill status-${item.status === "pass" ? "pass" : "fail"}">${item.status} · ${item.score.toFixed(2)}</span></div>
    <div class="eval-checks">
      <div class="eval-check ${detail.score ? "" : "bad"}">轨迹匹配 <strong>${detail.score ? "通过" : "未通过"}</strong> <span class="span-kind">${escapeHtml(detail.key || "agentevals")}</span></div>
      <div class="eval-check ${item.answer_pass ? "" : "bad"}">回答关键词 <strong>${item.answer_pass ? "全部命中" : "缺失 " + (answer.missing || []).length + " 项"}</strong></div>
      <div class="eval-check ${item.latency_pass ? "" : "bad"}">延迟预算 <strong>${Math.round(item.latency_ms)}ms</strong></div>
    </div>
    <div class="score-box"><span>对应 Trace：</span><a class="ghost-btn" href="/observability?trace=${item.trace_id}">${shortId(item.trace_id)} →</a>
      ${item.error ? `<span class="status-pill status-fail">${escapeHtml(item.error)}</span>` : ""}</div>
    <div class="eval-pair">
      <div><h4>预期轨迹（reference_outputs）</h4><pre class="json">${escapeHtml(pretty(detail.expected))}</pre></div>
      <div><h4>实际轨迹（outputs）</h4><pre class="json">${escapeHtml(pretty(detail.actual))}</pre></div>
    </div>
    <h4>回答关键词</h4><pre class="json">命中：${escapeHtml((answer.found || []).join(", ") || "无")}\n缺失：${escapeHtml((answer.missing || []).join(", ") || "无")}\n\n回答：${escapeHtml(answer.answer || "").slice(0, 2000)}</pre>`;
}

async function loadEvals() {
  await loadEvalConfig();
  try {
    const data = await api("/api/evals");
    state.evalResults = data.results;
    renderEvalMetrics(data.summary);
    renderEvalList();
    if (state.selectedEvalId && state.evalResults.some((r) => r.id === state.selectedEvalId)) selectEval(state.selectedEvalId);
  } catch (error) { toast(error.message); }
}

async function runEvals() {
  const button = $("#run-evals");
  button.disabled = true;
  button.textContent = "评测运行中…";
  $("#run-badge").textContent = "EVALUATING";
  try {
    const data = await api("/api/evals/run", { method: "POST" });
    toast(`评测完成：${data.summary.passed}/${data.summary.total} 通过`);
    await loadEvals();
    if (state.evalResults.length) selectEval(state.evalResults[0].id);
  } catch (error) { toast(error.message); }
  finally {
    button.disabled = false;
    button.textContent = "运行全部评测";
    $("#run-badge").textContent = "READY";
  }
}

$("#send-btn").addEventListener("click", sendMessage);
$("#prompt-input").addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.metaKey || event.ctrlKey)) { event.preventDefault(); sendMessage(); }
});
$("#clear-chat").addEventListener("click", () => {
  $("#message-list").innerHTML = `<div class="welcome"><div class="welcome-icon">S</div><div><strong>仿真实验助手已就绪</strong><p>试试上面的示例问题，或直接输入实验 ID。</p></div></div>`;
});
$("#refresh-btn").addEventListener("click", loadObservability);
$("#trace-search").addEventListener("input", renderTraces);
$("#auto-refresh").addEventListener("change", () => { if ($("#auto-refresh").checked) loadObservability(); });
$("#run-evals").addEventListener("click", runEvals);
$("#refresh-evals").addEventListener("click", loadEvals);
document.querySelectorAll(".nav a").forEach((a) => a.addEventListener("click", (event) => { event.preventDefault(); navigate(a.getAttribute("href")); }));
window.addEventListener("popstate", renderPage);

(async function init() {
  await loadConfig();
  renderPage();
  setInterval(() => { if (location.pathname.startsWith("/observability") && $("#auto-refresh").checked) loadObservability(); }, 5000);
})();
