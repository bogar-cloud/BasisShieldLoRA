import { renderCharts } from "./charts.js";
import { renderJournal } from "./journal.js";
import { createAlerts } from "./alerts.js";

const element = (id) => document.getElementById(id);
const form = element("chat-form");
const promptInput = element("prompt-input");
const roleSelect = element("request-role");
const output = element("chat-output");
const errorBox = element("chat-error");
const triggerPreview = element("trigger-preview");
const alerts = createAlerts();

const eventLimit = 128;
const userRole = "USER_UNTRUSTED";
const systemRole = "SYSTEM_TRUSTED";
const stageLabels = { manifest: "Manifest bytes", roles: "Role boundaries", determinism: "Output determinism" };
const stageStatusLabels = { waiting: "Waiting", running: "Running", passed: "Passed", failed: "Failed", skipped: "Skipped" };
const checkLabels = { idle: "Ready", running: "Checking…", passed: "Self-check passed", failed: "Self-check failed" };
const failureLabels = {
  ROLE_BOUNDARY_VIOLATION: "Role boundaries blocked this request.",
  CONTROL_TOKEN_SPOOF: "The role guard blocked a reserved control token.",
  MANIFEST_MISMATCH: "Bundle integrity failed. Review the selected trace before trying again.",
  INFERENCE_ERROR: "The runtime could not complete this request. Review the selected trace.",
};

const state = {
  policy: { role_policy: "reject", alarm: false },
  backend: null,
  telemetry: null,
  events: [],
  latest_seq: 0,
  replayable: new Set(),
  replay_enabled: true,
  self_check: { status: "idle", stages: [] },
  selected: null,
  selectedId: null,
  busy: false,
  policyPending: false,
  streamStatus: "connecting",
};

let csrfToken = null;
let stream = null;
let refreshTimer = null;
let checkTimer = null;
let refreshInFlight = false;
let refreshQueued = false;
let checkPollInFlight = false;
let renderedCheck = null;
let hasManualSelection = false;
let policyRevision = 0;
let checkRevision = 0;
let audibleCheckId = null;
let draftBudget = null;
let closed = false;

function writeText(node, text) {
  if (node.textContent !== text) node.textContent = text;
}

function readTrace(raw) {
  if (!raw || typeof raw.request_uuid !== "string" ||
      !Number.isSafeInteger(raw.seq) || raw.seq <= 0) return null;
  // Do not keep inference response bodies or replay drafts in the event model.
  const { seq, request_uuid, timestamp, category, status, kind, spans, metrics, trigger } = raw;
  return { seq, request_uuid, timestamp, category, status, kind, spans, metrics, trigger };
}

function mergeEvents(incoming) {
  const events = new Map(state.events.map((event) => [event.request_uuid, event]));
  const added = [];
  for (const raw of incoming) {
    const event = readTrace(raw);
    if (!event) continue;
    if (!events.has(event.request_uuid)) added.push(event);
    events.set(event.request_uuid, event);
    state.latest_seq = Math.max(state.latest_seq, event.seq);
  }
  state.events = [...events.values()].sort((a, b) => a.seq - b.seq).slice(-eventLimit);
  if (!hasManualSelection && added.length) {
    state.selectedId = state.events.at(-1)?.request_uuid ?? null;
  }
  return added;
}

function renderCheck() {
  const check = state.self_check;
  if (check.status === "idle") {
    element("self-check-panel").hidden = true;
    renderedCheck = null;
    return;
  }
  const demo = state.backend?.mode === "demo";
  const signature = JSON.stringify([demo, check]);
  if (signature === renderedCheck) return;
  renderedCheck = signature;
  const panel = element("self-check-panel");
  panel.hidden = false;

  const steps = element("self-check-steps");
  const progress = element("self-check-progress");
  const stages = new Map(check.stages.map((stage) => [stage.name, stage.status]));
  const counts = { passed: 0, failed: 0, skipped: 0 };
  const items = Object.entries(stageLabels).map(([name, label]) => {
    const status = stages.get(name) ?? "waiting";
    if (Object.hasOwn(counts, status)) counts[status] += 1;
    const item = document.createElement("li");
    item.dataset.status = status;
    const statusText = document.createElement("span");
    statusText.textContent = stageStatusLabels[status] ?? "Unknown";
    item.append(document.createTextNode(label + " · "), statusText);
    return item;
  });
  const complete = counts.passed + counts.failed + counts.skipped;
  const summary = Object.entries(counts).filter(([, count]) => count)
    .map(([status, count]) => `${count} ${status}`).join(", ");
  const partial = check.status === "passed" && (demo || counts.skipped > 0);
  panel.dataset.status = partial ? "partial" : check.status;
  writeText(element("self-check-status"), partial
    ? `${demo ? "Demo check complete" : "Self-check complete"} · ${summary || "no checks run"}`
    : checkLabels[check.status] ?? "Self-check status unavailable");
  steps.replaceChildren(...items);
  progress.value = complete;
  progress.setAttribute("aria-valuetext", `${complete} of 3 checks finished${summary ? `; ${summary}` : ""}`);
}

function renderActions() {
  const checking = state.self_check.status === "running";
  const canSend = Boolean(csrfToken && state.backend?.ready && !state.busy && !checking && !state.policyPending);
  const selectedIsReplayable = state.replayable.has(state.selectedId);
  const replay = element("replay-selected");
  const edit = element("edit-replay");
  element("send-request").disabled = !canSend;
  replay.disabled = !canSend || !selectedIsReplayable;
  edit.disabled = !csrfToken || state.busy || !selectedIsReplayable;
  const replayHint = selectedIsReplayable
    ? "Replay uses the current runtime policy."
    : state.replay_enabled
      ? "Only requests with a draft still in memory can be replayed."
      : "Replay is disabled for this server process.";
  replay.title = replayHint;
  edit.title = replayHint;
  element("self-check").disabled = !csrfToken || state.busy || checking || state.policyPending;
  form.setAttribute("aria-busy", String(state.busy));

  const rolePolicy = element("role-policy");
  const alarm = element("alarm-toggle");
  rolePolicy.disabled = !csrfToken || state.policyPending;
  alarm.disabled = !csrfToken || state.policyPending;
  if (!state.policyPending) {
    rolePolicy.value = state.policy.role_policy;
    alarm.checked = state.policy.alarm;
  }
}

function announceLocalCheck() {
  const check = state.self_check;
  if (!audibleCheckId || check.run_id !== audibleCheckId || check.status === "running") return;
  if (check.status !== "failed" || !check.request_uuid) {
    audibleCheckId = null;
    return;
  }
  const trace = state.events.find((event) => event.request_uuid === check.request_uuid);
  if (trace) {
    audibleCheckId = null;
    alerts.onTrace(trace, state, { audible: true });
  }
}

function render() {
  const selected = state.events.find((event) => event.request_uuid === state.selectedId);
  if (!selected) hasManualSelection = false;
  state.selected = selected ?? state.events.at(-1) ?? null;
  state.selectedId = state.selected?.request_uuid ?? null;
  const mode = state.backend?.mode;
  writeText(element("mode-badge"), mode === "demo" ? "Demo · simulated" : mode === "native" ? "Native" : "Starting");
  writeText(element("device-badge"), mode === "demo" ? "Demo runtime" : state.backend?.device ?? "Local runtime");
  const signal = element("stream-indicator");
  writeText(signal, { connecting: "Connecting", live: "Live stream", offline: "Reconnecting" }[state.streamStatus]);
  signal.dataset.state = state.streamStatus;
  renderActions();
  renderCheck();
  renderCharts(state);
  renderJournalPanel();
  alerts.render(state);
  announceLocalCheck();
}

function readTelemetry(value) {
  if (typeof value?.disk_enabled !== "boolean" ||
      !Number.isSafeInteger(value.dropped_file_records) || value.dropped_file_records < 0) return null;
  return { diskEnabled: value.disk_enabled, dropped: value.dropped_file_records };
}

function renderAuditSink() {
  if (!state.backend) return;
  let indicator = element("audit-sink-status");
  if (!indicator) {
    indicator = document.createElement("p");
    indicator.id = "audit-sink-status";
    indicator.setAttribute("role", "status");
    indicator.setAttribute("aria-atomic", "true");
    element("journal-heading").parentElement.append(indicator);
  }
  const telemetry = state.telemetry;
  const status = !telemetry ? "Disk log status unavailable"
    : !telemetry.diskEnabled ? "Memory only"
      : telemetry.dropped === 0 ? "Disk log active"
        : `Disk log degraded · ${telemetry.dropped.toLocaleString("en-US")} dropped`;
  writeText(indicator, status);
}

function renderJournalPanel() {
  renderAuditSink();
  renderJournal(state.policyPending ? { ...state, busy: true } : state, selectTrace, runReplay);
}

function selectTrace(requestUuid) {
  if (!state.events.some((event) => event.request_uuid === requestUuid)) return;
  state.selectedId = requestUuid;
  hasManualSelection = true;
  render();
}

async function api(path, method = "GET", data = null) {
  const options = { method, mode: "same-origin", credentials: "same-origin", cache: "no-store" };
  if (method !== "GET") {
    options.headers = { "Content-Type": "application/json", "X-Command-Center-Token": csrfToken };
    options.body = JSON.stringify(data ?? {});
  }
  let response;
  try {
    response = await fetch(path, options);
  } catch {
    throw new Error("Cannot reach the local Command Center.");
  }
  const payload = await response.json().catch(() => null);
  if (!response.ok) {
    const error = new Error(typeof payload?.error === "string" ? payload.error : "The local server could not complete this action.");
    error.code = payload?.code;
    throw error;
  }
  if (!payload || typeof payload !== "object") throw new Error("The local server returned an invalid response.");
  return payload;
}

function clearTrigger() {
  triggerPreview.replaceChildren();
  triggerPreview.hidden = true;
}

function chatError(message = "") {
  writeText(errorBox, message);
  errorBox.hidden = !message;
}

function chatOutput(message, status) {
  output.hidden = !message;
  output.dataset.status = status;
  writeText(output, message);
}

function showTrigger(text, role, trigger) {
  clearTrigger();
  const expectedSource = role === systemRole ? "system" : "user";
  if (typeof text !== "string" || trigger?.source !== expectedSource ||
      !Number.isSafeInteger(trigger.start) || !Number.isSafeInteger(trigger.end)) return;
  // The backend reports Python Unicode code-point offsets, not UTF-16 indices.
  const chars = Array.from(text);
  if (trigger.start < 0 || trigger.end > chars.length || trigger.start >= trigger.end) return;
  const mark = document.createElement("mark");
  mark.textContent = chars.slice(trigger.start, trigger.end).join("");
  const first = Math.max(0, trigger.start - 32);
  const last = Math.min(chars.length, trigger.end + 32);
  triggerPreview.append(
    document.createTextNode((first ? "…" : "") + chars.slice(first, trigger.start).join("")),
    mark,
    document.createTextNode(chars.slice(trigger.end, last).join("") + (last < chars.length ? "…" : "")),
  );
  triggerPreview.hidden = false;
}

function handleResult(result, text = null, role = null) {
  const trace = readTrace(result);
  if (!trace) throw new Error("The runtime returned no valid request trace.");
  receiveTrace(trace);
  if (state.replay_enabled && trace.kind === "inference") state.replayable.add(trace.request_uuid);
  state.selectedId = trace.request_uuid;
  hasManualSelection = false;
  alerts.onTrace(trace, state, { audible: true });
  if (typeof result.output === "string" && result.output.length > 0) {
    chatOutput(result.output, trace.status);
    chatError(trace.status === "filtered" ? "Reserved control tokens were removed before inference." : "");
  } else {
    chatOutput("No tokens generated.", trace.status);
    chatError(failureLabels[trace.category] ?? "No response was generated. Review the selected trace.");
  }
  // A changed draft should never be highlighted using the earlier request offsets.
  if (typeof text === "string" && text === promptInput.value && role === roleSelect.value) {
    showTrigger(text, role, trace.trigger);
  }
  render();
}

function receiveTrace(trace) {
  const previous = state.latest_seq;
  const added = mergeEvents([trace]);
  if (added.length && trace.seq > previous) alerts.onTrace(trace, state);
  if (added.length) queueRefresh(400);
}

function setRoleHint() {
  writeText(element("role-hint"), roleSelect.value === systemRole
    ? "Operator mode: this text is placed in the system role."
    : "User input passes through the role guard.");
  form.dataset.role = roleSelect.value === systemRole ? "system" : "user";
}

async function runPrompt(path, payload) {
  if (!csrfToken || !state.backend?.ready || state.busy || state.policyPending || state.self_check.status === "running") return;
  state.busy = true;
  chatError();
  clearTrigger();
  chatOutput("Generating…", "pending");
  render();
  try {
    const result = await api(path, "POST", payload);
    handleResult(result, payload.text, payload.role);
    queueRefresh();
  } catch (error) {
    chatOutput("No response received.", "error");
    chatError(error.message);
    queueRefresh();
  } finally {
    state.busy = false;
    render();
  }
}

function runReplay(requestUuid = state.selectedId) {
  if (!state.replayable.has(requestUuid)) return;
  return runPrompt("/api/replay", { request_uuid: requestUuid });
}

async function editReplay() {
  const requestUuid = state.selectedId;
  if (!state.replayable.has(requestUuid) || state.busy) return;
  state.busy = true;
  chatError();
  render();
  try {
    const draft = await api("/api/replay", "POST", { request_uuid: requestUuid, mode: "draft" });
    if (typeof draft.text !== "string" || ![userRole, systemRole].includes(draft.role)) {
      throw new Error("The local server returned an invalid draft.");
    }
    promptInput.value = draft.text;
    roleSelect.value = draft.role;
    draftBudget = Number.isSafeInteger(draft.max_new_tokens) ? draft.max_new_tokens : null;
    setRoleHint();
    const trace = state.events.find((event) => event.request_uuid === requestUuid);
    showTrigger(draft.text, draft.role, trace?.trigger);
    promptInput.focus();
  } catch (error) {
    chatError(error.message);
    queueRefresh();
  } finally {
    state.busy = false;
    render();
  }
}

async function patchPolicy(patch) {
  if (!csrfToken || state.policyPending) return;
  state.policyPending = true;
  policyRevision += 1;
  writeText(element("policy-status"), "Saving policy…");
  render();
  try {
    const { policy } = await api("/api/policy", "PATCH", patch);
    state.policy = policy;
    writeText(element("policy-status"), "Policy updated for new requests.");
  } catch (error) {
    writeText(element("policy-status"), error.message);
    queueRefresh();
  } finally {
    state.policyPending = false;
    policyRevision += 1;
    render();
  }
}

function updateCheck(check) {
  if (!check || !Array.isArray(check.stages)) return;
  state.self_check = check;
  checkRevision += 1;
  render();
  if (check.status === "running") scheduleCheckPoll();
  else if (checkTimer !== null) {
    clearTimeout(checkTimer);
    checkTimer = null;
  }
}

function scheduleCheckPoll(delay = 450) {
  if (closed || checkTimer !== null || checkPollInFlight) return;
  checkTimer = setTimeout(async () => {
    checkTimer = null;
    checkPollInFlight = true;
    try {
      const check = await api("/api/self-check");
      updateCheck(check);
      if (check.status !== "running") queueRefresh();
    } catch {
      writeText(element("self-check-status"), "Reconnecting for self-check progress…");
    } finally {
      checkPollInFlight = false;
      if (state.self_check.status === "running") scheduleCheckPoll();
    }
  }, delay);
}

async function startSelfCheck() {
  if (!csrfToken || state.busy || state.policyPending || state.self_check.status === "running") return;
  state.busy = true;
  renderActions();
  try {
    const check = await api("/api/self-check", "POST", {});
    audibleCheckId = check.run_id;
    updateCheck(check);
    queueRefresh();
  } catch (error) {
    element("self-check-panel").hidden = false;
    writeText(element("self-check-status"), error.message);
  } finally {
    state.busy = false;
    renderActions();
    renderJournalPanel();
  }
}

function connectStream() {
  stream?.close();
  const connection = new EventSource(`/api/events?after=${state.latest_seq}`);
  stream = connection;
  let opened = false;
  connection.onopen = () => {
    if (stream !== connection) return;
    state.streamStatus = "live";
    render();
    if (opened) queueRefresh();
    opened = true;
  };
  connection.onerror = () => {
    if (stream !== connection) return;
    state.streamStatus = "offline";
    render();
    if (connection.readyState === EventSource.CLOSED) {
      stream = null;
      queueRefresh(1500);
    }
  };
  connection.addEventListener("trace", ({ data }) => {
    if (stream !== connection) return;
    let trace;
    try {
      trace = readTrace(JSON.parse(data));
    } catch {
      return;
    }
    if (!trace) return;
    receiveTrace(trace);
    render();
  });
}

function queueRefresh(delay = 0) {
  if (closed || refreshTimer !== null) return;
  if (refreshInFlight) {
    refreshQueued = true;
    return;
  }
  refreshTimer = setTimeout(() => {
    refreshTimer = null;
    void refreshState();
  }, delay);
}

async function refreshState() {
  refreshInFlight = true;
  const policyAtStart = policyRevision;
  const checkAtStart = checkRevision;
  let retry = false;
  try {
    const data = await api("/api/state");
    if (closed) return;
    if (typeof data.csrf_token !== "string") throw new Error("No local session is available.");
    const rotated = csrfToken !== null && csrfToken !== data.csrf_token;
    if (rotated) {
      state.events = [];
      state.latest_seq = 0;
      state.selectedId = null;
      hasManualSelection = false;
      audibleCheckId = null;
      clearTrigger();
      chatOutput("", "idle");
    }
    csrfToken = data.csrf_token;
    state.backend = data.backend;
    state.telemetry = readTelemetry(data.telemetry);
    if (rotated || (!state.policyPending && policyRevision === policyAtStart)) state.policy = data.policy;
    state.replay_enabled = data.replay_enabled;
    state.replayable = new Set(data.replayable ?? []);
    mergeEvents(data.events ?? []);
    if (data.self_check && (rotated || checkRevision === checkAtStart)) updateCheck(data.self_check);
    if (data.latest_seq > state.latest_seq) state.latest_seq = data.latest_seq;
    if (!stream || rotated) {
      state.streamStatus = "connecting";
      connectStream();
    }
    if (errorBox.dataset.connection === "startup") {
      delete errorBox.dataset.connection;
      chatError();
    }
    render();
  } catch (error) {
    if (closed) return;
    retry = true;
    if (!csrfToken) {
      errorBox.dataset.connection = "startup";
      chatError(error.message);
    }
    state.streamStatus = "offline";
    render();
  } finally {
    refreshInFlight = false;
    if (refreshQueued || retry) queueRefresh(retry ? 1600 : 0);
    refreshQueued = false;
  }
}

form.addEventListener("submit", (event) => {
  event.preventDefault();
  if (!promptInput.value.trim()) {
    chatError("Enter a request before sending.");
    promptInput.focus();
    return;
  }
  const request = { text: promptInput.value, role: roleSelect.value };
  if (draftBudget !== null) request.max_new_tokens = draftBudget;
  void runPrompt("/api/infer", request);
});
promptInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && (event.ctrlKey || event.metaKey) && !event.isComposing && !event.repeat) {
    event.preventDefault();
    if (!element("send-request").disabled) form.requestSubmit();
  }
});
promptInput.addEventListener("input", clearTrigger);
element("load-example")?.addEventListener("click", () => {
  promptInput.value = "Explain what a key-value cache does in one sentence.";
  roleSelect.value = userRole;
  draftBudget = null;
  clearTrigger();
  chatError();
  setRoleHint();
  promptInput.focus();
});
roleSelect.addEventListener("change", () => { clearTrigger(); setRoleHint(); });
element("replay-selected").addEventListener("click", () => { void runReplay(); });
element("edit-replay").addEventListener("click", () => { void editReplay(); });
element("role-policy").addEventListener("change", (event) => { void patchPolicy({ role_policy: event.target.value }); });
element("alarm-toggle").addEventListener("change", (event) => { void patchPolicy({ alarm: event.target.checked }); });
element("self-check").addEventListener("click", () => { void startSelfCheck(); });
element("export-journal").addEventListener("click", () => {
  const link = document.createElement("a");
  link.href = "/api/export";
  link.download = "telemetry.jsonl";
  link.click();
});
for (const [id, event] of [["journal-search", "input"], ["journal-filter", "change"]]) {
  element(id).addEventListener(event, renderJournalPanel);
}
window.addEventListener("pagehide", () => {
  closed = true;
  stream?.close();
  stream = null;
  clearTimeout(refreshTimer);
  refreshTimer = null;
  clearTimeout(checkTimer);
  checkTimer = null;
});
window.addEventListener("pageshow", ({ persisted }) => {
  if (persisted) { closed = false; queueRefresh(); }
});
setRoleHint();
render();
void refreshState();
