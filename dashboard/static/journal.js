// The journal renders sanitized trace metadata, never prompt or output text.
const byId = (id) => document.getElementById(id);
const categories = Object.freeze({
  PASSED: "Passed",
  ROLE_BOUNDARY_VIOLATION: "Role boundary",
  CONTROL_TOKEN_SPOOF: "Control token",
  MANIFEST_MISMATCH: "Manifest mismatch",
  INFERENCE_ERROR: "Inference error",
});
const statuses = Object.freeze({ passed: "Passed", blocked: "Blocked", filtered: "Filtered", error: "Error" });
const kinds = Object.freeze({ inference: "Inference", startup: "Startup", self_check: "Self-check" });
const milliseconds = new Intl.NumberFormat(undefined, { maximumFractionDigits: 2 });
let previousRender = null;

function setText(node, value) {
  if (node && node.textContent !== value) node.textContent = value;
}

function known(dictionary, name, fallback) {
  return Object.hasOwn(dictionary, name) ? dictionary[name] : fallback;
}

function renderIntegrity(backend) {
  const integrity = byId("integrity-status");
  const hash = byId("manifest-hash");
  const demo = backend?.mode === "demo";
  const ready = backend?.mode === "native" && backend.ready === true;
  const digest = backend?.manifest_sha256;
  const validDigest = !demo && typeof digest === "string" && /^[a-f0-9]{64}$/i.test(digest);
  let state = "pending";
  let label = "Waiting for runtime";

  if (demo) {
    state = "demo";
    label = "Not checked in demo";
  } else if (backend?.integrity === "verified") {
    state = "passed";
    label = "Manifest verified";
  } else if (backend?.integrity === "mismatch") {
    state = "blocked";
    label = "Manifest mismatch";
  } else if (backend?.integrity === "error") {
    state = "error";
    label = "Integrity check unavailable";
  } else if (backend?.mode === "native") {
    label = "Verification pending";
  }

  if (integrity) {
    integrity.dataset.state = state;
    setText(integrity, label);
  }
  if (hash) {
    setText(hash, validDigest ? `SHA-256 ${digest.slice(0, 9)}…${digest.slice(-6)}` : "SHA-256 not available");
    const full = validDigest ? `Trusted manifest SHA-256: ${digest}` : "No trusted manifest digest available";
    hash.title = full;
    hash.setAttribute("aria-label", full);
  }
  for (const [id, key] of [["vocab-layout", "vocab"], ["prefill-layout", "prefill"]]) {
    const node = byId(id);
    if (!node) continue;
    const enabled = backend?.layouts?.[key];
    if (!ready || state !== "passed" || typeof enabled !== "boolean") {
      node.dataset.state = "pending";
      setText(node, demo || state === "blocked" ? "Not loaded" : "Unavailable");
    } else {
      node.dataset.state = enabled ? "passed" : "off";
      setText(node, enabled ? "Enabled" : "Off");
    }
  }
}

function addStatusFilter(filter) {
  if (!filter || filter.querySelector("[data-journal-status-options]")) return;
  const group = document.createElement("optgroup");
  group.label = "Status";
  group.dataset.journalStatusOptions = "";
  for (const [key, label] of Object.entries(statuses)) {
    const option = document.createElement("option");
    option.value = `status:${key}`;
    option.textContent = `Status: ${label}`;
    group.append(option);
  }
  filter.append(group);
}

function includeEvent(event, filter, words) {
  if (filter.startsWith("status:")) {
    if (event.status !== filter.slice(7)) return false;
  } else if (filter !== "all" && event.category !== filter) {
    return false;
  }
  if (!words.length) return true;
  const haystack = [
    event.request_uuid, event.timestamp, event.category, event.status, event.kind,
    known(categories, event.category, ""), known(statuses, event.status, ""), known(kinds, event.kind, ""),
  ].join(" ").toLowerCase();
  return words.every((word) => haystack.includes(word));
}

function appendTime(cell, timestamp) {
  const date = typeof timestamp === "string" ? new Date(timestamp) : null;
  if (!date || !Number.isFinite(date.valueOf())) {
    cell.textContent = "Unavailable";
    return;
  }
  const instant = date.toISOString();
  const time = document.createElement("time");
  time.dateTime = instant;
  time.textContent = instant.slice(11, 19);
  time.title = `${instant.slice(0, 10)} ${instant.slice(11, 23)} UTC`;
  time.setAttribute("aria-label", time.title);
  cell.append(time);
}

function pill(kind, status, label) {
  const node = document.createElement("span");
  node.className = `${kind}-pill`;
  node.dataset.status = Object.hasOwn(statuses, status) ? status : "unknown";
  node.textContent = label;
  return node;
}

function actionButton(action, uuid, label, describe, callback) {
  const button = document.createElement("button");
  button.type = "button";
  button.dataset.journalAction = action;
  button.dataset.journalRequest = uuid;
  button.textContent = label;
  button.setAttribute("aria-label", describe);
  button.addEventListener("click", (event) => {
    event.stopPropagation();
    callback(uuid);
  });
  return button;
}

function eventRow(event, selectedId, canReplay, replayDisabled, onSelect, onReplay) {
  const row = document.createElement("tr");
  const uuid = event.request_uuid;
  const shortId = uuid.length > 12 ? `${uuid.slice(0, 10)}…` : uuid;
  const selected = uuid === selectedId;
  const kindLabel = known(kinds, event.kind, "Request");
  const statusLabel = known(statuses, event.status, "Unknown");
  const categoryLabel = known(categories, event.category, "Unknown event");
  const [stamp, request, category, status, duration, actions] = Array.from({ length: 6 }, () =>
    document.createElement("td")
  );
  row.classList.toggle("is-selected", selected);
  row.dataset.requestUuid = uuid;
  appendTime(stamp, event.timestamp);

  const select = actionButton("select", uuid, shortId, `Inspect ${kindLabel.toLowerCase()} ${uuid}`, onSelect);
  select.title = `${kindLabel} · ${uuid}`;
  if (selected) select.setAttribute("aria-current", "true");
  request.append(select);
  row.addEventListener("click", () => onSelect(uuid));

  const eventLabel = event.category === "PASSED" ? kindLabel
    : event.kind === "inference" ? categoryLabel : `${kindLabel}: ${categoryLabel}`;
  const categoryPill = pill("event", event.status, eventLabel);
  categoryPill.title = `${kindLabel}: ${event.category ?? "unknown"}`;
  category.append(categoryPill);
  status.append(pill("status", event.status, statusLabel));
  const elapsed = event.metrics?.total_ms;
  duration.textContent = typeof elapsed === "number" && Number.isFinite(elapsed) && elapsed >= 0
    ? elapsed > 0 && elapsed < 0.01 ? "<0.01 ms" : `${milliseconds.format(elapsed)} ms`
    : "Not measured";
  if (canReplay) {
    const replay = actionButton("replay", uuid, "Replay", `Replay request ${uuid}`, onReplay);
    replay.disabled = replayDisabled;
    replay.title = "Replay retained draft with the current runtime policy";
    actions.append(replay);
  } else {
    const absent = document.createElement("span");
    absent.textContent = "–";
    absent.title = "No retained draft to replay";
    absent.setAttribute("aria-label", absent.title);
    actions.append(absent);
  }
  row.append(stamp, request, category, status, duration, actions);
  return row;
}

export function renderJournal(state, onSelect, onReplay) {
  renderIntegrity(state.backend);
  const body = byId("journal-body");
  if (!body) return;
  const search = byId("journal-search");
  const filter = byId("journal-filter");
  addStatusFilter(filter);
  const words = (search?.value ?? "").trim().toLowerCase().split(/\s+/).filter(Boolean);
  const mode = filter?.value || "all";
  const events = (state.events ?? []).filter((event) => typeof event?.request_uuid === "string");
  const visible = events.filter((event) => includeEvent(event, mode, words)).reverse();
  const selectedId = state.selected?.request_uuid ?? state.selectedId;
  const replayable = (event) => typeof onReplay === "function" && event.kind === "inference"
    && Boolean(state.replayable?.has(event.request_uuid));
  const replayDisabled = Boolean(state.busy || state.self_check?.status === "running" || !state.backend?.ready);
  const count = visible.length;
  const countLabel = count === events.length
    ? `${count} ${count === 1 ? "event" : "events"}`
    : `${count} of ${events.length} events`;
  setText(byId("journal-count"), countLabel);
  const empty = byId("journal-empty");
  if (empty) {
    empty.hidden = count > 0;
    setText(empty, events.length
      ? "No events match. Change the status or category, or clear the search."
      : "No events yet. Send a request to populate the journal.");
  }

  const signature = JSON.stringify([
    selectedId, replayDisabled,
    visible.map((event) => [
      event.request_uuid, event.seq, event.timestamp, event.category, event.status,
      event.kind, event.metrics?.total_ms, replayable(event),
    ]),
  ]);
  if (previousRender?.body === body && previousRender.signature === signature
      && previousRender.onSelect === onSelect && previousRender.onReplay === onReplay) return;
  previousRender = { body, signature, onSelect, onReplay };

  const focused = document.activeElement;
  const focusInRows = body.contains(focused);
  const restoreId = focusInRows ? focused.dataset?.journalRequest : null;
  const restoreAction = focusInRows ? focused.dataset?.journalAction : null;
  const fragment = document.createDocumentFragment();
  for (const event of visible) {
    fragment.append(eventRow(event, selectedId, replayable(event), replayDisabled, onSelect, onReplay));
  }
  let restore = null;
  if (restoreId && restoreAction) {
    const buttons = [...fragment.querySelectorAll("button[data-journal-request]")];
    restore = buttons.find((button) => !button.disabled
      && button.dataset.journalRequest === restoreId && button.dataset.journalAction === restoreAction);
    // The draft can expire or become temporarily non-replayable during a refresh.
    restore ??= buttons.find((button) => button.dataset.journalRequest === restoreId
      && button.dataset.journalAction === "select");
  }
  body.replaceChildren(fragment);
  if (focusInRows) (restore ?? search)?.focus({ preventScroll: true });
}
