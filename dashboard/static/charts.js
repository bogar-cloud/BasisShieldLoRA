/** Numeric observability views. Values come from the trace or the sampled backend state. */
const SVG = "http://www.w3.org/2000/svg";
const svgNode = (tag, properties = {}) => {
  const node = document.createElementNS(SVG, tag);
  for (const [key, value] of Object.entries(properties)) node.setAttribute(key, value);
  return node;
};
const byId = (id) => document.getElementById(id);
const isNumber = (value) => typeof value === "number" && Number.isFinite(value) && value >= 0;
const numberFormat = new Intl.NumberFormat("en-US", { maximumFractionDigits: 2 });
const intFormat = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
const text = (id, value) => {
  const node = byId(id);
  if (node && node.textContent !== value) node.textContent = value;
};
const format = (value) => numberFormat.format(value);
const formatMib = (value) => isNumber(value) ? `${format(value)} MiB` : "Not measured";
const clock = (value) => isNumber(value) ? `${format(value)} ms` : "Not measured";
const tickerStates = new WeakMap();
const traceKeys = new WeakMap();
const sparkKeys = new WeakMap();

const PHASES = new Map([
  ["queue", ["Queue", "var(--dim)"]],
  ["manifest_check", ["Manifest", "var(--steel)"]],
  ["role_guard", ["Role guard", "var(--amber)"]],
  ["tokenize", ["Tokenize", "#e7a9cf"]],
  ["prefill", ["Prefill", "#7ddad5"]],
  ["decode", ["Decode", "var(--green)"]],
  ["determinism", ["Determinism", "#b9a2ff"]],
]);

const KINDS = new Map([
  ["inference", "Inference"],
  ["startup", "Startup verification"],
  ["self_check", "Self-check"],
]);

/** One short, cancellable transition. The accessibility label is never interpolated. */
function ticker(id, value, { unit = "", digits = 1, simulated = false, label = "" } = {}) {
  const node = byId(id);
  if (!node) return;
  const target = isNumber(value) ? value : null;
  const formatter = new Intl.NumberFormat("en-US", {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
  const result = target === null ? "–" : formatter.format(target);
  const known = tickerStates.get(node);
  const caption = target === null ? "Not measured" : `${simulated ? "Simulated " : ""}${label}${label ? ": " : ""}${result}${unit ? ` ${unit}` : ""}`;
  if (node.getAttribute("aria-label") !== caption) node.setAttribute("aria-label", caption);
  if (known?.target === target && known.digits === digits) return;
  node.setAttribute("aria-live", "off");
  if (known?.frame !== undefined) cancelAnimationFrame(known.frame);
  const state = { target, digits, visible: known?.visible ?? target, frame: undefined };
  tickerStates.set(node, state);
  if (
    target === null || known?.visible == null || known.visible === target ||
    typeof matchMedia !== "function" || matchMedia("(prefers-reduced-motion: reduce)").matches
  ) {
    state.visible = target;
    node.textContent = result;
    return;
  }
  const start = known.visible;
  const started = performance.now();
  const animate = (now) => {
    const t = Math.min(1, Math.max(0, (now - started) / 230));
    const eased = 1 - (1 - t) ** 3;
    state.visible = start + (target - start) * eased;
    node.textContent = t === 1 ? result : formatter.format(state.visible);
    state.frame = t < 1 ? requestAnimationFrame(animate) : undefined;
  };
  state.frame = requestAnimationFrame(animate);
}

function metricCaption(id, label) {
  const caption = byId(id)?.closest(".metric")?.querySelector(".metric-caption");
  if (caption && caption.textContent !== label) caption.textContent = label;
}

function svgTitle(svg, label) {
  const title = svgNode("title");
  title.textContent = label;
  svg.setAttribute("aria-label", label);
  return title;
}

function sparkline(id, values, label, unit, simulated) {
  const svg = byId(id);
  if (!svg) return;
  const key = `${simulated}:${values.join(",")}`;
  if (sparkKeys.get(svg) === key) return;
  sparkKeys.set(svg, key);
  const points = values.filter(isNumber);
  const prefix = simulated ? "Demo · " : "";
  if (points.length === 0) {
    svg.replaceChildren(svgTitle(svg, `${prefix}${label}: no measurements yet`));
    return;
  }
  // Missing values break the stroke rather than being presented as zero.
  const lo = Math.min(...points);
  const hi = Math.max(...points);
  const x = (index) => (values.length > 1 ? 3 + index * 122 / (values.length - 1) : 64);
  const y = (value) => hi === lo ? 25 : 39 - (value - lo) * 31 / (hi - lo);
  const description = `${prefix}${label}, ${points.length} ${points.length === 1 ? "sample" : "samples"}. Last ${format(points.at(-1))} ${unit}; range ${format(lo)} to ${format(hi)} ${unit}.`;
  const nodes = [svgTitle(svg, description)];
  const positions = [];
  let line = "";
  let resumed = false;
  values.forEach((value, index) => {
    if (!isNumber(value)) { resumed = false; return; }
    positions.push([x(index), y(value)]);
    line += `${resumed ? " L" : " M"}${x(index)} ${y(value)}`;
    resumed = true;
  });
  if (positions.length > 1) nodes.push(svgNode("path", {
    d: line.trim(), fill: "none", stroke: "currentColor", "stroke-width": "1.25", "stroke-linecap": "round", "stroke-linejoin": "round",
  }));
  const last = positions.at(-1);
  nodes.push(svgNode("circle", { cx: last[0], cy: last[1], r: 2.25, fill: "currentColor" }));
  svg.replaceChildren(...nodes);
}

function latestMeasured(events, key) {
  return events.findLast((event) => isNumber(event.metrics?.[key]))?.metrics[key] ?? null;
}

function renderMetrics(events, simulated) {
  const requests = events.filter((event) => event.kind === "inference");
  const ttft = latestMeasured(requests, "ttft_ms");
  const throughput = latestMeasured(requests, "tokens_per_s");
  const peak = latestMeasured(requests, "peak_vram_mib");
  ticker("metric-ttft", ttft, { unit: "ms", digits: 1, simulated, label: "time to first token" });
  ticker("metric-throughput", throughput, { unit: "tok/s", digits: 1, simulated, label: "throughput" });
  ticker("metric-vram", peak, { unit: "MiB", digits: 0, simulated, label: "device-wide peak VRAM" });
  ticker("metric-requests", requests.length, { digits: 0, label: "retained inference requests" });
  metricCaption("metric-ttft", ttft === null ? "Not measured yet" : simulated ? "Simulated first-token latency" : "Last measured request");
  metricCaption("metric-throughput", throughput === null ? "Not measured yet" : simulated ? "Simulated throughput" : "Generation includes prefill");
  metricCaption("metric-vram", peak === null ? "Not measured yet" : simulated ? "Simulated device-wide peak" : "Sampled device-wide peak");
  const recent = requests.slice(-24);
  sparkline("ttft-chart", recent.map((event) => event.metrics?.ttft_ms), "Time to first token", "ms", simulated);
  sparkline("throughput-chart", recent.map((event) => event.metrics?.tokens_per_s), "Throughput", "tok/s", simulated);
}

function traceInfo(event, simulated) {
  const kind = KINDS.get(event.kind) ?? "Trace";
  const date = typeof event.timestamp === "string" ? new Date(event.timestamp) : null;
  const started = date && Number.isFinite(date.getTime()) ? ` · ${date.toISOString().slice(11, 19)} UTC` : "";
  const input = event.metrics?.input_tokens;
  const output = event.metrics?.output_tokens;
  const counts = isNumber(input) || isNumber(output) ?
    ` · ${isNumber(input) ? intFormat.format(input) : "?"} in / ${isNumber(output) ? intFormat.format(output) : "?"} out` : "";
  return `${simulated ? "Demo · " : ""}${kind}${started}${counts}`;
}

function renderWaterfall(event, simulated) {
  const timeline = byId("trace-timeline");
  if (!timeline) return;
  const key = event ? `${event.seq ?? ""}:${event.request_uuid ?? ""}:${simulated}` : "empty";
  if (traceKeys.get(timeline) === key) return;
  traceKeys.set(timeline, key);
  const empty = byId("trace-empty");
  const header = byId("trace-id");
  for (const prior of timeline.querySelectorAll(".waterfall-plot, .trace-span-inspector")) prior.remove();
  for (const [id, value] of [
    ["trace-meta", event ? traceInfo(event, simulated) : "Select a request to inspect its phases."],
    ["trace-total", clock(event?.metrics?.total_ms)],
    ["trace-id", event?.request_uuid ?? "–"],
    ["trace-category", event?.category ?? "–"],
    ["trace-status", event?.status ? event.status[0].toUpperCase() + event.status.slice(1) : "–"],
  ]) text(id, value);
  if (header) header.title = event?.request_uuid ?? "";
  const trigger = event?.trigger;
  text("trace-trigger", trigger && isNumber(trigger.start) && isNumber(trigger.end)
    ? `${trigger.source === "system" ? "System" : "User"} [${trigger.start}, ${trigger.end})`
    : "–");
  const spans = (Array.isArray(event?.spans) ? event.spans : [])
    .filter((span) => span && PHASES.has(span.name) && isNumber(span.start_ms) && isNumber(span.duration_ms))
    .sort((a, b) => a.start_ms - b.start_ms);
  if (empty) {
    empty.hidden = spans.length > 0;
    empty.textContent = event ? "No timed spans for this event" : "No trace selected yet";
  }
  if (spans.length === 0) return;

  // Separate actual overlaps into distinct lanes; gaps do not count as a phase.
  const lanes = [];
  const intervals = spans.map((span) => {
    const end = span.start_ms + span.duration_ms;
    let lane = lanes.findIndex((previous) => previous <= span.start_ms);
    if (lane < 0) lane = lanes.length;
    lanes[lane] = end;
    return { span, end, lane };
  });
  const max = Math.max(isNumber(event.metrics?.total_ms) ? event.metrics.total_ms : 0, ...intervals.map((entry) => entry.end));
  const plotWidth = 382;
  const x = (time) => 9 + (max > 0 ? time / max * plotWidth : 0);
  const top = 7;
  const laneHeight = 16;
  const axis = top + lanes.length * laneHeight + 3;
  const svg = svgNode("svg", {
    class: "waterfall-plot", viewBox: `0 0 400 ${axis + 17}`, role: "group",
    "aria-label": "Request phase timeline. Focus a span to read its start and duration.",
  });
  const inspector = document.createElement("p");
  inspector.className = "trace-span-inspector";
  inspector.setAttribute("aria-live", "polite");
  const defaultTip = event.kind === "inference"
    ? "Inspect a phase for timing. Manifest status is cached during inference."
    : "Inspect a phase for its start and duration.";
  inspector.textContent = defaultTip;

  const ticks = max > 0 ? [0, max / 4, max / 2, max * 3 / 4, max] : [0];
  const short = max >= 10000;
  for (const [i, tick] of ticks.entries()) {
    const at = x(tick);
    svg.append(svgNode("line", { x1: at, x2: at, y1: 5, y2: axis, stroke: "var(--line-strong)", "stroke-width": 0.5 }));
    const node = svgNode("text", {
      x: at, y: axis + 12, "text-anchor": i === 0 ? "start" : i === ticks.length - 1 ? "end" : "middle",
      fill: "var(--muted)", "font-size": 10, "font-family": "var(--mono)",
    });
    node.textContent = short ? `${format(tick / 1000)} s` : clock(tick);
    svg.append(node);
  }

  for (const { span, end, lane } of intervals) {
    const [label, color] = PHASES.get(span.name);
    const left = x(span.start_ms);
    const width = Math.max(0, x(end) - left);
    const y = top + lane * laneHeight;
    const hint = `${label}: starts at +${clock(span.start_ms)}, duration ${clock(span.duration_ms)}.`;
    const hit = svgNode("g", { class: "waterfall-hit", tabindex: "0", role: "img", "aria-label": hint });
    const target = svgNode("rect", {
      x: Math.max(3, left - (width < 10 ? 3 : 0)), y: y - 2,
      width: Math.min(397 - left, Math.max(10, width)), height: 15, fill: "transparent",
    });
    const visible = width >= 0.6
      ? svgNode("rect", { x: left, y, width, height: 10, rx: Math.min(2, width / 2), fill: color })
      : svgNode("line", { x1: left, x2: left, y1: y, y2: y + 10, stroke: color, "stroke-width": 1.25 });
    const title = svgNode("title");
    title.textContent = hint;
    hit.append(title, target, visible);
    hit.addEventListener("pointerenter", () => { inspector.textContent = hint; });
    hit.addEventListener("pointerleave", () => {
      if (document.activeElement !== hit) inspector.textContent = defaultTip;
    });
    hit.addEventListener("focus", () => { inspector.textContent = hint; });
    hit.addEventListener("blur", () => { inspector.textContent = defaultTip; });
    svg.append(hit);
  }

  timeline.append(svg, inspector);
}

function renderVram(hardware, simulated) {
  const { arena_mib: arena, kv_cache_mib: kv, used_vram_mib: used, free_vram_mib: free,
    total_vram_mib: total, peak_vram_mib: peak, source } = hardware;
  const chart = byId("vram-chart");
  const sampling = simulated || source === "cuda-sampled";
  // Samples are in MiB, derived from integer bytes; a tiny tolerance only
  // covers numeric formatting drift. Unknown/inconsistent samples remain unknown.
  const consistent = sampling && [used, free, total].every(isNumber) && total > 0 &&
    Math.abs(used + free - total) <= 0.01;
  // Only demo data ties the entire used/free sample and estimates to one
  // illustrative instant. A real request can release KV before the device
  // snapshot. Do not subtract model estimates from a different sample.
  const demoSplit = simulated && consistent && [arena, kv].every(isNumber) && arena + kv <= used;
  const other = demoSplit ? used - arena - kv : null;
  const estimateLane = !simulated && consistent &&
    (isNumber(arena) || isNumber(kv)) && (isNumber(arena) ? arena : 0) + (isNumber(kv) ? kv : 0) <= total;
  text("vram-arena", isNumber(arena) ? `${simulated ? "" : "≈ "}${formatMib(arena)}` : "–");
  text("vram-kv", isNumber(kv) ? `${simulated ? "" : "≈ "}${formatMib(kv)}` : "–");
  text("vram-other", other === null ? "–" : formatMib(other));
  text("vram-free", consistent ? formatMib(free) : "–");
  const subtitle = consistent
    ? simulated ? "Demo · simulated memory split"
      : estimateLane ? `${formatMib(used)} used · sample above, estimates below`
        : `${formatMib(used)} used · device-wide sample`
    : source === "cpu" ? "CPU mode · no VRAM sample"
      : "Device memory not measured";
  text("vram-caption", subtitle);
  const caption = byId("vram-caption");
  const note = [
    subtitle,
    isNumber(arena) ? `.shield arena size ${formatMib(arena)}; not a device allocation measurement` : "",
    isNumber(kv) ? `Last request KV estimate ${formatMib(kv)}` : "",
    consistent ? `Free ${formatMib(free)} of ${formatMib(total)}` : "",
    isNumber(peak) && sampling ? `${simulated ? "Simulated" : "Sampled"} device-wide peak ${formatMib(peak)}` : "",
  ].filter(Boolean).join(". ");
  if (caption) caption.title = note;
  if (!chart) return;
  const nodes = [svgTitle(chart, note)];
  const addLane = (segments, y, height, qualifier = "") => {
    let start = 0;
    for (const [label, amount, color] of segments) {
      if (!isNumber(amount)) continue;
      const width = Math.min(amount * 400 / total, Math.max(0, 400 - start));
      if (width > 0) {
        const rect = svgNode("rect", { x: start, y, width, height, fill: color });
        const title = svgNode("title");
        title.textContent = `${label}: ${formatMib(amount)}${qualifier}`;
        rect.append(title);
        nodes.push(rect);
      }
      start += width;
    }
  };
  if (consistent) {
    if (demoSplit) {
      addLane([[".shield arena", arena, "var(--green)"], ["KV-cache", kv, "#7ddad5"],
        ["Other", other, "var(--steel)"], ["Free", free, "#727586"]], 0, 12, " (simulated)");
    } else {
      addLane([["Sampled device use", used, "var(--steel)"], ["Free", free, "#727586"]],
        0, estimateLane ? 6 : 12, simulated ? " (simulated)" : "");
      if (estimateLane) {
        addLane([[".shield arena file size", arena, "var(--green)"], ["Last request KV estimate", kv, "#7ddad5"]], 8, 4,
          " (not part of the device sample)");
      }
    }
  }
  chart.replaceChildren(...nodes);
}

/** App-owned settings, chat, integrity and the journal are left untouched. */
export function renderCharts(state) {
  const events = Array.isArray(state.events) ? state.events : [];
  const backend = state.backend ?? {};
  const demo = backend.mode === "demo";
  renderMetrics(events, demo);
  renderWaterfall(state.selected ?? null, demo);
  renderVram(backend.hardware ?? {}, demo);
}
