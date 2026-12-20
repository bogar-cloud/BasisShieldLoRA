// The visual alarm uses redacted trace metadata. Audio is local to this tab.
const notices = {
  MANIFEST_MISMATCH: "Bundle integrity check failed. Review the trusted bundle before restarting.",
  ROLE_BOUNDARY_VIOLATION: "The role guard blocked a request. Review its trace in the event journal.",
  CONTROL_TOKEN_SPOOF: "The role guard blocked a reserved control token. Review its trace.",
};
const soundIcon = {
  muted: "M11 5 6 9H3v6h3l5 4V5Zm5 4 6 6m0-6-6 6",
  audible: "M11 5 6 9H3v6h3l5 4V5Zm4 4a4 4 0 0 1 0 6m3-9a8 8 0 0 1 0 12",
};
const minAlertIntervalMs = 1800;
const maxRecentSounds = 64;

function blockedNotice(event) {
  if (event?.status !== "blocked" || !Object.hasOwn(notices, event.category)) return "";
  return notices[event.category];
}

export function createAlerts() {
  const banner = document.getElementById("alarm-banner");
  const bannerLabel = banner?.querySelector("span");
  const muteButton = document.getElementById("mute-toggle");
  const muteLabel = muteButton?.querySelector("span");
  const muteIcon = muteButton?.querySelector("path");
  const Audio = window.AudioContext || window.webkitAudioContext;

  let muted = true;
  let context = null;
  let activeTone = null;
  let unlocking = false;
  let audioError = false;
  let toggleVersion = 0;
  let lastSound = -Infinity;
  const handled = new Set();

  function renderSoundControl() {
    if (!muteButton) return;
    const available = typeof Audio === "function";
    muteButton.disabled = !available;
    muteButton.setAttribute("aria-label", "Mute alert sound");
    muteButton.setAttribute("aria-pressed", String(muted));
    muteButton.title = !available
      ? "Alert sound is unavailable in this browser."
      : audioError
        ? "Alert sound could not start. Press to retry."
        : "Alert sound plays only for new blocked requests when the visual alarm is enabled.";
    if (muteLabel) {
      muteLabel.textContent = !available ? "Sound unavailable" : unlocking
        ? "Enabling sound…" : muted ? "Sound off" : "Sound on";
    }
    muteIcon?.setAttribute("d", muted ? soundIcon.muted : soundIcon.audible);
  }

  function stopTone() {
    const tone = activeTone;
    activeTone = null;
    if (!tone) return;
    tone.oscillator.onended = null;
    try { tone.oscillator.stop(); } catch { /* It may already have ended. */ }
    tone.oscillator.disconnect();
    tone.gain.disconnect();
  }

  function setMuted(value) {
    toggleVersion += 1;
    unlocking = false;
    muted = value !== false;
    audioError = false;
    if (muted) stopTone();
    renderSoundControl();
  }

  async function unlockAudio() {
    if (typeof Audio !== "function" || navigator.userActivation?.isActive === false) return false;
    try {
      if (!context || context.state === "closed") context = new Audio();
      if (context.state !== "running") await context.resume();
      return context.state === "running";
    } catch {
      return false;
    }
  }

  function playTone() {
    const now = performance.now();
    if (now - lastSound < minAlertIntervalMs || context?.state !== "running") return;
    stopTone();
    try {
      const t = context.currentTime;
      const oscillator = context.createOscillator();
      const gain = context.createGain();
      activeTone = { oscillator, gain };
      oscillator.type = "sine";
      oscillator.frequency.setValueAtTime(460, t);
      oscillator.frequency.setValueAtTime(620, t + 0.1);
      gain.gain.setValueAtTime(0, t);
      gain.gain.linearRampToValueAtTime(0.055, t + 0.025);
      gain.gain.exponentialRampToValueAtTime(0.001, t + 0.19);
      gain.gain.linearRampToValueAtTime(0, t + 0.22);
      oscillator.connect(gain);
      gain.connect(context.destination);
      oscillator.onended = () => {
        if (activeTone?.oscillator !== oscillator) return;
        activeTone = null;
        oscillator.disconnect();
        gain.disconnect();
      };
      oscillator.start(t);
      oscillator.stop(t + 0.225);
      lastSound = now;
    } catch {
      stopTone();
    }
  }

  function render(state) {
    const enabled = state?.policy?.alarm === true;
    if (!enabled) stopTone();
    const mismatch = state?.backend?.integrity === "mismatch";
    const latest = state?.events?.at(-1) ?? state?.selected;
    const message = enabled ? mismatch ? notices.MANIFEST_MISMATCH : blockedNotice(latest) : "";
    if (message && bannerLabel && bannerLabel.textContent !== message) bannerLabel.textContent = message;
    if (banner) banner.hidden = !message;
  }

  function onTrace(event, state, { audible = false } = {}) {
    render(state);
    // Only the controller can classify a response as a fresh local action.
    // Hydration, journal selection and SSE catch-up never request sound.
    if (!audible || state?.policy?.alarm !== true || !blockedNotice(event) ||
        typeof event.request_uuid !== "string" || handled.has(event.request_uuid)) return;
    handled.add(event.request_uuid);
    if (handled.size > maxRecentSounds) handled.delete(handled.values().next().value);
    if (!muted && document.visibilityState !== "hidden") playTone();
  }

  muteButton?.addEventListener("click", async () => {
    if (!muted || unlocking) {
      setMuted(true);
      return;
    }
    const version = ++toggleVersion;
    unlocking = true;
    audioError = false;
    renderSoundControl();
    const ready = await unlockAudio();
    if (version !== toggleVersion) return;
    setMuted(!ready);
    audioError = !ready;
    if (audioError) renderSoundControl();
  });

  window.addEventListener("pagehide", () => {
    setMuted(true);
    if (context?.state !== "closed") context?.close().catch(() => {});
    context = null;
  });
  renderSoundControl();

  return { render, onTrace, setMuted, unlockAudio };
}
