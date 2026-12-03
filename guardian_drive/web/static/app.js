"use strict";
// Guardian Drive dashboard. No frameworks, no inline scripts (strict CSP),
// and all server data is rendered with textContent (no innerHTML -> no XSS).

const $ = (id) => document.getElementById(id);
const state = {
  csrf: null,
  ws: null,
  wsBackoff: 500,
  telemetry: null,
  keys: new Set(),
  buttons: new Set(),
  joy: { x: 0, y: 0, active: false },
  lastSent: [0, 0],
  zones: [],
  draft: [],
  editing: false,
  editMode: "zones",
  masks: [],
  oldestEventId: null,
};

// ------------------------------------------------------------------ API
async function api(path, { method = "GET", body } = {}) {
  const headers = {};
  if (method !== "GET") {
    headers["X-CSRF-Token"] = state.csrf || "";
    headers["Content-Type"] = "application/json";
  }
  const res = await fetch(path, {
    method, headers, credentials: "same-origin",
    body: body === undefined ? undefined : JSON.stringify(body),
  });
  if (res.status === 401) {
    window.location.replace("/login");
    throw new Error("unauthenticated");
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

function el(tag, cls, text) {
  const e = document.createElement(tag);
  if (cls) e.className = cls;
  if (text !== undefined) e.textContent = text;
  return e;
}

function severityOf(score) {
  if (score >= 80) return "critical";
  if (score >= 60) return "high";
  if (score >= 35) return "medium";
  return "low";
}

function flash(msg) {
  const m = $("drive-msg");
  m.textContent = msg;
  m.hidden = false;
  clearTimeout(flash._t);
  flash._t = setTimeout(() => (m.hidden = true), 3000);
}

// ------------------------------------------------------------------ WebSocket
function connect() {
  const proto = location.protocol === "https:" ? "wss:" : "ws:";
  const ws = new WebSocket(`${proto}//${location.host}/ws`);
  state.ws = ws;
  ws.onopen = () => {
    state.wsBackoff = 500;
    $("conn").className = "dot dot-on";
  };
  ws.onclose = (ev) => {
    $("conn").className = "dot dot-off";
    state.ws = null;
    if (ev.code === 4401) { window.location.replace("/login"); return; }
    setTimeout(connect, state.wsBackoff);
    state.wsBackoff = Math.min(state.wsBackoff * 2, 8000);
  };
  ws.onmessage = (ev) => {
    let msg;
    try { msg = JSON.parse(ev.data); } catch (_) { return; }
    switch (msg.type) {
      case "telemetry": renderTelemetry(msg); break;
      case "event": addEvent(msg, true); break;
      case "mode": renderArm(msg.armed); break;
      case "clip": attachClip(msg.event_id); break;
      case "mission": if (msg.result) flash(`Mission ${msg.kind}: ${msg.result}`); break;
      case "driver_busy": flash("Another operator is driving right now."); break;
      case "pong": $("latency").textContent = `rtt ${Math.round(performance.now() - msg.t)} ms`; break;
    }
  };
}

function send(obj) {
  if (state.ws && state.ws.readyState === WebSocket.OPEN) state.ws.send(JSON.stringify(obj));
}

setInterval(() => send({ type: "ping", t: performance.now() }), 3000);

// ------------------------------------------------------------------ telemetry
function renderTelemetry(t) {
  state.telemetry = t;
  $("hw-chip").textContent = { pi: "Raspberry Pi", hil: "HIL sim (mock GPIO)" }[t.hardware] || "Simulator";
  $("fps").textContent = `${t.fps} fps`;
  $("infer").textContent = `AI ${t.inference_ms} ms`;
  renderArm(t.armed);

  const level = t.threat_level;
  const sev = severityOf(level);
  $("level").textContent = level;
  $("level-label").textContent = level < 10 ? "Clear" : sev[0].toUpperCase() + sev.slice(1);
  const fill = $("gauge-fill");
  fill.style.width = `${level}%`;
  fill.style.background = { low: "var(--ok)", medium: "var(--warn)", high: "var(--high)", critical: "var(--crit)" }[sev];

  const list = $("active-threats");
  list.replaceChildren(...t.active_threats.map((a) =>
    el("li", `sev-${severityOf(a.score)}`, `${a.score} - ${a.message}`)));

  $("detector").textContent = { tflite: "SSD-MobileNet v2 (TFLite)", simulated: "Simulated (no model)", motion: "Motion only" }[t.detector] || t.detector;
  $("camera").textContent = t.camera;
  const counts = {};
  t.objects.forEach((o) => (counts[o.label] = (counts[o.label] || 0) + 1));
  $("objects").textContent = Object.entries(counts).map(([k, v]) => `${v} ${k}`).join(", ") || "none";

  if (t.anomaly) {
    const a = t.anomaly;
    if (a.trained) {
      $("anomaly").textContent = a.last_anomalous ? "ANOMALY" : `normal (${a.samples} windows learned)`;
      $("anomaly-progress").style.width = "100%";
    } else {
      $("anomaly").textContent = `learning ${a.samples}/${a.needed}`;
      $("anomaly-progress").style.width = `${Math.min(100, (a.samples / a.needed) * 100)}%`;
    }
  } else {
    $("anomaly").textContent = "disabled";
  }


  const d = t.drive;
  $("distance").textContent = d.distance_cm < 0 ? "--" : `${Math.round(d.distance_cm)} cm${d.obstacle ? " !" : ""}`;
  $("distance").className = d.obstacle ? "warn" : "";
  $("motors").textContent = `${d.left.toFixed(2)} / ${d.right.toFixed(2)}`;
  $("wd").textContent = d.watchdog_stops;
  const estop = $("estop-btn");
  estop.classList.toggle("engaged", d.estop);
  estop.textContent = d.estop ? "RELEASE E-STOP" : "EMERGENCY STOP";
  $("patrol-btn").textContent = d.patrolling ? (d.patrol_paused ? "Patrol paused - stop" : "Stop patrol") : "Start patrol";
  $("sim-panel").hidden = !t.sim;
  renderV2(t);
  renderNav(t);
}

// ------------------------------------------------------------------ v3 map & missions
const mapState = { img: null, meta: null, places: [], loaded: false };
async function loadMap() {
  try {
    const [meta, nav] = await Promise.all([api("/api/map.json"), api("/api/nav")]);
    mapState.meta = meta;
    mapState.places = nav.places;
    const sel = $("nav-place");
    sel.replaceChildren(...nav.places.filter((p) => p !== "dock_approach").map((p) => {
      const o = document.createElement("option");
      o.value = p; o.textContent = p.replace(/_/g, " ");
      return o;
    }));
    const img = new Image();
    img.onload = () => { mapState.img = img; };
    img.src = `/api/map.png?t=${Date.now()}`;
    mapState.loaded = true;
  } catch (_) { /* navigation not available */ }
}

function renderNav(t) {
  const n = t.nav;
  $("nav-panel").hidden = !n;
  if (t.sound) {
    const last = t.sound.events.length ? t.sound.events[t.sound.events.length - 1] : null;
    $("sound-state").textContent = `Microphone ${t.sound.level_db} dBFS` +
      (last ? ` - last sound event: ${last.kind.replace(/_/g, " ")} at ${fmtTime(last.ts)}` : "");
  }
  if (!n) return;
  if (!mapState.loaded) { mapState.loaded = true; loadMap(); }
  const b = n.battery;
  $("battery").textContent = b ? `${Math.round(b.percent)}%${b.charging ? " charging" : ""}` : "--";
  $("battery").className = `chip${b && b.percent < 20 && !b.charging ? " sev-high" : ""}`;
  const m = n.mission;
  $("nav-state").textContent = `${n.state}${m ? ` - ${m.kind} ${m.targets.join(" > ")}` : ""}` +
    `${n.message ? ` - ${n.message}` : ""}`;
  drawMap(n);
}

function drawMap(n) {
  const c = $("map-canvas"), g = c.getContext("2d"), meta = mapState.meta;
  if (!mapState.img || !meta) return;
  if (c.width !== meta.width) { c.width = meta.width; c.height = meta.height; }
  g.drawImage(mapState.img, 0, 0);
  const px = (x) => x / meta.resolution, py = (y) => meta.height - y / meta.resolution;
  if (n.path && n.path.length) {
    g.strokeStyle = "#4da3ff"; g.lineWidth = 2; g.beginPath();
    g.moveTo(px(n.pose[0]), py(n.pose[1]));
    n.path.forEach(([x, y]) => g.lineTo(px(x), py(y)));
    g.stroke();
  }
  const [x, y, th] = n.pose;
  g.fillStyle = "#ff5a5a";
  g.beginPath(); g.arc(px(x), py(y), 4, 0, Math.PI * 2); g.fill();
  g.strokeStyle = "#ff5a5a"; g.beginPath(); g.moveTo(px(x), py(y));
  g.lineTo(px(x + 0.3 * Math.cos(th)), py(y + 0.3 * Math.sin(th))); g.stroke();
}

document.querySelectorAll("[data-mission]").forEach((b) => b.addEventListener("click", async () => {
  const kind = b.dataset.mission;
  try {
    await api("/api/mission", { method: "POST", body: { kind, place: $("nav-place").value } });
  } catch (e) { flash(e.message); }
}));

function renderV2(t) {
  if (t.care) {
    $("care-panel").hidden = !t.care.enabled;
    const down = t.care.people_down || [];
    const st = $("care-status");
    st.textContent = down.length ? `${down.length} person(s) on the floor` :
      `Watching for falls${t.care.pose ? " (pose model on)" : " (box shape)"}`;
    st.classList.toggle("alarm", down.length > 0);
    $("care-list").replaceChildren(...down.map((d) =>
      el("li", d.down_s >= 15 ? "sev-critical" : "sev-high", `Person #${d.id} down for ${d.down_s} s`)));
  }
  if (t.privacy) {
    if (document.activeElement !== $("blur-select")) $("blur-select").value = t.privacy.blur_people;
    $("mask-count").textContent = t.privacy.masks;
  }
  if (t.evidence) {
    $("ev-enc").textContent = t.evidence.encrypted ? "AES-256-GCM encrypted" : "not encrypted";
    $("ev-entries").textContent = `${t.evidence.entries} signed entries`;
    $("ev-head").textContent = t.evidence.head || "--";
    $("ev-key").textContent = t.evidence.key || "--";
  }
}

function renderArm(armed) {
  const b = $("arm-btn");
  b.textContent = armed ? "Armed" : "Disarmed";
  b.classList.toggle("disarmed", !armed);
  b.setAttribute("aria-pressed", String(armed));
}

// ------------------------------------------------------------------ events
function fmtTime(ts) {
  const d = new Date(ts * 1000);
  const time = d.toLocaleTimeString([], { hour: "2-digit", minute: "2-digit", second: "2-digit" });
  return d.toDateString() === new Date().toDateString()
    ? time : `${d.toLocaleDateString([], { month: "short", day: "numeric" })} ${time}`;
}

function addEvent(ev, isNew) {
  const li = el("li", `event sev-${ev.severity}${ev.acknowledged ? "" : " unacked"}${isNew ? " new" : ""}`);
  const img = el("img");
  img.loading = "lazy";
  img.alt = "Snapshot";
  if (ev.snapshot) {
    img.src = `/api/events/${ev.id}/snapshot`;
    img.addEventListener("click", () => openViewer(img.src, `${ev.message} - ${fmtTime(ev.ts)}`));
  }
  const body = el("div", "event-body");
  body.append(el("div", "event-title", ev.message));
  const meta = el("div", "event-meta");
  meta.append(el("span", "", fmtTime(ev.ts)), el("span", "", `${ev.kind.replace(/_/g, " ")} - ${ev.score}`));
  if (!ev.acknowledged) {
    const ack = el("button", "btn btn-ghost btn-sm", "Ack");
    ack.type = "button";
    ack.addEventListener("click", async () => {
      try {
        await api(`/api/events/${ev.id}/ack`, { method: "POST", body: {} });
        li.classList.remove("unacked");
        ack.remove();
        bumpUnack(-1);
      } catch (e) { flash(e.message); }
    });
    meta.append(ack);
  }
  body.append(meta);
  li.dataset.id = ev.id;
  li.append(img, body);
  if (ev.clip) addClipButton(li, ev);
  const list = $("events");
  if (isNew) {
    list.prepend(li);
    bumpUnack(1);
    beep(ev.score);
  } else {
    list.append(li);
  }
}

function addClipButton(li, ev) {
  const meta = li.querySelector(".event-meta");
  if (!meta || meta.querySelector(".clip-btn")) return;
  const b = el("button", "btn btn-ghost btn-sm clip-btn", "Play clip");
  b.type = "button";
  b.addEventListener("click", () => openViewer(`/api/events/${ev.id}/clip.mjpg?t=${Date.now()}`, `${ev.message} - clip`));
  meta.append(b);
}

function attachClip(eventId) {
  const li = document.querySelector(`.event[data-id="${eventId}"]`);
  if (li) addClipButton(li, { id: eventId, message: li.querySelector(".event-title").textContent });
}

function bumpUnack(delta) {
  const chip = $("unack");
  const n = Math.max(0, (parseInt(chip.dataset.n || "0", 10)) + delta);
  chip.dataset.n = n;
  chip.textContent = `${n} new`;
}

async function loadEvents(more = false) {
  const q = more && state.oldestEventId ? `?limit=30&before=${state.oldestEventId}` : "?limit=30";
  const data = await api(`/api/events${q}`);
  if (!more) {
    $("events").replaceChildren();
    $("unack").dataset.n = data.stats.unacknowledged;
    $("unack").textContent = `${data.stats.unacknowledged} new`;
  }
  data.events.forEach((e) => addEvent(e, false));
  if (data.events.length) state.oldestEventId = data.events[data.events.length - 1].id;
  $("more-events").hidden = data.events.length < 30;
}

let audioCtx = null;
function beep(score) {
  if (score < 60) return;
  try {
    audioCtx = audioCtx || new AudioContext();
    const o = audioCtx.createOscillator();
    const g = audioCtx.createGain();
    o.frequency.value = score >= 80 ? 880 : 660;
    g.gain.value = 0.05;
    o.connect(g).connect(audioCtx.destination);
    o.start();
    o.stop(audioCtx.currentTime + 0.15);
  } catch (_) { /* audio blocked until user interacts - fine */ }
}

function openViewer(src, caption) {
  $("viewer-img").src = src;
  $("viewer-cap").textContent = caption;
  $("viewer").hidden = false;
}
$("viewer").addEventListener("click", () => { $("viewer").hidden = true; $("viewer-img").src = ""; });

async function loadAudit() {
  const data = await api("/api/audit?limit=100");
  $("audit").replaceChildren(...data.audit.map((a) => {
    const li = el("li");
    li.append(el("strong", "", a.action.replace(/_/g, " ")), document.createTextNode(` - ${a.actor} - ${fmtTime(a.ts)}`));
    return li;
  }));
}
document.querySelector("details.panel").addEventListener("toggle", (e) => { if (e.target.open) loadAudit(); });

// ------------------------------------------------------------------ driving
const KEYMAP = {
  KeyW: "forward", ArrowUp: "forward", KeyS: "backward", ArrowDown: "backward",
  KeyA: "left", ArrowLeft: "left", KeyD: "right", ArrowRight: "right",
};

function speed() { return parseInt($("speed").value, 10) / 100; }

function targetWheels() {
  if (state.joy.active) {
    // Arcade drive: y forward, x turn.
    const { x, y } = state.joy;
    let l = y + x, r = y - x;
    const m = Math.max(1, Math.abs(l), Math.abs(r));
    return [(l / m) * speed(), (r / m) * speed()];
  }
  const dirs = new Set([...state.keys, ...state.buttons]);
  let fwd = (dirs.has("forward") ? 1 : 0) - (dirs.has("backward") ? 1 : 0);
  let turn = (dirs.has("right") ? 1 : 0) - (dirs.has("left") ? 1 : 0);
  if (!fwd && !turn) return [0, 0];
  let l, r;
  if (fwd === 0) { l = 0.7 * turn; r = -0.7 * turn; }           // spin in place
  else { l = fwd * (1 + 0.5 * turn * fwd); r = fwd * (1 - 0.5 * turn * fwd); } // arc
  const m = Math.max(1, Math.abs(l), Math.abs(r));
  return [(l / m) * speed(), (r / m) * speed()];
}

// 10 Hz command stream doubles as the dead-man heartbeat: stop sending -> robot stops.
setInterval(() => {
  const [l, r] = targetWheels();
  const moving = Math.abs(l) > 0.01 || Math.abs(r) > 0.01;
  const wasMoving = Math.abs(state.lastSent[0]) > 0.01 || Math.abs(state.lastSent[1]) > 0.01;
  if (moving) send({ type: "drive", left: +l.toFixed(3), right: +r.toFixed(3) });
  else if (wasMoving) send({ type: "stop" });
  state.lastSent = [l, r];
}, 100);

function typingInField(e) { return e.target instanceof HTMLInputElement && e.target.type === "text"; }
window.addEventListener("keydown", (e) => {
  if (typingInField(e)) return;
  if (e.code === "Space") { state.keys.clear(); send({ type: "stop" }); e.preventDefault(); return; }
  const dir = KEYMAP[e.code];
  if (dir) { state.keys.add(dir); e.preventDefault(); }
});
window.addEventListener("keyup", (e) => { const dir = KEYMAP[e.code]; if (dir) state.keys.delete(dir); });
window.addEventListener("blur", () => { state.keys.clear(); state.buttons.clear(); state.joy.active = false; });
document.addEventListener("visibilitychange", () => { if (document.hidden) { state.keys.clear(); state.buttons.clear(); } });

document.querySelectorAll(".pad").forEach((btn) => {
  const dir = btn.dataset.dir;
  const on = (e) => { e.preventDefault(); state.buttons.add(dir); btn.classList.add("pressed"); btn.setPointerCapture?.(e.pointerId); };
  const off = () => { state.buttons.delete(dir); btn.classList.remove("pressed"); };
  btn.addEventListener("pointerdown", on);
  ["pointerup", "pointercancel", "lostpointercapture"].forEach((ev) => btn.addEventListener(ev, off));
});

(function joystick() {
  const pad = $("joystick"), stick = $("stick");
  const R = 47; // travel radius in px
  const center = () => { stick.style.transform = "translate(0px, 0px)"; };
  function move(e) {
    const rect = pad.getBoundingClientRect();
    let dx = e.clientX - (rect.left + rect.width / 2);
    let dy = e.clientY - (rect.top + rect.height / 2);
    const d = Math.hypot(dx, dy);
    if (d > R) { dx *= R / d; dy *= R / d; }
    stick.style.transform = `translate(${dx}px, ${dy}px)`;
    const x = dx / R, y = -dy / R;
    const dead = 0.12;
    state.joy.x = Math.abs(x) < dead ? 0 : x;
    state.joy.y = Math.abs(y) < dead ? 0 : y;
  }
  pad.addEventListener("pointerdown", (e) => { state.joy.active = true; pad.setPointerCapture(e.pointerId); move(e); });
  pad.addEventListener("pointermove", (e) => { if (state.joy.active) move(e); });
  const end = () => { state.joy = { x: 0, y: 0, active: false }; center(); };
  ["pointerup", "pointercancel", "lostpointercapture"].forEach((ev) => pad.addEventListener(ev, end));
})();

$("speed").addEventListener("input", () => ($("speed-val").textContent = `${$("speed").value}%`));

$("estop-btn").addEventListener("click", async () => {
  const engaged = state.telemetry && state.telemetry.drive.estop;
  try { await api("/api/estop", { method: "POST", body: { engage: !engaged } }); } catch (e) { flash(e.message); }
});
$("patrol-btn").addEventListener("click", async () => {
  const patrolling = state.telemetry && state.telemetry.drive.patrolling;
  try { await api("/api/patrol", { method: "POST", body: { action: patrolling ? "stop" : "start" } }); } catch (e) { flash(e.message); }
});
$("arm-btn").addEventListener("click", async () => {
  const armed = !(state.telemetry ? state.telemetry.armed : true);
  try { const r = await api("/api/mode", { method: "POST", body: { armed } }); renderArm(r.armed); } catch (e) { flash(e.message); }
});
$("logout-btn").addEventListener("click", async () => {
  try { await api("/api/logout", { method: "POST", body: {} }); } finally { window.location.replace("/login"); }
});
document.querySelectorAll("[data-sim]").forEach((b) => b.addEventListener("click", async () => {
  try { await api("/api/sim", { method: "POST", body: { action: b.dataset.sim } }); } catch (e) { flash(e.message); }
}));
$("more-events").addEventListener("click", () => loadEvents(true));

$("blur-select").addEventListener("change", async (e) => {
  try { await api("/api/privacy", { method: "PUT", body: { blur_people: e.target.value } }); } catch (err) { flash(err.message); }
});
$("ev-verify").addEventListener("click", async () => {
  const out = $("ev-result");
  out.hidden = false;
  out.className = "small";
  out.textContent = "Verifying signatures and files ...";
  try {
    const r = await api("/api/evidence/verify");
    out.className = `small ${r.ok ? "ok-text" : "bad-text"}`;
    out.textContent = r.ok
      ? `Intact: ${r.entries} entries, ${r.files_checked} files verified.`
      : `TAMPERING DETECTED at entry #${r.first_bad_seq}: ${r.problem}`;
  } catch (e) { out.textContent = e.message; }
});
$("ev-export").addEventListener("click", async () => {
  try {
    const res = await fetch("/api/evidence/export", { method: "POST", credentials: "same-origin",
      headers: { "X-CSRF-Token": state.csrf, "Content-Type": "application/json" }, body: "{}" });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);
    const blob = await res.blob();
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob);
    a.download = `guardian-evidence-${new Date().toISOString().slice(0, 19).replace(/[:T]/g, "-")}.zip`;
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 5000);
  } catch (e) { flash(e.message); }
});

// ------------------------------------------------------------------ video
const video = $("video");
video.addEventListener("error", () => {
  setTimeout(() => (video.src = `/api/stream.mjpg?t=${Date.now()}`), 2000);
});

// ------------------------------------------------------------------ zone editor
const canvas = $("zone-canvas");
const ctx = canvas.getContext("2d");

function contentRect() {
  // The image is letterboxed (object-fit: contain) - find the drawn area.
  const box = canvas.getBoundingClientRect();
  const iw = video.naturalWidth || 640, ih = video.naturalHeight || 480;
  const scale = Math.min(box.width / iw, box.height / ih);
  const w = iw * scale, h = ih * scale;
  return { x: (box.width - w) / 2, y: (box.height - h) / 2, w, h, box };
}

function drawZones() {
  const { x, y, w, h, box } = contentRect();
  canvas.width = box.width * devicePixelRatio;
  canvas.height = box.height * devicePixelRatio;
  ctx.setTransform(devicePixelRatio, 0, 0, devicePixelRatio, 0, 0);
  ctx.clearRect(0, 0, box.width, box.height);
  if (!state.editing) return;
  const P = ([px, py]) => [x + px * w, y + py * h];
  const poly = (pts, fill, stroke, closed) => {
    if (!pts.length) return;
    ctx.beginPath();
    pts.map(P).forEach(([a, b], i) => (i ? ctx.lineTo(a, b) : ctx.moveTo(a, b)));
    if (closed) ctx.closePath();
    ctx.fillStyle = fill; ctx.strokeStyle = stroke; ctx.lineWidth = 2;
    if (closed) ctx.fill();
    ctx.stroke();
    pts.map(P).forEach(([a, b]) => { ctx.beginPath(); ctx.arc(a, b, 4, 0, 7); ctx.fillStyle = stroke; ctx.fill(); });
  };
  state.zones.forEach((z) => {
    if (state.editMode === "masks") poly(z.points, "rgba(0,0,0,.55)", "#94a3b8", true);
    else poly(z.points, "rgba(244,63,94,.18)", "#f43f5e", true);
    const [a, b] = P(z.points[0]);
    ctx.fillStyle = "#fff"; ctx.font = "12px system-ui"; ctx.fillText(z.name, a + 6, b + 14);
  });
  poly(state.draft, "rgba(56,189,248,.15)", "#38bdf8", state.draft.length > 2);
}

canvas.addEventListener("click", (e) => {
  if (!state.editing) return;
  const { x, y, w, h, box } = contentRect();
  const px = (e.clientX - box.left - x) / w, py = (e.clientY - box.top - y) / h;
  if (px < 0 || px > 1 || py < 0 || py > 1) return;
  state.draft.push([+px.toFixed(4), +py.toFixed(4)]);
  drawZones();
});

async function loadZones() {
  state.zones = state.editMode === "masks" ? (await api("/api/privacy")).masks : (await api("/api/zones")).zones;
}

function setEditing(on) {
  state.editing = on;
  $("zone-hint").textContent = state.editMode === "masks"
    ? "Masked areas are blacked out and never analysed or recorded. Click to place points."
    : "Click the video to place points.";
  $("mask-edit-btn").hidden = on;
  state.draft = [];
  $("video-wrap").classList.toggle("editing", on);
  $("zone-tools").hidden = !on;
  $("zone-edit-btn").hidden = on;
  drawZones();
}

$("zone-edit-btn").addEventListener("click", async () => { state.editMode = "zones"; $("zone-name").value = "Restricted"; await loadZones(); setEditing(true); });
$("mask-edit-btn").addEventListener("click", async () => { state.editMode = "masks"; $("zone-name").value = "Private"; await loadZones(); setEditing(true); });
$("zone-cancel").addEventListener("click", async () => { await loadZones(); setEditing(false); });
$("zone-undo").addEventListener("click", () => { state.draft.pop(); drawZones(); });
$("zone-clear").addEventListener("click", () => { state.zones = []; state.draft = []; drawZones(); });
$("zone-finish").addEventListener("click", () => {
  if (state.draft.length < 3) { flash("A zone needs at least 3 points."); return; }
  state.zones.push({ name: $("zone-name").value.trim() || "Zone", points: state.draft });
  state.draft = [];
  drawZones();
});
$("zone-save").addEventListener("click", async () => {
  try {
    if (state.draft.length >= 3) state.zones.push({ name: $("zone-name").value.trim() || "Zone", points: state.draft });
    if (state.editMode === "masks") {
      const r = await api("/api/privacy", { method: "PUT", body: { masks: state.zones } });
      state.zones = r.masks;
    } else {
      const r = await api("/api/zones", { method: "PUT", body: { zones: state.zones } });
      state.zones = r.zones;
    }
    setEditing(false);
  } catch (e) { flash(e.message); }
});
window.addEventListener("resize", drawZones);

// ------------------------------------------------------------------ boot
(async function init() {
  try {
    const s = await api("/api/session");
    state.csrf = s.csrf;
  } catch (_) { return; }
  connect();
  loadEvents().catch((e) => flash(e.message));
})();
