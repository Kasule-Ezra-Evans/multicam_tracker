/* Multi-Camera Tracker browser app. Vanilla JS, no external libraries (offline). */
"use strict";

// ---------------- helpers ----------------
const $ = (id) => document.getElementById(id);
const api = async (path, options = {}) => {
  const response = await fetch(path, options);
  if (!response.ok) {
    let detail = response.statusText;
    try { detail = (await response.json()).detail || detail; } catch (e) {}
    throw new Error(detail);
  }
  const type = response.headers.get("content-type") || "";
  return type.includes("application/json") ? response.json() : response.text();
};
const jsonPost = (path, body, method = "POST") =>
  api(path, { method, headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });

let toastTimer = null;
function toast(message, kind = "") {
  let element = document.querySelector(".toast");
  if (!element) { element = document.createElement("div"); element.className = "toast"; document.body.appendChild(element); }
  element.className = "toast " + kind;
  element.textContent = message;
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => element.remove(), 4500);
}
function idColor(id) {
  const hue = (Number(id) * 47) % 360;
  return `hsl(${hue}, 75%, 55%)`;
}
function fmt(value, digits = 2) {
  return value === null || value === undefined || value === "" ? "-" : Number(value).toFixed(digits);
}

// ---------------- frame player (codec-independent) ----------------
// Browsers only decode some codecs (e.g. H.264). To work with ANY video offline,
// the viewer shows server-decoded JPEG frames (OpenCV reads every codec) and
// steps a timeline, instead of relying on a browser <video> element.
class FramePlayer {
  constructor(img, canvas, urlFn, opts = {}) {
    this.img = img; this.canvas = canvas; this.urlFn = urlFn;
    this.time = 0; this.duration = opts.duration || 0; this.fps = opts.fps || 10;
    this.onFrame = opts.onFrame || null; this.onTime = opts.onTime || null;
    img.addEventListener("load", () => {
      canvas.width = img.naturalWidth; canvas.height = img.naturalHeight;
      if (this.onFrame) this.onFrame();
    });
  }
  setTime(t) {
    this.time = Math.max(0, Math.min(t, this.duration || t));
    this.img.src = this.urlFn(this.time);
    if (this.onTime) this.onTime(this.time);
  }
}

// ---------------- tabs ----------------
document.querySelectorAll("#nav button").forEach((button) => {
  button.addEventListener("click", () => {
    document.querySelectorAll("#nav button").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab").forEach((t) => t.classList.remove("active"));
    button.classList.add("active");
    $("tab-" + button.dataset.tab).classList.add("active");
    if (button.dataset.tab === "targets") refreshTargetCameras();
    if (button.dataset.tab === "run") { refreshOptions(); refreshRuns(); }
    if (button.dataset.tab === "replay") refreshReplayRuns();
    if (button.dataset.tab === "models") refreshModels();
    if (button.dataset.tab === "compare") refreshExperiments();
  });
});

// ---------------- cameras ----------------
let cameras = [];
async function refreshCameras() {
  const workspace = await api("/api/workspace");
  cameras = workspace.cameras;
  const list = $("camera-list");
  list.innerHTML = "";
  if (!cameras.length) { list.innerHTML = '<p class="hint">No cameras yet. Upload a video above.</p>'; return; }
  cameras.forEach((camera) => {
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `
      <img src="/api/cameras/${camera.id}/thumb" alt="">
      <div class="body">
        <div class="title">${escapeHtml(camera.name)}</div>
        <div class="meta">${camera.info.width}x${camera.info.height} · ${fmt(camera.info.fps, 1)} fps · ${fmt(camera.info.duration_seconds, 1)}s</div>
        <div class="row" style="margin-top:8px">
          <div style="flex:1"><label>Start offset (s)</label>
            <input type="number" step="0.1" value="${camera.start_offset_seconds}" data-offset="${camera.id}"></div>
          <button class="btn danger small" data-delete="${camera.id}">Delete</button>
        </div>
      </div>`;
    list.appendChild(card);
  });
  list.querySelectorAll("[data-delete]").forEach((button) =>
    button.addEventListener("click", async () => {
      await api("/api/cameras/" + button.dataset.delete, { method: "DELETE" });
      toast("Camera deleted", "success"); refreshCameras();
    }));
  list.querySelectorAll("[data-offset]").forEach((input) =>
    input.addEventListener("change", async () => {
      await jsonPost("/api/cameras/" + input.dataset.offset + "/offset", { offset: Number(input.value) }, "PUT");
      toast("Offset saved", "success");
    }));
}
function escapeHtml(text) {
  return String(text).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
$("upload-btn").addEventListener("click", async () => {
  const file = $("video-file").files[0];
  if (!file) { toast("Choose a video file first", "error"); return; }
  const form = new FormData();
  form.append("file", file);
  if ($("camera-name").value) form.append("name", $("camera-name").value);
  $("upload-btn").disabled = true; $("upload-btn").textContent = "Uploading...";
  try {
    await api("/api/cameras", { method: "POST", body: form });
    toast("Video uploaded", "success"); $("video-file").value = ""; $("camera-name").value = "";
    refreshCameras();
  } catch (error) { toast("Upload failed: " + error.message, "error"); }
  $("upload-btn").disabled = false; $("upload-btn").textContent = "Upload";
});

// ---------------- target selection ----------------
let targetKind = "person";
let selectCamera = null;
let selectPlayer = null;
let selectPlaying = false;
let selectTimer = null;
let targets = [];
function refreshTargetCameras() {
  const select = $("target-camera");
  const previous = select.value;
  select.innerHTML = cameras.map((c) => `<option value="${c.id}">${escapeHtml(c.name)}</option>`).join("");
  if (previous && cameras.some((c) => c.id === previous)) select.value = previous;
  loadSelectCamera();
  refreshTargets();
}
$("target-camera").addEventListener("change", loadSelectCamera);
function loadSelectCamera() {
  stopSelectPlay();
  selectCamera = cameras.find((c) => c.id === $("target-camera").value) || null;
  if (!selectCamera) { $("select-img").removeAttribute("src"); return; }
  const info = selectCamera.info || {};
  selectPlayer = new FramePlayer($("select-img"), $("select-canvas"),
    (t) => `/api/cameras/${selectCamera.id}/frame?t=${t.toFixed(3)}`,
    {
      duration: info.duration_seconds || 0, fps: info.fps || 10,
      onTime: (t) => {
        const d = selectPlayer.duration || 1;
        $("sel-seek").value = (t / d) * 1000;
        $("sel-time").textContent = fmt(t) + "s";
      },
    });
  selectPlayer.setTime(0);
}
function startSelectPlay() {
  if (!selectPlayer || selectPlaying) return;
  selectPlaying = true;
  const step = () => {
    if (!selectPlaying) return;
    const next = selectPlayer.time + 1 / selectPlayer.fps;
    if (next >= selectPlayer.duration) { stopSelectPlay(); return; }
    selectPlayer.setTime(next);
    selectTimer = setTimeout(step, 1000 / selectPlayer.fps);
  };
  step();
}
function stopSelectPlay() { selectPlaying = false; clearTimeout(selectTimer); }
document.querySelectorAll("#mode-toggle button").forEach((button) =>
  button.addEventListener("click", () => {
    document.querySelectorAll("#mode-toggle button").forEach((b) => b.classList.remove("active"));
    button.classList.add("active"); targetKind = button.dataset.kind;
    $("click-status").textContent = `Click a ${targetKind} in the paused frame`;
  }));
$("sel-play").addEventListener("click", startSelectPlay);
$("sel-pause").addEventListener("click", stopSelectPlay);
$("sel-seek").addEventListener("input", () => {
  stopSelectPlay();
  if (selectPlayer) selectPlayer.setTime((Number($("sel-seek").value) / 1000) * selectPlayer.duration);
});
$("select-canvas").addEventListener("click", async (event) => {
  if (!selectCamera || !selectPlayer) { toast("Choose a camera first", "error"); return; }
  if (selectPlaying) { toast("Pause the video first, then click the object", "error"); return; }
  const img = $("select-img");
  const canvas = $("select-canvas");
  const rect = canvas.getBoundingClientRect();
  const x = (event.clientX - rect.left) / rect.width * img.naturalWidth;
  const y = (event.clientY - rect.top) / rect.height * img.naturalHeight;
  $("click-status").textContent = "Detecting object at click...";
  try {
    const target = await jsonPost("/api/targets", {
      camera_id: selectCamera.id, time: selectPlayer.time, x, y, kind: targetKind,
    });
    toast(`Target added: ${target.kind} #${target.global_id}` + (target.plate ? ` plate ${target.plate}` : ""), "success");
    $("click-status").textContent = `Added ${target.kind} #${target.global_id}`;
    drawClickBox(target.box);
    refreshTargets();
  } catch (error) { toast(error.message, "error"); $("click-status").textContent = error.message; }
});
function drawClickBox(box) {
  const canvas = $("select-canvas");
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  ctx.strokeStyle = "#4aa3ff"; ctx.lineWidth = Math.max(2, canvas.width / 300);
  ctx.strokeRect(box[0], box[1], box[2] - box[0], box[3] - box[1]);
}
async function refreshTargets() {
  targets = await api("/api/targets");
  $("target-count").textContent = `(${targets.length})`;
  const list = $("target-list");
  list.innerHTML = targets.length ? "" : '<p class="hint">No targets yet. Pause a video and click a person or car.</p>';
  targets.forEach((target) => {
    const item = document.createElement("div");
    item.className = "target-item";
    item.innerHTML = `
      <img src="/api/targets/${target.id}/thumb" alt="">
      <div class="info">
        <div><span class="idchip" style="background:${idColor(target.global_id)}">ID ${target.global_id}</span>
          <b style="margin-left:6px">${target.kind}</b> <span class="muted">${target.class_name}</span></div>
        <div class="meta muted">${target.plate ? "Plate: " + target.plate + " · " : ""}t=${fmt(target.time)}s · conf ${fmt(target.conf)}</div>
      </div>
      <button class="btn danger small" data-del-target="${target.id}">Remove</button>`;
    list.appendChild(item);
  });
  list.querySelectorAll("[data-del-target]").forEach((button) =>
    button.addEventListener("click", async () => {
      await api("/api/targets/" + button.dataset.delTarget, { method: "DELETE" });
      refreshTargets();
    }));
}

// ---------------- config / tune ----------------
let options = {};
const MODEL_FIELDS = [
  ["detector", "Detector"], ["tracker", "Tracker"], ["reid", "Person Re-ID"],
  ["vehicle_reid", "Vehicle Re-ID"], ["plate_detector", "Plate detector"], ["ocr", "OCR"],
];
const NUMERIC_FIELDS = [
  ["process_fps", "Process FPS", 1], ["imgsz", "Detector input size", 32],
  ["conf", "Detection confidence", 0.05], ["match_threshold", "Person match threshold", 0.05],
  ["vehicle_match_threshold", "Vehicle match threshold", 0.05], ["min_track_frames", "Min track frames", 1],
  ["top_k_crops", "Person crops kept", 1], ["top_n_car_crops", "Car crops kept", 1],
  ["track_buffer_seconds", "Track buffer (s)", 0.5], ["warmup_frames", "Warmup frames", 1],
];
async function refreshOptions() {
  options = await api("/api/options");
  const config = await api("/api/config");
  const container = $("model-selects");
  container.innerHTML = "";
  MODEL_FIELDS.forEach(([key, label]) => {
    const items = options[key] || [];
    const field = document.createElement("div");
    field.className = "field";
    field.innerHTML = `<label>${label}</label><select id="cfg-${key}"></select><div class="meta muted" id="note-${key}" style="font-size:11px;margin-top:3px"></div>`;
    container.appendChild(field);
    const select = field.querySelector("select");
    const current = config[key];
    select.innerHTML = `<option value="auto">auto (best ready)</option>` +
      (key === "reid" || key === "vehicle_reid" ? `<option value="none">none (disable)</option>` : "") +
      items.map((item) => `<option value="${item.name}">${item.name} [${item.status}]</option>`).join("");
    select.value = current;
    const updateNote = () => {
      const item = items.find((i) => i.name === select.value);
      $("note-" + key).textContent = item ? `${item.trained_on || ""}` : "";
    };
    select.addEventListener("change", updateNote); updateNote();
  });
  const numeric = $("numeric-fields");
  numeric.innerHTML = "";
  NUMERIC_FIELDS.forEach(([key, label, step]) => {
    const field = document.createElement("div");
    field.className = "field";
    field.innerHTML = `<label>${label}</label><input type="number" step="${step}" id="cfg-${key}" value="${config[key]}">`;
    numeric.appendChild(field);
  });
  fillSelect("cfg-car_linking", options.car_linking, config.car_linking);
  fillSelect("cfg-crop_selection", options.crop_selection, config.crop_selection);
  const preprocess = $("preprocess-fields");
  const pp = config.preprocessing || {};
  preprocess.innerHTML = `<div class="field"><label>Scope</label><select id="pp-scope">
    <option value="crop">crop</option><option value="frame">frame</option></select></div>`;
  $("pp-scope").value = pp.scope || "crop";
  [["denoise", "Denoise"], ["white_balance", "White balance"], ["gamma", "Gamma"],
   ["clahe", "CLAHE"], ["sharpen", "Sharpen"]].forEach(([key, label]) => {
    const field = document.createElement("div");
    field.className = "field";
    field.innerHTML = `<label style="display:flex;align-items:center;gap:6px"><input type="checkbox" id="pp-${key}"> ${label}</label>`;
    preprocess.appendChild(field);
    field.querySelector("input").checked = !!(pp[key] && pp[key].enabled);
  });
}
function fillSelect(id, values, current) {
  $(id).innerHTML = values.map((v) => `<option value="${v}">${v}</option>`).join("");
  $(id).value = current;
}
function collectConfig() {
  const config = {};
  MODEL_FIELDS.forEach(([key]) => { config[key] = $("cfg-" + key).value; });
  NUMERIC_FIELDS.forEach(([key]) => { config[key] = Number($("cfg-" + key).value); });
  config.car_linking = $("cfg-car_linking").value;
  config.crop_selection = $("cfg-crop_selection").value;
  config.preprocessing = { scope: $("pp-scope").value };
  ["denoise", "white_balance", "gamma", "clahe", "sharpen"].forEach((key) => {
    config.preprocessing[key] = { enabled: $("pp-" + key).checked };
  });
  return config;
}
$("save-config").addEventListener("click", async () => {
  await jsonPost("/api/config", collectConfig(), "PUT");
  toast("Settings saved", "success");
});
$("start-run").addEventListener("click", async () => {
  if (!cameras.length) { toast("Upload at least one video first", "error"); return; }
  try {
    const job = await jsonPost("/api/runs", { name: $("run-name").value || null, config: collectConfig() });
    toast("Run started: " + job.name, "success");
    $("run-name").value = ""; refreshRuns();
  } catch (error) { toast(error.message, "error"); }
});

// ---------------- runs list ----------------
let runPollTimer = null;
async function refreshRuns() {
  const runs = await api("/api/runs");
  const body = $("runs-table").querySelector("tbody");
  body.innerHTML = runs.length ? "" : '<tr><td colspan="6" class="muted">No runs yet.</td></tr>';
  let anyRunning = false;
  runs.forEach((run) => {
    if (run.status === "running") anyRunning = true;
    const summary = run.summary || {};
    const row = document.createElement("tr");
    row.innerHTML = `
      <td>${escapeHtml(run.name)}</td>
      <td><span class="badge ${run.status === "done" ? "ready" : run.status === "error" ? "not_installed" : "weights_missing"}">${run.status}</span></td>
      <td style="min-width:120px"><div class="progress"><div style="width:${(run.progress || 0) * 100}%"></div></div>
        <span class="muted" style="font-size:11px">${run.processed || 0}/${run.total || "?"}</span></td>
      <td>${summary.frames_processed ?? "-"}</td>
      <td>${summary.global_ids ?? "-"}</td>
      <td class="row">
        <button class="btn secondary small" data-replay="${run.id}">Replay</button>
        ${run.status === "running" ? `<button class="btn danger small" data-stop="${run.id}">Stop</button>` : ""}
      </td>`;
    body.appendChild(row);
  });
  body.querySelectorAll("[data-replay]").forEach((button) =>
    button.addEventListener("click", () => {
      document.querySelector('#nav button[data-tab="replay"]').click();
      $("replay-run").value = button.dataset.replay; loadReplay();
    }));
  body.querySelectorAll("[data-stop]").forEach((button) =>
    button.addEventListener("click", async () => { await jsonPost("/api/runs/" + button.dataset.stop + "/stop", {}); refreshRuns(); }));
  clearTimeout(runPollTimer);
  if (anyRunning) runPollTimer = setTimeout(refreshRuns, 1500);
}

// ---------------- replay ----------------
let replay = null;
let replayCameras = [];
let replayPlaying = false;
let replayTimer = null;
let replayTime = 0;
async function refreshReplayRuns() {
  const runs = await api("/api/runs");
  const done = runs.filter((r) => r.status === "done" || r.summary);
  const select = $("replay-run");
  const previous = select.value;
  select.innerHTML = done.map((r) => `<option value="${r.id}">${escapeHtml(r.name)}</option>`).join("");
  if (previous && done.some((r) => r.id === previous)) select.value = previous;
}
$("replay-load").addEventListener("click", loadReplay);
async function loadReplay() {
  const runId = $("replay-run").value;
  if (!runId) { toast("No completed run to replay", "error"); return; }
  replay = await api("/api/runs/" + runId + "/replay");
  if (!replay.summary) { toast("Run has no summary yet", "error"); return; }
  $("replay-content").style.display = "block";
  buildReplayVideos();
  buildIdentityTable();
  buildSummaryTable();
  buildCharts();
  stopReplay();
  $("rp-seek").value = 0;
}
function maxDuration() {
  return Math.max(...replay.cameras.map((c) => (c.duration || 0) + (c.start_offset || 0)), 1);
}
function buildReplayVideos() {
  const grid = $("replay-videos");
  grid.innerHTML = "";
  replayCameras = [];
  const byCamera = {};
  replay.tracks.forEach((track) => {
    (byCamera[track.camera] = byCamera[track.camera] || []).push(track);
  });
  // Relabel frames from before a track became stable with its final global ID.
  const idByTrack = {};
  replay.identities.forEach((row) => { idByTrack[row.track_key] = row.global_id; });
  replay.cameras.forEach((camera) => {
    const rows = (byCamera[camera.id] || []).map((t) => ({
      time: Number(t.timestamp), id: t.global_id || idByTrack[t.track_key] || "", cls: t.class,
      box: [Number(t.x1), Number(t.y1), Number(t.x2), Number(t.y2)], key: t.track_key,
    })).filter((t) => t.id !== "");
    rows.sort((a, b) => a.time - b.time);
    const times = rows.map((r) => r.time);
    const wrap = document.createElement("div");
    wrap.innerHTML = `<div class="muted" style="margin-bottom:4px">${escapeHtml(camera.name)}</div>
      <div class="video-wrap"><img alt="" style="width:100%;display:block;background:#000;min-height:160px"><canvas></canvas></div>`;
    grid.appendChild(wrap);
    const img = wrap.querySelector("img");
    const canvas = wrap.querySelector("canvas");
    const player = new FramePlayer(img, canvas,
      (t) => `/api/runs/${replay.run_id}/frame/${camera.id}?t=${t.toFixed(3)}`,
      { duration: camera.duration || 0, onFrame: drawOverlays });
    replayCameras.push({ camera, player, canvas, img, rows, times });
  });
  setReplayTime(0);
}
function setReplayTime(global) {
  replayTime = Math.max(0, Math.min(global, maxDuration()));
  replayCameras.forEach(({ camera, player }) =>
    player.setTime(replayTime - (camera.start_offset || 0)));
  $("rp-seek").value = (replayTime / maxDuration()) * 1000;
  $("rp-time").textContent = fmt(replayTime) + "s";
  updateChartsMarker();
}
function floorIndex(times, value) {
  let lo = 0, hi = times.length - 1, result = -1;
  while (lo <= hi) { const mid = (lo + hi) >> 1; if (times[mid] <= value + 1e-6) { result = mid; lo = mid + 1; } else hi = mid - 1; }
  return result;
}
function activeFilter() {
  const text = $("id-filter").value.trim();
  if (!text) return null;
  return new Set(text.split(",").map((s) => Number(s.trim())).filter((n) => !isNaN(n)));
}
function drawOverlays() {
  if (!replay) return;
  const filter = activeFilter();
  const showTrails = $("trails-toggle").checked;
  const trailLen = Number($("trail-length").value) || 3;
  replayCameras.forEach(({ camera, player, canvas, img, rows, times }) => {
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!img.naturalWidth) return;
    const globalTime = player.time + (camera.start_offset || 0);
    const index = floorIndex(times, globalTime);
    if (index < 0) return;
    const frameTime = times[index];
    const current = [];
    for (let i = index; i >= 0 && times[i] === frameTime; i--) current.push(rows[i]);
    const scaleX = canvas.width / img.naturalWidth, scaleY = canvas.height / img.naturalHeight;
    const lineWidth = Math.max(2, canvas.width / 320);
    if (showTrails) {
      const paths = {};
      for (let i = index; i >= 0 && times[i] >= globalTime - trailLen; i--) {
        const row = rows[i];
        if (filter && !filter.has(Number(row.id))) continue;
        (paths[row.id] = paths[row.id] || []).push(row);
      }
      Object.entries(paths).forEach(([id, points]) => {
        ctx.strokeStyle = idColor(id); ctx.lineWidth = lineWidth * 0.7; ctx.globalAlpha = 0.7;
        ctx.beginPath();
        points.reverse().forEach((p, j) => {
          const cx = (p.box[0] + p.box[2]) / 2 * scaleX, cy = (p.box[1] + p.box[3]) / 2 * scaleY;
          if (j === 0) ctx.moveTo(cx, cy); else ctx.lineTo(cx, cy);
        });
        ctx.stroke(); ctx.globalAlpha = 1;
      });
    }
    current.forEach((row) => {
      if (filter && !filter.has(Number(row.id))) return;
      const [x1, y1, x2, y2] = row.box;
      const color = idColor(row.id);
      ctx.strokeStyle = color; ctx.lineWidth = lineWidth;
      ctx.strokeRect(x1 * scaleX, y1 * scaleY, (x2 - x1) * scaleX, (y2 - y1) * scaleY);
      const plate = plateFor(row.key);
      const label = `ID ${row.id}` + (plate ? " " + plate : "");
      ctx.font = `${Math.max(13, canvas.width / 40)}px system-ui`;
      const width = ctx.measureText(label).width + 8;
      ctx.fillStyle = color;
      ctx.fillRect(x1 * scaleX, Math.max(0, y1 * scaleY - 20), width, 20);
      ctx.fillStyle = "#fff"; ctx.fillText(label, x1 * scaleX + 4, Math.max(14, y1 * scaleY - 5));
    });
  });
}
let plateLookup = null;
function plateFor(trackKey) {
  if (!plateLookup) {
    plateLookup = {};
    (replay.plates || []).forEach((p) => { if (p.corrected_text) plateLookup[p.track_key] = p.corrected_text; });
  }
  return plateLookup[trackKey] || "";
}
function playReplay() {
  if (!replayCameras.length || replayPlaying) return;
  replayPlaying = true;
  const speed = Number($("rp-speed").value) || 1;
  const pfps = Number(replay.config.process_fps) || 10;
  const step = () => {
    if (!replayPlaying) return;
    const next = replayTime + 1 / pfps;
    if (next >= maxDuration()) { stopReplay(); return; }
    setReplayTime(next);
    replayTimer = setTimeout(step, 1000 / (pfps * speed));
  };
  step();
}
function stopReplay() {
  replayPlaying = false;
  clearTimeout(replayTimer);
  drawOverlays();
}
$("rp-play").addEventListener("click", playReplay);
$("rp-pause").addEventListener("click", stopReplay);
$("rp-speed").addEventListener("change", () => { if (replayPlaying) { stopReplay(); playReplay(); } });
$("rp-seek").addEventListener("input", () => {
  setReplayTime((Number($("rp-seek").value) / 1000) * maxDuration());
  drawOverlays();
});
["trails-toggle", "trail-length", "id-filter"].forEach((id) =>
  $(id).addEventListener("change", drawOverlays));

function buildIdentityTable() {
  plateLookup = null;
  const grouped = {};
  replay.identities.forEach((row) => {
    const id = row.global_id;
    const entry = grouped[id] || (grouped[id] = { id, cls: row.class, cameras: new Set(),
      first: Infinity, last: -Infinity, matched_by: new Set(), dist: row.match_distance,
      uncertain: false, plate: row.plate_text });
    row.cameras.split(",").forEach((c) => entry.cameras.add(c));
    entry.first = Math.min(entry.first, Number(row.first_time));
    entry.last = Math.max(entry.last, Number(row.last_time));
    entry.matched_by.add(row.matched_by);
    entry.uncertain = entry.uncertain || row.uncertain === "True";
    if (row.plate_text) entry.plate = row.plate_text;
    if (row.match_distance) entry.dist = row.match_distance;
  });
  const body = $("identity-table").querySelector("tbody");
  body.innerHTML = "";
  Object.values(grouped).sort((a, b) => Number(a.id) - Number(b.id)).forEach((entry) => {
    const row = document.createElement("tr");
    row.innerHTML = `<td><span class="idchip" style="background:${idColor(entry.id)}">${entry.id}</span></td>
      <td>${entry.cls}</td><td>${[...entry.cameras].join(", ")}</td>
      <td>${fmt(entry.first)}</td><td>${fmt(entry.last)}</td>
      <td>${[...entry.matched_by].join("/")}</td><td>${entry.dist || "-"}</td>
      <td>${entry.uncertain ? "yes" : ""}</td><td>${entry.plate || "-"}</td>`;
    body.appendChild(row);
  });
}
function buildSummaryTable() {
  const s = replay.summary;
  const rows = [
    ["Mode", s.mode], ["Wall time (s)", fmt(s.wall_clock_seconds)],
    ["Process CPU time (s)", fmt(s.process_cpu_time_seconds)],
    ["Frames read", s.frames_read], ["Frames processed", s.frames_processed],
    ["Frames skipped", s.frames_skipped], ["Throughput (fps)", fmt(s.throughput_fps)],
    ["Real-time factor", fmt(s.real_time_factor, 3)],
    ["Latency mean (ms)", fmt(s.latency_ms?.mean)], ["Latency p95 (ms)", fmt(s.latency_ms?.p95)],
    ["Latency max (ms)", fmt(s.latency_ms?.max)], ["Peak RAM (MB)", fmt(s.peak_ram_mb)],
    ["Global IDs", s.global_ids], ["Tracks", s.tracks],
    ["Person Re-ID", s.person_reid_model || "-"], ["Vehicle Re-ID", s.vehicle_reid_model || "-"],
    ["Plate stage", s.plate_stage_enabled ? "on" : "off"], ["OCR", s.ocr_engine || "-"],
    ["Clicked targets", s.seeded_targets ?? 0],
  ];
  $("summary-table").innerHTML = rows.map(([k, v]) => `<tr><td class="muted">${k}</td><td>${v ?? "-"}</td></tr>`).join("");
}

// ---------------- charts ----------------
let chartDefs = [];
function buildCharts() {
  const container = $("charts");
  container.innerHTML = "";
  const frames = replay.frames.filter((f) => f.processed === "True");
  const system = replay.system;
  const latency = frames.map((f) => ({
    t: Number(f.timestamp),
    v: ["decode", "preprocess", "detect", "track", "crop_score", "plate_detect", "ocr",
        "person_reid", "vehicle_reid", "matching", "visualization", "logging"]
      .reduce((sum, stage) => sum + Number(f[stage + "_ms"] || 0), 0),
  }));
  const series = [
    ["Latency (ms)", latency],
    ["Active tracks", frames.map((f) => ({ t: Number(f.timestamp), v: Number(f.active_tracks) }))],
    ["Gallery size", frames.map((f) => ({ t: Number(f.timestamp), v: Number(f.gallery_size) }))],
    ["CPU %", system.map((r) => ({ t: Number(r.time), v: Number(r.cpu_percent) }))],
    ["RAM (MB)", system.map((r) => ({ t: Number(r.time), v: Number(r.ram_mb) }))],
  ];
  chartDefs = [];
  series.forEach(([title, points]) => {
    const box = document.createElement("div");
    box.className = "chart-box";
    box.innerHTML = `<h3>${title}</h3><canvas></canvas>`;
    container.appendChild(box);
    const canvas = box.querySelector("canvas");
    chartDefs.push({ canvas, points, title });
  });
  drawCharts();
  drawStageChart();
}
function drawCharts() {
  const duration = maxDuration();
  chartDefs.forEach(({ canvas, points }) => {
    canvas.width = canvas.clientWidth || 300; canvas.height = 120;
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!points.length) return;
    const maxV = Math.max(...points.map((p) => p.v), 1e-6);
    ctx.strokeStyle = "#4aa3ff"; ctx.lineWidth = 1.5; ctx.beginPath();
    points.forEach((p, i) => {
      const x = (p.t / duration) * canvas.width;
      const y = canvas.height - (p.v / maxV) * (canvas.height - 10) - 5;
      if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
    });
    ctx.stroke();
  });
}
function updateChartsMarker() {
  if (!replayCameras.length) return;
  const global = replayTime;
  const duration = maxDuration();
  chartDefs.forEach(({ canvas, points }) => {
    const ctx = canvas.getContext("2d");
    // redraw base then marker
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (points.length) {
      const maxV = Math.max(...points.map((p) => p.v), 1e-6);
      ctx.strokeStyle = "#4aa3ff"; ctx.lineWidth = 1.5; ctx.beginPath();
      points.forEach((p, i) => {
        const x = (p.t / duration) * canvas.width;
        const y = canvas.height - (p.v / maxV) * (canvas.height - 10) - 5;
        if (i === 0) ctx.moveTo(x, y); else ctx.lineTo(x, y);
      });
      ctx.stroke();
    }
    const x = (global / duration) * canvas.width;
    ctx.strokeStyle = "#f85149"; ctx.lineWidth = 1; ctx.beginPath();
    ctx.moveTo(x, 0); ctx.lineTo(x, canvas.height); ctx.stroke();
  });
}
function drawStageChart() {
  const canvas = $("stage-chart");
  canvas.width = canvas.clientWidth || 600; canvas.height = 160;
  const ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  const stages = replay.summary.stage_ms || {};
  const entries = Object.entries(stages).filter(([, v]) => v.mean > 0).sort((a, b) => b[1].mean - a[1].mean);
  if (!entries.length) return;
  const maxV = Math.max(...entries.map(([, v]) => v.mean));
  const barH = Math.min(20, (canvas.height - 10) / entries.length);
  entries.forEach(([name, value], i) => {
    const y = i * barH + 4;
    const width = (value.mean / maxV) * (canvas.width - 160);
    ctx.fillStyle = "#4aa3ff"; ctx.fillRect(120, y, width, barH - 3);
    ctx.fillStyle = "#8b98a5"; ctx.font = "11px system-ui";
    ctx.fillText(name, 4, y + barH - 6);
    ctx.fillStyle = "#e6edf3"; ctx.fillText(fmt(value.mean, 1) + " ms", 124 + width, y + barH - 6);
  });
}

// ---------------- models ----------------
async function refreshModels() {
  const models = await api("/api/models");
  const groups = {};
  models.forEach((model) => {
    const key = model.type + (model.type === "reid" ? ` (${model.domain || "person"})` : "");
    (groups[key] = groups[key] || []).push(model);
  });
  const container = $("models-list");
  container.innerHTML = "";
  Object.entries(groups).forEach(([group, entries]) => {
    const panel = document.createElement("div");
    panel.className = "panel";
    panel.innerHTML = `<h2 style="font-size:14px">${group}</h2><table><thead><tr>
      <th>Name</th><th>Status</th><th>Trained on</th><th>Params</th><th>Size MB</th><th></th></tr></thead><tbody></tbody></table>`;
    const body = panel.querySelector("tbody");
    entries.sort((a, b) => a.name.localeCompare(b.name)).forEach((model) => {
      const row = document.createElement("tr");
      row.innerHTML = `<td>${model.name}</td><td><span class="badge ${model.status}">${model.status}</span></td>
        <td class="muted">${model.trained_on || "-"}</td><td>${model.params ? model.params.toLocaleString() : "-"}</td>
        <td>${model.size_mb ?? "-"}</td>
        <td>${model.download_url && model.status !== "ready" ? `<button class="btn secondary small" data-dl="${model.name}">Download</button>` : ""}</td>`;
      body.appendChild(row);
    });
    container.appendChild(panel);
  });
  container.querySelectorAll("[data-dl]").forEach((button) =>
    button.addEventListener("click", async () => {
      button.disabled = true; button.textContent = "...";
      const result = await jsonPost("/api/models/download", { name: button.dataset.dl });
      toast(result.map((r) => `${r.name}: ${r.status}`).join(", "), "success");
      refreshModels();
    }));
}
$("verify-models").addEventListener("click", async () => {
  $("models-status").textContent = "Verifying...";
  const results = await jsonPost("/api/models/verify", {});
  const ok = results.filter((r) => r.ok === true).length;
  const fail = results.filter((r) => r.ok === false).length;
  $("models-status").textContent = `${ok} OK, ${fail} FAIL`;
  toast(`Verified: ${ok} OK, ${fail} FAIL`, fail ? "error" : "success");
  refreshModels();
});
$("download-all").addEventListener("click", async () => {
  $("models-status").textContent = "Downloading...";
  const results = await jsonPost("/api/models/download", { all: true });
  $("models-status").textContent = results.map((r) => `${r.name}:${r.status}`).join(" ");
  refreshModels();
});
$("add-model-btn").addEventListener("click", async () => {
  const file = $("add-weights").files[0];
  const name = $("add-name").value.trim();
  if (!file || !name) { toast("Provide a name and a weights file", "error"); return; }
  const form = new FormData();
  form.append("file", file); form.append("type", $("add-type").value); form.append("name", name);
  form.append("domain", $("add-domain").value);
  if ($("add-arch").value) form.append("arch", $("add-arch").value);
  if ($("add-trained").value) form.append("trained_on", $("add-trained").value);
  try {
    await api("/api/models/add", { method: "POST", body: form });
    toast("Model added: " + name, "success"); refreshModels();
  } catch (error) { toast(error.message, "error"); }
});

// ---------------- compare ----------------
async function refreshExperiments() {
  try {
    const experiments = await api("/api/experiments");
    $("experiment-select").innerHTML = experiments.map((e) => `<option value="${e}">${e}</option>`).join("");
    loadComparisons();
  } catch (e) { $("compare-status").textContent = "Comparison backend not ready yet."; }
}
$("start-compare").addEventListener("click", async () => {
  const experiment = $("experiment-select").value;
  if (!experiment) return;
  $("compare-status").textContent = "Starting...";
  try {
    const result = await jsonPost("/api/compare", { experiment });
    $("compare-status").textContent = "Running: " + (result.name || experiment);
    pollComparison(result.name || experiment);
  } catch (error) { toast(error.message, "error"); $("compare-status").textContent = ""; }
});
let comparePoll = null;
function pollComparison(name) {
  clearTimeout(comparePoll);
  comparePoll = setTimeout(async () => {
    const status = await api("/api/comparisons/" + name);
    if (status.status === "running") { $("compare-status").textContent = `Running ${status.done || 0}/${status.total || "?"}`; pollComparison(name); }
    else { $("compare-status").textContent = status.status; loadComparisons(); }
  }, 2000);
}
async function loadComparisons() {
  try {
    const list = await api("/api/comparisons");
    const container = $("compare-results");
    if (!list.length) { container.innerHTML = '<p class="hint">No comparisons yet.</p>'; return; }
    container.innerHTML = "";
    for (const name of list) {
      const data = await api("/api/comparisons/" + name);
      const panel = document.createElement("div");
      panel.className = "panel";
      let table = "";
      if (data.results && data.results.length) {
        const keys = Object.keys(data.results[0]);
        table = `<table><thead><tr>${keys.map((k) => `<th>${k}</th>`).join("")}</tr></thead><tbody>
          ${data.results.map((row) => `<tr>${keys.map((k) => `<td>${row[k] ?? ""}</td>`).join("")}</tr>`).join("")}</tbody></table>`;
      }
      panel.innerHTML = `<h2 style="font-size:14px">${escapeHtml(name)} <span class="muted">(${data.status || ""})</span></h2>${table}`;
      container.appendChild(panel);
    }
  } catch (e) {}
}

// ---------------- init ----------------
refreshCameras();
$("click-status").textContent = "Click a person in the paused frame";