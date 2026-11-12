/* Multi-Camera Tracker — friendly browser app. Vanilla JS, offline (Tailwind compiled locally). */
"use strict";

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
const escapeHtml = (value) => String(value ?? "").replace(/[&<>"']/g, (character) => ({
  "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;",
}[character]));

let toastTimer = null;
function toast(message, kind = "") {
  let element = document.querySelector("#toast");
  if (!element) {
    element = document.createElement("div");
    element.id = "toast";
    element.className = "fixed left-1/2 bottom-6 z-[60] -translate-x-1/2 rounded-xl2 bg-espresso px-5 py-3 text-sm text-cream shadow-soft";
    document.body.appendChild(element);
  }
  element.textContent = message;
  element.style.borderColor = kind === "error" ? "#dc2626" : "#A3704C";
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => element.remove(), 4200);
}
const fmt = (v, d = 1) => (v === null || v === undefined || v === "" ? "–" : Number(v).toFixed(d));
function idColor(id) {
  const hue = (Number(id) * 47) % 360;
  return `hsl(${hue}, 62%, 42%)`;
}
function download(filename, blobOrUrl) {
  const a = document.createElement("a");
  a.href = blobOrUrl;
  a.download = filename;
  document.body.appendChild(a);
  a.click();
  a.remove();
}

/* ---------------- wizard steps ---------------- */
const STEPS = ["upload", "select", "models", "run", "results", "compare"];
const stepDone = { upload: false, select: false, models: false, run: false, results: false };
function showStep(name) {
  if (name !== "results" && location.hash) history.replaceState(null, "", location.pathname);
  STEPS.forEach((s) => $("panel-" + s).classList.toggle("hidden", s !== name));
  document.querySelectorAll("#stepper .step-btn[data-step]").forEach((b) => {
    const dot = b.querySelector("[data-dot]");
    const active = b.dataset.step === name;
    b.classList.toggle("is-active", active);
    b.setAttribute("aria-current", active ? "page" : "false");
    dot.className = (active ? "step-active" : stepDone[b.dataset.step] ? "step-done" : "step-idle");
  });
  if (name === "select") refreshTargetCameras();
  if (name === "models") refreshModelCards();
  if (name === "run") refreshRuns();
  if (name === "results") refreshReplayRuns();
  if (name === "compare") refreshComparePanel();
  window.scrollTo({ top: 0, behavior: "smooth" });
}
document.querySelectorAll("#stepper .step-btn[data-step]").forEach((b) => b.addEventListener("click", () => showStep(b.dataset.step)));
// Sidebar card: what this computer offers (fetched once).
api("/api/hardware").then((h) => {
  const acc = Object.keys(h.openvino_devices || {}).filter((d) => d !== "CPU");
  const names = acc.map((d) => (d.startsWith("GPU") ? "graphics chip" : d === "NPU" ? "NPU" : d));
  $("side-hardware-text").textContent = names.length
    ? `Uses the ${names.join(" and ")} as well as the processor.`
    : "Uses the processor only (no graphics chip or NPU found).";
}).catch(() => { $("side-hardware-text").textContent = "Runs privately on this computer."; });
document.querySelectorAll("[data-goto]").forEach((b) => b.addEventListener("click", () => showStep(b.dataset.goto)));

/* ---------------- friendly model statuses ---------------- */
function friendlyStatus(model) {
  switch (model.status) {
    case "ready":
      return { label: "Ready", cls: "badge-ok", tip: "Installed on this computer and working." };
    case "bootstrap_synthetic":
      return { label: "Practice weights", cls: "badge-warn", tip: "Trained on computer-generated images. Fine to try things out, but not for reporting accuracy." };
    case "needs_training":
      return { label: "Needs training", cls: "badge-off", tip: "Only a generic backbone exists. It must first be trained on labelled data on a computer with PyTorch (e.g. Google Colab), then added here." };
    case "weights_missing":
      return model.download_url
        ? { label: "One-click download", cls: "badge-warn", tip: "Not on this computer yet. Press Download to fetch it once (needs internet)." }
        : { label: "Not available", cls: "badge-off", tip: "No ready-made weights exist. Train or export it elsewhere, then add it in the Model library." };
    case "not_installed":
      return { label: "Optional extra", cls: "badge-off", tip: "Needs an optional package from the requirements files." };
    default:
      return { label: model.status, cls: "badge-off", tip: "" };
  }
}

/* ---------------- hybrid player (smooth native video, frame fallback) ---------------- */
class Player {
  constructor(opts) {
    this.video = opts.video; this.img = opts.img; this.canvas = opts.canvas;
    this.frameUrl = opts.frameUrl; this.videoUrl = opts.videoUrl;
    this.duration = opts.duration || 0; this.fps = opts.fps || 25;
    this.onFrame = opts.onFrame || (() => {}); this.onTime = opts.onTime || (() => {});
    this.mode = opts.mode || "auto";   // auto = try native video, else frames; frame = frames only
    this.time = 0; this.playing = false; this.speed = 1; this._raf = null; this._last = 0;
    this._prefetch = {};
    if (this.video && this.mode === "auto" && this.videoUrl) {
      this.video.src = this.videoUrl;
      this.video.addEventListener("loadedmetadata", () => {
        if (this.video.videoWidth > 0) {
          this.mode = "video";
          this.duration = this.video.duration || this.duration;
          this.img.classList.add("hidden"); this.video.classList.remove("hidden");
          this._sizeCanvas(this.video.videoWidth, this.video.videoHeight);
          this.onFrame();
        } else this._toFrameMode();
      });
      this.video.addEventListener("error", () => this._toFrameMode());
    } else this._toFrameMode();
  }
  _toFrameMode() {
    this.mode = "frame";
    if (this.video) this.video.classList.add("hidden");
    if (this.img) this.img.classList.remove("hidden");
    this.img.addEventListener("load", () => {
      this._sizeCanvas(this.img.naturalWidth, this.img.naturalHeight);
      this.onFrame();
    });
    this._loadFrame(this.time);
  }
  _sizeCanvas(w, h) { this.canvas.width = w; this.canvas.height = h; }
  _loadFrame(t) {
    const url = this.frameUrl(Math.max(0, t));
    if (this.img.src.endsWith(url)) { this.onFrame(); return; }
    this.img.src = url;
    for (let k = 1; k <= 2; k++) {   // prefetch the next couple of frames for smooth stepping
      const next = this.frameUrl(t + k / this.fps);
      if (!this._prefetch[next]) { const im = new Image(); im.src = next; this._prefetch[next] = im; }
    }
  }
  get current() { return this.mode === "video" ? this.video.currentTime : this.time; }
  setTime(t) {
    this.time = Math.max(0, Math.min(t, this.duration || t));
    if (this.mode === "video") this.video.currentTime = this.time;
    else this._loadFrame(this.time);
    this.onTime(this.time);
  }
  play() {
    if (this.playing) return;
    this.playing = true;
    if (this.mode === "video") { this.video.playbackRate = this.speed; this.video.play(); }
    this._last = performance.now();
    const loop = (now) => {
      if (!this.playing) return;
      const dt = (now - this._last) / 1000; this._last = now;
      if (this.mode === "frame") {
        this.time += dt * this.speed;
        if (this.time >= this.duration) { this.pause(); return; }
        this._loadFrame(this.time);
      }
      this.onTime(this.current);
      this.onFrame();
      this._raf = requestAnimationFrame(loop);
    };
    this._raf = requestAnimationFrame(loop);
  }
  pause() { this.playing = false; cancelAnimationFrame(this._raf); if (this.mode === "video") this.video.pause(); }
  setSpeed(s) { this.speed = s; if (this.mode === "video") this.video.playbackRate = s; }
}

/* ---------------- step 1: cameras ---------------- */
let cameras = [];
async function refreshCameras() {
  const workspace = await api("/api/workspace");
  cameras = workspace.cameras;
  stepDone.upload = cameras.length > 0;
  const list = $("camera-list");
  list.innerHTML = "";
  if (!cameras.length) {
    list.innerHTML = '<p class="text-sm text-taupe">No cameras yet — add your first video above.</p>';
    return;
  }
  cameras.forEach((camera) => {
    const card = document.createElement("div");
    card.className = "card p-3";
    card.innerHTML = `
      <img src="/api/cameras/${camera.id}/thumb" class="w-full rounded-lg" alt="">
      <div class="mt-2 flex items-center gap-2">
        <div class="min-w-0 flex-1">
          <p class="truncate text-sm font-semibold">${camera.name}</p>
          <p class="text-xs text-taupe">${camera.info.width}×${camera.info.height} · ${fmt(camera.info.duration_seconds)} s</p>
        </div>
        <button class="btn-danger text-xs" data-del="${camera.id}">Remove</button>
      </div>
      <details class="mt-3 rounded-xl bg-cream px-3 py-2">
      <summary class="cursor-pointer text-xs font-semibold text-ink">Camera settings
        <span class="font-normal text-taupe">· offset ${camera.start_offset_seconds || 0} s · size ${camera.imgsz || "auto"} · ${camera.recording_start ? "clock " + escapeHtml(camera.recording_start.slice(0, 16).replace("T", " ")) : "clip time"}</span></summary>
      <label class="tip mt-2 block text-xs text-taupe" data-tip="Shift this camera's clock to line it up with the others if the recordings do not start at the same moment. Usually leave at 0.">
        Start offset (s)
        <input type="number" step="0.1" value="${camera.start_offset_seconds}" data-offset="${camera.id}" class="input mt-1 text-xs">
      </label>
      <label class="tip mt-2 block text-xs text-taupe" data-tip="Picture size the detector uses for this camera. Larger finds small or far-away people in crowds but is slower for this camera only. Automatic uses the size from the analysis settings.">
        Detector picture size
        <select data-imgsz="${camera.id}" class="input mt-1 text-xs">
          ${[["", "Automatic (analysis setting)"], ["640", "640"], ["960", "960 (crowds, far away)"], ["1280", "1280 (very small people; slow)"]]
            .map(([v, t]) => `<option value="${v}" ${String(camera.imgsz || "") === v ? "selected" : ""}>${t}</option>`).join("")}
        </select>
      </label>
      <label class="tip mt-2 block text-xs text-taupe" data-tip="Real date and time of this video's first frame, so results show clock times. Filled in automatically when the file says it; otherwise type it, or leave empty to show time into the clip.">
        Recording started at ${camera.recording_start_source === "metadata" ? "(from the file)" : camera.recording_start ? "(typed)" : "(unknown: clip time is used)"}
        <input type="datetime-local" step="1" value="${(camera.recording_start || "").slice(0, 19)}" data-start="${camera.id}" class="input mt-1 text-xs">
      </label>
      </details>`;
    list.appendChild(card);
  });
  list.querySelectorAll("[data-del]").forEach((b) => b.addEventListener("click", async () => {
    await api("/api/cameras/" + b.dataset.del, { method: "DELETE" });
    toast("Camera removed"); refreshCameras();
  }));
  list.querySelectorAll("[data-offset]").forEach((i) => i.addEventListener("change", async () => {
    await jsonPost(`/api/cameras/${i.dataset.offset}/offset`, { offset: Number(i.value) }, "PUT");
    toast("Offset saved");
  }));
  list.querySelectorAll("select[data-imgsz]").forEach((i) => i.addEventListener("change", async () => {
    await jsonPost(`/api/cameras/${i.dataset.imgsz}/imgsz`, { imgsz: i.value ? Number(i.value) : null }, "PUT");
    toast("Picture size saved for this camera");
  }));
  list.querySelectorAll("[data-start]").forEach((i) => i.addEventListener("change", async () => {
    try {
      await jsonPost(`/api/cameras/${i.dataset.start}/start`, { recording_start: i.value || null }, "PUT");
      toast(i.value ? "Recording start time saved" : "Start time cleared");
      refreshCameras();
    } catch (e) { toast(e.message, "error"); }
  }));
}
$("upload-btn").addEventListener("click", async () => {
  const file = $("video-file").files[0];
  if (!file) { toast("Choose a video file first", "error"); return; }
  const form = new FormData(); form.append("file", file);
  if ($("camera-name").value) form.append("name", $("camera-name").value);
  $("upload-btn").disabled = true; $("upload-btn").textContent = "Adding…";
  try {
    await api("/api/cameras", { method: "POST", body: form });
    toast("Camera added"); $("video-file").value = ""; $("camera-name").value = "";
    await refreshCameras();
  } catch (e) { toast("Could not add video: " + e.message, "error"); }
  $("upload-btn").disabled = false; $("upload-btn").textContent = "Add camera";
});

$("local-add-btn").addEventListener("click", async () => {
  const path = $("local-path").value.trim();
  if (!path) { toast("Paste the full path to the video first", "error"); return; }
  $("local-add-btn").disabled = true; $("local-add-btn").textContent = "Reading…";
  try {
    const camera = await jsonPost("/api/cameras/local", { path, name: $("camera-name").value || null });
    toast("Added " + camera.name + " (read in place, no upload)");
    $("local-path").value = ""; $("camera-name").value = "";
    await refreshCameras();
  } catch (e) { toast(e.message, "error"); }
  $("local-add-btn").disabled = false; $("local-add-btn").textContent = "Add from path";
});

/* ---------------- step 2: click targets ---------------- */
let selectPlayer = null, targetKind = "person", targets = [];
function refreshTargetCameras() {
  const select = $("target-camera");
  const prev = select.value;
  select.innerHTML = cameras.map((c) => `<option value="${c.id}">${c.name}</option>`).join("");
  if (prev && cameras.some((c) => c.id === prev)) select.value = prev;
  loadSelectCamera();
  refreshTargets();
}
$("target-camera").addEventListener("change", loadSelectCamera);
function loadSelectCamera() {
  if (selectPlayer) selectPlayer.pause();
  const camera = cameras.find((c) => c.id === $("target-camera").value);
  if (!camera) return;
  selectPlayer = new Player({
    video: $("play-video"), img: $("play-img"), canvas: $("play-canvas"),
    videoUrl: `/api/cameras/${camera.id}/video`,
    frameUrl: (t) => `/api/cameras/${camera.id}/frame?t=${t.toFixed(3)}`,
    duration: camera.info.duration_seconds, fps: camera.info.fps || 25, mode: "auto",
    onTime: (t) => { $("sel-seek").value = (t / (selectPlayer.duration || 1)) * 1000; $("sel-time").textContent = fmt(t) + " s"; },
  });
  $("click-status").textContent = "Press Play, pause on a clear frame, then click a " + targetKind + ".";
}
document.querySelectorAll("#mode-toggle .kind-btn").forEach((b) => b.addEventListener("click", () => {
  targetKind = b.dataset.kind;
  document.querySelectorAll("#mode-toggle .kind-btn").forEach((x) => {
    x.className = "kind-btn px-5 py-2 text-sm font-semibold " + (x === b ? "bg-caramel text-white" : "bg-white text-espresso");
  });
  $("click-status").textContent = "Now click a " + targetKind + " in the paused picture.";
}));
function syncSelectButton() {
  const playing = !!(selectPlayer && selectPlayer.playing);
  $("sel-play").textContent = playing ? "❚❚ Pause" : "▶ Play";
  $("sel-play").className = playing ? "btn-ghost" : "btn-primary";
}
$("sel-play").addEventListener("click", () => {
  if (!selectPlayer) return;
  if (selectPlayer.playing) selectPlayer.pause(); else selectPlayer.play();
  setTimeout(syncSelectButton, 30);
});
setInterval(syncSelectButton, 500);  // also follows the video stopping at its end
$("sel-seek").addEventListener("input", () => selectPlayer && selectPlayer.pause() || selectPlayer.setTime((Number($("sel-seek").value) / 1000) * selectPlayer.duration));
let drawMode = false, drawStart = null, drawBox = null;
function setDrawMode(on) {
  drawMode = on;
  const b = $("draw-box-btn");
  if (b) { b.className = on ? "btn-primary text-xs" : "btn-ghost text-xs"; b.textContent = on ? "✎ Drawing: drag around them" : "✎ Draw a box instead"; }
  $("play-canvas").style.cursor = on ? "crosshair" : "";
}
function visibilityAdvice(target, camera) {
  if (target.analysis_visible !== false) return "";
  return `<span class="badge-warn">Small or far away</span> The analysis at its current picture size will probably miss this ${target.kind}.
    <button class="btn-ghost text-xs" data-imgsz="${target.suggested_imgsz}" data-cam="${camera.id}">Use picture size ${target.suggested_imgsz} for ${escapeHtml(camera.name)}</button>
    <span class="text-taupe">(only this camera gets slower)</span>`;
}
async function addTarget(body, camera) {
  $("click-status").textContent = "Looking at that spot…";
  try {
    const target = await jsonPost("/api/targets", body);
    stepDone.select = true;
    lastClickBox = target.box;
    toast(`Added ${target.kind} #${target.global_id}${target.plate ? " (plate " + target.plate + ")" : ""}`);
    const how = { zoomed: " (found by zooming in)", drawn: " (your box)" }[target.selected_by] || "";
    $("click-status").innerHTML = `Selected ${target.kind} #${target.global_id}${how}. Click more, or continue. ${visibilityAdvice(target, camera)}`;
    $("click-status").querySelectorAll("[data-imgsz]").forEach((b) => b.addEventListener("click", async () => {
      await jsonPost(`/api/cameras/${b.dataset.cam}/imgsz`, { imgsz: Number(b.dataset.imgsz) }, "PUT");
      toast(`${camera.name} will be analysed at picture size ${b.dataset.imgsz}`);
      b.replaceWith(document.createTextNode(`✓ ${camera.name} set to ${b.dataset.imgsz}.`));
      refreshCameras();
    }));
    setDrawMode(false);
    drawHover(null);
    refreshTargets();
  } catch (e) {
    toast(e.message, "error");
    $("click-status").textContent = e.message;
    if (!body.box) setDrawMode(true);  // nothing detected there: let them draw it
  }
}
const canvasPoint = (event) => {
  const rect = $("play-canvas").getBoundingClientRect();
  return [(event.clientX - rect.left) / rect.width * $("play-canvas").width, (event.clientY - rect.top) / rect.height * $("play-canvas").height];
};
$("play-canvas").addEventListener("mousedown", (event) => {
  if (!drawMode || !selectPlayer || selectPlayer.playing) return;
  drawStart = canvasPoint(event); drawBox = null;
});
$("play-canvas").addEventListener("mousemove", (event) => {
  if (!drawMode || !drawStart) return;
  const [x, y] = canvasPoint(event);
  drawBox = [Math.min(drawStart[0], x), Math.min(drawStart[1], y), Math.max(drawStart[0], x), Math.max(drawStart[1], y)];
  drawHover(drawBox, "your box");
});
window.addEventListener("mouseup", async () => {
  if (!drawMode || !drawStart) return;
  drawStart = null;
  if (!drawBox) return;
  const camera = cameras.find((c) => c.id === $("target-camera").value);
  const box = drawBox; drawBox = null;
  await addTarget({ camera_id: camera.id, time: selectPlayer.current, x: (box[0] + box[2]) / 2, y: (box[1] + box[3]) / 2, kind: targetKind, box }, camera);
});
$("play-canvas").addEventListener("click", async (event) => {
  if (!selectPlayer || drawMode) return;
  if (selectPlayer.playing) { toast("Pause first, then click the person or car", "error"); return; }
  const [x, y] = canvasPoint(event);
  const camera = cameras.find((c) => c.id === $("target-camera").value);
  await addTarget({ camera_id: camera.id, time: selectPlayer.current, x, y, kind: targetKind }, camera);
});
{
  // "Draw a box" button next to the click status line
  const button = document.createElement("button");
  button.id = "draw-box-btn"; button.className = "btn-ghost text-xs mt-2";
  button.title = "When a click finds nobody (crowds, far away, partly hidden), drag a box around the person or car.";
  button.addEventListener("click", () => setDrawMode(!drawMode));
  $("click-status").insertAdjacentElement("afterend", button);
  setDrawMode(false);
}
async function refreshTargets() {
  targets = await api("/api/targets");
  $("target-count").textContent = `(${targets.length})`;
  const list = $("target-list");
  list.innerHTML = targets.length ? "" : '<p class="text-sm text-taupe">Nothing selected yet — that is fine, the app will track everyone.</p>';
  targets.forEach((t) => {
    const row = document.createElement("div");
    row.className = "card flex items-center gap-3 p-3";
    row.innerHTML = `
      <img src="/api/targets/${t.id}/thumb" class="h-14 w-14 rounded-lg object-cover" alt="">
      <div class="min-w-0 flex-1">
        <p class="text-sm font-semibold"><span class="mr-1 inline-block h-3 w-3 rounded-full" style="background:${idColor(t.global_id)}"></span>${t.kind} #${t.global_id}</p>
        <p class="truncate text-xs text-taupe">${t.plate ? "plate " + t.plate + " · " : ""}at ${fmt(t.time)} s</p>
      </div>
      <button class="btn-danger text-xs" data-del="${t.id}">Remove</button>`;
    list.appendChild(row);
  });
  list.querySelectorAll("[data-del]").forEach((b) => b.addEventListener("click", async () => {
    await api("/api/targets/" + b.dataset.del, { method: "DELETE" }); refreshTargets();
  }));
}

/* ---------------- step 3: model cards ---------------- */
let options = {}, config = {};
const ROLES = [
  ["detector", "Find people & cars", "Looks at every frame and draws boxes around people and cars. Bigger models are more accurate but slower."],
  ["tracker", "Follow movement in one camera", "Connects the boxes frame-to-frame inside one camera so each person or car keeps its number while on screen."],
  ["reid", "Recognise the same person", "Compares how a person looks (clothes, build) so the same person gets the same number in different cameras. Faces are never used."],
  ["vehicle_reid", "Recognise the same car", "Same idea for cars, used when the number plate cannot be read."],
  ["plate_detector", "Find licence plates", "Finds the plate rectangle on each car so its text can be read."],
  ["ocr", "Read plate text", "Reads the letters and numbers on a plate, so the same car can be matched by its plate across cameras."],
];
async function refreshModelCards() {
  options = await api("/api/options");
  config = await api("/api/config");
  const container = $("model-cards");
  container.innerHTML = "";
  for (const [key, label, tip] of ROLES) {
    const items = options[key] || [];
    const card = document.createElement("div");
    card.className = "card";
    card.innerHTML = `
      <label class="tip field-label" data-tip="${tip}">${label} <span class="text-taupe">ⓘ</span></label>
      <div class="flex items-center gap-2">
        <select id="cfg-${key}" class="input flex-1"></select>
        <span id="chip-${key}"></span>
      </div>
      <div class="mt-2 flex items-center gap-2">
        <button id="dl-${key}" class="btn-ghost hidden text-xs">Download</button>
        <p id="note-${key}" class="text-xs text-taupe"></p>
      </div>`;
    container.appendChild(card);
    const select = card.querySelector("select");
    // Only models that can run here; the rest are listed on the Models page.
    const runnable = items.filter((m) => m.status === "ready" || m.name === config[key]);
    const hidden = items.length - runnable.length;
    select.innerHTML = `<option value="auto">Automatic (best ready model)</option>` +
      (key === "reid" || key === "vehicle_reid" ? `<option value="none">Off</option>` : "") +
      runnable.map((m) => `<option value="${m.name}">${m.name}</option>`).join("");
    if (hidden > 0) card.querySelector("p[id^=note-]").dataset.hidden = `${hidden} more on the Models page (download, export or train).`;
    select.value = config[key] || "auto";
    const update = () => {
      const name = select.value;
      const model = items.find((m) => m.name === name);
      const chip = $("chip-" + key), dl = $("dl-" + key), note = $("note-" + key);
      const more = note.dataset.hidden ? " " + note.dataset.hidden : "";
      if (!model) { chip.innerHTML = '<span class="badge-ok">Ready</span>'; dl.classList.add("hidden"); note.textContent = "The app picks the best installed model." + more; return; }
      const f = friendlyStatus(model);
      chip.innerHTML = `<span class="tip ${f.cls}" data-tip="${f.tip}">${f.label}</span>`;
      dl.classList.toggle("hidden", !(model.download_url && model.status !== "ready"));
      dl.onclick = async () => { dl.disabled = true; dl.textContent = "Downloading…"; await jsonPost("/api/models/download", { name: model.name }); toast("Downloaded " + model.name); refreshModelCards(); };
      note.textContent = model.trained_on && model.trained_on !== "unknown" ? "Trained on: " + model.trained_on : "";
    };
    select.addEventListener("change", update); update();
  }
  buildAdvanced();
}
const ADVANCED = [
  ["process_fps", "Frames analysed per second", 1, "How many frames per second to look at. Higher follows fast movement better but is slower."],
  ["imgsz", "Detector picture size", 32, "Size of the picture given to the detector. Bigger sees small distant objects better but is slower."],
  ["camera_workers", "Detector calls in flight (0 = auto)", 1, "How many frames the detector works on at the same time. Auto picks 4 on the built-in graphics chip and a safe number for the processor otherwise. Tracking and matching still happen in timestamp order."],
  ["conf", "Detection certainty", 0.05, "Minimum confidence to accept a detection. Raise it to ignore faint guesses."],
  ["match_threshold", "Same-person strictness", 0.05, "How alike two people must look to be called the same person. Lower = stricter (fewer wrong merges)."],
  ["vehicle_match_threshold", "Same-car strictness", 0.05, "How alike two cars must look to be called the same car. Lower = stricter."],
  ["min_track_frames", "Frames before trusting a track", 1, "How many frames a person must be seen before the app commits to following them."],
];
function buildAdvanced() {
  const box = $("adv-fields");
  box.innerHTML = "";
  for (const [key, label, step, tip] of ADVANCED) {
    const div = document.createElement("div");
    div.innerHTML = `<label class="tip field-label" data-tip="${tip}">${label} <span class="text-taupe">ⓘ</span></label>
      <input type="number" step="${step}" id="adv-${key}" value="${config[key] ?? ""}" class="input">`;
    box.appendChild(div);
    div.querySelector("input").addEventListener("change", saveConfig);
  }
  const linking = document.createElement("div");
  linking.innerHTML = `<label class="tip field-label" data-tip="How cars are matched across cameras: by number plate first, by looks only, or by looks only ignoring plates.">How cars are matched ⓘ</label>
    <select id="adv-car_linking" class="input">${options.car_linking.map((v) => `<option>${v}</option>`).join("")}</select>`;
  box.appendChild(linking);
  linking.querySelector("select").value = config.car_linking;
  linking.querySelector("select").addEventListener("change", saveConfig);

  const plates = document.createElement("div");
  plates.innerHTML = `<label class="field-label">Plate detection and OCR</label>
    <select id="adv-plate_stage_enabled" class="input">
      <option value="true">On</option><option value="false">Off</option>
    </select>`;
  box.appendChild(plates);
  plates.querySelector("select").value = config.plate_stage_enabled === false ? "false" : "true";
  plates.querySelector("select").addEventListener("change", saveConfig);

  for (const [key, label, tip, choices] of SPEED_CHOICES) {
    const div = document.createElement("div");
    div.innerHTML = `<label class="tip field-label" data-tip="${tip}">${label} <span class="text-taupe">ⓘ</span></label>
      <select id="adv-${key}" class="input">${choices.map(([v, t]) => `<option value="${v}">${t}</option>`).join("")}</select>`;
    box.appendChild(div);
    const select = div.querySelector("select");
    const current = config[key];
    select.value = current === undefined || current === null ? choices[0][0] : String(current);
    select.addEventListener("change", saveConfig);
  }
  const experimental = document.createElement("label");
  experimental.className = "tip flex items-center gap-2 text-sm";
  experimental.dataset.tip = "Try-out tools in the results: head count over time, zones and loitering, floor-plan route, focused re-analysis of one person. Saved in this browser only.";
  experimental.innerHTML = `<input type="checkbox" id="adv-experimental" class="accent-caramel"> Show experimental features ⓘ`;
  box.appendChild(experimental);
  const toggle = experimental.querySelector("input");
  try { toggle.checked = localStorage.getItem("experimental") === "1"; } catch (e) { /* private mode */ }
  toggle.addEventListener("change", () => {
    try { localStorage.setItem("experimental", toggle.checked ? "1" : "0"); } catch (e) { /* ignore */ }
    window.dispatchEvent(new Event("experimental:changed"));
    toast(toggle.checked ? "Experimental tools shown in Results" : "Experimental tools hidden");
  });
  const hw = document.createElement("p");
  hw.id = "hardware-note";
  hw.className = "text-xs text-taupe";
  hw.style.gridColumn = "1 / -1";
  box.appendChild(hw);
  api("/api/hardware").then((h) => {
    const cpu = h.cpu || {};
    const devices = Object.values(h.openvino_devices || {}).join(", ") || "none found";
    const acc = Object.keys(h.openvino_devices || {}).filter((d) => d !== "CPU");
    hw.textContent = `This computer: ${cpu.performance_cores ?? "?"} performance + ${cpu.efficient_cores ?? 0} efficient CPU cores` +
      (acc.length ? ` · also found: ${acc.map((d) => h.openvino_devices[d]).join(", ")}. Each model is placed automatically on whichever of these runs it fastest (tested once on this computer); video decoding uses the graphics chip.`
                  : " · no built-in graphics chip or NPU usable, so everything runs on the processor.");
  }).catch(() => {});
}
const SPEED_CHOICES = [
  ["decode_strategy", "Frame sampling", "Automatic reads only the video's keyframes when they are frequent enough for the frames-per-second you chose (much faster, and keyframes are the sharpest frames). The real rate used is shown in the results.",
    [["auto", "Automatic (keyframes when possible)"], ["keyframes", "Keyframes only"], ["frames", "Exact frames per second"]]],
  ["person_id_timing", "When to decide who a person is", "Early: after a few frames, so IDs appear quickly. At end: when the person leaves the camera, using the best pictures from their whole visit (more evidence, IDs appear later).",
    [["early", "Early (after a few frames)"], ["at_end", "When the person leaves the view"]]],
  ["review_matches", "Let me confirm or reject matches", "On: the results show Confirm / Not this person buttons next to every sighting, so a person checks the machine's matches and the case only keeps what was confirmed. Off: a fully automatic report.",
    [["true", "Yes, show Confirm / Not this person"], ["false", "No, fully automatic"]]],
  ["motion_gate", "Skip empty, unchanging frames", "When nobody is being followed in a camera and its picture is not changing, skip the detector for that frame. Big savings on quiet CCTV footage.",
    [["true", "On"], ["false", "Off"]]],
];
function collectConfig() {
  const out = {};
  ROLES.forEach(([key]) => { out[key] = $("cfg-" + key).value; });
  ADVANCED.forEach(([key]) => { const el = $("adv-" + key); if (el) out[key] = Number(el.value); });
  const linking = $("adv-car_linking"); if (linking) out.car_linking = linking.value;
  const plates = $("adv-plate_stage_enabled"); if (plates) out.plate_stage_enabled = plates.value === "true";
  const sampling = $("adv-decode_strategy"); if (sampling) out.decode_strategy = sampling.value;
  const idTiming = $("adv-person_id_timing"); if (idTiming) out.person_id_timing = idTiming.value;
  const review = $("adv-review_matches"); if (review) out.review_matches = review.value === "true";
  const gate = $("adv-motion_gate"); if (gate) out.motion_gate = gate.value === "true";
  return out;
}
let saveTimer = null;
function saveConfig() {
  clearTimeout(saveTimer);
  saveTimer = setTimeout(async () => {
    await jsonPost("/api/config", collectConfig(), "PUT");
    stepDone.models = true;
    toast("Settings saved");
  }, 400);
}

/* ---------------- step 4: run ---------------- */
let runPoll = null;
async function refreshRuns() {
  const runs = await api("/api/runs");
  const list = $("runs-list");
  list.innerHTML = runs.length ? "" : '<p class="text-sm text-taupe">No analyses yet.</p>';
  let running = false;
  runs.forEach((run) => {
    const active = run.status === "running" || run.status === "queued" || run.status === "paused";
    if (active) running = true;
    const s = run.summary || {};
    const row = document.createElement("div");
    row.className = "card flex flex-wrap items-center gap-3 p-3";
    const speed = s.timeline_speed ? ` · ${s.timeline_speed.toFixed(2)}× real time` : "";
    row.innerHTML = `
      <div class="min-w-0 flex-1">
        <p class="text-sm font-semibold">${escapeHtml(run.name || run.id)}</p>
        <p class="text-xs text-taupe">${run.status === "paused" ? `paused at ${Math.round((run.progress || 0) * 100)}% — resume to continue` : run.status === "done" ? `${s.global_ids ?? "–"} people & cars · ${s.frames_processed ?? "–"} frames${speed}` : run.status === "running" ? `working… ${Math.round((run.progress || 0) * 100)}%${liveText(run.live)}` : run.status === "queued" ? "waiting for the current analysis to finish" : run.status}</p>
      </div>
      ${run.status === "done" ? `<button class="btn-ghost text-xs" data-rename="${escapeHtml(run.id)}">Rename</button>` : ""}
      ${run.status === "running" || run.status === "paused" ? `<button class="btn-ghost text-xs" data-watch="${run.id}">Watch live</button>
        <button class="btn-ghost text-xs" data-pause="${run.id}" data-paused="${run.status === "paused"}">${run.status === "paused" ? "▶ Resume" : "❚❚ Pause"}</button>` : ""}
      ${active ? `<button class="btn-danger text-xs" data-stop="${run.id}">${run.status === "queued" ? "Cancel" : "Stop"}</button>` : ""}
      ${run.status === "done" ? `<button class="btn-ghost text-xs" data-view="${run.id}">View results</button>` : ""}`;
    list.appendChild(row);
  });
  list.querySelectorAll("[data-stop]").forEach((b) => b.addEventListener("click", async () => { await jsonPost("/api/runs/" + b.dataset.stop + "/stop", {}); refreshRuns(); }));
  list.querySelectorAll("[data-rename]").forEach((b) => b.addEventListener("click", async () => {
    const current = runs.find((run) => run.id === b.dataset.rename)?.name || "";
    const name = window.prompt("Name this analysis", current);
    if (name === null) return;
    try {
      await jsonPost("/api/runs/" + encodeURIComponent(b.dataset.rename) + "/label", { name }, "PUT");
      toast("Analysis renamed");
      refreshRuns();
    } catch (e) { toast(e.message, "error"); }
  }));
  list.querySelectorAll("[data-watch]").forEach((b) => b.addEventListener("click", () => pollRun(b.dataset.watch)));
  list.querySelectorAll("[data-pause]").forEach((b) => b.addEventListener("click", async () => {
    await jsonPost(`/api/runs/${b.dataset.pause}/${b.dataset.paused === "true" ? "resume" : "pause"}`, {});
    refreshRuns();
  }));
  list.querySelectorAll("[data-view]").forEach((b) => b.addEventListener("click", async () => { showStep("results"); $("replay-run").value = b.dataset.view; await loadReplay(); }));
  clearTimeout(runPoll);
  if (running) runPoll = setTimeout(refreshRuns, 1500);
}
$("start-run").addEventListener("click", async () => {
  if (!cameras.length) { toast("Add at least one camera video first", "error"); showStep("upload"); return; }
  saveConfig();
  try {
    const job = await jsonPost("/api/runs", {
      name: $("analysis-name").value.trim() || null,
      config: collectConfig(),
    });
    $("analysis-name").value = "";
    stepDone.run = true;
    $("start-run").disabled = true;
    pollRun(job.id);
  } catch (e) { toast(e.message, "error"); }
});
function liveText(live) {
  if (!live) return "";
  if (live.message && !live.frames_per_second) return " · " + live.message;
  const parts = [];
  if (live.timeline_speed) parts.push(`${live.timeline_speed.toFixed(2)}× real time`);
  if (live.frames_per_second) parts.push(`${live.frames_per_second.toFixed(1)} frames/s`);
  if (live.motion_gated_frames) parts.push(`${live.motion_gated_frames} quiet frames skipped`);
  return parts.length ? " · " + parts.join(" · ") : "";
}
function formatDuration(seconds) {
  seconds = Math.max(1, Math.round(seconds));
  const h = Math.floor(seconds / 3600), m = Math.floor((seconds % 3600) / 60), s = seconds % 60;
  return h ? `${h} h ${m} min` : m ? `${m} min ${s} s` : `${s} s`;
}
function pollRun(id) {
  clearTimeout(runPoll);
  let started = null;
  const tick = async () => {
    const job = await api("/api/runs/" + id);
    const pct = Math.round((job.progress || 0) * 100);
    $("run-bar").style.width = pct + "%";
    let eta = "";
    if (job.status === "paused") started = null;  // restart the ETA clock after a pause
    if (job.status === "running" && started === null) started = performance.now() - ((job.live?.elapsed_seconds || 0) * 1000);
    if (job.status === "running" && job.progress > 0.02 && started !== null) {
      const elapsed = (performance.now() - started) / 1000;
      const total = elapsed / job.progress;
      eta = ` · about ${formatDuration(total - elapsed)} left`;
    }
    $("run-status").textContent = job.status === "running"
      ? `${job.name ? job.name + " · " : ""}Reading videos, finding people & cars, matching across cameras… ${pct}%${eta}${liveText(job.live)}`
      : job.status === "queued" ? `${job.name ? job.name + " · " : ""}Waiting for the analysis that is already running to finish…`
      : job.status === "paused" ? `${job.name ? job.name + " · " : ""}Paused at ${pct}%. Press Resume to continue where it stopped.`
      : job.status === "done" ? "Finished — opening your results." : "Stopped or failed: " + (job.error || "");
    if (window.Investigation) Investigation.live(id, job.status);
    if (job.status === "running" || job.status === "queued" || job.status === "paused") { runPoll = setTimeout(tick, 1200); return; }
    $("start-run").disabled = false;
    if (job.status === "done") {
      showStep("results");
      $("replay-run").value = id;
      await loadReplay();
    }
  };
  tick();
}

/* ---------------- step 5: results, replay, charts ---------------- */
let replay = null, replayPlayers = [], replayTime = 0, replayPlaying = false, replayTimer = null, plateLookup = null;
async function refreshReplayRuns() {
  const runs = (await api("/api/runs")).filter((r) => r.status === "done");
  const select = $("replay-run");
  const prev = select.value;
  select.innerHTML = runs.map((r) => `<option value="${escapeHtml(r.id)}">${escapeHtml(r.name || r.id)}</option>`).join("");
  if (prev && runs.some((r) => r.id === prev)) select.value = prev;
  if (runs.length && !Investigation.state.run) loadReplay();
}
$("replay-load").addEventListener("click", loadReplay);
function maxDuration() { return Math.max(...replay.cameras.map((c) => (c.duration || 0) + (c.start_offset || 0)), 1); }
async function loadReplay() {
  const id = $("replay-run").value;
  if (!id) return;
  stepDone.results = true;
  api("/api/runs/" + encodeURIComponent(id)).then((job) => { $("replay-analysis-name").textContent = job.name || id; }).catch(() => {});
  if (window.Investigation) Investigation.open(id);
  if (!$("tab-research") || $("tab-research").classList.contains("hidden")) { replay = null; return; }
  await loadResearch(id);
}
async function loadResearch(id) {
  $("research-status").textContent = "Loading every box of this analysis…";
  replay = await api("/api/runs/" + id + "/replay");
  $("research-status").textContent = "";
  if (!replay.summary) { toast("That run has no results yet", "error"); return; }
  $("replay-analysis-name").textContent = replay.analysis_name || id;
  stepDone.results = true;
  plateLookup = null;
  buildSummaryCards();
  buildReplayVideos();
  buildStoryCards();
  buildNeedsReview();
  buildRecipe();
  buildSummaryTable();
  buildCharts();
  setReplayTime(0);
}
function buildSummaryCards() {
  const s = replay.summary;
  const people = new Set(replay.identities.filter((i) => i.class === "person").map((i) => i.global_id)).size;
  const cars = new Set(replay.identities.filter((i) => i.class !== "person").map((i) => i.global_id)).size;
  const plates = new Set(replay.plates.filter((p) => p.corrected_text).map((p) => p.corrected_text)).size;
  const cards = [
    ["People tracked", people, "Distinct people followed across all cameras."],
    ["Cars tracked", cars, "Distinct vehicles followed across all cameras."],
    ["Plates read", plates, "Different licence plates successfully read."],
    ["Analysis time", fmt(s.wall_clock_seconds) + " s", "How long the analysis took on this computer."],
  ];
  $("summary-cards").innerHTML = cards.map(([label, value, tip]) => `
    <div class="card tip" data-tip="${tip}">
      <p class="text-xs uppercase tracking-wide text-taupe">${label}</p>
      <p class="mt-1 text-3xl font-bold text-caramel">${value}</p>
    </div>`).join("");
}
function buildReplayVideos() {
  const grid = $("replay-videos");
  grid.innerHTML = "";
  replayPlayers = [];
  const byCamera = {};
  replay.tracks.forEach((t) => (byCamera[t.camera] = byCamera[t.camera] || []).push(t));
  const idByTrack = {};
  replay.identities.forEach((r) => { idByTrack[r.track_key] = r.global_id; });
  replay.cameras.forEach((camera) => {
    const rows = (byCamera[camera.id] || []).map((t) => ({
      time: Number(t.timestamp), id: t.global_id || idByTrack[t.track_key] || "",
      box: [Number(t.x1), Number(t.y1), Number(t.x2), Number(t.y2)], key: t.track_key,
    })).filter((t) => t.id !== "");
    rows.sort((a, b) => a.time - b.time);
    const wrap = document.createElement("div");
    wrap.innerHTML = `<p class="mb-1 text-sm font-semibold">${camera.name}</p>
      <div class="relative overflow-hidden rounded-xl2 border border-line bg-black">
        <img alt="" class="w-full"><canvas class="absolute inset-0 h-full w-full"></canvas>
      </div>`;
    grid.appendChild(wrap);
    const img = wrap.querySelector("img"), canvas = wrap.querySelector("canvas");
    const player = new Player({
      img, canvas, mode: "frame", fps: camera.fps || 10, duration: camera.duration || 0,
      frameUrl: (t) => `/api/runs/${replay.run_id}/frame/${camera.id}?t=${t.toFixed(3)}&w=960`,
      onFrame: drawOverlays,
    });
    replayPlayers.push({ camera, player, canvas, img, rows, times: rows.map((r) => r.time) });
  });
}
function setReplayTime(global) {
  replayTime = Math.max(0, Math.min(global, maxDuration()));
  replayPlayers.forEach(({ camera, player }) => player.setTime(replayTime - (camera.start_offset || 0)));
  $("rp-seek").value = (replayTime / maxDuration()) * 1000;
  $("rp-time").textContent = fmt(replayTime) + " s";
  updateChartMarkers();
}
function floorIndex(times, value) {
  let lo = 0, hi = times.length - 1, res = -1;
  while (lo <= hi) { const mid = (lo + hi) >> 1; if (times[mid] <= value + 1e-6) { res = mid; lo = mid + 1; } else hi = mid - 1; }
  return res;
}
function plateFor(key) {
  if (!plateLookup) { plateLookup = {}; (replay.plates || []).forEach((p) => { if (p.corrected_text) plateLookup[p.track_key] = p.corrected_text; }); }
  return plateLookup[key] || "";
}
function drawOverlays() {
  if (!replay) return;
  const filterRaw = $("id-filter").value.trim();
  const filter = filterRaw ? new Set(filterRaw.split(",").map((s) => Number(s.trim()))) : null;
  const trails = $("trails-toggle").checked, trailLen = Number($("trail-length").value) || 3;
  replayPlayers.forEach(({ camera, player, canvas, img, rows, times }) => {
    const ctx = canvas.getContext("2d");
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    if (!img.naturalWidth) return;
    const globalTime = player.time + (camera.start_offset || 0);
    const idx = floorIndex(times, globalTime);
    if (idx < 0) return;
    const frameTime = times[idx];
    const current = [];
    for (let i = idx; i >= 0 && times[i] === frameTime; i--) current.push(rows[i]);
    const sx = canvas.width / img.naturalWidth, sy = canvas.height / img.naturalHeight;
    const lw = Math.max(2, canvas.width / 300);
    if (trails) {
      const paths = {};
      for (let i = idx; i >= 0 && times[i] >= globalTime - trailLen; i--) {
        const row = rows[i];
        if (filter && !filter.has(Number(row.id))) continue;
        (paths[row.id] = paths[row.id] || []).push(row);
      }
      Object.entries(paths).forEach(([id, pts]) => {
        ctx.strokeStyle = idColor(id); ctx.lineWidth = lw * 0.7; ctx.globalAlpha = 0.65;
        ctx.beginPath();
        pts.reverse().forEach((p, j) => {
          const cx = (p.box[0] + p.box[2]) / 2 * sx, cy = (p.box[1] + p.box[3]) / 2 * sy;
          j ? ctx.lineTo(cx, cy) : ctx.moveTo(cx, cy);
        });
        ctx.stroke(); ctx.globalAlpha = 1;
      });
    }
    current.forEach((row) => {
      if (filter && !filter.has(Number(row.id))) return;
      const [x1, y1, x2, y2] = row.box, color = idColor(row.id);
      const bw = (x2 - x1) * sx, bh = (y2 - y1) * sy;
      ctx.strokeStyle = color; ctx.lineWidth = lw;
      ctx.strokeRect(x1 * sx, y1 * sy, bw, bh);
      if (bh < 36) return;  // skip labels on tiny distant boxes to reduce clutter
      const plate = plateFor(row.key);
      const label = `#${row.id}` + (plate ? " " + plate : "");
      ctx.font = `600 ${Math.max(12, canvas.width / 44)}px Inconsolata, monospace`;
      const w = ctx.measureText(label).width + 8;
      ctx.globalAlpha = 0.9; ctx.fillStyle = color; ctx.fillRect(x1 * sx, Math.max(0, y1 * sy - 20), w, 20); ctx.globalAlpha = 1;
      ctx.fillStyle = "#fff"; ctx.fillText(label, x1 * sx + 4, Math.max(15, y1 * sy - 5));
    });
  });
}
$("rp-play").addEventListener("click", () => {
  if (replayPlaying) { stopReplay(); return; }
  replayPlaying = true;
  $("rp-play").textContent = "❚❚ Pause";
  const pfps = Math.max(...replayPlayers.map((p) => p.player.fps), 10);
  const speed = Number($("rp-speed").value);
  const step = () => {
    if (!replayPlaying) return;
    const next = replayTime + 1 / pfps;
    if (next >= maxDuration()) { stopReplay(); return; }
    setReplayTime(next);
    replayTimer = setTimeout(step, 1000 / (pfps * speed));
  };
  step();
});
function stopReplay() { replayPlaying = false; clearTimeout(replayTimer); $("rp-play").textContent = "▶ Play"; drawOverlays(); }
$("rp-speed").addEventListener("change", () => { if (replayPlaying) { stopReplay(); $("rp-play").click(); } });
// Space bar = play/pause for whichever player is on screen (not while typing).
document.addEventListener("keydown", (event) => {
  if (event.code !== "Space" || /INPUT|TEXTAREA|SELECT/.test(document.activeElement?.tagName || "")) return;
  const visible = (id) => { const el = $(id); return el && el.offsetParent !== null; };
  let button = null;
  const smooth = [...document.querySelectorAll("[data-player-toggle]")].find((el) => el.offsetParent !== null);
  if (smooth) button = smooth;
  else if (visible("rp-play")) button = $("rp-play");
  else if (visible("sel-play")) button = $("sel-play");
  if (button) { event.preventDefault(); button.click(); }
});
$("rp-seek").addEventListener("input", () => { setReplayTime((Number($("rp-seek").value) / 1000) * maxDuration()); drawOverlays(); });
["trails-toggle", "trail-length", "id-filter"].forEach((id) => $(id).addEventListener("change", drawOverlays));

function buildStoryCards() {
  const box = $("story-cards");
  const stories = replay.stories || [];
  box.innerHTML = stories.length ? "" : '<p class="text-sm text-taupe">Nothing identified in this run.</p>';
  stories.forEach((s) => {
    const card = document.createElement("div");
    card.className = "card flex gap-3 p-3";
    card.innerHTML = `
      <img src="${s.thumb}" class="h-20 w-16 rounded-lg object-cover bg-cream" alt="" onerror="this.style.visibility='hidden'">
      <div class="min-w-0 flex-1">
        <p class="text-sm font-semibold">
          <span class="mr-1 inline-block h-3 w-3 rounded-full" style="background:${idColor(s.id)}"></span>
          ${s.cls} #${s.id} ${s.seeded ? '<span class="badge-ok ml-1">your click</span>' : ""}
        </p>
        <p class="mt-1 text-xs leading-relaxed text-taupe">${s.story}</p>
        <p class="mt-1 text-xs">
          <button class="btn-ghost text-xs" data-focus="${s.id}">Show in replay</button>
        </p>
      </div>`;
    box.appendChild(card);
  });
  box.querySelectorAll("[data-focus]").forEach((b) => b.addEventListener("click", () => {
    $("id-filter").value = b.dataset.focus;
    drawOverlays();
    $("replay-videos").scrollIntoView({ behavior: "smooth", block: "center" });
    toast("Replay now shows only #" + b.dataset.focus);
  }));
}
function buildNeedsReview() {
  const box = $("needs-review");
  const stories = (replay.stories || []).filter((s) => s.uncertain);
  const plates = (replay.plates || []).filter((p) => p.corrected_text && Number(p.confidence) < 0.7);
  if (!stories.length && !plates.length) {
    box.innerHTML = '<p class="text-sm text-taupe">Nothing flagged — every match looked confident.</p>';
    return;
  }
  let html = '<ul class="space-y-2 text-sm">';
  stories.forEach((s) => { html += `<li>• ${s.cls} #${s.id}: matched across cameras but the margin was small — check the replay.</li>`; });
  plates.forEach((p) => { html += `<li>• Plate read “${p.corrected_text}” with only ${Math.round(Number(p.confidence) * 100)}% confidence — verify by eye.</li>`; });
  box.innerHTML = html + "</ul>";
}
function buildRecipe() {
  const cfg = replay.config || {};
  const models = (replay.models || []).filter((m) => m.name);
  const named = { detector: "find people & cars", tracker: "follow movement", reid: "recognise people",
    vehicle_reid: "recognise cars", plate_detector: "find plates", ocr: "read plates" };
  const lines = models.map((m) => `<span class="badge-ok mr-1">${m.name}</span> ${named[m.type] || m.type}`).join(" · ");
  $("recipe-card").innerHTML = `
    <p class="text-xs uppercase tracking-wide text-taupe">Recipe used for this analysis</p>
    <p class="mt-2 text-sm leading-relaxed">${lines || "–"}</p>
    <p class="mt-2 text-xs text-taupe">Settings: ${cfg.process_fps ?? "–"} frames/s · detector input ${cfg.imgsz ?? "–"}px ·
      car matching “${(cfg.car_linking || "").replace(/_/g, " ")}” · person strictness ${cfg.match_threshold ?? "–"} · car strictness ${cfg.vehicle_match_threshold ?? "–"}</p>`;
}
function buildSummaryTable() {
  const s = replay.summary;
  const rows = [
    ["Cameras", replay.cameras.length], ["Frames analysed", s.frames_processed],
    ["People & cars found", s.global_ids], ["Speed", fmt(s.throughput_fps) + " frames/s"],
    ["Real-time factor", fmt(s.real_time_factor, 2) + "×"], ["Peak memory", fmt(s.peak_ram_mb, 0) + " MB"],
    ["Person model", s.person_reid_model || "–"], ["Car model", s.vehicle_reid_model || "–"],
    ["Plate reading", s.plate_stage_enabled ? "on" : "off"], ["Your clicked targets", s.seeded_targets ?? 0],
  ];
  $("summary-table").innerHTML = rows.map(([k, v]) =>
    `<tr class="border-t border-line"><td class="p-2 text-taupe">${k}</td><td class="p-2 font-semibold">${v}</td></tr>`).join("");
}

/* charts with PNG download */
let chartDefs = [];
const STAGE_LABELS = { decode: "Reading video", preprocess: "Enhancing", detect: "Finding objects", track: "Following in camera", crop_score: "Choosing best snapshots", plate_detect: "Finding plates", ocr: "Reading plates", person_reid: "Comparing people", vehicle_reid: "Comparing cars", matching: "Matching across cameras", visualization: "Drawing", logging: "Saving logs" };
function buildCharts() {
  const container = $("charts");
  container.innerHTML = "";
  chartDefs = [];
  const frames = replay.frames.filter((f) => f.processed === "True");
  const system = replay.system;
  const stages = replay.summary.stage_ms || {};
  const series = [
    ["Computer load over time (CPU %)", system.map((r) => ({ t: Number(r.time), v: Number(r.cpu_percent) })), "line", "How busy your computer was during the analysis."],
    ["Memory used over time (MB)", system.map((r) => ({ t: Number(r.time), v: Number(r.ram_mb) })), "line", "How much memory the analysis used."],
    ["Time to process one frame (ms)", frames.map((f) => ({ t: Number(f.timestamp), v: ["decode", "preprocess", "detect", "track", "crop_score", "plate_detect", "ocr", "person_reid", "vehicle_reid", "matching", "visualization", "logging"].reduce((s, k) => s + Number(f[k + "_ms"] || 0), 0) })), "line", "Lower is faster. Spikes mean a heavy moment (e.g. reading a plate)."],
    ["People & cars on screen over time", frames.map((f) => ({ t: Number(f.timestamp), v: Number(f.active_tracks) })), "line", "How many people/cars were visible at each moment."],
    ["Where the time went (average ms per frame)", Object.entries(stages).filter(([, v]) => v.mean > 0).sort((a, b) => b[1].mean - a[1].mean).map(([k, v]) => ({ label: STAGE_LABELS[k] || k, v: v.mean })), "bar", "Which part of the analysis costs the most time."],
  ];
  series.forEach(([title, points, kind, tip], index) => {
    const card = document.createElement("div");
    card.className = "card tip";
    card.dataset.tip = tip;
    card.innerHTML = `<div class="flex items-center gap-2"><h4 class="flex-1 text-sm font-semibold">${title}</h4>
      <button class="btn-ghost text-xs" data-dl="${index}">Download PNG</button></div>
      <canvas class="mt-2 h-48 w-full"></canvas>`;
    container.appendChild(card);
    chartDefs.push({ canvas: card.querySelector("canvas"), points, kind, title });
    card.querySelector("[data-dl]").addEventListener("click", () => {
      const canvas = chartDefs[index].canvas;
      download(chartDefs[index].title.replace(/[^a-z0-9]+/gi, "_").toLowerCase() + ".png", canvas.toDataURL("image/png"));
    });
  });
  drawCharts();
}
function drawCharts() {
  const duration = maxDuration();
  chartDefs.forEach(({ canvas, points, kind }) => {
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 400, h = canvas.clientHeight || 190;
    canvas.width = w * dpr; canvas.height = h * dpr;
    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    ctx.clearRect(0, 0, w, h);
    if (!points.length) { ctx.fillStyle = "#8C827A"; ctx.fillText("no data", 10, 20); return; }
    ctx.strokeStyle = "#EDE7DE"; ctx.lineWidth = 1;
    for (let g = 0; g <= 3; g++) { const y = 8 + (h - 30) * g / 3; ctx.beginPath(); ctx.moveTo(34, y); ctx.lineTo(w - 6, y); ctx.stroke(); }
    if (kind === "bar") {
      const maxV = Math.max(...points.map((p) => p.v));
      const bh = Math.min(26, (h - 20) / points.length);
      points.forEach((p, i) => {
        const y = 10 + i * bh;
        const bw = (p.v / maxV) * (w - 170);
        ctx.fillStyle = "#A3704C"; ctx.fillRect(150, y, bw, bh - 5);
        ctx.fillStyle = "#2D1E17"; ctx.font = "12px Inconsolata, monospace";
        ctx.fillText(p.label, 4, y + bh - 9);
        ctx.fillStyle = "#8C827A"; ctx.fillText(p.v.toFixed(1) + " ms", 154 + bw, y + bh - 9);
      });
      return;
    }
    const maxV = Math.max(...points.map((p) => p.v), 1e-6);
    ctx.strokeStyle = "#A3704C"; ctx.lineWidth = 2; ctx.beginPath();
    points.forEach((p, i) => {
      const x = 34 + (p.t / duration) * (w - 44);
      const y = 8 + (h - 30) * (1 - p.v / maxV);
      i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
    });
    ctx.stroke();
    ctx.fillStyle = "#8C827A"; ctx.font = "11px Inconsolata, monospace";
    ctx.fillText(maxV.toFixed(0), 2, 14); ctx.fillText("0", 2, h - 22);
    ctx.fillText("0 s", 34, h - 6); ctx.fillText(duration.toFixed(0) + " s", w - 40, h - 6);
  });
}
function updateChartMarkers() {
  const duration = maxDuration();
  chartDefs.forEach(({ canvas, points, kind }) => {
    if (kind !== "line") return;
    drawChartsSingleMarker(canvas, points, duration, replayTime);
  });
}
function drawChartsSingleMarker(canvas, points, duration, marker) {
  // redraw then vertical marker
  const dpr = window.devicePixelRatio || 1;
  const w = canvas.width / dpr, h = canvas.height / dpr;
  const ctx = canvas.getContext("2d");
  ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  ctx.clearRect(0, 0, w, h);
  const maxV = Math.max(...points.map((p) => p.v), 1e-6);
  ctx.strokeStyle = "#A3704C"; ctx.lineWidth = 2; ctx.beginPath();
  points.forEach((p, i) => {
    const x = 34 + (p.t / duration) * (w - 44);
    const y = 8 + (h - 30) * (1 - p.v / maxV);
    i ? ctx.lineTo(x, y) : ctx.moveTo(x, y);
  });
  ctx.stroke();
  const x = 34 + (marker / duration) * (w - 44);
  ctx.strokeStyle = "#2D1E17"; ctx.lineWidth = 1; ctx.setLineDash([4, 3]);
  ctx.beginPath(); ctx.moveTo(x, 4); ctx.lineTo(x, h - 20); ctx.stroke(); ctx.setLineDash([]);
}

/* downloads for research attachments */
$("dl-report").addEventListener("click", async () => {
  if (!replay && $("replay-run").value) await loadResearch($("replay-run").value);
  if (!replay) return;
  const lines = [["section", "key", "value"]];
  Object.entries(replay.summary).forEach(([k, v]) => {
    if (typeof v !== "object") lines.push(["summary", k, v]);
  });
  replay.identities.forEach((r) => lines.push(["identity", "global_id", r.global_id, "class", r.class, "cameras", r.cameras, "matched_by", r.matched_by, "plate", r.plate_text]));
  replay.plates.forEach((r) => lines.push(["plate", "track", r.track_key, "text", r.corrected_text, "confidence", r.confidence]));
  const csv = lines.map((row) => row.map((c) => `"${String(c ?? "").replace(/"/g, '""')}"`).join(",")).join("\n");
  download(`report_${replay.run_id}.csv`, URL.createObjectURL(new Blob([csv], { type: "text/csv" })));
});
$("dl-summary").addEventListener("click", async () => {
  const runId = $("replay-run").value;
  if (!runId) return;
  const summary = await api(`/api/runs/${runId}/summary`);
  download(`summary_${runId}.json`, URL.createObjectURL(new Blob([JSON.stringify(summary, null, 2)], { type: "application/json" })));
});

/* ---------------- model library ---------------- */
$("open-library").addEventListener("click", async () => { $("library").classList.remove("hidden"); await refreshLibrary(); });
$("close-library").addEventListener("click", () => $("library").classList.add("hidden"));
async function refreshLibrary() {
  const models = await api("/api/models");
  const groups = {};
  models.forEach((m) => { const k = m.type + (m.type === "reid" ? ` (${m.domain || "person"})` : ""); (groups[k] = groups[k] || []).push(m); });
  const box = $("models-list");
  box.innerHTML = "";
  Object.entries(groups).forEach(([group, entries]) => {
    const section = document.createElement("div");
    section.className = "card p-3";
    section.innerHTML = `<h3 class="text-sm font-semibold">${group}</h3><div class="mt-2 space-y-1"></div>`;
    const rows = section.querySelector("div");
    // Ready models first, then what can be downloaded, then what needs work elsewhere.
    const rank = (m) => m.status === "ready" ? 0 : m.category === "download" ? 1 : m.category === "export_elsewhere" ? 2 : 3;
    const nextStep = { download: "can be downloaded", export_elsewhere: "needs exporting on a PyTorch machine",
      train: "needs training first", generated: "made on this computer" };
    entries.sort((a, b) => rank(a) - rank(b) || a.name.localeCompare(b.name)).forEach((m) => {
      const f = friendlyStatus(m);
      const row = document.createElement("div");
      row.className = "flex flex-wrap items-center gap-2 border-t border-line py-1.5 text-sm";
      const hint = m.status === "ready" ? (m.category === "generated" ? nextStep.generated : "") : (nextStep[m.category] || "");
      row.innerHTML = `<span class="w-52 font-semibold">${m.name}</span>
        <span class="tip ${f.cls}" data-tip="${f.tip}">${f.label}</span>
        <span class="flex-1 truncate text-xs text-taupe" title="${escapeHtml(m.notes || "")}">${hint ? hint + " · " : ""}${m.trained_on || ""}</span>
        ${m.download_url && m.status !== "ready" ? `<button class="btn-ghost text-xs" data-dl="${m.name}">Download</button>` : ""}`;
      rows.appendChild(row);
    });
    box.appendChild(section);
  });
  box.querySelectorAll("[data-dl]").forEach((b) => b.addEventListener("click", async () => {
    b.disabled = true; b.textContent = "Downloading…";
    const res = await jsonPost("/api/models/download", { name: b.dataset.dl });
    toast(res.map((r) => `${r.name}: ${r.status}`).join(", "));
    refreshLibrary();
  }));
}
$("verify-models").addEventListener("click", async () => {
  $("models-status").textContent = "Checking…";
  const results = await jsonPost("/api/models/verify", {});
  const ok = results.filter((r) => r.ok === true).length, fail = results.filter((r) => r.ok === false).length;
  $("models-status").textContent = `${ok} working, ${fail} problems`;
  toast(`Checked: ${ok} working, ${fail} problems`);
  refreshLibrary();
});
$("download-all").addEventListener("click", async () => {
  $("models-status").textContent = "Downloading available models…";
  await jsonPost("/api/models/download", { all: true });
  $("models-status").textContent = "Done.";
  refreshLibrary(); refreshModelCards();
});

/* ---------------- hover: show what a click would select ---------------- */
let hoverCache = { key: null, dets: [] }, lastClickBox = null;
async function hoverDetections() {
  const camera = cameras.find((c) => c.id === $("target-camera").value);
  if (!camera || !selectPlayer) return [];
  const t = Math.round(selectPlayer.current * 10) / 10;
  const key = camera.id + "@" + t;
  if (hoverCache.key !== key) {
    hoverCache.key = key;
    hoverCache.dets = await api(`/api/cameras/${camera.id}/detect?t=${t}`).catch(() => []);
  }
  return hoverCache.dets;
}
function drawHover(box, label) {
  const canvas = $("play-canvas"), ctx = canvas.getContext("2d");
  ctx.clearRect(0, 0, canvas.width, canvas.height);
  if (lastClickBox) {
    ctx.strokeStyle = "#A3704C"; ctx.lineWidth = Math.max(3, canvas.width / 240);
    ctx.strokeRect(lastClickBox[0], lastClickBox[1], lastClickBox[2] - lastClickBox[0], lastClickBox[3] - lastClickBox[1]);
  }
  if (!box) return;
  ctx.setLineDash([8, 5]); ctx.strokeStyle = "#2D1E17"; ctx.lineWidth = Math.max(2, canvas.width / 300);
  ctx.strokeRect(box[0], box[1], box[2] - box[0], box[3] - box[1]);
  ctx.setLineDash([]);
  ctx.font = `600 ${Math.max(13, canvas.width / 40)}px Inconsolata, monospace`;
  ctx.fillStyle = "#2D1E17"; ctx.fillRect(box[0], Math.max(0, box[1] - 22), ctx.measureText(label).width + 10, 22);
  ctx.fillStyle = "#FBF9F4"; ctx.fillText(label, box[0] + 5, Math.max(16, box[1] - 6));
}
$("play-canvas").addEventListener("mousemove", async (event) => {
  if (!selectPlayer || selectPlayer.playing) return;
  const dets = await hoverDetections();
  const rect = $("play-canvas").getBoundingClientRect();
  const x = (event.clientX - rect.left) / rect.width * $("play-canvas").width;
  const y = (event.clientY - rect.top) / rect.height * $("play-canvas").height;
  if (drawMode) return;
  const hit = dets.find((d) => x >= d.box[0] && x <= d.box[2] && y >= d.box[1] && y <= d.box[3]);
  drawHover(hit ? hit.box : null, hit ? `${hit.class_name} ${Math.round(hit.conf * 100)}%` : "");
});
$("play-canvas").addEventListener("mouseleave", () => drawHover(null));

/* ---------------- presets ---------------- */
const SPEED_DEFAULTS = { device: "auto", hw_decode: "auto", motion_gate: true, decode_strategy: "auto", person_id_timing: "early" };
const PRESETS = {
  fast: { process_fps: 5, imgsz: 480, conf: 0.3, detector: "yolo11n", min_track_frames: 3,
    classes: [0, 2], plate_stage_enabled: true, vehicle_reid: "auto", car_linking: "plate_then_appearance", camera_workers: 0, ...SPEED_DEFAULTS },
  people_only_fast: { process_fps: 5, imgsz: 480, conf: 0.3, detector: "yolo11n", min_track_frames: 3,
    classes: [0], plate_stage_enabled: false, vehicle_reid: "none", car_linking: "appearance", camera_workers: 0, ...SPEED_DEFAULTS },
  balanced: { process_fps: 10, imgsz: 640, conf: 0.25, detector: "yolo11n", min_track_frames: 5,
    classes: [0, 2], plate_stage_enabled: true, vehicle_reid: "auto", car_linking: "plate_then_appearance", camera_workers: 0, ...SPEED_DEFAULTS },
  accurate: { process_fps: 15, imgsz: 640, conf: 0.2, detector: "yolo11s", min_track_frames: 5,
    classes: [0, 2], plate_stage_enabled: true, vehicle_reid: "auto", car_linking: "plate_then_appearance", camera_workers: 0, ...SPEED_DEFAULTS },
};
document.querySelectorAll("[data-preset]").forEach((b) => b.addEventListener("click", async () => {
  const p = PRESETS[b.dataset.preset];
  for (const [key, value] of Object.entries(p)) {
    const el = $("cfg-" + key) || $("adv-" + key);
    if (el) el.value = String(value);
  }
  await jsonPost("/api/config", p, "PUT");
  toast("Preset applied: " + b.textContent);
}));

/* ---------------- compare wizard ---------------- */
const CMP_ROLE = { detector: "detector", reid: "reid", tracker: "tracker", ocr: "ocr",
  vehicle_reid: "vehicle_reid", plate_detector: "plate_detector" };
const CMP_FIXED = {
  process_fps: [2, 4, 5, 10, 15],
  imgsz: [320, 416, 480, 640],
  device: ["auto", "cpu", "gpu", "npu"],
  decode_strategy: ["keyframes", "frames"],
  person_id_timing: ["early", "at_end"],
  motion_gate: ["true", "false"],
};
const CMP_NUMERIC = new Set(["process_fps", "imgsz"]);
async function refreshComparePanel() {
  if (!options.detector) { options = await api("/api/options"); }
  const vary = $("cmp-vary").value;
  const box = $("cmp-options");
  box.innerHTML = "";
  let values = [];
  if (CMP_FIXED[vary]) values = CMP_FIXED[vary];
  else values = (options[CMP_ROLE[vary]] || []).filter((m) => m.status === "ready").map((m) => m.name);
  if (!values.length) values = (options[CMP_ROLE[vary]] || []).map((m) => m.name);
  values.forEach((v, i) => {
    const label = document.createElement("label");
    label.className = "flex items-center gap-2 rounded-lg border border-line bg-white px-3 py-2 text-sm";
    label.innerHTML = `<input type="checkbox" value="${v}" class="accent-caramel" ${i < 2 ? "checked" : ""}> ${v}`;
    box.appendChild(label);
  });
  refreshRunVsRunSelects();
  refreshGroundTruthSelect();
}
$("cmp-vary").addEventListener("change", refreshComparePanel);

/* ---------------- ground truth: check & correct IDs ---------------- */
async function refreshGroundTruthSelect() {
  try {
    const sets = await api("/api/ground-truth");
    const select = $("cmp-gt"), current = select.value;
    select.innerHTML = `<option value="">No ground truth (speed only)</option>` +
      sets.map((s) => `<option value="${escapeHtml(s.name)}">${escapeHtml(s.name)} · ${s.people_and_cars ?? "?"} people & cars, ${s.start ?? 0}-${s.end ?? "?"} s</option>`).join("");
    select.value = current;
  } catch (e) { /* optional */ }
}
$("gt-load").addEventListener("click", async () => {
  const run = $("replay-run").value;
  if (!run) { toast("Open a finished analysis above first", "error"); return; }
  const start = Number($("gt-start").value || 0), end = Number($("gt-end").value || 120);
  $("gt-status").textContent = "Loading…";
  const rows = await api(`/api/runs/${encodeURIComponent(run)}/gt-candidates?start=${start}&end=${end}`);
  const groups = {};
  rows.forEach((r) => { (groups[r.predicted_global_id || "?"] = groups[r.predicted_global_id || "?"] || []).push(r); });
  const list = $("gt-list");
  list.innerHTML = "";
  Object.entries(groups).forEach(([gid, tracks]) => {
    const box = document.createElement("div");
    box.className = "rounded-lg border border-line p-2";
    box.innerHTML = `<p class="text-xs font-semibold">Given ID ${escapeHtml(gid)} · ${tracks.length} track(s)</p>
      <div class="mt-2 flex flex-wrap gap-2">${tracks.map((t) => `
        <label class="flex flex-col items-center gap-1 text-xs" style="width:7.5rem">
          <img src="${t.thumb}" alt="" loading="lazy" style="height:84px;max-width:7rem;object-fit:contain" onerror="this.style.visibility='hidden'">
          <span class="text-taupe">${escapeHtml(t.camera)} · ${t.first.toFixed(1)}–${t.last.toFixed(1)} s</span>
          <input class="input" style="padding:2px 6px" data-gt-key="${escapeHtml(t.track_key)}" value="id${escapeHtml(gid)}">
        </label>`).join("")}</div>`;
    list.appendChild(box);
  });
  $("gt-status").textContent = rows.length
    ? `${rows.length} tracks in ${Object.keys(groups).length} given IDs. Correct the labels, name the set, then save.`
    : "No tracks in this window.";
});
$("gt-save").addEventListener("click", async () => {
  const run = $("replay-run").value;
  const inputs = [...$("gt-list").querySelectorAll("[data-gt-key]")];
  if (!run || !inputs.length) { toast("List the tracks first", "error"); return; }
  const labels = {};
  inputs.forEach((i) => { labels[i.dataset.gtKey] = i.value.trim(); });
  try {
    const result = await jsonPost("/api/ground-truth", {
      name: $("gt-name").value.trim(), run_id: run,
      start: Number($("gt-start").value || 0), end: Number($("gt-end").value || 120), labels });
    toast(`Saved ground truth "${result.name}": ${result.people_and_cars} people & cars, ${result.boxes} boxes`);
    $("gt-status").textContent = `Saved as ${result.name}. Choose it in Compare to score accuracy.`;
    refreshGroundTruthSelect();
  } catch (e) { toast(e.message, "error"); }
});
$("cmp-run").addEventListener("click", async () => {
  const vary = $("cmp-vary").value;
  const chosen = [...$("cmp-options").querySelectorAll("input:checked")].map((i) =>
    CMP_NUMERIC.has(vary) ? Number(i.value) : vary === "motion_gate" ? i.value === "true" : i.value);
  if (chosen.length < 2) { toast("Tick at least two options to compare", "error"); return; }
  $("cmp-run").disabled = true;
  $("cmp-status").textContent = "Starting…";
  try {
    const job = await jsonPost("/api/compare-models", { vary_key: vary, options: chosen, base: collectConfig(),
      ground_truth: $("cmp-gt").value || null });
    pollComparison(job.name, vary);
  } catch (e) { toast(e.message, "error"); $("cmp-run").disabled = false; }
});
function pollComparison(name, vary) {
  const tick = async () => {
    const state = await api("/api/comparisons/" + name);
    if (state.status === "running") {
      $("cmp-status").textContent = `Analising option ${state.done || 0} of ${state.total || "?"}…`;
      setTimeout(tick, 2000);
      return;
    }
    $("cmp-run").disabled = false;
    $("cmp-status").textContent = "Done.";
    renderComparison(state, vary);
  };
  tick();
}
function renderComparison(state, vary) {
  const rows = state.results || [];
  const box = $("cmp-results");
  if (!rows.length) { box.innerHTML = '<p class="text-sm text-taupe">No results.</p>'; return; }
  const byLabel = {};
  rows.forEach((r) => { (byLabel[r.label] = byLabel[r.label] || []).push(r); });
  const labels = Object.keys(byLabel);
  const r0 = (r, key) => r[key] !== "" && r[key] != null;
  const metric = (arr, key) => {
    const vals = arr.filter((r) => r0(r, key)).map((r) => Number(r[key])).filter((n) => !isNaN(n));
    return vals.length ? vals.reduce((a, b) => a + b, 0) / vals.length : null;
  };
  const table = labels.map((label) => {
    const arr = byLabel[label];
    const value = label.replace(vary + "=", "");
    const failed = arr.some((r) => String(r.weights_note || "").startsWith("RUN FAILED"));
    return { value, failed,
      fps: metric(arr, "throughput_fps"), latency: metric(arr, "latency_mean_ms"),
      ram: metric(arr, "peak_ram_mb"), ids: metric(arr, "global_ids"),
      speed: metric(arr, "timeline_speed"), idf1: metric(arr, "idf1"),
      recall: metric(arr, "detection_recall"), falseLinks: metric(arr, "person_false_link_rate") };
  });
  const hasAccuracy = table.some((t) => t.idf1 != null);
  // Best trade-offs: no other option is both at least as fast and at least as accurate.
  const best = new Set();
  if (hasAccuracy) {
    const valid = table.filter((t) => !t.failed && t.idf1 != null && t.fps != null);
    valid.forEach((t) => {
      const beaten = valid.some((o) => o !== t && o.fps >= t.fps && o.idf1 >= t.idf1 && (o.fps > t.fps || o.idf1 > t.idf1));
      if (!beaten) best.add(t.value);
    });
  }
  let html = `<div class="card overflow-auto p-0"><table class="w-full text-sm">
    <thead class="bg-white text-left text-xs uppercase tracking-wide text-taupe"><tr>
      <th class="p-2">${vary}</th><th class="p-2">Speed (frames/s)</th><th class="p-2">× real time</th><th class="p-2">Time per frame (ms)</th>
      <th class="p-2">Peak memory (MB)</th><th class="p-2">People & cars found</th>
      ${hasAccuracy ? '<th class="p-2 tip" data-tip="Identity accuracy across all cameras against your ground truth (0-1, higher is better).">IDF1 ⓘ</th><th class="p-2">Detection recall</th><th class="p-2">Wrong person links</th>' : ""}
      <th class="p-2">Status</th></tr></thead><tbody>`;
  table.forEach((t) => {
    html += `<tr class="border-t border-line"><td class="p-2 font-semibold">${t.value}${best.has(t.value) ? ' <span class="badge-ok">best trade-off</span>' : ""}</td>
      <td class="p-2">${fmt(t.fps)}</td><td class="p-2">${fmt(t.speed)}</td><td class="p-2">${fmt(t.latency)}</td><td class="p-2">${fmt(t.ram, 0)}</td>
      <td class="p-2">${t.ids ?? "–"}</td>
      ${hasAccuracy ? `<td class="p-2">${fmt(t.idf1, 3)}</td><td class="p-2">${fmt(t.recall, 3)}</td><td class="p-2">${fmt(t.falseLinks, 3)}</td>` : ""}
      <td class="p-2">${t.failed ? '<span class="badge-warn">could not run</span>' : '<span class="badge-ok">ok</span>'}</td></tr>`;
  });
  html += "</tbody></table></div>";
  if (!hasAccuracy) html += `<p class="mt-2 text-xs text-taupe">Tip: create a ground-truth set in Results (“Check & correct IDs”) and choose it above to add accuracy columns, so you can pick the fastest settings that are still accurate.</p>`;
  const ok = table.filter((t) => !t.failed && t.fps);
  if (ok.length >= 2) {
    const fastest = ok.reduce((a, b) => (a.fps > b.fps ? a : b));
    const most = ok.reduce((a, b) => ((a.ids ?? 0) >= (b.ids ?? 0) ? a : b));
    html += `<p class="card mt-4 text-sm leading-relaxed">In plain words: <b>${fastest.value}</b> was the fastest
      (${fmt(fastest.fps)} frames/s). <b>${most.value}</b> found the most people & cars (${most.ids ?? "–"}).
      ${fastest.value === most.value ? "One option wins on both — a clear choice." : "Choose based on whether speed or thoroughness matters more for this footage."}</p>`;
  }
  html += `<div class="mt-3 flex gap-2"><button class="btn-ghost text-xs" id="cmp-dl">Download comparison (CSV-ready JSON)</button></div>`;
  box.innerHTML = html;
  $("cmp-dl").addEventListener("click", () =>
    download(`comparison_${vary}.json`, URL.createObjectURL(new Blob([JSON.stringify(state, null, 2)], { type: "application/json" }))));
}
async function refreshRunVsRunSelects() {
  const runs = (await api("/api/runs")).filter((r) => r.status === "done").map((r) => r.id);
  ["rr-a", "rr-b"].forEach((id, i) => {
    const sel = $(id);
    sel.innerHTML = runs.map((r) => `<option>${r}</option>`).join("");
    if (runs[i]) sel.value = runs[i];
  });
}
$("rr-run").addEventListener("click", async () => {
  const a = await api("/api/runs/" + $("rr-a").value + "/replay");
  const b = await api("/api/runs/" + $("rr-b").value + "/replay");
  const rows = [["measure", a.run_id, b.run_id],
    ["People & cars found", a.summary.global_ids, b.summary.global_ids],
    ["Frames analysed", a.summary.frames_processed, b.summary.frames_processed],
    ["Speed (frames/s)", fmt(a.summary.throughput_fps), fmt(b.summary.throughput_fps)],
    ["Time per frame (ms)", fmt(a.summary.latency_ms.mean), fmt(b.summary.latency_ms.mean)],
    ["Peak memory (MB)", fmt(a.summary.peak_ram_mb, 0), fmt(b.summary.peak_ram_mb, 0)],
    ["Detector", a.config.detector, b.config.detector],
    ["Person model", a.config.reid, b.config.reid],
    ["Car model", a.config.vehicle_reid, b.config.vehicle_reid],
    ["Plate reader", a.config.ocr, b.config.ocr]];
  $("rr-results").innerHTML = `<div class="card overflow-auto p-0"><table class="w-full text-sm">
    <tbody>${rows.map((r, i) => `<tr class="border-t border-line ${i === 0 ? 'bg-white text-xs uppercase text-taupe' : ''}">
      <td class="p-2">${r[0]}</td><td class="p-2 font-semibold">${r[1]}</td><td class="p-2 font-semibold">${r[2]}</td></tr>`).join("")}</tbody></table></div>`;
});

/* ---------------- init ---------------- */
async function openFromLink() {
  // #investigate/<analysis id>/<person or car id>: open that case directly.
  const match = location.hash.match(/^#investigate\/([^/]+)(?:\/(\d+))?/);
  if (!match) return false;
  const run = decodeURIComponent(match[1]);
  Investigation.state.run = run;  // stops the automatic "open the latest analysis"
  showStep("results");
  await refreshReplayRuns();
  $("replay-run").value = run;
  await Investigation.open(run);
  if (match[2]) await Investigation.openCase(Number(match[2]));
  return true;
}
refreshCameras().then(async () => { if (!(await openFromLink().catch(() => false))) showStep("upload"); });
