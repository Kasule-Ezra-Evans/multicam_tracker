/* Experimental investigation features, shown only when "Show experimental
 * features" is ticked in Advanced settings (stored in this browser only).
 *   Head count over time · Zones & loitering · Floor-plan route · Focused re-analysis
 */
(() => {
  const enabled = () => { try { return localStorage.getItem("experimental") === "1"; } catch (e) { return false; } };
  const esc = (v) => escapeHtml(v);
  const PALETTE = ["#e08a1e", "#2f6fd6", "#3a3", "#d33", "#8a3cc8", "#0aa", "#7b4a22", "#e77fb0"];
  let current = { run: null, cameras: {} };

  window.addEventListener("investigation:run", (e) => { current = e.detail; renderRunPanel(); });
  window.addEventListener("investigation:case", (e) => renderCasePanel(e.detail));
  window.addEventListener("experimental:changed", () => { renderRunPanel(); const c = Investigation.state; if (c.gid != null) Investigation.openCase(c.gid); });

  /* ---------------- run-level panel ---------------- */
  function renderRunPanel() {
    const box = $("inv-experimental");
    if (!box) return;
    if (!enabled() || !current.run) { box.innerHTML = ""; return; }
    box.innerHTML = `<details class="card mb-6"><summary class="cursor-pointer text-sm font-semibold">Experimental tools
        <span class="badge-off ml-1">try-out</span></summary>
      <div class="mt-3 flex flex-wrap gap-2">
        <button class="btn-ghost text-xs" data-x="counts">Head count over time</button>
        <button class="btn-ghost text-xs" data-x="zones">Zones &amp; loitering</button>
        <button class="btn-ghost text-xs" data-x="plan">Floor plan</button>
      </div><div id="x-body" class="mt-3"></div></details>`;
    box.querySelectorAll("[data-x]").forEach((b) => b.addEventListener("click", () => ({ counts, zones, plan })[b.dataset.x]()));
  }

  /* ---------------- head count ---------------- */
  async function counts() {
    const body = $("x-body");
    body.innerHTML = '<p class="text-sm text-taupe">Counting…</p>';
    const d = await api(`/api/runs/${encodeURIComponent(current.run)}/counts?bucket=30`);
    const cams = Object.keys(d.series);
    if (!cams.length) { body.innerHTML = '<p class="text-sm text-taupe">No people found.</p>'; return; }
    const maxT = Math.max(...cams.flatMap((c) => d.series[c].map((p) => p[0]))) + d.bucket;
    const maxN = Math.max(1, ...cams.flatMap((c) => d.series[c].map((p) => p[1])));
    const W = 900, H = 220, X = 40;
    let svg = `<svg viewBox="0 0 ${W + X + 10} ${H + 40}" style="width:100%" font-size="11">
      <line x1="${X}" y1="${H}" x2="${X + W}" y2="${H}" stroke="#ccc"/><text x="4" y="12" fill="#777">${maxN}</text><text x="4" y="${H}" fill="#777">0</text>`;
    cams.forEach((cid, i) => {
      const pts = d.series[cid].map(([t, n]) => `${(X + (t / maxT) * W).toFixed(1)},${(H - (n / maxN) * (H - 10)).toFixed(1)}`).join(" ");
      svg += `<polyline points="${pts}" fill="none" stroke="${PALETTE[i % PALETTE.length]}" stroke-width="2"/>`;
    });
    svg += `<text x="${X}" y="${H + 16}" fill="#777">${esc(Investigation.clock(d.cameras[cams[0]], 0))}</text>
      <text x="${X + W}" y="${H + 16}" text-anchor="end" fill="#777">${esc(Investigation.clock(d.cameras[cams[0]], maxT))}</text></svg>`;
    body.innerHTML = `<p class="text-xs text-taupe">Different people seen per camera in each 30-second slot.</p>${svg}
      <div class="flex flex-wrap gap-3 text-xs">${cams.map((c, i) => `<span><span style="display:inline-block;width:10px;height:10px;background:${PALETTE[i % PALETTE.length]}"></span> ${esc(d.cameras[c]?.name || c)}</span>`).join("")}</div>`;
  }

  /* ---------------- zones & loitering ---------------- */
  async function zones() {
    const body = $("x-body");
    const cams = Object.values(current.cameras);
    body.innerHTML = `<div class="flex flex-wrap items-end gap-3">
        <label class="text-xs text-taupe">Camera<select id="z-cam" class="input">${cams.map((c) => `<option value="${esc(c.id)}">${esc(c.name)}</option>`).join("")}</select></label>
        <label class="text-xs text-taupe">Picture at minute<input id="z-min" type="number" min="0" value="0" class="input" style="width:6rem"></label>
        <label class="text-xs text-taupe">Zone name<input id="z-name" class="input" placeholder="e.g. Entrance" style="width:10rem"></label>
        <label class="text-xs text-taupe">Loitering after (minutes)<input id="z-loiter" type="number" min="0.1" step="0.5" value="2" class="input" style="width:6rem"></label>
        <button id="z-clear" class="btn-ghost text-xs">Clear points</button><button id="z-save" class="btn-primary text-xs">Save zone</button>
      </div>
      <p class="mt-2 text-xs text-taupe">Click on the picture to outline the area (3 or more points). People count as inside when their feet are in it.</p>
      <div style="position:relative;max-width:720px" class="mt-2"><img id="z-img" alt="" style="width:100%;border-radius:8px;background:#111">
        <canvas id="z-canvas" style="position:absolute;inset:0;width:100%;height:100%;cursor:crosshair"></canvas></div>
      <div id="z-list" class="mt-4"></div>`;
    let points = [];
    const draw = () => {
      const canvas = $("z-canvas"), img = $("z-img");
      canvas.width = img.naturalWidth || 640; canvas.height = img.naturalHeight || 360;
      const ctx = canvas.getContext("2d");
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      if (!points.length) return;
      ctx.fillStyle = "rgba(224,138,30,.25)"; ctx.strokeStyle = "#e08a1e"; ctx.lineWidth = 3;
      ctx.beginPath(); points.forEach(([x, y], i) => (i ? ctx.lineTo : ctx.moveTo).call(ctx, x * canvas.width, y * canvas.height));
      ctx.closePath(); ctx.fill(); ctx.stroke();
    };
    const loadPicture = () => {
      const cam = current.cameras[$("z-cam").value];
      $("z-img").src = `/api/runs/${encodeURIComponent(current.run)}/frame/${encodeURIComponent(cam.id)}?t=${Number($("z-min").value || 0) * 60}&w=720`;
    };
    $("z-img").onload = draw;
    $("z-cam").onchange = () => { points = []; loadPicture(); };
    $("z-min").onchange = loadPicture;
    $("z-canvas").onclick = (e) => { const r = e.target.getBoundingClientRect(); points.push([(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height]); draw(); };
    $("z-clear").onclick = () => { points = []; draw(); };
    $("z-save").onclick = async () => {
      try {
        await jsonPost(`/api/runs/${encodeURIComponent(current.run)}/zones`, { camera: $("z-cam").value, points,
          name: $("z-name").value || "Zone", loiter_seconds: Number($("z-loiter").value || 2) * 60 });
        points = []; draw(); toast("Zone saved"); listZones();
      } catch (e) { toast(e.message, "error"); }
    };
    loadPicture();
    listZones();
  }
  async function listZones() {
    const list = await api(`/api/runs/${encodeURIComponent(current.run)}/zones`);
    $("z-list").innerHTML = list.length ? list.map((z) => `<div class="card mt-2 p-2"><div class="flex flex-wrap items-center gap-2 text-sm">
        <b>${esc(z.name)}</b><span class="text-taupe">${esc(current.cameras[z.camera]?.name || z.camera)} · loitering after ${(z.loiter_seconds / 60).toFixed(1)} min</span>
        <button class="btn-ghost ml-auto text-xs" data-report="${z.id}">Who was there</button><button class="btn-danger text-xs" data-del="${z.id}">Delete</button></div>
        <div class="z-report mt-2"></div></div>`).join("") : '<p class="text-xs text-taupe">No zones yet.</p>';
    $("z-list").querySelectorAll("[data-del]").forEach((b) => b.addEventListener("click", async () => {
      await fetch(`/api/runs/${encodeURIComponent(current.run)}/zones/${b.dataset.del}`, { method: "DELETE" }); listZones();
    }));
    $("z-list").querySelectorAll("[data-report]").forEach((b) => b.addEventListener("click", async () => {
      const out = b.closest(".card").querySelector(".z-report");
      out.innerHTML = '<p class="text-xs text-taupe">Checking every box in this camera…</p>';
      const r = await api(`/api/runs/${encodeURIComponent(current.run)}/zones/${b.dataset.report}/report`);
      const cam = current.cameras[r.zone.camera];
      out.innerHTML = r.people.length ? `<div style="display:grid;grid-template-columns:repeat(auto-fill,minmax(130px,1fr));gap:10px">${r.people.map((p) => `
        <button class="text-left text-xs" data-open="${p.global_id}"><img src="${p.thumb}" alt="" style="height:110px;width:100%;object-fit:contain;background:#f6f1ea;border-radius:6px">
          #${p.global_id} ${p.loitering ? '<span class="badge-warn">loitering</span>' : ""}<br>
          <span class="text-taupe">${Math.round(p.seconds_inside)} s inside · ${p.entries} entr${p.entries === 1 ? "y" : "ies"}<br>from ${esc(Investigation.clock(cam, p.first))}</span></button>`).join("")}</div>`
        : '<p class="text-xs text-taupe">Nobody entered this zone.</p>';
      out.querySelectorAll("[data-open]").forEach((x) => x.addEventListener("click", () => Investigation.openCase(Number(x.dataset.open))));
    }));
  }

  /* ---------------- floor plan ---------------- */
  async function plan() {
    const body = $("x-body");
    const info = await api("/api/floorplan");
    const cams = Object.values(current.cameras);
    body.innerHTML = `<div class="flex flex-wrap items-end gap-3">
        <label class="text-xs text-taupe">Floor plan or site map (PNG/JPEG)<input id="p-file" type="file" accept="image/png,image/jpeg,image/webp" class="input"></label>
        <label class="text-xs text-taupe">Place camera<select id="p-cam" class="input">${cams.map((c) => `<option value="${esc(c.id)}">${esc(c.name)}</option>`).join("")}</select></label>
        <span class="text-xs text-taupe">then click its position on the plan</span></div>
      <div id="p-wrap" class="mt-2" style="position:relative;max-width:820px">${info.image_url ? `<img id="p-img" src="${info.image_url}?v=${Date.now()}" alt="" style="width:100%;border-radius:8px">` : '<p class="text-sm text-taupe">Upload a plan first.</p>'}
        <svg id="p-svg" style="position:absolute;inset:0;width:100%;height:100%;cursor:crosshair"></svg></div>`;
    const positions = info.cameras || {};
    const drawMarkers = () => {
      const svg = $("p-svg");
      if (!svg) return;
      svg.innerHTML = Object.entries(positions).map(([cid, [x, y]]) => `<g><circle cx="${x * 100}%" cy="${y * 100}%" r="9" fill="#2f6fd6" stroke="#fff" stroke-width="2"/>
        <text x="${x * 100}%" y="${y * 100}%" dy="-13" text-anchor="middle" font-size="12" fill="#2f6fd6" font-weight="600">${esc(current.cameras[cid]?.name || cid)}</text></g>`).join("");
    };
    drawMarkers();
    $("p-file").onchange = async () => {
      const form = new FormData(); form.append("file", $("p-file").files[0]);
      const res = await fetch("/api/floorplan/image", { method: "POST", body: form });
      if (!res.ok) { toast((await res.json()).detail || "Upload failed", "error"); return; }
      toast("Floor plan saved"); plan();
    };
    const svg = $("p-svg");
    if (svg && info.image_url) svg.addEventListener("click", async (e) => {
      const r = svg.getBoundingClientRect();
      positions[$("p-cam").value] = [(e.clientX - r.left) / r.width, (e.clientY - r.top) / r.height];
      await jsonPost("/api/floorplan/cameras", positions, "PUT");
      drawMarkers();
    });
  }

  /* ---------------- case-level panel ---------------- */
  async function renderCasePanel({ run, gid, case: c }) {
    const box = $("case-experimental");
    if (!box) return;
    if (!enabled()) { box.innerHTML = ""; return; }
    const info = await api("/api/floorplan").catch(() => ({}));
    const pos = info.cameras || {};
    let map = '<p class="text-xs text-taupe">Upload a floor plan and place the cameras (Experimental tools above) to see the route on it.</p>';
    if (info.image_url && c.route.some((r) => pos[r.camera])) {
      const steps = c.route.filter((r) => pos[r.camera]);
      const lines = steps.slice(1).map((r, i) => {
        const [x1, y1] = pos[steps[i].camera], [x2, y2] = pos[r.camera];
        return `<line x1="${x1 * 100}%" y1="${y1 * 100}%" x2="${x2 * 100}%" y2="${y2 * 100}%" stroke="#e08a1e" stroke-width="4" marker-end="url(#arrow)" opacity=".85"/>`;
      }).join("");
      const dots = steps.map((r, i) => `<circle cx="${pos[r.camera][0] * 100}%" cy="${pos[r.camera][1] * 100}%" r="11" fill="#e08a1e" stroke="#fff" stroke-width="2"/>
        <text x="${pos[r.camera][0] * 100}%" y="${pos[r.camera][1] * 100}%" dy="4" text-anchor="middle" font-size="11" fill="#fff" font-weight="700">${i + 1}</text>`).join("");
      map = `<div style="position:relative;max-width:820px"><img src="${info.image_url}" alt="" style="width:100%;border-radius:8px">
        <svg style="position:absolute;inset:0;width:100%;height:100%"><defs><marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="5" markerHeight="5" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#e08a1e"/></marker></defs>${lines}${dots}</svg></div>
        <p class="text-xs text-taupe">Numbers follow the order of the route (cameras without a position are skipped).</p>`;
    }
    box.innerHTML = `<details class="card mt-6"><summary class="cursor-pointer text-sm font-semibold">Experimental for #${gid} <span class="badge-off ml-1">try-out</span></summary>
      <h5 class="mt-3 text-xs font-semibold">Route on the floor plan</h5>${map}
      <h5 class="mt-4 text-xs font-semibold">Focused re-analysis</h5>
      <p class="text-xs text-taupe">Re-analyse only the minutes around this ${c.class === "person" ? "person's" : "car's"} sightings, in every camera, at more detail,
        starting from their appearance. Finds sightings the first pass missed. It runs as a new analysis in step 4.</p>
      <div class="mt-2 flex flex-wrap items-end gap-3">
        <label class="text-xs text-taupe">Minutes around each sighting<input id="r-margin" type="number" min="0.1" step="0.5" value="0.5" class="input" style="width:6rem"></label>
        <label class="text-xs text-taupe">Frames per second<input id="r-fps" type="number" min="1" max="30" value="10" class="input" style="width:6rem"></label>
        <label class="text-xs text-taupe">Picture size<select id="r-size" class="input"><option>640</option><option selected>960</option><option>1280</option></select></label>
        <button id="r-start" class="btn-primary text-xs">Start focused re-analysis</button></div></details>`;
    $("r-start").onclick = async () => {
      try {
        const job = await jsonPost(`/api/runs/${encodeURIComponent(run)}/refine/${gid}`, {
          margin_seconds: Number($("r-margin").value || 0.5) * 60, process_fps: Number($("r-fps").value || 10), imgsz: Number($("r-size").value || 960) });
        toast(`Started: ${job.refine_windows_seconds} s of footage per camera`);
        showStep("run"); pollRun(job.id); refreshRuns();
      } catch (e) { toast(e.message, "error"); }
    };
  }
})();
