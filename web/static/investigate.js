/* Investigation views for security staff.
 *
 * Live run view · "who you selected" check · people browser with filters ·
 * case view (timeline, route, sightings with Confirm / Not this person,
 * find-more-like-this, seen-together, follow-this-person player, clip export,
 * case report).
 *
 * Everything asks the server for small slices (one person, one page of people)
 * from the per-run index; nothing loads whole logs. Frames are fetched one at a
 * time per pane, so playback paces itself to what the laptop can serve.
 */
const Investigation = (() => {
  const SWATCH = { black: "#222", white: "#f4f4f4", grey: "#9a9a9a", red: "#d33", orange: "#f08a00", yellow: "#e8c200",
    green: "#3a3", blue: "#2f6fd6", purple: "#8a3cc8", pink: "#e77fb0", brown: "#7b4a22" };
  const COLORS = Object.keys(SWATCH);
  const GRID = (min) => `display:grid;grid-template-columns:repeat(auto-fill,minmax(${min}px,1fr));gap:12px`;
  const st = { run: null, cameras: {}, reviewMode: true, offset: 0, total: 0, gid: null, player: null,
    filters: { cls: "", camera: "", min_cameras: 1, upper: "", lower: "", plate: "", uncertain: false, seeded: false, sort: "first", from: "", to: "" } };

  /* ---------------- helpers ---------------- */
  const esc = (v) => escapeHtml(v);
  function clock(cam, t, withDate = false) {
    const c = cam || {};
    const local = Math.max(0, Number(t) - Number(c.offset || 0));
    if (c.recording_start) {
      const d = new Date(new Date(c.recording_start).getTime() + local * 1000);
      if (!isNaN(d)) return withDate ? d.toLocaleString() : d.toLocaleTimeString();
    }
    const h = Math.floor(local / 3600), m = Math.floor((local % 3600) / 60), s = (local % 60).toFixed(1).padStart(4, "0");
    return `clip ${h ? h + ":" + String(m).padStart(2, "0") : m}:${s}`;
  }
  const cam = (id) => st.cameras[id] || { name: id };
  const camName = (id) => cam(id).name || id;
  function duration(seconds) {
    seconds = Math.max(0, Math.round(seconds));
    const h = Math.floor(seconds / 3600), m = Math.floor((seconds % 3600) / 60), s = seconds % 60;
    return h ? `${h} h ${m} min` : m ? `${m} min ${s} s` : `${s} s`;
  }
  const swatch = (c) => c ? `<span title="${esc(c)} (approximate)" style="display:inline-block;width:11px;height:11px;border-radius:3px;background:${SWATCH[c] || "#ccc"};border:1px solid #888;vertical-align:-1px"></span>` : "";
  const kindLabel = (cls) => (cls === "person" ? "Person" : "Vehicle");
  const loading = (text) => `<p class="text-sm text-taupe">${esc(text)}</p>`;

  /* ---------------- tabs ---------------- */
  document.querySelectorAll(".tab-btn").forEach((b) => b.addEventListener("click", () => showTab(b.dataset.tab)));
  async function showTab(name) {
    document.querySelectorAll(".tab-btn").forEach((b) => { b.className = "tab-btn " + (b.dataset.tab === name ? "btn-primary" : "btn-ghost"); });
    $("tab-investigate").classList.toggle("hidden", name !== "investigate");
    $("tab-research").classList.toggle("hidden", name !== "research");
    if (name === "research" && st.run && (!replay || replay.run_id !== st.run)) await loadResearch(st.run);
  }

  /* ---------------- open a finished run ---------------- */
  async function open(runId) {
    st.run = runId; st.gid = null; st.offset = 0;
    history.replaceState(null, "", `#investigate/${encodeURIComponent(runId)}`);
    if (st.player) st.player.stop();
    showTab("investigate");
    const root = $("tab-investigate");
    root.innerHTML = `
      <div id="inv-experimental"></div>
      <div id="inv-targets"></div>
      <div id="inv-case" class="hidden"></div>
      <div id="inv-browser">
        <h3 class="mt-10 font-display text-xl">Everyone found</h3><p class="text-xs text-taupe">Filter to narrow down, then click a picture to open the case.</p>
        <div id="inv-filters" class="card mt-3"></div>
        <p id="inv-count" class="mt-3 text-sm text-taupe"></p>
        <div id="inv-people" class="mt-3" style="${GRID(160)}"></div>
        <div class="mt-4"><button id="inv-more" class="btn-ghost hidden">Show more</button></div>
      </div>`;
    $("inv-targets").innerHTML = loading("Preparing the investigation index (older analyses: once, up to a minute)…");
    try {
      const data = await api(`/api/runs/${encodeURIComponent(runId)}/targets`);
      st.cameras = data.cameras || {};
      st.reviewMode = data.review_mode !== false;
      renderTargets(data.targets);
    } catch (e) { $("inv-targets").innerHTML = loading(e.message); return; }
    renderFilters();
    loadPeople(true);
    window.dispatchEvent(new CustomEvent("investigation:run", { detail: { run: runId, cameras: st.cameras } }));
  }

  /* ---------------- who you selected ---------------- */
  function renderTargets(targets) {
    const box = $("inv-targets");
    if (!targets.length) {
      box.innerHTML = `<div class="card text-sm text-taupe">No person or car was clicked before this analysis. Use the list below,
        or click any picture and “Find more like this” to follow someone.</div>`;
      return;
    }
    box.innerHTML = `<h3 class="font-display text-xl">Who you selected</h3><p class="text-xs text-taupe">Check it is the right person before relying on the results.</p>` + targets.map((t) => {
      const seen = t.cameras_seen.length;
      const status = t.found
        ? `<span class="badge-ok">Followed in ${seen} camera${seen === 1 ? "" : "s"}</span>`
        : `<span class="badge-warn">Not found by the analysis</span>`;
      const best = Object.entries(t.best_per_camera || {}).map(([cid, tr]) => `
        <figure class="text-center text-xs" style="width:120px">
          <img src="${tr.thumb}" alt="" loading="lazy" style="height:120px;max-width:118px;object-fit:contain;margin:auto;border-radius:6px">
          <figcaption class="text-taupe">${esc(camName(cid))}<br>${esc(clock(cam(cid), tr.first))}
          ${tr.confidence != null ? `<br>match ${(tr.confidence * 100).toFixed(0)}%` : ""}${tr.uncertain ? ' <span class="badge-warn">check</span>' : ""}</figcaption>
        </figure>`).join("");
      return `<div class="card mt-3">
        <div class="flex flex-wrap items-center gap-3">
          <p class="font-semibold">${kindLabel(t.kind)} #${t.global_id} ${t.plate ? "· plate " + esc(t.plate) : ""}</p>${status}
          <div class="ml-auto flex gap-2">
            ${t.found ? `<button class="btn-primary text-xs" data-case="${t.global_id}">Open case</button>` : ""}
            ${t.has_embedding ? `<button class="btn-ghost text-xs" data-similar-target="${esc(t.id)}">Find more like this</button>` : ""}
          </div>
        </div>
        <div class="mt-3 flex flex-wrap items-start gap-4">
          <figure class="text-xs text-taupe"><img src="${t.frame_url}" alt="" style="height:170px;border-radius:8px"><figcaption>Where you clicked: ${esc(camName(t.camera_id))}, ${esc(clock(cam(t.camera_id), Number(t.time || 0) + Number(cam(t.camera_id).offset || 0)))}</figcaption></figure>
          <figure class="text-xs text-taupe"><img src="${t.crop_url}" alt="" style="height:170px;border-radius:8px"><figcaption>Selected</figcaption></figure>
          <div class="flex flex-wrap gap-2">${best || '<p class="text-sm text-taupe">The analysis did not match anyone to this selection. Try “Find more like this”.</p>'}</div>
        </div>
        <div class="similar-box mt-3"></div>
      </div>`;
    }).join("");
    box.querySelectorAll("[data-case]").forEach((b) => b.addEventListener("click", () => openCase(Number(b.dataset.case))));
    box.querySelectorAll("[data-similar-target]").forEach((b) => b.addEventListener("click", () =>
      showSimilar(b.closest(".card").querySelector(".similar-box"), { target: b.dataset.similarTarget }, null)));
  }

  /* ---------------- people browser ---------------- */
  function renderFilters() {
    const f = st.filters;
    const camOptions = Object.values(st.cameras).map((c) => `<option value="${esc(c.id)}">${esc(c.name)}</option>`).join("");
    const colorOptions = `<option value="">any</option>` + COLORS.map((c) => `<option>${c}</option>`).join("");
    const nCams = Math.max(1, Object.keys(st.cameras).length);
    $("inv-filters").innerHTML = `
      <div style="${GRID(150)}">
        <label class="text-xs text-taupe">Show<select data-f="cls" class="input"><option value="">people and cars</option><option value="person">people</option><option value="vehicle">cars</option></select></label>
        <label class="text-xs text-taupe">Seen in camera<select data-f="camera" class="input"><option value="">any camera</option>${camOptions}</select></label>
        <label class="text-xs text-taupe">In at least<select data-f="min_cameras" class="input">${Array.from({ length: nCams }, (_, i) => `<option value="${i + 1}">${i + 1} camera${i ? "s" : ""}</option>`).join("")}</select></label>
        <label class="text-xs text-taupe">From minute<input data-f="from" type="number" min="0" class="input" placeholder="start"></label>
        <label class="text-xs text-taupe">To minute<input data-f="to" type="number" min="0" class="input" placeholder="end"></label>
        <label class="text-xs text-taupe tip" data-tip="Approximate: lighting changes colours.">Top / car colour<select data-f="upper" class="input">${colorOptions}</select></label>
        <label class="text-xs text-taupe">Trousers / skirt<select data-f="lower" class="input">${colorOptions}</select></label>
        <label class="text-xs text-taupe tip" data-tip="Part of a plate is enough; look-alike characters (0/O, 8/B…) also match.">Plate<input data-f="plate" class="input" placeholder="e.g. UBA 12"></label>
        <label class="text-xs text-taupe">Order<select data-f="sort" class="input"><option value="first">first seen</option><option value="cameras">most cameras</option><option value="duration">longest present</option><option value="id">ID</option></select></label>
      </div>
      <div class="mt-3 flex flex-wrap gap-4 text-sm">
        <label class="flex items-center gap-2"><input type="checkbox" data-f="seeded" class="accent-caramel"> Only who I selected</label>
        <label class="flex items-center gap-2"><input type="checkbox" data-f="uncertain" class="accent-caramel"> Only uncertain matches (worth checking)</label>
      </div>`;
    $("inv-filters").querySelectorAll("[data-f]").forEach((el) => {
      const key = el.dataset.f;
      if (el.type === "checkbox") el.checked = !!f[key]; else el.value = f[key];
      el.addEventListener(el.tagName === "INPUT" && el.type !== "checkbox" ? "change" : "input", () => {
        f[key] = el.type === "checkbox" ? el.checked : el.value;
        loadPeople(true);
      });
    });
  }
  async function loadPeople(reset) {
    if (reset) { st.offset = 0; $("inv-people").innerHTML = ""; }
    const f = st.filters;
    const q = new URLSearchParams({ sort: f.sort, limit: 48, offset: st.offset, min_cameras: f.min_cameras });
    ["cls", "camera", "upper", "lower", "plate"].forEach((k) => { if (f[k]) q.set(k, f[k]); });
    if (f.uncertain) q.set("uncertain", "true");
    if (f.seeded) q.set("seeded", "true");
    if (f.from !== "") q.set("start", Number(f.from) * 60);
    if (f.to !== "") q.set("end", Number(f.to) * 60);
    const data = await api(`/api/runs/${encodeURIComponent(st.run)}/people?${q}`);
    st.total = data.total;
    st.offset += data.people.length;
    $("inv-count").textContent = `${data.total} ${data.total === 1 ? "match" : "matches"} · click a picture to open the case`;
    $("inv-people").insertAdjacentHTML("beforeend", data.people.map((p) => `
      <button class="card p-2 text-left" data-open="${p.global_id}" style="cursor:pointer">
        <img src="${p.thumb}" alt="" loading="lazy" style="height:150px;width:100%;object-fit:contain;border-radius:6px;background:#f6f1ea">
        <p class="mt-1 text-sm font-semibold">${kindLabel(p.class)} #${p.global_id}
          ${p.seeded ? '<span class="badge-ok">selected</span>' : ""}${p.uncertain ? ' <span class="badge-warn">check</span>' : ""}</p>
        <p class="text-xs text-taupe">${p.cameras.length} camera${p.cameras.length === 1 ? "" : "s"} · ${esc(clock(cam(p.cameras[0]), p.first))}<br>
          present ${duration(p.last - p.first)} ${swatch(p.upper_color)} ${swatch(p.lower_color)} ${p.plates.length ? "· " + esc(p.plates[0]) : ""}</p>
      </button>`).join(""));
    $("inv-people").querySelectorAll("[data-open]:not([data-bound])").forEach((b) => {
      b.dataset.bound = "1";
      b.addEventListener("click", () => openCase(Number(b.dataset.open)));
    });
    $("inv-more").classList.toggle("hidden", st.offset >= st.total);
    $("inv-more").onclick = () => loadPeople(false);
  }

  /* ---------------- one case ---------------- */
  async function openCase(gid) {
    if (st.gid !== gid) st.showAllTracks = false;
    st.gid = gid;
    history.replaceState(null, "", `#investigate/${encodeURIComponent(st.run)}/${gid}`);
    if (st.player) st.player.stop();
    const box = $("inv-case");
    box.classList.remove("hidden");
    $("inv-browser").classList.add("hidden");
    $("inv-targets").classList.add("hidden");
    box.innerHTML = loading("Loading case…");
    window.scrollTo({ top: $("tab-investigate").offsetTop - 80, behavior: "smooth" });
    let c;
    try { c = await api(`/api/runs/${encodeURIComponent(st.run)}/case/${gid}`); }
    catch (e) { box.innerHTML = loading(e.message); return; }
    st.cameras = c.cameras || st.cameras;
    const live = c.tracks.filter((t) => t.review !== "rejected");
    const visible = c.segments.reduce((a, s) => a + (s.end - s.start), 0);
    const firstCam = c.route[0]?.camera;
    const nCams = Object.keys(st.cameras).length || Object.keys(c.dwell_seconds).length;
    const bestTracks = Object.values(c.best_per_camera || {});
    const hero = bestTracks.sort((a, b) => (b.boxes || 0) - (a.boxes || 0))[0];
    const toCheck = c.tracks.filter((t) => t.uncertain && !t.review).length;
    const colours = (() => {
      const top = {}, bottom = {};
      live.forEach((t) => { if (t.upper_color) top[t.upper_color] = (top[t.upper_color] || 0) + (t.boxes || 1); if (t.lower_color) bottom[t.lower_color] = (bottom[t.lower_color] || 0) + (t.boxes || 1); });
      const best = (o) => Object.entries(o).sort((a, b) => b[1] - a[1])[0]?.[0];
      return { top: best(top), bottom: best(bottom) };
    })();
    const noun = c.class === "person" ? "person" : "car";
    box.innerHTML = `
      <header class="flex flex-wrap items-end gap-4">
        <div class="min-w-0 flex-1">
          <button class="text-sm text-taupe hover:text-espresso" id="case-back">← Everyone found</button>
          <h2 class="mt-1 text-4xl">${kindLabel(c.class)} #${gid}</h2>
        </div>
        <a class="btn-ghost" target="_blank" href="/api/runs/${encodeURIComponent(st.run)}/case/${gid}/report">Case report</a>
        <button class="btn-primary" id="case-export">Export video</button>
      </header>
      <p id="case-export-status" class="mt-2 text-xs text-taupe"></p>
      <div id="case-exports" class="text-xs"></div>

      <div class="mt-5 flex flex-wrap gap-3">
        <div class="stat"><p class="stat-label">First seen</p><p class="stat-value">${esc(clock(cam(firstCam), c.first))}</p></div>
        <div class="stat"><p class="stat-label">Last seen</p><p class="stat-value">${esc(clock(cam(c.route[c.route.length - 1]?.camera), c.last))}</p></div>
        <div class="stat"><p class="stat-label">Visible for</p><p class="stat-value">${duration(visible)}</p></div>
        <div class="stat"><p class="stat-label">Cameras</p><p class="stat-value">${Object.keys(c.dwell_seconds).length} of ${nCams}</p></div>
      </div>

      <div class="mt-5 flex flex-wrap items-start gap-5">
        <section class="flex min-w-0 flex-col gap-5" style="flex:999 1 560px" aria-label="Follow player">
          <div class="card p-3.5">
            <div id="follow-panes" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:8px"></div>
            <div class="mt-3.5 flex flex-wrap items-center gap-2.5">
              <button id="follow-play" class="btn-primary" title="Play / pause (space bar)">▶ Play</button>
              <button id="follow-prev" class="btn-ghost text-xs">Previous sighting</button>
              <button id="follow-next" class="btn-ghost text-xs">Next sighting</button>
              <label class="ml-1 flex items-center gap-2 text-xs text-taupe">Speed <select id="follow-speed" class="input" style="width:5rem;min-height:36px"><option>0.5</option><option selected>1</option><option>2</option><option>4</option></select></label>
              <span id="follow-label" class="ml-auto text-xs text-taupe"></span>
            </div>
          </div>
          <div class="card">
            <div class="flex flex-wrap items-baseline gap-3">
              <h3 class="font-display text-lg">When and where</h3>
              <span class="text-xs text-taupe">Click a bar to watch that moment · striped = needs a check</span>
            </div>
            <div class="mt-3 overflow-auto" id="case-timeline"></div>
            <div class="mt-3 flex flex-wrap items-center gap-2 text-sm" id="case-route"></div>
          </div>
        </section>

        <aside class="flex flex-col gap-5" style="flex:1 1 320px" aria-label="Subject and sightings">
          <div class="card">
            <div class="flex gap-4">
              ${hero ? `<img src="${hero.thumb}" alt="" class="h-36 w-24 shrink-0 rounded-xl bg-sand object-contain">` : `<div class="h-36 w-24 shrink-0 rounded-xl bg-sand"></div>`}
              <div class="flex min-w-0 flex-1 flex-col gap-2">
                <span class="badge-ok self-start">Followed in ${Object.keys(c.dwell_seconds).length} camera${Object.keys(c.dwell_seconds).length === 1 ? "" : "s"}</span>
                ${live.some((t) => t.seeded) ? '<span class="badge-off self-start">Your selection</span>' : ""}
                <div class="flex flex-wrap gap-1.5 text-xs">
                  ${colours.top ? `<span class="rounded-md bg-sand px-2 py-1">${c.class === "person" ? "Top" : "Colour"} ${swatch(colours.top)} ${esc(colours.top)}</span>` : ""}
                  ${colours.bottom ? `<span class="rounded-md bg-sand px-2 py-1">Trousers ${swatch(colours.bottom)} ${esc(colours.bottom)}</span>` : ""}
                  ${c.plates.length ? `<span class="rounded-md bg-sand px-2 py-1 font-mono">${esc(c.plates.join(", "))}</span>` : ""}
                </div>
              </div>
            </div>
            ${hero ? `<button class="btn-ghost mt-4 w-full" id="case-more">Find more like this ${noun}</button>` : ""}
          </div>
          <div class="card">
            <div class="flex items-baseline justify-between">
              <h3 class="font-display text-lg">Sightings</h3>
              <span class="text-xs ${toCheck ? "text-ochre" : "text-taupe"}">${toCheck ? toCheck + " to check" : live.length + " in this case"}</span>
            </div>
            ${c.review_mode ? "" : '<p class="mt-1 text-xs text-taupe">Automatic report: confirming was switched off for this analysis.</p>'}
            <div id="case-tracks" class="mt-3 flex flex-col gap-2"></div>
          </div>
        </aside>
      </div>

      <div id="case-similar" class="mt-5"></div>

      <h3 class="mt-8 font-display text-lg">Seen together with</h3>
      <p class="text-xs text-taupe">Same camera, same time, for more than 2 seconds.</p>
      <div id="case-companions" class="mt-3 flex flex-wrap gap-3"></div>

      <div id="case-experimental"></div>
      <div class="card-flat mt-8 flex flex-wrap items-center gap-3 text-xs text-taupe">
        <span>Evidence: exported videos are fingerprinted (SHA-256) and listed in the case report.</span>
        <button class="btn-ghost text-xs" id="case-hash">Fingerprint the original videos</button> <span id="case-hash-status"></span>
      </div>`;
    if (hero && $("case-more")) $("case-more").onclick = () => showSimilar($("case-similar"), { track_key: hero.track_key }, c.global_id);
    $("case-back").onclick = closeCase;
    renderTimeline(c);
    renderRoute(c);
    renderTracks(c);
    renderCompanions(c);
    renderExports(c.exports);
    $("case-export").onclick = () => startExport(gid);
    $("case-hash").onclick = startHash;
    st.player = new FollowPlayer(c, gid);
    st.player.init();
    window.dispatchEvent(new CustomEvent("investigation:case", { detail: { run: st.run, gid, case: c } }));
  }
  function closeCase() {
    if (st.player) st.player.stop();
    st.gid = null;
    history.replaceState(null, "", `#investigate/${encodeURIComponent(st.run)}`);
    $("inv-case").classList.add("hidden");
    $("inv-browser").classList.remove("hidden");
    $("inv-targets").classList.remove("hidden");
  }
  function renderTimeline(c) {
    const lanes = Object.keys(st.cameras).length ? Object.keys(st.cameras) : [...new Set(c.segments.map((s) => s.camera))];
    if (!c.segments.length) { $("case-timeline").innerHTML = loading("No confirmed sightings."); return; }
    const pad = Math.max(5, (c.last - c.first) * 0.03);
    const start = c.first - pad, span = Math.max(1, c.last - c.first + 2 * pad);
    const W = 900, LH = 30, X = 112;
    const uncertainTracks = new Set(c.tracks.filter((t) => t.uncertain && t.review !== "confirmed").map((t) => t.track_key));
    let svg = `<svg viewBox="0 0 ${W + X + 10} ${lanes.length * LH + 34}" style="width:100%;min-width:640px" font-size="15" font-family="inherit">
      <defs><pattern id="hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)"><rect width="6" height="6" fill="#C9A07E"/><line x1="0" y1="0" x2="0" y2="6" stroke="#F4EFE7" stroke-width="3"/></pattern></defs>`;
    lanes.forEach((cid, row) => {
      const y = row * LH + 4;
      svg += `<text x="0" y="${y + 17}" fill="#4A3D35">${esc(camName(cid)).slice(0, 14)}</text><rect x="${X}" y="${y}" width="${W}" height="${LH - 8}" rx="4" fill="#F4EFE7"/>`;
      c.segments.filter((s) => s.camera === cid).forEach((s, i) => {
        const x = X + ((s.start - start) / span) * W, w = Math.max(3, ((s.end - s.start) / span) * W);
        const unsure = s.tracks.some((k) => uncertainTracks.has(k));
        svg += `<rect class="seg" data-t="${s.start}" x="${x.toFixed(1)}" y="${y}" width="${w.toFixed(1)}" height="${LH - 8}" rx="3" fill="${unsure ? "url(#hatch)" : "#A3704C"}" style="cursor:pointer"><title>${esc(camName(cid))}: ${esc(clock(cam(cid), s.start))} – ${esc(clock(cam(cid), s.end))}${unsure ? " (uncertain match)" : ""}</title></rect>`;
      });
    });
    const y = lanes.length * LH + 22, ref = cam(c.route[0].camera);
    svg += `<text x="${X}" y="${y}" fill="#777">${esc(clock(ref, start))}</text><text x="${X + W}" y="${y}" text-anchor="end" fill="#777">${esc(clock(ref, start + span))}</text>
      <text x="${X + W / 2}" y="${y}" text-anchor="middle" fill="#999">hatched = uncertain match</text></svg>`;
    $("case-timeline").innerHTML = svg;
    $("case-timeline").querySelectorAll(".seg").forEach((r) => r.addEventListener("click", () => st.player && st.player.seek(Number(r.dataset.t))));
  }
  function renderRoute(c) {
    $("case-route").innerHTML = c.route.map((r, i) => `${i ? '<span class="text-taupe">→</span>' : ""}
      <button class="rounded-xl border border-line bg-cream px-3 py-1.5 text-left text-xs hover:border-line-strong" data-seek="${r.start}"><span class="font-semibold">${esc(camName(r.camera))}</span><br>
      <span class="text-taupe">${esc(clock(cam(r.camera), r.start))} · ${duration(r.end - r.start)}</span></button>`).join(" ");
    $("case-route").querySelectorAll("[data-seek]").forEach((b) => b.addEventListener("click", () => st.player && st.player.seek(Number(b.dataset.seek))));
  }
  function renderTracks(c) {
    const how = { appearance: "matched by looks", plate: "matched by number plate", new: "first sighting" };
    const needsCheck = (t) => t.uncertain && t.review !== "confirmed" && t.review !== "rejected";
    const ordered = [...c.tracks].sort((a, b) => (needsCheck(b) - needsCheck(a)) || ((a.first || 0) - (b.first || 0)));
    const shown = st.showAllTracks ? ordered : ordered.slice(0, 8);
    $("case-tracks").innerHTML = shown.map((t) => {
      const rejected = t.review === "rejected";
      const unsure = t.uncertain && t.review !== "confirmed" && !rejected;
      const conf = t.confidence != null ? `${(t.confidence * 100).toFixed(0)}%` : "–";
      const state = t.review === "confirmed" ? '<span class="badge-ok">confirmed</span>'
        : rejected ? '<span class="badge-off">not this person</span>' : unsure ? '<span class="badge-warn">check</span>' : "";
      return `<div class="flex items-center gap-3 rounded-xl p-2 ${unsure ? "bg-ochre-soft/60" : "bg-cream"}" style="${rejected ? "opacity:.5" : ""}">
        <button class="shrink-0" data-seek="${t.first}" title="Watch this sighting">
          <img src="${t.thumb}" alt="" loading="lazy" class="h-16 w-12 rounded-lg bg-sand object-contain"></button>
        <div class="min-w-0 flex-1">
          <p class="flex flex-wrap items-center gap-1.5 text-sm font-semibold">${esc(camName(t.camera))} ${state}</p>
          <p class="text-xs text-taupe" title="${esc(how[t.matched_by] || t.matched_by || "")}"><span class="font-mono">${esc(clock(cam(t.camera), t.first))}</span> · match ${conf}</p>
          <button class="text-xs text-caramel-dark hover:underline" data-similar="${esc(t.track_key)}">More like this</button>
        </div>
        ${c.review_mode && !t.review ? `
          <button class="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-sage/25 bg-white text-sage hover:bg-sage-soft" aria-label="Confirm" title="Confirm" data-review="confirmed" data-key="${esc(t.track_key)}">✓</button>
          <button class="flex h-9 w-9 shrink-0 items-center justify-center rounded-lg border border-clay/25 bg-white text-clay hover:bg-clay-soft" aria-label="Not this person" title="Not this person" data-review="rejected" data-key="${esc(t.track_key)}">✕</button>` : ""}
        ${c.review_mode && t.review ? `<button class="btn-ghost text-xs" data-review="clear" data-key="${esc(t.track_key)}">Undo</button>` : ""}
      </div>`;
    }).join("") + (ordered.length > 8 ? `<button class="btn-ghost text-xs mt-1" id="tracks-toggle">${st.showAllTracks ? "Show fewer" : `Show all ${ordered.length} sightings`}</button>` : "");
    if ($("tracks-toggle")) $("tracks-toggle").onclick = () => { st.showAllTracks = !st.showAllTracks; renderTracks(c); };
    $("case-tracks").querySelectorAll("[data-review]").forEach((b) => b.addEventListener("click", async () => {
      try {
        await jsonPost(`/api/runs/${encodeURIComponent(st.run)}/review`, { track_key: b.dataset.key, verdict: b.dataset.review, global_id: c.global_id });
        toast(b.dataset.review === "rejected" ? "Removed from this case" : b.dataset.review === "confirmed" ? "Confirmed" : "Review undone");
        openCase(c.global_id);
      } catch (e) { toast(e.message, "error"); }
    }));
    $("case-tracks").querySelectorAll("[data-similar]").forEach((b) => b.addEventListener("click", () =>
      showSimilar($("case-similar"), { track_key: b.dataset.similar }, c.global_id)));
    $("case-tracks").querySelectorAll("[data-seek]").forEach((b) => b.addEventListener("click", () => {
      st.player && st.player.seek(Number(b.dataset.seek));
      $("follow-panes").scrollIntoView({ behavior: "smooth", block: "center" });
    }));
  }
  function renderCompanions(c) {
    $("case-companions").innerHTML = c.companions.length ? c.companions.map((p) => `
      <button class="card p-2 text-center text-xs" data-open="${p.global_id}" style="width:120px">
        <img src="${p.thumb}" alt="" loading="lazy" style="height:110px;width:100%;object-fit:contain">
        #${p.global_id}<br><span class="text-taupe">${duration(p.seconds_together)} together</span></button>`).join("")
      : '<p class="text-sm text-taupe">Nobody was seen with them for more than 2 seconds.</p>';
    $("case-companions").querySelectorAll("[data-open]").forEach((b) => b.addEventListener("click", () => openCase(Number(b.dataset.open))));
  }

  /* ---------------- find more like this ---------------- */
  async function showSimilar(box, query, gid) {
    box.innerHTML = loading("Searching every sighting in this analysis…");
    const q = new URLSearchParams({ limit: 30, ...query });
    if (gid != null) q.set("exclude_gid", gid);
    let rows;
    try { rows = await api(`/api/runs/${encodeURIComponent(st.run)}/similar?${q}`); }
    catch (e) { box.innerHTML = loading(e.message); return; }
    box.innerHTML = `<div class="card"><div class="flex items-center gap-2"><p class="text-sm font-semibold">Most similar sightings ${gid != null ? "not yet in this case" : ""}</p>
      <button class="btn-ghost ml-auto text-xs" data-close>Close</button></div>
      <p class="text-xs text-taupe">Ranked by appearance only — always check the picture.${gid != null && st.reviewMode ? " “Add to #" + gid + "” confirms it belongs to this case." : ""}</p>
      <div class="mt-2" style="${GRID(130)}">${rows.map((r) => `<div class="text-xs">
        <img src="${r.thumb}" alt="" loading="lazy" style="height:120px;width:100%;object-fit:contain;border-radius:6px;background:#f6f1ea">
        <b>${(r.similarity * 100).toFixed(0)}%</b> · ${esc(camName(r.camera))}<br><span class="text-taupe">${esc(clock(cam(r.camera), r.first))} · now #${r.global_id ?? "–"}</span>
        <div class="mt-1 flex flex-wrap gap-1">
          ${gid != null && st.reviewMode ? `<button class="btn-ghost text-xs" data-add="${esc(r.track_key)}">Add to #${gid}</button>` : ""}
          ${r.global_id != null ? `<button class="btn-ghost text-xs" data-open="${r.global_id}">Open #${r.global_id}</button>` : ""}
        </div></div>`).join("")}</div></div>`;
    box.querySelector("[data-close]").onclick = () => { box.innerHTML = ""; };
    box.querySelectorAll("[data-open]").forEach((b) => b.addEventListener("click", () => openCase(Number(b.dataset.open))));
    box.querySelectorAll("[data-add]").forEach((b) => b.addEventListener("click", async () => {
      await jsonPost(`/api/runs/${encodeURIComponent(st.run)}/review`, { track_key: b.dataset.add, verdict: "confirmed", global_id: gid });
      toast(`Added to #${gid}`);
      openCase(gid);
    }));
  }

  /* ---------------- evidence: export, hashes ---------------- */
  function renderExports(exports) {
    $("case-exports").innerHTML = (exports || []).map((e) => `<div>🎞 <a class="underline" href="${e.url}" download>${esc(e.file)}</a>
      <span class="text-taupe">· ${e.footage_seconds} s of footage · ${esc(e.encoder)} · SHA-256 ${esc(e.sha256.slice(0, 16))}…</span></div>`).join("");
  }
  async function pollTask(id, onProgress) {
    for (;;) {
      const t = await api(`/api/evidence-tasks/${id}`);
      onProgress(t);
      if (t.status === "done" || t.status === "error") return t;
      await new Promise((r) => setTimeout(r, 1000));
    }
  }
  async function startExport(gid) {
    const status = $("case-export-status");
    $("case-export").disabled = true;
    try {
      const task = await jsonPost(`/api/runs/${encodeURIComponent(st.run)}/export/${gid}`, {});
      const done = await pollTask(task.id, (t) => {
        status.textContent = t.status === "queued" ? "Waiting for another export to finish…" : `Making the video… ${Math.round(t.progress * 100)}% (only the moments they are visible are processed)`;
      });
      if (done.status === "done") {
        status.textContent = `Ready: ${done.result.footage_seconds} s of footage, encoded with ${done.result.encoder}.`;
        if (st.gid === gid) { const c = await api(`/api/runs/${encodeURIComponent(st.run)}/case/${gid}`); renderExports(c.exports); }
      } else status.textContent = "Export failed: " + done.error;
    } catch (e) { status.textContent = e.message; }
    if ($("case-export")) $("case-export").disabled = false;
  }
  async function startHash() {
    const label = $("case-hash-status");
    const task = await jsonPost(`/api/runs/${encodeURIComponent(st.run)}/hash-videos`, {});
    const done = await pollTask(task.id, (t) => { label.textContent = `Reading the original videos… ${Math.round(t.progress * 100)}%`; });
    label.textContent = done.status === "done" ? "Done — fingerprints are in the case report." : "Failed: " + done.error;
  }

  /* ---------------- follow-this-person player ---------------- */
  class FollowPlayer {
    constructor(c, gid) { this.c = c; this.gid = gid; this.t = 0; this.playing = false; this.timer = null; this.panes = {}; this.fps = 5; }
    async init() {
      const rows = await api(`/api/runs/${encodeURIComponent(st.run)}/case/${this.gid}/boxes`);
      this.samples = {};
      rows.forEach(([camera, t, x1, y1, x2, y2]) => (this.samples[camera] = this.samples[camera] || []).push([t, x1, y1, x2, y2]));
      const PAD = 1.5;
      const parts = this.c.segments.map((s) => [Math.max(0, s.start - PAD), s.end + PAD, s.camera]).sort((a, b) => a[0] - b[0]);
      this.scenes = [];
      parts.forEach(([a, b, camId]) => {
        const last = this.scenes[this.scenes.length - 1];
        if (last && a <= last.end) { last.end = Math.max(last.end, b); last.parts.push([a, b, camId]); }
        else this.scenes.push({ start: a, end: b, parts: [[a, b, camId]] });
      });
      if (!this.scenes.length) { $("follow-label").textContent = "Nothing to show."; return; }
      this.t = this.scenes[0].start;
      $("follow-play").onclick = () => (this.playing ? this.pause() : this.play());
      $("follow-prev").onclick = () => this.jump(-1);
      $("follow-next").onclick = () => this.jump(1);
      this.render();
    }
    sceneIndex(t) { const i = this.scenes.findIndex((s) => t <= s.end); return i < 0 ? this.scenes.length - 1 : i; }
    visible(t) {
      const s = this.scenes[this.sceneIndex(t)];
      return [...new Set(s.parts.filter(([a, b]) => t >= a && t <= b).map((p) => p[2]))].slice(0, 4);
    }
    box(camId, t) {
      const rows = this.samples[camId] || [];
      let lo = 0, hi = rows.length;
      while (lo < hi) { const mid = (lo + hi) >> 1; if (rows[mid][0] < t) lo = mid + 1; else hi = mid; }
      const a = rows[lo - 1], b = rows[lo];
      if (a && b && b[0] - a[0] <= 1.0) { const w = (t - a[0]) / (b[0] - a[0] || 1); return [1, 2, 3, 4].map((k) => a[k] + (b[k] - a[k]) * w); }
      const near = [a, b].filter(Boolean).sort((p, q) => Math.abs(p[0] - t) - Math.abs(q[0] - t))[0];
      return near && Math.abs(near[0] - t) <= 0.5 ? near.slice(1) : null;
    }
    pane(camId) {
      if (!this.panes[camId]) {
        const div = document.createElement("div");
        div.style.position = "relative";
        div.innerHTML = `<img alt="" style="width:100%;display:block;border-radius:6px;background:#000">
          <canvas style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none"></canvas>
          <p class="text-xs" style="position:absolute;left:6px;top:4px;background:rgba(0,0,0,.6);color:#fff;padding:1px 6px;border-radius:4px"></p>`;
        const img = div.querySelector("img");
        img.onload = () => { this.drawBox(camId); this.panes[camId].busy = false; if (this.panes[camId].next) this.request(camId); };
        img.onerror = () => { this.panes[camId].busy = false; };
        this.panes[camId] = { div, img, canvas: div.querySelector("canvas"), label: div.querySelector("p"), busy: false, next: null, shown: null };
      }
      return this.panes[camId];
    }
    request(camId) {
      const p = this.panes[camId];
      if (p.busy || p.next == null) return;
      const t = p.next; p.next = null; p.busy = true; p.shown = t;
      const local = Math.max(0, t - Number(cam(camId).offset || 0));
      p.img.src = `/api/runs/${encodeURIComponent(st.run)}/frame/${encodeURIComponent(camId)}?t=${local.toFixed(3)}&w=640`;
      p.label.textContent = `${camName(camId)} · ${clock(cam(camId), t, true)}`;
    }
    drawBox(camId) {
      const p = this.panes[camId], ctx = p.canvas.getContext("2d");
      p.canvas.width = p.img.naturalWidth; p.canvas.height = p.img.naturalHeight;
      ctx.clearRect(0, 0, p.canvas.width, p.canvas.height);
      const b = this.box(camId, p.shown);
      if (!b) return;
      const scale = p.img.naturalWidth / (Number(cam(camId).width) || p.img.naturalWidth);
      ctx.strokeStyle = "#D39A6A"; ctx.lineWidth = 3;
      ctx.strokeRect(b[0] * scale, b[1] * scale, (b[2] - b[0]) * scale, (b[3] - b[1]) * scale);
      ctx.fillStyle = "#D39A6A"; ctx.font = "bold 16px sans-serif";
      ctx.fillText(`#${this.gid}`, b[0] * scale, Math.max(16, b[1] * scale - 5));
    }
    render() {
      const cams = this.visible(this.t);
      const holder = $("follow-panes");
      if (!holder) return this.stop();
      const keep = new Set(cams);
      [...holder.children].forEach((child) => { if (!keep.has(child.dataset.cam)) child.remove(); });
      cams.forEach((camId) => {
        const p = this.pane(camId);
        if (!p.div.isConnected) { p.div.dataset.cam = camId; holder.appendChild(p.div); }
        p.next = this.t;
        this.request(camId);
      });
      const si = this.sceneIndex(this.t);
      $("follow-label").textContent = `Sighting ${si + 1} of ${this.scenes.length} · ${cams.map(camName).join(" + ")}`;
    }
    play() {
      this.playing = true; $("follow-play").textContent = "❚❚ Pause"; $("follow-play").className = "btn-ghost";
      const step = () => {
        if (!this.playing) return;
        let next = this.t + 1 / this.fps;
        const scene = this.scenes[this.sceneIndex(this.t)];
        if (next > scene.end) {
          const i = this.scenes.indexOf(scene) + 1;
          if (i >= this.scenes.length) { this.pause(); return; }
          next = this.scenes[i].start;
        }
        this.t = next;
        this.render();
        const speed = Number($("follow-speed")?.value || 1);
        this.timer = setTimeout(step, 1000 / (this.fps * speed));
      };
      step();
    }
    pause() { this.playing = false; clearTimeout(this.timer); const b = $("follow-play"); if (b) { b.textContent = "▶ Play"; b.className = "btn-primary"; } }
    stop() { this.pause(); }
    seek(t) {
      const i = this.scenes.findIndex((s) => t >= s.start - 0.01 && t <= s.end + 0.01);
      this.t = i >= 0 ? Math.max(t, this.scenes[i].start) : (this.scenes.find((s) => s.start >= t) || this.scenes[this.scenes.length - 1]).start;
      this.render();
    }
    jump(direction) {
      const i = Math.min(this.scenes.length - 1, Math.max(0, this.sceneIndex(this.t) + direction));
      this.t = this.scenes[i].start;
      this.render();
    }
  }

  /* ---------------- live run view (focused on the selection, no blinking) ---------------- */
  const HOLD_SECONDS = 4;  // keep a camera on screen this long after the person leaves it
  const liveState = { run: null, since: 0, sightings: new Map(), timer: null, versions: {}, shownAt: {}, urls: {} };

  // Swap a picture only after the new one has fully downloaded: no blank frames.
  async function swapPicture(img, runId, name, version) {
    if (!img || liveState.versions[name] === version) return;
    liveState.versions[name] = version;
    try {
      const response = await fetch(`/api/runs/${encodeURIComponent(runId)}/live-frame/${encodeURIComponent(name)}?v=${version}`);
      if (!response.ok) return;
      const url = URL.createObjectURL(await response.blob());
      const old = liveState.urls[name];
      img.src = url;
      liveState.urls[name] = url;
      if (old) setTimeout(() => URL.revokeObjectURL(old), 2000);
    } catch (e) { /* next tick retries */ }
  }

  function live(runId, status) {
    const box = $("live-view");
    if (!box) return;
    if (liveState.run !== runId) {
      clearTimeout(liveState.timer);
      Object.values(liveState.urls).forEach((u) => URL.revokeObjectURL(u));
      Object.assign(liveState, { run: runId, since: 0, sightings: new Map(), versions: {}, shownAt: {}, urls: {} });
      box.innerHTML = `
        <div class="card mt-4">
          <div class="flex flex-wrap items-center gap-3">
            <p class="text-sm font-semibold">Live view</p>
            <span id="live-status" class="text-xs text-taupe"></span>
            <button id="live-pause" class="btn-ghost ml-auto text-xs">❚❚ Pause analysis</button>
          </div>
          <div id="live-progress" class="mt-3" style="${GRID(170)}"></div>
        </div>
        <div class="card mt-4">
          <p class="text-sm font-semibold">Following your selection</p>
          <p id="live-focus-note" class="text-xs text-taupe"></p>
          <div id="live-focus" class="mt-2" style="display:grid;grid-template-columns:repeat(auto-fit,minmax(320px,1fr));gap:10px"></div>
          <p class="mt-3 text-xs font-semibold">Sightings so far</p>
          <div id="live-targets" class="mt-1 flex gap-2" style="overflow-x:auto;padding-bottom:4px"></div>
        </div>
        <details class="card mt-4"><summary class="cursor-pointer text-sm font-semibold">All cameras (overview, every 15 s)</summary>
          <div id="live-overview" class="mt-2" style="${GRID(200)}"></div></details>`;
      $("live-pause").onclick = async () => {
        const paused = $("live-pause").dataset.paused === "true";
        await jsonPost(`/api/runs/${encodeURIComponent(liveState.run)}/${paused ? "resume" : "pause"}`, {});
        clearTimeout(liveState.timer); liveState.timer = null;
        if (!liveState.busy) tickLive();
      };
    }
    box.classList.remove("hidden");
    if (["running", "queued", "paused"].includes(status) && !liveState.timer && !liveState.busy) tickLive();
  }

  function focusPane(holder, camId, title) {
    let pane = holder.querySelector(`[data-cam="${CSS.escape(camId)}"]`);
    if (!pane) {
      pane = document.createElement("figure");
      pane.dataset.cam = camId;
      pane.className = "text-xs text-taupe";
      pane.innerHTML = `<img alt="" style="width:100%;border-radius:8px;background:#111;aspect-ratio:16/9;object-fit:contain"><figcaption></figcaption>`;
      holder.appendChild(pane);
    }
    pane.querySelector("figcaption").textContent = title;
    return pane.querySelector("img");
  }

  async function tickLive() {
    const runId = liveState.run;
    liveState.timer = null;
    liveState.busy = true;
    let d;
    try { d = await api(`/api/runs/${encodeURIComponent(runId)}/live?since=${liveState.since}`); }
    catch (e) { liveState.busy = false; liveState.timer = setTimeout(tickLive, 3000); return; }
    liveState.busy = false;
    if (runId !== liveState.run) return;
    liveState.since = d.since;
    const cams = d.cameras || {};
    const lv = d.live || {};
    const camOf = (cid) => ({ ...(cams[cid] || {}), offset: cams[cid]?.offset || 0 });
    const paused = d.status === "paused";
    $("live-pause").dataset.paused = paused;
    $("live-pause").textContent = paused ? "▶ Resume analysis" : "❚❚ Pause analysis";
    $("live-pause").classList.toggle("hidden", !["running", "paused"].includes(d.status));
    $("live-status").textContent = paused ? "paused — nothing is being analysed until you resume"
      : d.status === "queued" ? "waiting for the analysis ahead of it…"
      : lv.message && !lv.frames_per_second ? lv.message
      : lv.timeline_speed ? `${lv.timeline_speed.toFixed(2)}× real time · ${d.identified} people & cars identified so far` : "starting…";

    // Progress bars: update widths in place (no re-render, no flicker).
    const marks = lv.watermark_seconds || {}, durs = lv.duration_seconds || {};
    const progress = $("live-progress");
    Object.keys(durs).forEach((cid) => {
      let row = progress.querySelector(`[data-cam="${CSS.escape(cid)}"]`);
      if (!row) {
        row = document.createElement("div");
        row.dataset.cam = cid; row.className = "text-xs";
        row.innerHTML = `<div class="flex justify-between"><span>${esc(cams[cid]?.name || cid)}</span><span class="pct text-taupe"></span></div>
          <div class="mt-1 h-2 overflow-hidden rounded-full bg-line"><div class="bar h-full bg-caramel" style="width:0;transition:width .8s linear"></div></div>`;
        progress.appendChild(row);
      }
      const pct = Math.min(100, (100 * (marks[cid] || 0)) / (durs[cid] || 1));
      row.querySelector(".bar").style.width = pct + "%";
      row.querySelector(".pct").textContent = pct.toFixed(0) + "%";
    });

    // Focus panes: cameras where the selection is visible now (held a few seconds).
    const pictures = d.pictures || {};
    const now = Date.now() / 1000;
    Object.keys(lv.target_cameras || {}).forEach((cid) => { liveState.shownAt[cid] = now; });
    const focus = $("live-focus");
    const keep = Object.keys(liveState.shownAt).filter((cid) => now - liveState.shownAt[cid] <= HOLD_SECONDS && pictures[cid]);
    [...focus.children].forEach((child) => { if (!keep.includes(child.dataset.cam)) child.remove(); });
    keep.forEach((cid) => {
      const seen = (lv.target_last_seen || {})[cid];
      const img = focusPane(focus, cid, `${cams[cid]?.name || cid}${seen != null ? " · " + clock(camOf(cid), seen) : ""}`);
      swapPicture(img, runId, cid, pictures[cid]);
    });
    const hasTargets = (d.targets || []).length > 0;
    if (!hasTargets) {
      $("live-focus-note").textContent = "Nobody was selected before this analysis. Select people in step 2 to follow them live; the overview below shows the cameras.";
    } else if (!keep.length) {
      const last = Object.entries(lv.target_last_seen || {}).sort((a, b) => b[1] - a[1])[0];
      $("live-focus-note").textContent = last ? `Not in view right now. Last seen in ${cams[last[0]]?.name || last[0]} at ${clock(camOf(last[0]), last[1])}.`
        : "Not seen yet — the selected person appears here as soon as the analysis finds them.";
    } else {
      $("live-focus-note").textContent = "Only your selection is boxed.";
    }

    // Sightings strip: append new ones only.
    const strip = $("live-targets");
    d.target_sightings.forEach((s) => {
      if (liveState.sightings.has(s.track_key)) return;
      liveState.sightings.set(s.track_key, s);
      const fig = document.createElement("figure");
      fig.className = "text-center text-xs"; fig.style.cssText = "flex:0 0 96px";
      fig.innerHTML = `<img src="${s.thumb}" alt="" style="height:100px;width:96px;object-fit:contain;background:#f6f1ea;border-radius:6px">
        <figcaption>#${esc(s.global_id)} · ${esc(cams[s.camera]?.name || s.camera)}<br><span class="text-taupe">${esc(clock(camOf(s.camera), s.first))}</span></figcaption>`;
      strip.prepend(fig);
    });
    if (!strip.children.length) strip.innerHTML = hasTargets ? '<p class="text-xs text-taupe">None yet.</p>' : "";
    else strip.querySelector("p")?.remove();

    // Overview: plain pictures every 15 s, only when the section is open.
    const overview = $("live-overview");
    if (overview.closest("details").open) {
      Object.keys(pictures).filter((n) => n.endsWith("_overview")).sort().forEach((name) => {
        const cid = name.slice(0, -"_overview".length);
        swapPicture(focusPane(overview, cid, cams[cid]?.name || cid), runId, name, pictures[name]);
      });
    }

    if (["running", "queued", "paused"].includes(d.status)) liveState.timer = setTimeout(tickLive, paused ? 2000 : 1000);
    else {
      $("live-status").textContent = d.status === "done" ? "finished — open the results for the full case" : d.status || "";
      $("live-pause").classList.add("hidden");
    }
  }

  return { open, openCase, live, showTab, clock, camName: (id) => camName(id), state: st };
})();
window.Investigation = Investigation;
