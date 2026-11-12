/* SmoothPlayer: calm, smooth playback of one person across cameras.
 *
 * - Plays the ORIGINAL recordings with the browser's hardware video decoder
 *   (full frame rate); the server only sends this person's boxes.
 * - Boxes glide: interpolated between the analysed frames (4-10 per second),
 *   eased, and faded in/out when the person appears or leaves.
 * - A "director" turns sightings into chapters: each camera stays on screen at
 *   least a few seconds, cameras showing the person at the same time sit side
 *   by side (up to 4), panes slide in/out smoothly, gaps between cameras are
 *   skipped with a short card instead of dead time.
 * - Live mode plays only chapters the analysis has finished (a queue), at a
 *   steady pace, and waits calmly when it catches up.
 */
(() => {
  const PAD = 1.2;          // seconds shown before/after each sighting
  const MIN_SHOT = 4.0;     // a camera stays at least this long
  const MERGE_GAP = 2.5;    // sightings closer than this in one camera = one visit
  const SCENE_GAP = 2.0;    // visits closer than this across cameras = one chapter
  const CARD_SECONDS = 1.8; // chapter card duration (also hides video seeking)
  const BOX_COLOR = "#D39A6A";

  const esc = (v) => String(v ?? "").replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  function clockText(cam, t) {
    const local = Math.max(0, t - Number(cam?.offset || 0));
    if (cam?.recording_start) {
      const d = new Date(new Date(cam.recording_start).getTime() + local * 1000);
      if (!isNaN(d)) return d.toLocaleTimeString();
    }
    const m = Math.floor(local / 60), s = (local % 60).toFixed(0).padStart(2, "0");
    return `${m}:${s}`;
  }
  const humanGap = (s) => (s >= 90 ? `${Math.round(s / 60)} min` : `${Math.round(s)} s`);

  class SmoothPlayer {
    constructor(root, opts) {
      this.root = root;
      this.run = opts.run;
      this.gid = opts.gid;
      this.cameras = opts.cameras || {};
      this.live = !!opts.live;
      this.speed = opts.speed || 1;
      this.story = opts.story !== false;
      this.onTime = opts.onTime || null;
      this.samples = {};        // camera -> [[t, x1, y1, x2, y2], ...] sorted
      this.watermark = {};      // live: camera -> analysed up to (global seconds)
      this.chapters = [];
      this.t = 0;
      this.playing = false;
      this.card = null;         // {until, text, next}
      this.panes = {};
      this.drawn = {};          // camera -> eased box + alpha
      this._raf = null;
      this._build();
    }

    /* ---------------- data ---------------- */
    addBoxes(rows) {
      // rows: [camera, t, x1, y1, x2, y2, (person id)]; several selected people are supported
      rows.forEach(([cam, t, x1, y1, x2, y2, gid]) => {
        const byPerson = (this.samples[cam] = this.samples[cam] || {});
        (byPerson[gid ?? this.gid] = byPerson[gid ?? this.gid] || []).push([Number(t), x1, y1, x2, y2]);
      });
      Object.values(this.samples).forEach((byPerson) => Object.values(byPerson).forEach((list) => list.sort((a, b) => a[0] - b[0])));
      this._plan();
    }
    setWatermarks(marks) { this.watermark = marks || {}; this._plan(); }

    _plan() {
      // 1. visits per camera
      const visits = [];
      Object.entries(this.samples).forEach(([cam, byPerson]) => Object.values(byPerson).forEach((list) => {
        let cur = null;
        list.forEach(([t]) => {
          if (cur && t - cur.end <= MERGE_GAP) cur.end = t;
          else { cur = { cam, start: t, end: t, n: 0 }; visits.push(cur); }
          cur.n += 1;
        });
      }));
      // 2. padded shots with a minimum length
      const shots = visits.map((v) => {
        const start = Math.max(0, v.start - PAD);
        return { cam: v.cam, start, end: Math.max(v.end + PAD, start + MIN_SHOT), firstSeen: v.start, brief: v.end - v.start < 1.5 };
      }).sort((a, b) => a.start - b.start);
      // 3. chapters = overlapping / nearby shots
      const chapters = [];
      shots.forEach((s) => {
        const last = chapters[chapters.length - 1];
        if (last && s.start <= last.end + SCENE_GAP) { last.end = Math.max(last.end, s.end); last.shots.push(s); }
        else chapters.push({ start: s.start, end: s.end, shots: [s] });
      });
      // brief glimpses don't open a pane when another camera is already showing them
      chapters.forEach((c) => {
        const solid = c.shots.filter((s) => !s.brief);
        if (solid.length) c.shots = c.shots.filter((s) => !s.brief || !solid.some((o) => o.start <= s.end && s.start <= o.end));
        c.cams = [...new Set(c.shots.map((s) => s.cam))];
        // the chapter spans only the shots that are actually shown
        c.start = Math.min(...c.shots.map((s) => s.start));
        c.end = Math.max(...c.shots.map((s) => s.end));
      });
      // live: a chapter is ready once every camera in it is analysed past its end
      chapters.forEach((c) => {
        c.ready = !this.live || c.cams.every((cam) => (this.watermark[cam] ?? -1) >= c.end + 1.0);
      });
      const wasEmpty = !this.chapters.length;
      this.chapters = chapters;
      if (wasEmpty && chapters.length) this.t = chapters[0].start;
      this._renderChapters();
    }

    readyChapters() { return this.chapters.filter((c) => c.ready); }
    chapterAt(t) { return this.chapters.findIndex((c) => t >= c.start - 0.01 && t <= c.end + 0.01); }
    visibleCams(t) {
      const i = this.chapterAt(t);
      if (i < 0) return [];
      const shots = this.chapters[i].shots;
      const now = [...new Set(shots.filter((s) => t >= s.start && t <= s.end).map((s) => s.cam))];
      if (now.length) return now.slice(0, 4);
      // a short gap inside a chapter: keep the nearest camera on screen, never a blank stage
      const nearest = shots.reduce((best, s) => {
        const d = t < s.start ? s.start - t : t - s.end;
        return !best || d < best.d ? { d, cam: s.cam } : best;
      }, null);
      return nearest ? [nearest.cam] : [];
    }

    /* ---------------- DOM ---------------- */
    _build() {
      this.root.innerHTML = `
        <div class="sp-stage" style="position:relative;background:#1B1310;border-radius:12px;overflow:hidden;aspect-ratio:16/9">
          <div class="sp-panes" style="position:absolute;inset:0;display:flex;flex-wrap:wrap;align-content:center;justify-content:center;gap:4px;padding:4px"></div>
          <div class="sp-card" style="position:absolute;inset:0;display:flex;align-items:center;justify-content:center;opacity:0;pointer-events:none;transition:opacity .45s ease;background:rgba(27,19,16,.78)"></div>
          <div class="sp-wait" style="position:absolute;inset:0;display:none;align-items:center;justify-content:center;color:#E4D8CC;font-size:14px;text-align:center;padding:24px"></div>
        </div>
        <div class="sp-chapters" style="display:flex;gap:3px;margin-top:12px;height:10px"></div>
        <div style="display:flex;flex-wrap:wrap;align-items:center;gap:10px;margin-top:12px">
          <button class="btn-primary sp-toggle" data-player-toggle title="Play / pause (space bar)">▶ Play</button>
          <button class="btn-ghost text-xs sp-prev" aria-label="Previous chapter">⏮</button>
          <button class="btn-ghost text-xs sp-next" aria-label="Next chapter">⏭</button>
          <label class="text-xs text-taupe" style="display:flex;align-items:center;gap:6px">Speed
            <select class="input sp-speed" style="width:5rem;min-height:36px"><option value="0.5">0.5×</option><option value="1" selected>1×</option><option value="2">2×</option></select></label>
          <label class="text-xs text-taupe" style="display:flex;align-items:center;gap:6px"><input type="checkbox" class="sp-story accent-caramel" checked> Chapter cards</label>
          <span class="sp-label text-xs text-taupe" style="margin-left:auto"></span>
        </div>`;
      const $$ = (sel) => this.root.querySelector(sel);
      this.el = { panes: $$(".sp-panes"), card: $$(".sp-card"), wait: $$(".sp-wait"), chapters: $$(".sp-chapters"),
                  toggle: $$(".sp-toggle"), label: $$(".sp-label") };
      this.el.toggle.onclick = () => (this.playing ? this.pause() : this.play());
      $$(".sp-prev").onclick = () => this.jump(-1);
      $$(".sp-next").onclick = () => this.jump(1);
      $$(".sp-speed").value = String(this.speed);
      $$(".sp-speed").onchange = (e) => { this.speed = Number(e.target.value); };
      $$(".sp-story").checked = this.story;
      $$(".sp-story").onchange = (e) => { this.story = e.target.checked; };
      this._raf = requestAnimationFrame((ts) => this._frame(ts));
    }

    _renderChapters() {
      const box = this.el.chapters;
      const total = this.chapters.reduce((a, c) => a + (c.end - c.start), 0) || 1;
      box.innerHTML = this.chapters.map((c, i) => `<button title="Chapter ${i + 1} · ${c.cams.map((k) => esc(this.cameras[k]?.name || k)).join(" + ")}"
          data-ch="${i}" style="flex:${Math.max(0.02, (c.end - c.start) / total)} 1 0;border:0;padding:0;border-radius:4px;cursor:pointer;
          background:${c.ready ? "#E7DCCF" : "repeating-linear-gradient(135deg,#EFE7DC 0 4px,#F7F2EB 4px 8px)"};position:relative;overflow:hidden">
          <span data-fill="${i}" style="position:absolute;inset:0 auto 0 0;width:0;background:#A3704C;transition:width .2s linear"></span></button>`).join("");
      box.querySelectorAll("[data-ch]").forEach((b) => b.addEventListener("click", () => {
        const c = this.chapters[Number(b.dataset.ch)];
        if (c?.ready) this.seek(c.start, true);
      }));
    }

    _pane(cam) {
      if (this.panes[cam]) return this.panes[cam];
      const meta = this.cameras[cam] || {};
      const div = document.createElement("div");
      div.style.cssText = "position:relative;flex:0 0 0;max-width:0;opacity:0;transition:flex-basis .7s ease,max-width .7s ease,opacity .6s ease;border-radius:8px;overflow:hidden;background:#000 center/contain no-repeat;aspect-ratio:16/9";
      div.innerHTML = `<video muted playsinline preload="auto" style="width:100%;height:100%;object-fit:contain;display:block"></video>
        <canvas style="position:absolute;inset:0;width:100%;height:100%;pointer-events:none"></canvas>
        <div style="position:absolute;left:8px;bottom:8px;padding:3px 9px;border-radius:7px;background:rgba(27,19,16,.72);color:#F3EDE6;font:500 12px Inter,sans-serif"></div>`;
      const video = div.querySelector("video");
      video.src = `/api/runs/${encodeURIComponent(this.run)}/video/${encodeURIComponent(cam)}`;
      const pane = { div, video, canvas: div.querySelector("canvas"), caption: div.querySelector("div"), meta, fallback: false, img: null };
      video.addEventListener("error", () => this._fallback(pane, cam));
      // Until the video has drawn the right frame (first load, or after a seek),
      // a still of that moment shows instead of black.
      video.style.opacity = "0";
      video.style.transition = "opacity .35s ease";
      video.addEventListener("seeked", () => { video.style.opacity = "1"; });
      video.addEventListener("playing", () => { video.style.opacity = "1"; });
      this.panes[cam] = pane;
      return pane;
    }

    _fallback(pane, cam) {
      // The browser cannot play this file's format: use server-decoded frames.
      if (pane.fallback) return;
      pane.fallback = true;
      const img = document.createElement("img");
      img.style.cssText = "width:100%;height:100%;object-fit:contain;display:block";
      pane.video.replaceWith(img);
      pane.img = img;
      pane.lastFrame = -1;
      pane.cam = cam;
    }

    _layout(cams) {
      const n = cams.length;
      const basis = n <= 1 ? "100%" : n === 2 ? "calc(50% - 2px)" : "calc(50% - 2px)";
      Object.entries(this.panes).forEach(([cam, p]) => {
        const on = cams.includes(cam);
        if (on && !p.div.isConnected) this.el.panes.appendChild(p.div);
        p.div.style.flexBasis = on ? basis : "0px";
        p.div.style.maxWidth = on ? basis : "0px";
        p.div.style.opacity = on ? "1" : "0";
        if (!on && !p.video.paused) p.video.pause();
      });
      cams.forEach((cam) => {
        const p = this._pane(cam);
        if (!p.div.isConnected) { this.el.panes.appendChild(p.div); requestAnimationFrame(() => this._layout(cams)); }
      });
    }

    /* ---------------- playback ---------------- */
    play() {
      if (!this.readyChapters().length) return this._waiting();
      this.playing = true;
      this.el.toggle.textContent = "❚❚ Pause";
      this.el.toggle.className = "btn-ghost sp-toggle";
      if (this.chapterAt(this.t) < 0) this.seek(this.readyChapters()[0].start, true);
    }
    pause() {
      this.playing = false;
      this.el.toggle.textContent = "▶ Play";
      this.el.toggle.className = "btn-primary sp-toggle";
      Object.values(this.panes).forEach((p) => p.video && !p.video.paused && p.video.pause());
    }
    destroy() { this.pause(); cancelAnimationFrame(this._raf); Object.values(this.panes).forEach((p) => { if (p.video) { p.video.removeAttribute("src"); p.video.load(); } }); }

    seek(t, withCard = false) {
      const i = this.chapters.findIndex((c) => t <= c.end);
      if (i < 0) return;
      this.t = Math.max(t, this.chapters[i].start);
      if (withCard) this._showCard(i, null);
      this._syncVideos(true);
    }
    jump(dir) {
      const i = Math.max(0, this.chapterAt(this.t));
      const next = this.chapters[Math.min(this.chapters.length - 1, Math.max(0, i + dir))];
      if (next && next.ready) this.seek(next.start, true);
    }

    _showCard(i, prev) {
      if (!this.story && prev !== null) return;
      const c = this.chapters[i];
      const names = c.cams.map((k) => esc(this.cameras[k]?.name || k));
      const gap = prev ? c.start + PAD - prev.end : null;
      const from = prev ? esc(this.cameras[prev.cams[prev.cams.length - 1]]?.name || "") : "";
      this.el.card.innerHTML = `<div style="text-align:center;color:#F3EDE6;font-family:Inter,sans-serif">
          <div style="font:600 11px Inter,sans-serif;letter-spacing:.12em;text-transform:uppercase;color:#D9C7B5">Chapter ${i + 1} of ${this.chapters.length}</div>
          <div style="margin-top:8px;font:600 26px Fraunces,Georgia,serif">${names.join(" + ")}</div>
          <div style="margin-top:6px;font:500 14px Inconsolata,monospace;color:#D9C7B5">${esc(clockText(this.cameras[c.cams[0]], c.start + PAD))}</div>
          ${prev ? `<div style="margin-top:14px;display:inline-flex;align-items:center;gap:10px;padding:6px 14px;border-radius:999px;background:rgba(163,112,76,.25);font-size:13px">
            ${from} <span style="opacity:.7">→</span> ${names[0]} <span style="opacity:.7">· off camera ${humanGap(Math.max(0, gap))}</span></div>` : ""}
        </div>`;
      this.card = { until: performance.now() + CARD_SECONDS * 1000 };
      this.el.card.style.opacity = "1";
    }

    _waiting() {
      this.el.wait.style.display = "flex";
      this.el.wait.innerHTML = this.live
        ? `<div><div style="font:600 18px Fraunces,Georgia,serif;color:#F3EDE6">Waiting for the next sighting</div>
           <div style="margin-top:6px">The analysis is still working; finished chapters play here, smoothly, as they are ready.</div></div>`
        : `<div>No sightings to play.</div>`;
    }

    _syncVideos(force) {
      const cams = this.visibleCams(this.t);
      this._layout(cams);
      cams.forEach((cam) => {
        const p = this._pane(cam);
        const local = Math.max(0, this.t - Number(p.meta.offset || 0));
        if (p.fallback) return;
        const v = p.video;
        if (force || Math.abs(v.currentTime - local) > 0.35) {
          if (force || v.readyState < 2) {
            p.div.style.backgroundImage = `url("/api/runs/${encodeURIComponent(this.run)}/frame/${encodeURIComponent(cam)}?t=${local.toFixed(2)}&w=640")`;
          }
          try { v.currentTime = local; } catch (e) { /* metadata not loaded yet */ }
        }
        v.playbackRate = this.speed;
        const shouldPlay = this.playing && !this.card;
        if (shouldPlay && v.paused) v.play().catch(() => {});
        if (!shouldPlay && !v.paused) v.pause();
      });
      return cams;
    }

    _frame(ts) {
      const dt = this._last ? Math.min(0.1, (ts - this._last) / 1000) : 0;
      this._last = ts;
      if (this.card && performance.now() > this.card.until) { this.card = null; this.el.card.style.opacity = "0"; }
      const ready = this.readyChapters();
      if (this.playing && !this.card) {
        this.el.wait.style.display = "none";
        let i = this.chapterAt(this.t);
        this.t += dt * this.speed;
        if (i >= 0 && this.t > this.chapters[i].end) {
          const next = this.chapters.findIndex((c, k) => k > i && c.ready);
          if (next < 0) {
            this.t = this.chapters[i].end;
            if (this.live && this.chapters.length > ready.length) this._waiting();
            else this.pause();
          } else {
            this.t = this.chapters[next].start;
            this._showCard(next, this.chapters[i]);
            this._syncVideos(true);
          }
        }
      } else if (this.playing && this.live && !ready.length) this._waiting();
      const cams = this._syncVideos(false);
      this._drawBoxes(cams, dt);
      this._updateChrome(cams);
      this._raf = requestAnimationFrame((t2) => this._frame(t2));
    }

    _boxAt(cam, gid, t) {
      const list = (this.samples[cam] || {})[gid] || [];
      let lo = 0, hi = list.length;
      while (lo < hi) { const mid = (lo + hi) >> 1; if (list[mid][0] < t) lo = mid + 1; else hi = mid; }
      const a = list[lo - 1], b = list[lo];
      if (a && b && b[0] - a[0] <= 1.2) {
        const w = (t - a[0]) / Math.max(1e-6, b[0] - a[0]);
        const s = w * w * (3 - 2 * w);  // smoothstep: no visible jerks at samples
        return [1, 2, 3, 4].map((k) => a[k] + (b[k] - a[k]) * s);
      }
      const near = [a, b].filter(Boolean).sort((p, q) => Math.abs(p[0] - t) - Math.abs(q[0] - t))[0];
      return near && Math.abs(near[0] - t) <= 0.45 ? near.slice(1) : null;
    }

    _drawBoxes(cams, dt) {
      cams.forEach((cam) => {
        const p = this.panes[cam];
        if (!p) return;
        if (p.fallback && p.img) {
          const local = Math.max(0, this.t - Number(p.meta.offset || 0));
          const frame = Math.round(local * 5);
          if (frame !== p.lastFrame && (!p.loading)) {
            p.lastFrame = frame; p.loading = true;
            p.img.onload = p.img.onerror = () => { p.loading = false; };
            p.img.src = `/api/runs/${encodeURIComponent(this.run)}/frame/${encodeURIComponent(cam)}?t=${(frame / 5).toFixed(2)}&w=960`;
          }
        }
        const canvas = p.canvas, rect = canvas.getBoundingClientRect();
        const dpr = window.devicePixelRatio || 1;
        if (canvas.width !== Math.round(rect.width * dpr)) { canvas.width = Math.round(rect.width * dpr); canvas.height = Math.round(rect.height * dpr); }
        const ctx = canvas.getContext("2d");
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        const W = Number(p.meta.width) || 1920, H = Number(p.meta.height) || 1080;
        const scale = Math.min(canvas.width / W, canvas.height / H);
        const ox = (canvas.width - W * scale) / 2, oy = (canvas.height - H * scale) / 2;
        Object.keys(this.samples[cam] || {}).forEach((gid) => {
        const target = this._boxAt(cam, gid, this.t);
        const key = cam + "|" + gid;
        const d = this.drawn[key] || (this.drawn[key] = { box: null, alpha: 0 });
        const k = 1 - Math.exp(-(dt || 0.016) / 0.09);   // gentle easing (~90 ms)
        if (target) d.box = d.box ? d.box.map((v, i) => v + (target[i] - v) * k) : target.slice();
        d.alpha += ((target ? 1 : 0) - d.alpha) * (1 - Math.exp(-(dt || 0.016) / 0.15));
        if (!d.box || d.alpha < 0.02) return;  // (inside the per-person loop)
        const [x1, y1, x2, y2] = d.box.map((v, i) => (i % 2 === 0 ? ox + v * scale : oy + v * scale));
        ctx.globalAlpha = d.alpha;
        ctx.lineWidth = Math.max(2, 3 * dpr);
        ctx.strokeStyle = BOX_COLOR;
        const r = 6 * dpr;
        ctx.beginPath();
        ctx.roundRect ? ctx.roundRect(x1, y1, x2 - x1, y2 - y1, r) : ctx.rect(x1, y1, x2 - x1, y2 - y1);
        ctx.stroke();
        const label = `#${gid}`;
        ctx.font = `600 ${12 * dpr}px Inter, sans-serif`;
        const w = ctx.measureText(label).width + 12 * dpr;
        ctx.fillStyle = BOX_COLOR;
        ctx.beginPath();
        ctx.roundRect ? ctx.roundRect(x1, y1 - 20 * dpr, w, 18 * dpr, 4 * dpr) : ctx.rect(x1, y1 - 20 * dpr, w, 18 * dpr);
        ctx.fill();
        ctx.fillStyle = "#2D1E17";
        ctx.fillText(label, x1 + 6 * dpr, y1 - 7 * dpr);
        ctx.globalAlpha = 1;
        });
      });
    }

    _updateChrome(cams) {
      cams.forEach((cam) => {
        const p = this.panes[cam];
        if (p) p.caption.textContent = `${p.meta.name || cam} · ${clockText(p.meta, this.t)}`;
      });
      const i = this.chapterAt(this.t);
      this.chapters.forEach((c, k) => {
        const fill = this.el.chapters.querySelector(`[data-fill="${k}"]`);
        if (!fill) return;
        const pct = k < i ? 100 : k > i ? 0 : Math.min(100, (100 * (this.t - c.start)) / Math.max(0.1, c.end - c.start));
        fill.style.width = pct + "%";
      });
      const ready = this.readyChapters().length;
      this.el.label.textContent = this.chapters.length
        ? `Chapter ${Math.max(1, i + 1)} of ${this.chapters.length}${this.live && ready < this.chapters.length ? ` · ${ready} ready` : ""}`
        : "";
      if (this.onTime) this.onTime(this.t, cams);
    }
  }

  window.SmoothPlayer = SmoothPlayer;
})();
