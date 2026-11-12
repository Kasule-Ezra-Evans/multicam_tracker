/* "Label people": build our own Re-ID training set from tracklets.
 *
 * The app proposes who is who in each one-minute window; the person labelling
 * corrects it. Keyboard: M = same person, O = move out (someone else),
 * J = not usable, D = window done, Esc = clear selection.
 */
const Labeling = (() => {
  const st = { dataset: null, window: null, view: null, selected: new Set(), dismissed: new Set(), mode: "windows" };
  const esc = (v) => escapeHtml(v);
  const img = (path) => `/api/label/${encodeURIComponent(st.dataset)}/image?path=${encodeURIComponent(path)}`;
  const BLOCK = { train: "Training", val: "Validation", test: "Test" };
  const mmss = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

  async function open() {
    const box = $("label-root");
    box.innerHTML = '<p class="text-sm text-taupe">Loading…</p>';
    let sets = [];
    try { sets = await api("/api/label/datasets"); } catch (e) { box.innerHTML = `<p class="text-sm text-clay">${esc(e.message)}</p>`; return; }
    if (!sets.length) {
      box.innerHTML = `<div class="card text-sm text-taupe">No tracklets yet. They are cut from your footage with
        <span class="font-mono">python tools/make_tracklets.py</span>.</div>`;
      return;
    }
    if (!st.dataset || !sets.some((s) => s.name === st.dataset)) {
      st.dataset = (sets.find((s) => s.name !== "first_try") || sets[0]).name;
    }
    box.innerHTML = `
      <div class="flex flex-wrap items-end gap-3">
        <label class="w-56"><span class="field-label">Dataset</span>
          <select id="lab-dataset" class="input">${sets.map((s) => `<option value="${esc(s.name)}">${esc(s.name)}</option>`).join("")}</select></label>
        <div class="tabs" role="tablist">
          <button class="tab-btn" data-mode="windows">Label windows</button>
          <button class="tab-btn" data-mode="lookalikes">Lookalike check</button>
        </div>
        <button id="lab-export" class="btn-ghost ml-auto">Export training set</button>
      </div>
      <div id="lab-stats" class="mt-4 flex flex-wrap gap-3"></div>
      <div id="lab-body" class="mt-5"></div>`;
    $("lab-dataset").value = st.dataset;
    $("lab-dataset").onchange = () => { st.dataset = $("lab-dataset").value; st.window = null; render(); };
    box.querySelectorAll("[data-mode]").forEach((b) => b.addEventListener("click", () => { st.mode = b.dataset.mode; render(); }));
    $("lab-export").onclick = exportSet;
    render();
  }

  function setTabs() {
    document.querySelectorAll("#label-root [data-mode]").forEach((b) => {
      b.className = "tab-btn " + (b.dataset.mode === st.mode ? "btn-primary" : "btn-ghost");
    });
  }

  function renderStats(stats) {
    const stat = (label, value, tip) => `<div class="stat tip" data-tip="${esc(tip)}"><p class="stat-label">${label}</p><p class="stat-value">${value}</p></div>`;
    $("lab-stats").innerHTML =
      stat("Windows done", `${stats.windows_done}/${stats.windows_total}`, "One-minute windows you have finished checking. Only finished windows are used.") +
      stat("Training people", stats.train.people, `${stats.train.multi_camera_people} of them seen in 2 or more cameras; ${stats.train.pictures} pictures.`) +
      stat("Validation people", stats.val.people, "Used during training to pick the best version and the thresholds.") +
      stat("Test people", stats.test.people, "Never trained on. Scored once at the end; also the answer key for the app.") +
      stat("Your time", `${stats.minutes_spent} min`, "Time spent editing windows (pauses longer than 5 minutes are not counted).");
  }

  async function render() {
    setTabs();
    if (st.mode === "lookalikes") return renderLookalikes();
    const data = await api(`/api/label/${encodeURIComponent(st.dataset)}/windows`);
    renderStats(data.stats);
    const byBlock = { test: [], val: [], train: [] };
    data.windows.forEach((w) => (byBlock[w.block] || (byBlock[w.block] = [])).push(w));
    const chip = (w) => {
      const done = w.status === "done";
      const cls = !w.ready ? "border-line bg-sand text-taupe cursor-not-allowed" : done ? "border-sage/30 bg-sage-soft text-sage" :
        w.window === st.window ? "border-caramel bg-white text-espresso shadow-ring" : "border-line bg-white text-espresso hover:border-line-strong";
      return `<button class="rounded-xl border px-3 py-2 text-left text-sm ${cls}" data-window="${esc(w.window)}" ${w.ready ? "" : "disabled"}>
        <span class="font-semibold">${esc(w.window)}</span>
        <span class="block text-xs ${done ? "" : "text-taupe"}">${!w.ready ? "being prepared…" : done ? `done · ${w.people} people` : `${w.tracklets} pieces`}${w.start != null ? " · " + mmss(w.start) : ""}</span></button>`;
    };
    $("lab-body").innerHTML = `
      <div class="card">
        ${["test", "val", "train"].map((b) => byBlock[b] && byBlock[b].length ? `
          <div class="mb-3 flex flex-wrap items-center gap-2">
            <span class="w-24 text-xs font-semibold uppercase tracking-wide text-taupe">${BLOCK[b]}</span>
            ${byBlock[b].map(chip).join("")}
          </div>` : "").join("")}
        <p class="text-xs text-taupe">Start with the Test windows: they are also the answer key for scoring the app.</p>
      </div>
      <div id="lab-window" class="mt-5"></div>`;
    $("lab-body").querySelectorAll("[data-window]").forEach((b) => b.addEventListener("click", () => openWindow(b.dataset.window)));
    if (st.window) openWindow(st.window, true);
  }

  async function openWindow(window, keepScroll) {
    st.window = window;
    st.selected.clear();
    const box = $("lab-window");
    if (!box) return;
    box.innerHTML = '<p class="text-sm text-taupe">Preparing this window (the first time takes a little while)…</p>';
    try { st.view = await api(`/api/label/${encodeURIComponent(st.dataset)}/window/${encodeURIComponent(window)}`); }
    catch (e) { box.innerHTML = `<p class="text-sm text-clay">${esc(e.message)}</p>`; return; }
    document.querySelectorAll("#lab-body [data-window]").forEach((b) => b.classList.toggle("shadow-ring", b.dataset.window === window));
    drawWindow();
    if (!keepScroll) box.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function tile(t) {
    const on = st.selected.has(t.tracklet);
    return `<button class="flex w-[76px] shrink-0 flex-col items-center gap-0.5 rounded-lg border p-1 text-[10px] transition
        ${on ? "border-caramel bg-caramel-soft ring-2 ring-caramel/40" : "border-line bg-white hover:border-line-strong"}"
        data-t="${esc(t.tracklet)}" title="${esc(t.camera)} · ${mmss(t.start)}–${mmss(t.end)} · ${t.crops} pictures">
      <img src="${img(t.thumb)}" alt="" loading="lazy" class="h-[104px] w-[64px] rounded bg-sand object-contain">
      <span class="font-semibold text-espresso">${esc(t.camera)}</span>
      <span class="font-mono text-taupe">${mmss(t.start)}</span></button>`;
  }

  function drawWindow() {
    const v = st.view;
    const people = v.people.filter((p) => !p.junk);
    const junk = v.people.find((p) => p.junk);
    const done = v.status === "done";
    const suggestions = v.suggestions.filter((s) => !st.dismissed.has(s.a + "|" + s.b));
    const byId = Object.fromEntries(v.people.map((p) => [p.person, p]));
    $("lab-window").innerHTML = `
      <div class="sticky top-0 z-20 -mx-1 mb-3 flex flex-wrap items-center gap-2 rounded-xl border border-line bg-cream/95 px-3 py-2 backdrop-blur">
        <span class="font-display text-lg">${esc(v.window)}</span>
        <span class="badge-off">${BLOCK[v.block] || v.block}</span>
        <span class="text-xs text-taupe">${people.length} people · <b id="lab-count">${st.selected.size}</b> selected</span>
        <span class="ml-auto"></span>
        <button class="btn-primary text-xs" data-act="merge" title="M">Same person</button>
        <button class="btn-ghost text-xs" data-act="split" title="O">Move out (someone else)</button>
        <button class="btn-ghost text-xs" data-act="junk" title="J">Not usable</button>
        <button class="btn-ghost text-xs" data-act="clear" title="Esc">Clear</button>
        <button class="${done ? "btn-ghost" : "btn-dark"} text-xs" data-act="done" title="D">${done ? "Reopen window" : "Window done ✓"}</button>
      </div>
      <details class="card-flat mb-4 text-sm" ${localStorage.getItem("lab-help-seen") ? "" : "open"}>
        <summary class="cursor-pointer font-semibold">How to label (2 minutes to read)</summary>
        <ol class="mt-2 list-decimal space-y-1 pl-5 text-taupe">
          <li>Each card is <b>one person</b> as the app guessed. Each picture is a short piece of their walk in one camera.</li>
          <li>If a card mixes two people: click the wrong pictures and press <b>Move out</b> (O).</li>
          <li>If two cards are the same person: click a picture in each (or the card titles) and press <b>Same person</b> (M). The "Maybe the same person" list helps.</li>
          <li>Pictures of half a person, two people, or not a person: <b>Not usable</b> (J).</li>
          <li>Use clothes, bags, hair and build, not faces. If you cannot tell, leave them apart: a missed link is harmless, a wrong one teaches the model a mistake.</li>
          <li>When every card is right, press <b>Window done</b> (D).</li>
        </ol>
      </details>
      ${suggestions.length ? `<div class="card mb-4">
        <p class="text-sm font-semibold">Maybe the same person <span class="font-normal text-taupe">· closest pairs first</span></p>
        <div class="mt-2 flex gap-3 overflow-x-auto pb-1">${suggestions.slice(0, 6).map((s) => {
          const a = byId[s.a], b = byId[s.b];
          if (!a || !b) return "";
          const mini = (p) => p.tracklets.slice(0, 2).map((t) => `<img src="${img(t.thumb)}" alt="" class="h-20 w-12 rounded bg-sand object-contain" title="${esc(t.camera)}">`).join("");
          return `<div class="flex shrink-0 items-center gap-2 rounded-xl border border-line bg-cream p-2">
            ${mini(a)}<span class="text-taupe">⇄</span>${mini(b)}
            <div class="flex flex-col gap-1">
              <button class="btn-primary text-xs" data-same="${esc(s.a)}|${esc(s.b)}">Same</button>
              <button class="btn-ghost text-xs" data-notsame="${esc(s.a)}|${esc(s.b)}">No</button></div></div>`;
        }).join("")}</div></div>` : ""}
      <div class="grid gap-3" style="grid-template-columns:repeat(auto-fill,minmax(250px,1fr))">
        ${people.map((p) => `
          <div class="card p-3 ${p.tracklets.every((t) => st.selected.has(t.tracklet)) ? "ring-2 ring-caramel/40" : ""}">
            <button class="mb-2 flex w-full items-center gap-2 text-left" data-person="${esc(p.person)}" title="Select the whole card">
              <span class="font-mono text-xs text-taupe">${esc(p.person.split("_p")[1] || p.person)}</span>
              <span class="text-xs ${p.cameras.length > 1 ? "font-semibold text-sage" : "text-taupe"}">${p.cameras.length} camera${p.cameras.length > 1 ? "s" : ""}</span>
            </button>
            <div class="flex flex-wrap gap-1.5">${p.tracklets.map(tile).join("")}</div>
          </div>`).join("")}
      </div>
      ${junk ? `<details class="mt-4"><summary class="cursor-pointer text-sm text-taupe">Not usable (${junk.tracklets.length})</summary>
        <div class="mt-2 flex flex-wrap gap-1.5">${junk.tracklets.map(tile).join("")}</div>
        <p class="mt-1 text-xs text-taupe">To bring one back, select it and press Move out.</p></details>` : ""}`;
    const root = $("lab-window");
    root.querySelectorAll("[data-t]").forEach((b) => b.addEventListener("click", () => toggle([b.dataset.t])));
    root.querySelectorAll("[data-person]").forEach((b) => b.addEventListener("click", () => {
      const p = byId[b.dataset.person];
      const all = p.tracklets.every((t) => st.selected.has(t.tracklet));
      p.tracklets.forEach((t) => (all ? st.selected.delete(t.tracklet) : st.selected.add(t.tracklet)));
      drawWindow();
    }));
    root.querySelectorAll("[data-act]").forEach((b) => b.addEventListener("click", () => act(b.dataset.act)));
    root.querySelectorAll("[data-same]").forEach((b) => b.addEventListener("click", () => {
      const [a, c] = b.dataset.same.split("|");
      act("merge", { persons: [a, c] });
    }));
    root.querySelectorAll("[data-notsame]").forEach((b) => b.addEventListener("click", () => { st.dismissed.add(b.dataset.notsame); drawWindow(); }));
    root.querySelector("details")?.addEventListener("toggle", () => { try { localStorage.setItem("lab-help-seen", "1"); } catch (e) { /* ignore */ } });
  }

  function toggle(names) {
    names.forEach((n) => (st.selected.has(n) ? st.selected.delete(n) : st.selected.add(n)));
    drawWindow();
  }

  async function act(what, extra) {
    const base = `/api/label/${encodeURIComponent(st.dataset)}/window/${encodeURIComponent(st.window)}`;
    const tracklets = [...st.selected];
    try {
      if (what === "clear") { st.selected.clear(); drawWindow(); return; }
      if (what === "done") {
        const status = st.view.status === "done" ? "todo" : "done";
        await jsonPost(base + "/status", { status });
        toast(status === "done" ? "Window saved as done" : "Window reopened");
        st.view.status = status;
        render();
        return;
      }
      if (what === "merge") {
        if (!extra && tracklets.length < 2) { toast("Select pictures from two cards first", "error"); return; }
        try { await jsonPost(base + "/merge", extra || { tracklets }); }
        catch (e) {
          if (!/same moment/.test(e.message) || !confirm(e.message + ".\n\nMerge anyway?")) throw e;
          await jsonPost(base + "/merge", Object.assign(extra || { tracklets }, { force: true }));
        }
      } else if (what === "split" || what === "junk") {
        if (!tracklets.length) { toast("Select the pictures first", "error"); return; }
        await jsonPost(base + "/" + what, { tracklets });
      }
      st.selected.clear();
      await openWindow(st.window, true);
    } catch (e) { toast(e.message, "error"); }
  }

  async function renderLookalikes() {
    const body = $("lab-body");
    body.innerHTML = '<p class="text-sm text-taupe">Comparing people across windows…</p>';
    const [data, windows] = await Promise.all([api(`/api/label/${encodeURIComponent(st.dataset)}/lookalikes`),
      api(`/api/label/${encodeURIComponent(st.dataset)}/windows`)]);
    renderStats(windows.stats);
    const strip = (ts) => ts.map((t) => `<img src="${img(t.thumb)}" alt="" class="h-24 w-14 rounded bg-sand object-contain" title="${esc(t.camera)}">`).join("");
    body.innerHTML = `
      <div class="card-flat mb-4 text-sm text-taupe">
        People from <b>different windows</b> who look alike. Decide if they are the same person.
        <b>Same block</b>: "same" joins them, so the model is never told one person is two.
        <b>Leak check</b> (e.g. training vs test): "same" removes them from the later set, so the test only has people the model never saw.
        ${data.decided} decided so far.</div>
      ${data.pairs.length ? data.pairs.map((p) => `
        <div class="card mb-3 flex flex-wrap items-center gap-3">
          <span class="${p.kind === "leak check" ? "badge-warn" : "badge-off"}">${p.kind}: ${BLOCK[p.a_block]} / ${BLOCK[p.b_block]}</span>
          <div class="flex gap-1">${strip(p.a_tracklets)}</div><span class="text-taupe">⇄</span><div class="flex gap-1">${strip(p.b_tracklets)}</div>
          <div class="ml-auto flex gap-2">
            <button class="btn-primary text-xs" data-pair="${esc(p.a)}|${esc(p.b)}|same">Same person</button>
            <button class="btn-ghost text-xs" data-pair="${esc(p.a)}|${esc(p.b)}|different">Different</button></div>
        </div>`).join("") : '<p class="text-sm text-taupe">Nothing to check: no look-alike pairs between finished windows.</p>'}`;
    body.querySelectorAll("[data-pair]").forEach((b) => b.addEventListener("click", async () => {
      const [a, c, verdict] = b.dataset.pair.split("|");
      try { await jsonPost(`/api/label/${encodeURIComponent(st.dataset)}/pair`, { a, b: c, verdict }); renderLookalikes(); }
      catch (e) { toast(e.message, "error"); }
    }));
  }

  async function exportSet() {
    const button = $("lab-export");
    button.disabled = true;
    button.textContent = "Exporting…";
    try {
      const r = await jsonPost(`/api/label/${encodeURIComponent(st.dataset)}/export`, {});
      const s = r.splits;
      toast(`Exported: ${s.train.people} training, ${s.val.people} validation, ${s.test.people} test people`);
    } catch (e) { toast(e.message, "error"); }
    button.disabled = false;
    button.textContent = "Export training set";
  }

  document.addEventListener("keydown", (event) => {
    if ($("panel-label")?.classList.contains("hidden") || st.mode !== "windows" || !st.view) return;
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
    const key = event.key.toLowerCase();
    const map = { m: "merge", o: "split", j: "junk", d: "done", escape: "clear" };
    if (key === "d" && st.view.status === "done") return;  // D only finishes; reopening is a deliberate click
    if (map[key]) { event.preventDefault(); act(map[key]); }
  });

  function preset(dataset, window) { st.dataset = dataset; st.window = window || null; st.mode = "windows"; }

  return { open, preset };
})();
