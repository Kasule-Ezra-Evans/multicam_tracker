/* "Label people": build our own Re-ID training set from tracklets.
 *
 * Default: one task (a window) and one question at a time: "are these the
 * same person?" Keys: Y same, N different, U can't tell, J not usable, Z undo.
 * The card editor (advanced) and the lookalike check are under "Other tools".
 */
const Labeling = (() => {
  const st = { dataset: null, window: null, view: null, selected: new Set(), dismissed: new Set(), mode: "guided", question: null, busy: false };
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
      st.dataset = sets[0].name;  // the server lists the current (planned, newest) dataset first
    }
    box.innerHTML = `
      <div id="lab-stats" class="flex flex-wrap gap-3"></div>
      <div id="lab-body" class="mt-5"></div>
      <details class="mt-10 text-sm" id="lab-tools">
        <summary class="cursor-pointer text-taupe">Other tools (not needed for your current task)</summary>
        <div class="mt-3 flex flex-wrap items-end gap-3">
          <label class="w-56"><span class="field-label">Dataset</span>
            <select id="lab-dataset" class="input">${sets.map((s) => `<option value="${esc(s.name)}">${esc(s.name)}</option>`).join("")}</select></label>
          <div class="tabs" role="tablist">
            <button class="tab-btn" data-mode="guided">Questions</button>
            <button class="tab-btn" data-mode="windows">All cards (advanced)</button>
            <button class="tab-btn" data-mode="lookalikes">Lookalike check</button>
          </div>
          <button id="lab-export" class="btn-ghost ml-auto">Export training set</button>
        </div>
      </details>`;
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
    if (st.mode === "guided") return;
    $("lab-stats").innerHTML =
      stat("Windows done", `${stats.windows_done}/${stats.windows_total}`, "One-minute windows you have finished checking. Only finished windows are used.") +
      stat("Training people", stats.train.people, `${stats.train.multi_camera_people} of them seen in 2 or more cameras; ${stats.train.pictures} pictures.`) +
      stat("Validation people", stats.val.people, "Used during training to pick the best version and the thresholds.") +
      stat("Test people", stats.test.people, "Never trained on. Scored once at the end; also the answer key for the app.") +
      stat("Your time", `${stats.minutes_spent} min`, "Time spent editing windows (pauses longer than 5 minutes are not counted).");
  }

  // ---------------------------------------------------------------- guided
  const base = () => `/api/label/${encodeURIComponent(st.dataset)}`;

  function renderProgress(windows) {
    const part = (block) => {
      const ws = windows.filter((w) => w.block === block);
      const done = ws.filter((w) => w.status === "done").length;
      return `<span class="${done === ws.length && ws.length ? "text-sage" : ""}">${BLOCK[block]} <b class="font-mono">${done}/${ws.length}</b></span>`;
    };
    $("lab-stats").innerHTML = `<p class="text-sm text-taupe">Windows checked: ${part("test")} · ${part("val")} · ${part("train")}</p>`;
  }

  async function renderGuided() {
    const body = $("lab-body");
    body.innerHTML = '<p class="text-sm text-taupe">Loading your next task…</p>';
    const info = await api(`${base()}/next-window`);
    renderProgress(info.windows);
    const open = info.windows.find((w) => w.window === st.window && w.status !== "done" && w.ready);
    st.window = open ? st.window : info.window;
    if (!st.window) {
      if (info.windows.some((w) => !w.ready && w.status !== "done")) {
        body.innerHTML = `<div class="card"><p class="eyebrow">Your task now</p>
          <h3 class="mt-1 font-display text-xl">Nothing to do yet</h3>
          <p class="mt-2 text-sm text-taupe">The next windows are still being prepared from the footage. Come back later.</p></div>`;
        return;
      }
      const joins = await api(`${base()}/joins/next`);
      if (!joins.done) return drawPairTask("joins", joins);
      const look = await api(`${base()}/lookalikes/next`);
      if (!look.done) return drawPairTask("lookalikes", look);
      st.question = null;
      body.innerHTML = `<div class="card"><p class="eyebrow">Your task now</p>
        <h3 class="mt-1 font-display text-xl">Labelling is complete ✓</h3>
        <p class="mt-2 text-sm text-taupe">Every window, every join and every lookalike pair has been decided.
          Tell the assistant; it exports the training set and scores the app against your answer key.</p></div>`;
      return;
    }
    const q = await api(`${base()}/window/${encodeURIComponent(st.window)}/question`);
    drawQuestion(info.windows, q);
  }

  function side(label, data) {
    return `<div class="min-w-0 flex-1 rounded-xl bg-cream p-3">
      <p class="text-xs font-semibold uppercase tracking-wide text-taupe">${label}</p>
      <div class="mt-2 flex flex-wrap gap-2">${data.pictures.map((pic) => `
        <figure class="text-center"><img src="${img(pic.path)}" alt="" class="h-48 w-24 rounded-lg bg-sand object-contain">
        <figcaption class="mt-0.5 text-[11px] text-taupe">${esc(pic.camera)}</figcaption></figure>`).join("")}</div>
      <p class="mt-1 text-xs text-taupe">${data.cameras.length} camera${data.cameras.length > 1 ? "s" : ""} · ${mmss(data.from)}–${mmss(data.to)}</p>
    </div>`;
  }

  function drawQuestion(windows, q) {
    const body = $("lab-body");
    const w = windows.find((x) => x.window === st.window) || { window: st.window, block: "" };
    const testIndex = windows.filter((x) => x.block === w.block).findIndex((x) => x.window === w.window) + 1;
    const total = windows.filter((x) => x.block === w.block).length;
    const header = `<p class="eyebrow">Your task now</p>
      <h3 class="mt-1 font-display text-xl">Check window ${esc(w.window)} <span class="text-base font-normal text-taupe">· ${BLOCK[w.block] || ""} window ${testIndex} of ${total}</span></h3>`;
    if (q.done) {
      st.question = null;
      body.innerHTML = `<div class="card">${header}
        <p class="mt-3 text-lg">✓ Finished. You answered ${q.answered} questions; this window has ${q.people} people.</p>
        <div class="mt-4 flex gap-2"><button class="btn-primary" id="lab-next">Start the next task →</button>
        <button class="btn-ghost" id="lab-undo">↶ Undo my last answer</button></div></div>`;
      $("lab-next").onclick = () => { st.window = null; renderGuided(); };
      $("lab-undo").onclick = () => send("undo");
      return;
    }
    st.question = q.question;
    const done = q.answered, left = q.remaining;
    const pct = Math.round(100 * done / Math.max(1, done + left));
    const member = q.question.kind === "member";
    body.innerHTML = `<div class="card">${header}
      <p class="mt-1 text-sm text-taupe">Answer one question at a time. When the questions run out, this window is finished.</p>
      <div class="mt-3 h-2 overflow-hidden rounded-full bg-sand"><div class="h-full rounded-full bg-caramel" style="width:${pct}%"></div></div>
      <p class="mt-1 text-xs text-taupe">${done} answered · about ${left} left</p>
    </div>
    <div class="card mt-4">
      <p class="font-display text-2xl">${esc(q.question.prompt)}</p>
      <p class="mt-1 text-sm text-taupe">Look at clothes, bags, hair, shoes and build. Ignore the camera angle and the light.</p>
      <div class="mt-4 flex flex-wrap gap-4">${side(member ? "Left: the group so far" : "Left", q.question.left)}
        ${side(member ? "Right: one more piece" : "Right", q.question.right)}</div>
      <div class="mt-5 flex flex-wrap items-center gap-2">
        <button class="btn-primary min-w-[170px]" data-answer="same">Same person <kbd class="ml-1 opacity-70">Y</kbd></button>
        <button class="btn-ghost min-w-[170px]" data-answer="different">Different people <kbd class="ml-1 opacity-70">N</kbd></button>
        <button class="btn-ghost" data-answer="unsure">Can't tell <kbd class="ml-1 opacity-70">U</kbd></button>
        ${member ? `<button class="btn-ghost text-xs" data-answer="unusable" title="Half a person, two people in one picture, or not a person">Right picture is unusable <kbd class="ml-1 opacity-70">J</kbd></button>` : ""}
        <button class="ml-auto text-sm text-taupe hover:text-espresso" id="lab-undo" ${done ? "" : "disabled"}>↶ Undo <kbd class="opacity-70">Z</kbd></button>
      </div>
      <p class="mt-3 text-xs text-taupe">Not sure? Choose <b>Can't tell</b>: it keeps them apart, which is always safe.</p>
    </div>`;
    body.querySelectorAll("[data-answer]").forEach((b) => b.addEventListener("click", () => send("answer", b.dataset.answer)));
    $("lab-undo").onclick = () => send("undo");
  }

  // Task 2 (second look at joins) and task 3 (lookalikes): same one-question layout.
  const PAIR_TASKS = {
    joins: {
      number: 2, title: "Second look at your joins",
      why: "Each of these was joined as one person. A wrong join teaches the model a mistake, so look again, slowly: trousers, shoes, bags, hair.",
      prompt: "Second look: are these two the same person?",
    },
    lookalikes: {
      number: 3, title: "Lookalike check between windows",
      why: "These people come from different minutes and look alike. If they are one person, the app joins them (same set) or removes them from the test (training vs test), so the test only has people the model never saw.",
      prompt: "Are these two the same person?",
    },
  };

  function drawPairTask(kind, data) {
    const task = PAIR_TASKS[kind];
    st.question = { pairTask: kind, data };
    const done = data.answered, left = data.remaining;
    const pct = Math.round(100 * done / Math.max(1, done + left));
    const from = kind === "joins" ? `${BLOCK[data.block] || ""} window ${esc(data.window)}`
      : data.kind === "re-check"
        ? `<b>Re-check:</b> your earlier answers about these two disagree with your other answers (e.g. A = B, B = C but A ≠ C) · ${BLOCK[data.a_block]} vs ${BLOCK[data.b_block]}`
        : `${BLOCK[data.a_block]} vs ${BLOCK[data.b_block]}`;
    $("lab-body").innerHTML = `<div class="card"><p class="eyebrow">Your task now · task ${task.number} of 3</p>
      <h3 class="mt-1 font-display text-xl">${task.title}</h3>
      <p class="mt-1 text-sm text-taupe">${task.why}</p>
      <div class="mt-3 h-2 overflow-hidden rounded-full bg-sand"><div class="h-full rounded-full bg-caramel" style="width:${pct}%"></div></div>
      <p class="mt-1 text-xs text-taupe">${done} done · ${left} left</p></div>
    <div class="card mt-4">
      <p class="font-display text-2xl">${task.prompt}</p>
      <p class="mt-1 text-sm text-taupe">${from} · take about 10 seconds; when in doubt choose Can't tell.</p>
      <div class="mt-4 flex flex-wrap gap-4">${side("Left", data.left)}${side("Right", data.right)}</div>
      <div class="mt-5 flex flex-wrap items-center gap-2">
        <button class="btn-primary min-w-[170px]" data-answer="same">Same person <kbd class="ml-1 opacity-70">Y</kbd></button>
        <button class="btn-ghost min-w-[170px]" data-answer="different">Different people <kbd class="ml-1 opacity-70">N</kbd></button>
        <button class="btn-ghost" data-answer="unsure">Can't tell <kbd class="ml-1 opacity-70">U</kbd></button>
      </div></div>`;
    $("lab-body").querySelectorAll("[data-answer]").forEach((b) => b.addEventListener("click", () => sendPair(b.dataset.answer)));
  }

  async function sendPair(answer) {
    if (st.busy || !st.question?.pairTask) return;
    st.busy = true;
    const { pairTask, data } = st.question;
    try {
      const next = pairTask === "joins"
        ? await jsonPost(`${base()}/joins/answer`, { window: data.window, index: data.index, answer })
        : await jsonPost(`${base()}/lookalikes/answer`, { a: data.a, b: data.b, answer });
      if (next.done) { st.busy = false; renderGuided(); return; }
      drawPairTask(pairTask, next);
    } catch (e) { toast(e.message, "error"); }
    st.busy = false;
  }

  async function send(kind, answer) {
    if (st.busy) return;
    st.busy = true;
    try {
      const url = `${base()}/window/${encodeURIComponent(st.window)}/${kind}`;
      const q = kind === "undo" ? await jsonPost(url, {}) : await jsonPost(url, { id: st.question.id, answer });
      const info = await api(`${base()}/next-window`);
      renderProgress(info.windows);
      drawQuestion(info.windows, q);
    } catch (e) { toast(e.message, "error"); }
    st.busy = false;
  }

  async function render() {
    setTabs();
    if (st.mode === "guided") return renderGuided();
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
    if ($("panel-label")?.classList.contains("hidden")) return;
    if (["INPUT", "SELECT", "TEXTAREA"].includes(document.activeElement?.tagName)) return;
    if (st.mode === "guided") {
      const key = event.key.toLowerCase();
      const answers = { y: "same", n: "different", u: "unsure", j: "unusable" };
      if (st.question?.pairTask) {
        const pick = { y: "same", n: "different", u: "unsure" }[key];
        if (pick) { event.preventDefault(); sendPair(pick); }
        return;
      }
      if (key === "z") { event.preventDefault(); send("undo"); return; }
      if (answers[key] && st.question && (key !== "j" || st.question.kind === "member")) {
        event.preventDefault();
        send("answer", answers[key]);
      }
      return;
    }
    if (st.mode !== "windows" || !st.view) return;
    const key = event.key.toLowerCase();
    const map = { m: "merge", o: "split", j: "junk", d: "done", escape: "clear" };
    if (key === "d" && st.view.status === "done") return;  // D only finishes; reopening is a deliberate click
    if (map[key]) { event.preventDefault(); act(map[key]); }
  });

  function preset(dataset, window) { st.dataset = dataset; st.window = window || null; st.mode = "guided"; }

  return { open, preset };
})();
