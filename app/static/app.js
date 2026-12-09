// Forensics Lab front end, plain JS (no build step). Talks to app/api.py.
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const COLORS = { resnet50: "#8b1a1a", clip: "#1f6feb", dinov2: "#0e9f6e", resnet50_aug: "#e07b22", clip_aug: "#7c3aed" };
const color = (n) => COLORS[n] || "#555";
const FAMILY = {
  jpeg: { label: "JPEG quality", fmt: (v) => (v == null ? "clean" : "q" + v), cleanX: 100 },
  resize: { label: "resize factor (then back to 224)", fmt: (v) => (v == null ? "1×" : v + "×"), cleanX: 1 },
  blur: { label: "Gaussian blur σ", fmt: (v) => (v == null ? "none" : "σ" + v), cleanX: 0 },
  noise: { label: "noise std (0-255)", fmt: (v) => (v == null ? "none" : "±" + v), cleanX: 0 },
  social: { label: "resize 0.75× then JPEG quality", fmt: (v) => (v == null ? "clean" : "q" + v), cleanX: 100 },
};

const S = {
  models: [], selected: new Set(), thr: 0.5, band: 0.1,
  file: null, fileName: "", origURL: null, truth: null, sampleId: null,
  steps: [], last: null, stress: null, family: "jpeg", view: "orig",
  challenge: false, guessed: false, guess: null,
  board: { human: [0, 0], models: {} }, analysed: 0, flagged: 0,
};

const toast = (msg, ms = 2600) => {
  const t = $("#toast"); t.textContent = msg; t.classList.remove("hidden");
  clearTimeout(toast._t); toast._t = setTimeout(() => t.classList.add("hidden"), ms);
};
const verdictOf = (p) => (Math.abs(p - S.thr) < S.band ? "uncertain" : p >= S.thr ? "fake" : "real");
const label = (n) => (S.models.find((m) => m.name === n) || { label: n }).label;
const ready = (m) => m.status === "ready" || m.status === "stand-in";
const esc = (t) => String(t).replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" })[c]);

// models / sidebar
async function loadModels() {
  const r = await fetch("/api/models").then((r) => r.json());
  const first = S.models.length === 0;
  S.models = r.models; S.band = r.band;
  $("#band-val").textContent = r.band.toFixed(2);
  $("#chip-device").textContent = "device · " + r.device.toUpperCase();
  if (first) { S.thr = r.threshold; $("#thr").value = r.threshold; $("#thr-val").textContent = r.threshold.toFixed(2); }
  // select newly ready models of Problem 1 by default, keep user choices after that
  for (const m of S.models) {
    if (ready(m) && !S._seen?.has(m.name)) { if (m.problem === "1a" || m.deployed || S.selected.size === 0) S.selected.add(m.name); }
    if (ready(m)) (S._seen ||= new Set()).add(m.name);
  }
  renderModels();
  $("#chip-standin").classList.toggle("hidden", !S.models.some((m) => m.status === "stand-in"));
  $("#chip-jpeg").classList.toggle("hidden", !r.jpeg || r.jpeg.matches_training);
  if (S.models.some((m) => m.status === "queued" || m.status === "loading")) setTimeout(loadModels, 1500);
}

function renderModels() {
  for (const [p, box] of [["1a", $("#models-p1")], ["1b", $("#models-p2")]]) {
    box.innerHTML = "";
    for (const m of S.models.filter((m) => m.problem === p)) {
      const b = document.createElement("button");
      const on = S.selected.has(m.name);
      b.className = "mcard" + (on ? " on" : "") + (ready(m) ? "" : " off-limits");
      const c = m.card || {};
      const st = m.status === "stand-in" ? "stand-in" : m.status;
      b.innerHTML = `
        <span class="swatch" style="background:${color(m.name)}"></span>
        <span class="status"><span class="dot ${st}"></span>${st}</span>
        <div class="mname">${m.label}</div>
        <div class="mrole">${m.role}, ${m.blurb}</div>
        <div class="mstats">
          ${c.seen_auroc != null ? `<span>seen <b>${c.seen_auroc.toFixed(3)}</b></span>` : ""}
          <span>unseen <b>${c.unseen_auroc?.toFixed(3) ?? "–"}</b></span>
          <span>re-upload <b>${c.social_unseen_auroc?.toFixed(3) ?? "–"}</b></span>
        </div>
        ${m.deployed ? '<span class="badge">DEPLOYED</span>' : ""}`;
      b.title = m.error || `AUROC on the test set (docs/FINDINGS.md). version ${m.version || "–"}`;
      b.onclick = () => {
        if (!ready(m)) return toast(`${m.label}: ${m.status}${m.error ? " · " + m.error : ""}`);
        on ? S.selected.delete(m.name) : S.selected.add(m.name);
        renderModels();
        if (S.file) rerun();
      };
      box.appendChild(b);
    }
  }
}
$("#sel-all").onclick = () => { S.models.filter(ready).forEach((m) => S.selected.add(m.name)); renderModels(); if (S.file) rerun(); };
$("#thr").oninput = (e) => {
  S.thr = +e.target.value; $("#thr-val").textContent = S.thr.toFixed(2);
  if (S.last) { renderVerdicts(); drawChart(); }
};
$("#challenge").onchange = (e) => { S.challenge = e.target.checked; $("#board").classList.toggle("hidden", !S.challenge); renderGallery(); renderBoard(); };

// input
const drop = $("#drop");
drop.onclick = () => $("#file").click();
$("#file").onchange = (e) => e.target.files[0] && useFile(e.target.files[0], e.target.files[0].name, null, null);
drop.ondragover = (e) => { e.preventDefault(); drop.classList.add("over"); };
drop.ondragleave = () => drop.classList.remove("over");
drop.ondrop = (e) => { e.preventDefault(); drop.classList.remove("over"); const f = e.dataTransfer.files[0]; if (f) useFile(f, f.name, null, null); };
window.addEventListener("paste", (e) => { const f = [...e.clipboardData.files][0]; if (f) useFile(f, "pasted image", null, null); });

let SAMPLES = [], GEN = "all";
async function loadSamples() {
  SAMPLES = await fetch("/api/samples").then((r) => r.json()).catch(() => []);
  // shuffle once so reals and fakes are mixed
  for (let i = SAMPLES.length - 1; i > 0; i--) { const j = Math.floor(Math.random() * (i + 1)); [SAMPLES[i], SAMPLES[j]] = [SAMPLES[j], SAMPLES[i]]; }
  const gens = [...new Set(SAMPLES.map((s) => s.generator_name))];
  $("#gen-filter").innerHTML = ["all", ...gens].map((g) => `<button data-g="${g}" class="${g === GEN ? "on" : ""}">${g}</button>`).join("");
  $$("#gen-filter button").forEach((b) => (b.onclick = () => { GEN = b.dataset.g; $$("#gen-filter button").forEach((x) => x.classList.toggle("on", x === b)); renderGallery(); }));
  renderGallery();
}
function renderGallery() {
  const g = $("#gallery");
  const list = SAMPLES.filter((s) => GEN === "all" || s.generator_name === GEN);
  if (!SAMPLES.length) { g.innerHTML = '<div class="empty">No test samples: point the server at the genimage_project folder (manifests/ + processed/). Uploads still work.</div>'; return; }
  g.innerHTML = "";
  for (const s of list) {
    const b = document.createElement("button");
    b.className = "thumb" + (s.id === S.sampleId ? " active" : "");
    const showTruth = !S.challenge;
    b.innerHTML = `<img loading="lazy" src="/api/sample?kind=thumb&id=${encodeURIComponent(s.id)}" alt="">
      <span class="tg">${s.generator_name}</span>${showTruth ? `<span class="tt ${s.y ? "fake" : "real"}">${s.y ? "AI" : "REAL"}</span>` : ""}`;
    b.onclick = async () => {
      const blob = await fetch(`/api/sample?kind=raw&id=${encodeURIComponent(s.id)}`).then((r) => r.blob());
      useFile(blob, `${s.generator_name} test image`, { y: s.y, gen: s.generator_name }, s.id);
    };
    g.appendChild(b);
  }
}

function useFile(blob, name, truth, sampleId) {
  S.file = blob; S.fileName = name; S.truth = truth; S.sampleId = sampleId; S.steps = [];
  if (S.origURL) URL.revokeObjectURL(S.origURL);
  S.origURL = URL.createObjectURL(blob);
  $("#drop-preview").src = S.origURL; drop.classList.add("has");
  S.guessed = !(S.challenge && truth); S.guess = null;
  $("#results").classList.remove("hidden");
  $("#guess").classList.toggle("hidden", S.guessed);
  renderGallery();
  setView("orig");
  rerun(true);
  $("#results").scrollIntoView({ behavior: "smooth", block: "start" });
}

// analysis
const selectedReady = () => S.models.filter((m) => S.selected.has(m.name) && ready(m)).map((m) => m.name);

async function rerun(withStress = true) {
  const models = selectedReady();
  if (!models.length) return toast("Select at least one loaded model on the left");
  $("#stage").classList.add("busy");
  S.last = null; renderVerdicts();
  const fd = () => { const f = new FormData(); f.append("file", S.file, "upload"); f.append("models", models.join(",")); return f; };
  const a = fd(); a.append("steps", JSON.stringify(S.steps));
  const jobs = [fetch("/api/analyze", { method: "POST", body: a }).then(ok)];
  if (withStress) { const b = fd(); b.append("family", S.family); jobs.push(fetch("/api/stress", { method: "POST", body: b }).then(ok)); }
  try {
    const [res, st] = await Promise.all(jobs);
    S.last = res;
    if (st) S.stress = st;
    if (!S.steps.length) countSession(res);
    if (S._pendingTally) { S._pendingTally(); S._pendingTally = null; renderBoard(); }
    renderVerdicts(); renderView(); drawChart();
  } catch (e) { toast("Analysis failed: " + e.message, 5000); }
  finally { $("#stage").classList.remove("busy"); }
}
async function ok(r) { if (!r.ok) throw new Error((await r.json().catch(() => ({}))).detail || r.statusText); return r.json(); }

function countSession(res) {
  S.analysed += 1;
  const c = consensusOf(res.results);
  if (c.v === "fake") S.flagged += 1;
  $("#chip-session").textContent = `${S.analysed} analysed · ${Math.round((100 * S.flagged) / S.analysed)}% flagged AI`;
}

function consensusOf(results) {
  const vs = results.map((r) => verdictOf(r.p_fake));
  const nf = vs.filter((v) => v === "fake").length, nr = vs.filter((v) => v === "real").length;
  const v = nf > nr ? "fake" : nr > nf ? "real" : "uncertain";
  return { v, nf, nr, n: vs.length };
}

function renderVerdicts() {
  const rows = $("#rows"), cons = $("#consensus");
  if (!S.last) {
    cons.className = "consensus pending";
    cons.innerHTML = `<div><div class="big">ANALYSING…</div><div class="small">${esc(S.fileName)}</div></div>`;
    rows.innerHTML = ""; $("#facts").innerHTML = ""; return;
  }
  const res = S.last.results;
  const c = consensusOf(res);
  const title = { fake: "AI-GENERATED", real: "REAL PHOTO", uncertain: "UNCERTAIN" }[c.v];
  const agree = c.v === "fake" ? c.nf : c.v === "real" ? c.nr : Math.max(c.nf, c.nr);
  const revealed = S.guessed;
  $(".stress").classList.toggle("hidden", !revealed);
  cons.className = "consensus " + (revealed ? c.v : "pending");
  const truthHTML = S.truth && revealed
    ? `<div class="truth">ground truth<b>${S.truth.y ? "AI · " + S.truth.gen : "REAL photo"}</b>${c.v === "uncertain" ? "" : (c.v === "fake") === !!S.truth.y ? "✓ models got it" : "✗ models fooled"}</div>`
    : "";
  cons.innerHTML = revealed
    ? `<div><div class="big">${title}</div><div class="small">${c.v === "uncertain" ? "models disagree or sit near the threshold" : `${agree} of ${c.n} model${c.n > 1 ? "s" : ""} agree`} · threshold ${S.thr.toFixed(2)}</div></div>${truthHTML}`
    : `<div><div class="big">? ? ?</div><div class="small">make your guess to reveal</div></div>`;

  rows.innerHTML = "";
  for (const r of res) {
    const v = verdictOf(r.p_fake), p = r.p_fake;
    const correct = S.truth && v !== "uncertain" ? (v === "fake") === !!S.truth.y : null;
    const el = document.createElement("div"); el.className = "row";
    el.innerHTML = `
      <div><div class="rn"><span class="sw" style="background:${color(r.model)}"></span>${label(r.model)}</div>
        <div class="rs">${r.latency_ms.toFixed(0)} ms · v ${String(r.model_version).slice(0, 7)}</div></div>
      <div><div class="meter"><div class="band" style="left:${(S.thr - S.band) * 100}%;width:${S.band * 200}%"></div>
        <div class="thr" style="left:${S.thr * 100}%"></div><div class="pin" style="left:${revealed ? 50 : 50}%"></div></div>
        <div class="meter-scale"><span>real</span><span>P(fake)</span><span>AI</span></div></div>
      <div class="rv">${revealed ? `<div class="pct">${(p * 100).toFixed(1)}%</div><span class="pill ${v}">${v.toUpperCase()}</span>
        ${correct === null || !S.truth ? "" : correct ? ' <span class="ok">✓</span>' : ' <span class="bad">✗</span>'}` : '<div class="pct">–</div>'}</div>`;
    rows.appendChild(el);
    if (revealed) requestAnimationFrame(() => requestAnimationFrame(() => ($(".pin", el).style.left = p * 100 + "%")));
  }
  const i = S.last.input || {};
  const kb = i.bytes ? (i.bytes / 1024).toFixed(0) + " KB" : "";
  $("#facts").innerHTML = [
    `<span>${i.format || "?"} · ${i.width}×${i.height} · ${kb}${i.jpeg_quality ? " · JPEG q~" + Math.round(i.jpeg_quality) : ""}</span>`,
    `<span>→ re-encoded to 224 px JPEG q96</span>`,
    i.format === "PNG" ? `<span class="warn" title="In GenImage every fake is a PNG and every real a JPEG. A metadata-only tree gets 100%. We re-encode everything so models can't use this.">format bias neutralised</span>` : "",
    S.steps.length ? `<span class="warn">damage: ${S.steps.map((s) => s.join(" ")).join(" + ")}</span>` : "",
  ].join("");
}

// guess / scoreboard
$$("#guess button").forEach((b) => (b.onclick = () => {
  S.guess = +b.dataset.g; S.guessed = true; $("#guess").classList.add("hidden");
  const t = S.truth.y;
  S.board.human[0] += S.guess === t ? 1 : 0; S.board.human[1] += 1;
  const tally = () => { for (const r of S.last.results) { const v = verdictOf(r.p_fake); const s = (S.board.models[r.model] ||= [0, 0]); s[0] += v !== "uncertain" && (v === "fake") === !!t ? 1 : 0; s[1] += 1; } };
  if (S.last) tally(); else S._pendingTally = tally;
  toast(S.guess === t ? "Nice, you got it right!" : `Fooled! It was ${t ? "AI-generated (" + S.truth.gen + ")" : "a real photo"}.`);
  renderVerdicts(); renderBoard(); renderView();
}));
function renderBoard() {
  if (!S.challenge) return;
  const card = (n, [c, k], human) => `<div class="bcard ${human ? "human" : ""}"><div class="bn">${n}</div>
    <div class="bs">${k ? Math.round((100 * c) / k) : 0}%</div><small>${c} / ${k} correct</small><div class="bb"><i style="width:${k ? (100 * c) / k : 0}%"></i></div></div>`;
  $("#board-rows").innerHTML = card("🧑 You", S.board.human, true) +
    Object.entries(S.board.models).map(([n, s]) => card(label(n), s)).join("");
}

// viewer
$$("#view-tabs button").forEach((b) => (b.onclick = () => setView(b.dataset.v)));
$("#cam-model").onchange = renderView;
$("#cam-alpha").oninput = () => ($("#v-heat").style.opacity = $("#cam-alpha").value);
function setView(v) { S.view = v; $$("#view-tabs button").forEach((b) => b.classList.toggle("on", b.dataset.v === v)); renderView(); }
function renderView() {
  const img = $("#v-img"), heat = $("#v-heat"), note = $("#view-note"), stage = $("#stage");
  heat.style.display = "none"; $("#cam-ctl").classList.add("hidden"); stage.classList.remove("pixel");
  const L = S.last;
  const tag = $("#damage-tag");
  if (S.steps.length) { tag.classList.remove("hidden"); tag.innerHTML = `showing ${S.steps.map((s) => s.join(" ")).join(" + ")} <button id="clean-btn">back to clean</button>`;
    $("#clean-btn").onclick = () => { S.steps = []; rerun(false); }; } else tag.classList.add("hidden");
  if (S.view === "orig" || !L) {
    img.src = S.origURL || ""; note.innerHTML = "The file as uploaded. Models never see this directly."; return;
  }
  if (S.view === "input") {
    img.src = L.model_input; stage.classList.add("pixel");
    note.innerHTML = "Exactly what every model scores: center square crop, 224 × 224, re-saved as JPEG q96 (same as training)."; return;
  }
  if (S.view === "fft") {
    if (!L.fft) { img.src = L.model_input; note.textContent = "Image too small for a spectrum."; return; }
    img.src = L.fft; stage.classList.add("pixel");
    note.innerHTML = "Log-magnitude FFT of the center 128 px. In our EDA, <b>BigGAN</b> fakes showed a grid of bright peaks (GAN upsampling) and the <b>SD family</b> extra high-frequency energy, which survives preprocessing."; return;
  }
  // grad-cam
  const names = Object.keys(L.cams || {});
  if (!names.length) { img.src = L.model_input; note.innerHTML = "Grad-CAM needs a convolutional model. Select <b>ResNet-50</b> or <b>ResNet-50 + aug</b> on the left."; return; }
  const sel = $("#cam-model");
  if ([...sel.options].map((o) => o.value).join() !== names.join()) sel.innerHTML = names.map((n) => `<option value="${n}">${label(n)}</option>`).join("");
  const c = L.cams[sel.value] || L.cams[names[0]];
  img.src = c.crop; heat.src = c.heat; heat.style.display = "block"; heat.style.opacity = $("#cam-alpha").value;
  $("#cam-ctl").classList.remove("hidden");
  note.innerHTML = "Our own Grad-CAM on <code>layer4</code>: regions pushing the score towards <b>AI</b>, on the 192 px center crop the ResNet sees. In nb 04 caught SD fakes gave one central blob; missed ADM / GLIDE / BigGAN fakes showed almost nothing.";
}

// stress chart
$$("#stress-tabs button").forEach((b) => (b.onclick = async () => {
  S.family = b.dataset.f; $$("#stress-tabs button").forEach((x) => x.classList.toggle("on", x === b));
  if (!S.file) return;
  const f = new FormData(); f.append("file", S.file, "upload"); f.append("models", selectedReady().join(",")); f.append("family", S.family);
  $("#chart").style.opacity = .4;
  try { S.stress = await fetch("/api/stress", { method: "POST", body: f }).then(ok); drawChart(); }
  catch (e) { toast("Stress test failed: " + e.message); }
  finally { $("#chart").style.opacity = 1; }
}));

function drawChart() {
  const svg = $("#chart"), st = S.stress;
  if (!st) { svg.innerHTML = ""; return; }
  const W = 900, H = 300, m = { l: 46, r: 16, t: 14, b: 40 };
  const fam = FAMILY[st.family];
  const xs = st.levels.map((v) => (v == null ? fam.cleanX : v));
  const order = xs.map((x, i) => i);
  const desc = st.family === "jpeg" || st.family === "social"; // mild -> harsh, left to right
  order.sort((a, b) => (desc ? xs[b] - xs[a] : xs[a] - xs[b]));
  const n = order.length;
  const X = (k) => m.l + (k / (n - 1)) * (W - m.l - m.r);
  const Y = (p) => m.t + (1 - p) * (H - m.t - m.b);
  let h = `<rect class="zone-f" x="${m.l}" y="${Y(1)}" width="${W - m.l - m.r}" height="${Y(S.thr) - Y(1)}"/>
    <rect class="zone-r" x="${m.l}" y="${Y(S.thr)}" width="${W - m.l - m.r}" height="${Y(0) - Y(S.thr)}"/>
    <text class="zl" x="${W - m.r - 6}" y="${Y(1) + 16}" text-anchor="end" fill="#d1453b">CALLED AI</text>
    <text class="zl" x="${W - m.r - 6}" y="${Y(0) - 8}" text-anchor="end" fill="#0f8b6c">CALLED REAL</text><g class="grid">`;
  for (const p of [0, .25, .5, .75, 1]) h += `<line x1="${m.l}" x2="${W - m.r}" y1="${Y(p)}" y2="${Y(p)}"/>`;
  h += `</g><g class="axis">`;
  for (const p of [0, .25, .5, .75, 1]) h += `<text x="${m.l - 8}" y="${Y(p) + 4}" text-anchor="end">${p.toFixed(2)}</text>`;
  order.forEach((i, k) => (h += `<text x="${X(k)}" y="${H - m.b + 18}" text-anchor="middle">${fam.fmt(st.levels[i])}</text>`));
  h += `<text x="${(W + m.l) / 2}" y="${H - 4}" text-anchor="middle">${fam.label} →  harsher</text>
    <text transform="translate(12 ${(H - m.b) / 2}) rotate(-90)" text-anchor="middle">P(fake)</text></g>
    <line class="thr" x1="${m.l}" x2="${W - m.r}" y1="${Y(S.thr)}" y2="${Y(S.thr)}"/>`;
  const caps = [];
  for (const [name, sc] of Object.entries(st.scores)) {
    const pts = order.map((i, k) => [X(k), Y(sc[i]), sc[i], st.levels[i]]);
    h += `<path class="line" stroke="${color(name)}" d="M${pts.map((p) => p[0].toFixed(1) + " " + p[1].toFixed(1)).join(" L")}"/>`;
    pts.forEach(([x, y, p, lv]) => (h += `<circle class="pt" r="5" cx="${x}" cy="${y}" fill="${color(name)}" data-m="${name}" data-p="${p}" data-l="${lv}"/>`));
    // first level where the call flips away from the clean call
    const v0 = verdictOf(pts[0][2]);
    const flip = pts.find((p) => verdictOf(p[2]) !== v0 && verdictOf(p[2]) !== "uncertain");
    if (flip) caps.push(`<b>${label(name)}</b> flips to ${verdictOf(flip[2]).toUpperCase()} at ${fam.fmt(flip[3])}`);
  }
  svg.innerHTML = h;
  $("#legend").innerHTML = Object.keys(st.scores).map((n) => `<span><i style="background:${color(n)}"></i>${label(n)}</span>`).join("");
  $("#stress-caption").innerHTML = caps.length ? caps.join(" · ") + "." : "No model changes its call across this range.";
  const tip = $("#tip");
  $$("#chart .pt").forEach((c) => {
    c.onmouseenter = () => {
      const r = svg.getBoundingClientRect(), sx = r.width / W, sy = r.height / H;
      tip.style.left = c.cx.baseVal.value * sx + "px"; tip.style.top = c.cy.baseVal.value * sy + "px";
      tip.innerHTML = `${label(c.dataset.m)} · ${fam.fmt(c.dataset.l === "null" ? null : +c.dataset.l)} · P(fake) ${(+c.dataset.p).toFixed(3)}`;
      tip.classList.remove("hidden");
    };
    c.onmouseleave = () => tip.classList.add("hidden");
    c.onclick = () => {
      const lv = c.dataset.l === "null" ? null : +c.dataset.l;
      S.steps = lv == null ? [] : st.family === "social" ? [["resize", 0.75], ["jpeg", lv]] : [[st.family, lv]];
      rerun(false); setView(S.view === "orig" ? "input" : S.view);
    };
  });
}
window.addEventListener("resize", () => S.stress && drawChart());

loadModels(); loadSamples();
