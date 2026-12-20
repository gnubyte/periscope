/* Periscope renderer: every view is driven by the local engine API. */
'use strict';
const $ = (s, r = document) => r.querySelector(s);
const esc = (s) => String(s ?? '').replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
const clamp = (v, a = 0, b = 1) => Math.max(a, Math.min(b, v));
const fmt = (n) => Number(n).toLocaleString('en-US');
const aHex = (a) => Math.round(clamp(a) * 255).toString(16).padStart(2, '0');
const nl = (s) => String(s).replace(/\n/g, '↵').replace(/\t/g, '⇥');
const show = (p) => JSON.stringify(p).slice(1, -1).replace(/\\n/g, '↵').replace(/\\"/g, '"');

const PORT = (window.periscope && window.periscope.port) || Number(new URLSearchParams(location.search).get('port')) || 8977;
const PLATFORM = (window.periscope && window.periscope.platform) || new URLSearchParams(location.search).get('platform') || '';
if (PLATFORM === 'darwin') document.body.classList.add('mac');
const API = `http://127.0.0.1:${PORT}`;
async function api(path, body) {
  const opt = body === undefined ? {} : { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) };
  const r = await fetch(API + path, opt);
  const j = await r.json();
  if (!r.ok || (j && j.error)) throw new Error(j.error || r.statusText);
  return j;
}
function f16(b64) {
  const bin = atob(b64), n = bin.length / 2, out = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    const h = bin.charCodeAt(2 * i) | (bin.charCodeAt(2 * i + 1) << 8);
    const s = h & 0x8000 ? -1 : 1, e = (h >> 10) & 31, f = h & 1023;
    out[i] = e === 0 ? s * f * 5.960464477539063e-8 : e === 31 ? (f ? NaN : s * Infinity) : s * Math.pow(2, e - 15) * (1 + f / 1024);
  }
  return out;
}
function setupCanvas(cv, w, h) { const d = window.devicePixelRatio || 1; cv.width = Math.round(w * d); cv.height = Math.round(h * d); cv.style.width = w + 'px'; cv.style.height = h + 'px'; const c = cv.getContext('2d'); c.setTransform(d, 0, 0, d, 0, 0); return c; }
const STOPS = [[0, [13, 18, 28]], [.22, [24, 52, 104]], [.48, [30, 134, 160]], [.74, [112, 208, 140]], [1, [246, 232, 104]]];
function heatRGB(v) { v = clamp(v); for (let i = 1; i < STOPS.length; i++) { if (v <= STOPS[i][0]) { const [a, ca] = STOPS[i - 1], [b, cb] = STOPS[i], t = (v - a) / (b - a); return ca.map((c, j) => Math.round(c + (cb[j] - c) * t)); } } return STOPS[4][1]; }
const heat = (v) => `rgb(${heatRGB(v).join(',')})`;
function toast(msg, err) { const t = document.createElement('div'); t.className = 'toast'; if (err) { t.style.background = '#3a1820'; t.style.borderColor = '#6d2a39'; t.style.color = '#ffc6d1'; } t.textContent = msg; document.body.appendChild(t); setTimeout(() => { t.style.opacity = 0; setTimeout(() => t.remove(), 300); }, err ? 4200 : 2200); }

const CATC = { syntax: '#6ea8fe', lang: '#4cc9e0', fact: '#f2b84b', code: '#7bd88f', math: '#b392f0', reason: '#e879c7', format: '#ff9f5a', safety: '#f2768e', circuit: '#a9b6cc' };
const CATN = { syntax: 'Syntax & grammar', lang: 'Multilingual', fact: 'Factual recall', code: 'Code', math: 'Math', reason: 'Reasoning', format: 'Formatting', safety: 'Safety / refusal', circuit: 'Attention circuits' };
const CATS = Object.keys(CATC);

/* ------------------------------------------------------------------ state */
const S = {
  status: null, struct: null, view: 'start', sel: null, layer: 0, colorBy: 'label', catOn: new Set(CATS),
  trace: null, traces: [], tok: 0, showPrompt: false, applyFreeze: true, busy: null,
  lensCache: {}, firedCache: {}, cursor: { t: 0, l: 0 }, bpHits: [], watch: ['act(L15.H13)'], diff: null,
  skills: null, skill: 'code', verify: null, module: null, method: 'patch', ampK: 1.5, targets: null, buildRes: null,
  steer: null, steerCfg: { cat: 'code', layer: 14, k: 4 },
  tensor: null, tview: null, wmode: 'edited', wsel: null, wgroup: null, models: null, jobs: {},
  strands: null, strandSel: null, strandPick: { captures: new Set(), sources: new Set() }, strandTry: null, strandK: 1,
};
const PL = window.PLAIN;
S.plain = localStorage.getItem('periscope.plain') !== '0';
const term = (k, text) => { const g = PL.term(k); return g ? `<span class="term" data-term="${k}">${text || g.name}</span>` : (text || k); };
const N = (tech) => (S.plain && PL.NAMES[tech]) ? PL.NAMES[tech] : tech;
const PT = (plain, tech) => S.plain ? plain : tech;
function guideHtml(v) {
  if (!S.plain) return '';
  const g = PL.guide(v); if (!g) return '';
  if (localStorage.getItem('periscope.guide.' + v) === 'hidden') return `<div class="guide-mini" data-guide-show="${v}">? What am I looking at</div>`;
  return `<div class="guide"><div class="gi">?</div><div><h3>${g.title}</h3><p>${g.what}</p><div class="an"><b>If you think in code:</b> ${g.code}</div><ol>${g.steps.map((x) => `<li>${x}</li>`).join('')}</ol></div><button class="btn sm" data-guide-hide="${v}">Got it</button></div>`;
}
const P = () => S.struct ? S.struct.project : { symbols: {}, frozen: {}, breakpoints: [], edits: [], modules: {} };
const LAB = () => (S.struct && S.struct.labels) ? S.struct.labels.components : null;
const HP = () => S.struct.hp;
const LT = (l) => S.struct.layers[l].type;
const isAttn = (l) => LT(l) !== 'deltanet';
const MOE = () => !!(S.struct && S.struct.moe);
const TY = { attn: ['A', 'Full attention', 'full look-back layer'], deltanet: ['Δ', 'Gated DeltaNet', 'memory-style layer'], local: ['S', 'Sliding-window attention', 'short look-back layer'], global: ['G', 'Global attention', 'full look-back layer'], moe: ['A', 'Attention + mixture of experts', 'look-back + experts layer'] };
const tyL = (l) => (TY[LT(l)] || TY.attn)[0];
const tyN = (l) => (TY[LT(l)] || TY.attn)[1];
const ffnDown = (l) => `blk.${l}.${MOE() ? 'ffn_down_exps' : 'ffn_down'}.weight`;
function typeLegend() { const seen = [...new Set(S.struct.layers.map((x) => x.type))]; return seen.map((t) => `${TY[t][0]} = ${S.plain ? term(t === 'local' ? 'sliding' : t === 'deltanet' ? 'deltanet' : 'attn', TY[t][2]) : TY[t][1]}`).join(', '); }
const NMIX = () => S.struct.n_mix, NFFN = () => S.struct.n_ffn_groups;
const compId = (l, kind, i) => `L${l}.${kind === 'mixer' ? 'H' : 'G'}${i}`;
function parseComp(id) { const m = /^L(\d+)\.([HG])(\d+)$/.exec(id); return m ? { l: +m[1], kind: m[2] === 'H' ? 'mixer' : 'ffn', idx: +m[3] } : null; }
const symName = (id) => P().symbols[id];
const labelOf = (id) => { const L = LAB(); return L ? L[id] : null; };
function frozenSpec(id) { const f = P().frozen[id]; return f == null ? null : typeof f === 'string' ? { mode: f, k: 1 } : f; }

async function saveProject(patch) {
  const p = await api('/project', patch);
  S.struct.project = p;
  renderSidebar(); renderStatus();
  const nf = $('#nFz'); if (nf) nf.textContent = Object.keys(p.frozen).length;
}
async function toggleFreeze(id, mode = 'zero', k = 1) {
  const fz = { ...P().frozen };
  if (fz[id]) delete fz[id]; else fz[id] = { mode, k };
  await saveProject({ frozen: fz });
}

/* ------------------------------------------------------------------ boot */
async function boot() {
  renderRail();
  for (;;) {
    try { S.status = await api('/status'); break; } catch (_) { await new Promise((r) => setTimeout(r, 500)); }
  }
  await pollStatus();
}
async function pollStatus() {
  try { S.status = await api('/status'); } catch (e) { S.status = { state: 'error', msg: 'Engine unreachable' }; }
  const st = S.status.state;
  if (st === 'ready' && (!S.struct || S.struct.name !== S.status.model)) {
    S.struct = await api('/structure'); PL.setModel(S.struct);
    S.layer = Math.min(S.layer, S.struct.hp.layers - 1);
    S.sel = null; S.trace = null; S.traces = []; S.tensor = ffnDown(Math.floor(S.struct.hp.layers / 2)); S.wgroup = null; S.wsel = null;
    S.home = null;
    $('#overlay').innerHTML = ''; S._pickerHtml = null;
    renderAll();
  } else if (st !== 'ready') {
    renderPicker();
  }
  renderStatus();
  setTimeout(pollStatus, st === 'loading' ? 700 : 3000);
}
async function renderPicker() {
  const st = S.status;
  if (!S.models || S.models._t < Date.now() - 8000) {
    try { S.models = await api('/models'); S.models._t = Date.now(); } catch (_) { S.models = []; }
    try { S.folders = await api('/models/folders'); } catch (_) { S.folders = { known: [], custom: [] }; }
  }
  const ms = S.models, F = S.folders || { known: [], custom: [] }, native = !!(window.periscope && window.periscope.pickModelFile);
  const busy = st.state === 'loading';
  const groupOf = (m) => (m.source === 'file' ? m.where : 'Ollama');
  const order = ['Ollama', 'Hugging Face', 'Atomic Chat', 'LM Studio', 'Jan', 'GPT4All', 'llama.cpp', 'Your folder', 'Opened before'];
  const groups = [...new Set(ms.map(groupOf))].sort((a, b) => ((order.indexOf(a) + 1) || 99) - ((order.indexOf(b) + 1) || 99));
  const tail = (p) => { const parts = String(p || '').split(/[\\/]/); return (parts.length > 3 ? '…/' : '') + parts.slice(-3).join('/'); };
  const gb = (b) => (b >= 1e9 ? (b / 1e9).toFixed(1) + ' GB' : Math.round(b / 1e6) + ' MB');
  const row = (m) => `<div class="mrow ${m.supported ? '' : 'off'}"><div><b>${esc(m.name)}</b>${m.family ? ` <span class="fam fam-${m.family.kind}">${esc(m.family.name)} · ${m.family.kind === 'moe' ? 'mixture of experts' : m.family.kind}</span>` : ''}
      <span>${[m.parameter_size, m.layers ? `${m.layers} layers` : '', m.experts ? `${m.experts} experts per layer` : '', m.quantization, m.format === 'safetensors' ? 'safetensors' : '', m.size ? gb(m.size) + ' file' : ''].filter(Boolean).map(esc).join(' · ')}</span>
      ${m.family && m.supported ? `<span class="fam-plain">${esc(m.family.plain)}</span>` : ''}
      ${m.why ? `<span class="why">${esc(m.why)}</span>` : ''}
      ${m.source === 'disk' ? '<span class="dim">Found in Ollama’s model folder (Ollama isn’t listing it right now). You can still open it; saving edited copies back into Ollama needs Ollama to see it.</span>' : ''}
      ${m.source === 'file' ? `<span class="dim mono path" title="${esc(m.path)}">${esc(tail(m.path))}${native ? ` · <a href="#" data-reveal="${esc(m.path)}">show in folder</a>` : ''}</span>` : ''}</div>
      <button class="btn ${m.supported ? 'primary' : ''}" data-load="${esc(m.name)}" ${m.source === 'file' ? `data-path="${esc(m.path)}"` : ''} ${m.supported && !busy ? '' : 'disabled style="opacity:.4"'}>${m.loaded ? 'Loaded' : 'Open'}</button></div>`;
  const GROUP_NOTE = {
    Ollama: 'Models you pulled with <code>ollama pull</code>.',
    'Hugging Face': 'GGUF files in your Hugging Face download cache.',
    'Atomic Chat': 'Models downloaded in Atomic Chat.',
    'Opened before': 'Files you opened from elsewhere on disk.',
    'Your folder': 'Folders you asked Periscope to look in.',
  };
  const known = F.known || [], custom = F.custom || [];
  const html = `<div class="overlay"><div class="picker">
    <h1>Open a model</h1><p class="muted">Pick a model you’ve downloaded with Ollama, Hugging Face, Atomic Chat, LM Studio or Jan, or open any <b>.gguf</b> file on your computer. Periscope reads its weights from disk and runs it itself, with a window into every layer. Nothing is uploaded anywhere.</p>
    <div class="ptools">${native
      ? '<button class="btn primary" id="pickFile">Open a model file…</button><button class="btn" id="pickFolder">Add a folder of models…</button>'
      : '<input class="inp" id="pathIn" placeholder="Full path to a .gguf file, or a folder of models" spellcheck="false"><button class="btn primary" id="openPath">Open file</button><button class="btn" id="addPath">Add folder</button>'}</div>
    ${busy ? `<div class="banner"><span class="spin"></span><div class="grow">${esc(st.msg)}</div><div class="prog"><i style="width:${(st.progress * 100).toFixed(0)}%"></i></div></div>` : ''}
    ${st.state === 'error' ? `<div class="banner err">${esc(st.msg)}</div>` : ''}
    ${groups.map((g) => `<div class="pgroup"><div class="pg-h"><b>${esc(g)}</b><span>${GROUP_NOTE[g] || ''}</span></div>${ms.filter((m) => groupOf(m) === g).map(row).join('')}</div>`).join('')}
    ${ms.length ? '' : `<div class="banner">No models found yet. Either open a .gguf file you downloaded (for example from Hugging Face), or install Ollama from ollama.com and download a small model in a terminal: <code>ollama pull gemma3:1b</code> (0.8 GB), <code>ollama pull granite3.1-moe:1b</code> (1.4 GB, mixture of experts) or <code>ollama pull qwen3.5:4b</code> (3.4 GB).</div>`}
    <div class="pfoot">
      <div><b>Where Periscope looks:</b> Ollama’s model folder${known.map((k) => `, <span title="${esc(k.path)}">${esc(k.label)}</span>`).join('')}${custom.map((c) => `, <span class="mono" title="${esc(c)}">${esc(tail(c))}</span> <a href="#" data-unfolder="${esc(c)}" title="Stop looking in this folder">✕</a>`).join('')}.</div>
      <div><b>Downloading from Hugging Face?</b> Periscope opens <b>GGUF</b> files. Many models are also published as GGUF (by ggml-org, bartowski or unsloth): download a single <code>.gguf</code> file, such as a Q4_K_M or Q8_0 one, then open it here. Models that only come as <code>.safetensors</code> need converting first.</div>
    </div>
  </div></div>`;
  if (S._pickerHtml !== html || !$('#overlay .picker')) { $('#overlay').innerHTML = html; S._pickerHtml = html; }
  const openPath = async (path) => {
    if (!path) return;
    try { await api('/load', { name: '', path }); S.struct = null; S.models = null; } catch (er) { toast(er.message, true); }
  };
  const addFolder = async (path) => {
    if (!path) return;
    try { S.folders = await api('/models/folders', { add: path }); S.models = null; renderPicker(); toast('Added. Models in that folder are listed under “Your folder”.'); } catch (er) { toast(er.message, true); }
  };
  $('#overlay').onclick = async (e) => {
    if (e.target.closest('a[href="#"]')) e.preventDefault();
    if (e.target.id === 'pickFile') return openPath(await window.periscope.pickModelFile());
    if (e.target.id === 'pickFolder') return addFolder(await window.periscope.pickModelFolder());
    if (e.target.id === 'openPath') return openPath($('#pathIn').value.trim());
    if (e.target.id === 'addPath') return addFolder($('#pathIn').value.trim());
    const rv = e.target.closest('[data-reveal]'); if (rv) return window.periscope.revealPath(rv.dataset.reveal);
    const uf = e.target.closest('[data-unfolder]'); if (uf) { S.folders = await api('/models/folders', { remove: uf.dataset.unfolder }); S.models = null; return renderPicker(); }
    const b = e.target.closest('[data-load]'); if (!b) return;
    try { await api('/load', b.dataset.path ? { name: b.dataset.load, path: b.dataset.path } : { name: b.dataset.load }); S.struct = null; } catch (er) { toast(er.message, true); }
  };
  const pi = $('#pathIn'); if (pi) pi.onkeydown = (e) => { if (e.key === 'Enter') openPath(pi.value.trim()); };
}

/* ------------------------------------------------------------------ jobs */
async function runJob(startPromise, label, onDone) {
  let j;
  try { j = await startPromise; } catch (e) { toast(e.message, true); return; }
  S.jobs[j.id] = { ...j, label };
  renderStatus();
  const tick = async () => {
    try { j = await api(`/jobs/${j.id}`); } catch (e) { delete S.jobs[j.id]; return; }
    S.jobs[j.id] = { ...j, label };
    renderStatus();
    if (S.view === 'atlas' || S.view === 'skills' || S.view === 'start') { const b = $('#jobBanner'); if (b) b.innerHTML = jobHtml(); }
    const hl = $('#hLabel'); if (hl && label === 'Labeling' && !j.done) { hl.disabled = true; hl.innerHTML = `<span class="spin"></span> Mapping ${Math.round(j.progress * 100)}%`; }
    if (!j.done) return setTimeout(tick, 900);
    delete S.jobs[j.id];
    renderStatus();
    if (j.error) { toast(`${label} failed: ${j.error}`, true); return; }
    toast(`${label}: ${j.msg}`);
    onDone && await onDone(j);
  };
  tick();
}
function jobHtml() { const js = Object.values(S.jobs); return js.map((j) => `<span class="spin"></span> ${esc(j.label)} · ${esc(j.msg || 'starting')} <span class="prog" style="display:inline-block;vertical-align:middle"><i style="width:${(j.progress * 100).toFixed(0)}%"></i></span>`).join('<br>'); }
async function refreshStruct() { S.struct = await api('/structure'); PL.setModel(S.struct); renderAll(); }
function startLabeling() {
  runJob(api('/labels/run', {}), 'Labeling', async () => {
    S.trace = null; S.traces = [];
    const again = S.home && S.home.tr ? S.home.prompt : null;  // recordings made before mapping are cleared by the engine
    if (again) S.home = { prompt: again };
    await refreshStruct();
    if (again) await homeAsk(again);
  });
  if (S.view === 'start') toast('Mapping the model… you can keep exploring; names appear when it finishes.');
}

/* ------------------------------------------------------------------ shell */
const IC = {
  start: '<path d="M4 11l8-7 8 7v9h-5v-6H9v6H4z"/>',
  atlas: '<path d="M4 4h6v6H4zM14 4h6v6h-6zM4 14h6v6H4zM14 14h6v6h-6z"/>',
  trace: '<path d="M3 12h3l3-7 4 14 3-7h5"/>',
  debug: '<path d="M8 8h8v9a4 4 0 0 1-8 0zM9 8a3 3 0 0 1 6 0M4 12h4M16 12h4M5 18l3-2M19 18l-3-2M5 6l3 2M19 6l-3 2"/>',
  skills: '<circle cx="12" cy="12" r="8"/><path d="M12 4v8l6 4"/>',
  transplant: '<path d="M4 8h12l-3-3M20 16H8l3 3"/>',
  weights: '<path d="M5 4v16M12 4v16M19 4v16"/><circle cx="5" cy="9" r="2"/><circle cx="12" cy="15" r="2"/><circle cx="19" cy="7" r="2"/>',
  strands: '<path d="M7 3c0 6 10 6 10 12s-10 6-10 6M17 3c0 6-10 6-10 12"/><path d="M8.5 7h7M8.5 17h7"/>',
};
const VIEWS = [['start', 'Start'], ['atlas', 'Atlas'], ['trace', 'Trace'], ['debug', 'Debug'], ['skills', 'Skills'], ['transplant', 'Transplant'], ['weights', 'Weights'], ['strands', 'Strands']];
function renderRail() { $('#rail').innerHTML = VIEWS.map(([k, n], i) => `<button data-v="${k}" class="${S.view === k ? 'on' : ''}"><span class="k">${i + 1}</span><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${IC[k]}</svg>${n}</button>`).join(''); }
$('#rail').onclick = (e) => { const b = e.target.closest('button'); if (b) go(b.dataset.v); };
document.addEventListener('keydown', (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === 'k') { e.preventDefault(); $('#search').focus(); return; }
  if (e.target.isContentEditable || /INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;
  const i = +e.key; if (i >= 1 && i <= VIEWS.length) go(VIEWS[i - 1][0]);
});
$('#modelPill').onclick = () => { S.models = null; renderPicker(); $('#overlay').insertAdjacentHTML('beforeend', ''); const o = $('#overlay .overlay'); if (o) o.addEventListener('click', (e) => { if (e.target === o && S.struct) $('#overlay').innerHTML = ''; }); };
$('#search').addEventListener('keydown', (e) => {
  if (e.key !== 'Enter' || !S.struct) return;
  const q = e.target.value.trim().toLowerCase(); if (!q) return;
  const syms = Object.entries(P().symbols).find(([, n]) => n.toLowerCase() === q);
  if (syms) { select({ type: 'cell', id: syms[0] }); go('atlas'); return; }
  const id = q.toUpperCase().replace('·', '.').replace(/^L(\d+)\.(H|G)(\d+)$/, 'L$1.$2$3');
  if (parseComp(id)) { select({ type: 'cell', id }); go('atlas'); return; }
  for (const L of S.struct.layers) { const t = L.tensors.find((t) => t.name.toLowerCase().includes(q)); if (t) { S.tensor = t.name; go('weights'); return; } }
  const L = LAB(); if (L) { const hit = Object.entries(L).find(([, v]) => (v.label || '').toLowerCase().includes(q)); if (hit) { select({ type: 'cell', id: hit[0] }); go('atlas'); return; } }
  toast('Nothing found for “' + q + '”');
});

function renderSidebar() {
  if (!S.struct) { $('#sidebar').innerHTML = ''; return; }
  const p = P();
  const syms = Object.entries(p.symbols).map(([id, name]) => { const lb = labelOf(id); const fz = frozenSpec(id); return `<div class="sb-item ${S.sel && S.sel.id === id ? 'on' : ''}" data-sel="${id}"><span class="sdot" style="background:${lb && lb.cat ? CATC[lb.cat] : '#555'}"></span><div class="t"><b class="sym">${esc(name)}</b><span>${id} · ${esc((lb && lb.label) || PT('no clear specialty', 'unlabeled'))}${fz ? ' · ❄ ' + fz.mode : ''}</span></div></div>`; }).join('') || '<div class="sb-item"><div class="t"><span>Name a component in the inspector to add a symbol.</span></div></div>';
  const mods = Object.entries(p.modules || {}).map(([n, m]) => `<div class="sb-item" data-mod="${esc(n)}"><span class="sdot" style="background:#7bd88f"></span><div class="t"><b class="mono">${esc(n)}</b><span>${m.components.length} components · ${esc(m.source || '')}</span></div></div>`).join('') || '<div class="sb-item"><div class="t"><span>None yet. Create one from Skills.</span></div></div>';
  const trs = S.traces.map((t) => `<div class="sb-item ${S.trace && S.trace.id === t.id ? 'on' : ''}" data-tr="${t.id}"><div class="t"><b>${esc(t.prompt.slice(0, 40))}</b><span>${t.T} tokens · ${Object.keys(t.frozen || {}).length} freezes${t.steer && t.steer.length ? ' · steered' : ''}</span></div></div>`).join('') || '<div class="sb-item"><div class="t"><span>No traces yet</span></div></div>';
  $('#sidebar').innerHTML = `
    <div class="sb-h">Model</div>
    <div class="sb-item on" data-v="atlas"><span class="sdot" style="background:#7bd88f"></span><div class="t"><b class="mono">${esc(S.struct.name)}</b><span>${esc((S.struct.family || {}).name || S.struct.arch)} · ${HP().layers} layers${MOE() ? ` · ${S.struct.experts} experts` : ''} · ${(S.struct.params / 1e9).toFixed(2)}B</span></div></div>
    <div class="sb-open" id="openOther">Open another model…</div>
    <div class="sb-h">Symbols</div>${syms}
    <div class="sb-h">Modules</div>${mods}
    <div class="sb-h">Traces (this session)</div>${trs}`;
}
$('#sidebar').onclick = (e) => {
  if (e.target.id === 'openOther') { $('#modelPill').click(); return; }
  const it = e.target.closest('.sb-item'); if (!it) return;
  if (it.dataset.sel) { select({ type: 'cell', id: it.dataset.sel }); if (S.view !== 'atlas') go('atlas'); }
  else if (it.dataset.mod) { S.module = it.dataset.mod; S.targets = null; go('transplant'); }
  else if (it.dataset.tr) { const t = S.traces.find((x) => x.id === it.dataset.tr); if (t) { setTrace(t); go('trace'); } }
  else if (it.dataset.v) go(it.dataset.v);
};

function renderStatus() {
  const st = S.status || {};
  const js = Object.values(S.jobs);
  const L = LAB();
  $('#pillName').textContent = S.struct ? S.struct.name : (st.model || 'No model');
  $('#pillSub').textContent = S.struct ? `${(S.struct.params / 1e9).toFixed(1)}B · ${(S.struct.family || {}).name || S.struct.arch} · ${S.struct.device}` : '';
  $('#statusbar').innerHTML = `<span class="${st.state === 'ready' ? 'ok' : st.state === 'error' ? 'wrn' : ''}">● ${esc(st.msg || 'Connecting to engine…')}</span>
    ${st.gpu_bytes ? `<span>GPU memory ${(st.gpu_bytes / 1e9).toFixed(1)} GB</span>` : ''}
    ${S.struct ? `<span class="acc">❄ ${Object.keys(P().frozen).length} frozen</span><span class="${P().edits.length ? 'wrn' : ''}">✎ ${P().edits.length} weight edit${P().edits.length === 1 ? '' : 's'}</span>` : ''}
    ${S.steer ? '<span class="acc">⇢ steering on</span>' : ''}
    ${S.strands && S.strands.status && S.strands.status.live ? '<span class="acc">≋ strand live</span>' : ''}
    ${js.map((j) => `<span><span class="spin"></span> ${esc(j.label)} ${(j.progress * 100).toFixed(0)}%</span>`).join('')}
    ${S.busy ? `<span><span class="spin"></span> ${esc(S.busy)}</span>` : ''}
    <span class="spacer"></span>
    ${S.struct ? `<span>${L ? `Labels: ${S.struct.labels.n_labeled}/${S.struct.labels.n_total} components` : 'Not labeled yet'}</span>` : ''}`;
}

function go(v) {
  if (!S.struct) return;
  S.view = v; renderRail();
  const fn = VIEWS_IMPL[v];
  $('#main').onclick = null; $('#main').onchange = null; $('#main').oninput = null;
  $('#main').innerHTML = fn.html();
  const vh = $('#main .vhead');
  if (vh) {
    vh.insertAdjacentHTML('afterend', guideHtml(v));
    // In plain mode the guide card replaces the technical intro paragraph.
    const vp = vh.querySelector('p');
    if (S.plain && vp && v !== 'atlas' && PL.GUIDES[v]) vp.textContent = PL.GUIDES[v].title + '.';
  }
  $('#main').scrollTop = 0;
  fn.mount && fn.mount();
  renderInspector();
}
function renderAll() { renderSidebar(); renderStatus(); go(S.view); }
function select(sel) {
  S.sel = sel;
  if (sel.type === 'cell') S.layer = parseComp(sel.id).l;
  if (sel.type === 'layer') S.layer = sel.l;
  renderInspector(); renderSidebar();
  const v = VIEWS_IMPL[S.view]; v.onSelect && v.onSelect();
}

/* tooltip */
const tip = $('#tip');
function showTip(e, html) { tip.classList.remove('gl'); tip.innerHTML = html; tip.style.display = 'block'; tip.style.left = Math.min(e.clientX + 14, innerWidth - 300) + 'px'; tip.style.top = Math.min(e.clientY + 14, innerHeight - 140) + 'px'; }
const hideTip = () => { tip.style.display = 'none'; };
document.addEventListener('mouseover', (e) => {
  const t = e.target.closest && e.target.closest('.term');
  if (!t) { if (tip.classList.contains('gl')) { tip.classList.remove('gl'); hideTip(); } return; }
  const g = PL.term(t.dataset.term); if (!g) return;
  tip.classList.add('gl');
  tip.innerHTML = `<div class="gt">${g.name}</div>${g.plain}<div class="ga"><i>In code terms:</i> ${g.code}</div>`;
  tip.style.display = 'block';
  const r = t.getBoundingClientRect(), h = tip.offsetHeight;
  tip.style.left = Math.max(8, Math.min(r.left, innerWidth - 360)) + 'px';
  tip.style.top = (r.bottom + 6 + h > innerHeight ? Math.max(8, r.top - 6 - h) : r.bottom + 6) + 'px';
});
document.addEventListener('click', (e) => {
  const h = e.target.closest && e.target.closest('[data-guide-hide]');
  const sh = e.target.closest && e.target.closest('[data-guide-show]');
  if (h) { localStorage.setItem('periscope.guide.' + h.dataset.guideHide, 'hidden'); go(S.view); }
  if (sh) { localStorage.removeItem('periscope.guide.' + sh.dataset.guideShow); go(S.view); }
}, true);
function renderPlainToggle() { $('#plainToggle').querySelectorAll('button').forEach((b) => b.classList.toggle('on', (b.dataset.p === '1') === S.plain)); }
$('#plainToggle').onclick = (e) => { const b = e.target.closest('button'); if (!b) return; S.plain = b.dataset.p === '1'; localStorage.setItem('periscope.plain', S.plain ? '1' : '0'); renderPlainToggle(); hideTip(); if (S.struct) renderAll(); };
renderPlainToggle();

/* ------------------------------------------------------------------ trace helpers */
function setTrace(tr) {
  if (!tr._mix) { tr._mix = f16(tr.mix); tr._ffn = f16(tr.ffn); tr._la = f16(tr.layer_act); }
  S.trace = tr; S.lensCache = {}; S.firedCache = {};
  if (S.tok < tr.n_prompt - 1 || S.tok >= tr.T) S.tok = Math.min(tr.T - 1, tr.n_prompt);
  S.cursor = { t: S.tok, l: 0 };
}
function traceAct(id, t) {
  const tr = S.trace; if (!tr) return null;
  const c = parseComp(id); if (!c) return null;
  if (c.kind === 'mixer') return tr._mix[(c.l * tr.T + t) * NMIX() + c.idx];
  return tr._ffn[(c.l * tr.T + t) * NFFN() + c.idx];
}
async function runTrace(prompt, opts = {}) {
  S.busy = 'Generating with hooks…'; renderStatus();
  const btn = $('#runTrace'); if (btn) { btn.disabled = true; btn.innerHTML = '<span class="spin"></span> Running'; }
  try {
    const tr = await api('/trace', { prompt, max_new: opts.max_new || 160, think: !!opts.think, frozen: S.applyFreeze ? P().frozen : {}, steer: S.steer ? [S.steer] : [] });
    S.traces.unshift(tr); if (S.traces.length > 12) S.traces.pop();
    S.tok = tr.n_prompt; setTrace(tr);
    S.bpHits = [];
  } catch (e) { toast(e.message, true); }
  S.busy = null; renderStatus(); renderSidebar();
}

/* =================================================================== START (guided walkthrough for newcomers) */
const SUGGEST = [['A fact', 'What is the capital of France?'], ['Math', 'What is 17 times 23?'], ['Code', 'Write a Python function that reverses a string.'],
  ['Translation', 'Translate "good morning" into French.'], ['Creative', 'Write a haiku about the ocean.']];
const pct = (p) => (p >= 0.995 ? '>99' : p < 0.01 ? (p > 0 ? '<1' : '0') : Math.round(p * 100)) + '%';
const q = (s) => `“${esc(String(s).trim() || s)}”`;
function partKind(id) { const c = parseComp(id); return c.kind === 'mixer' ? (isAttn(c.l) ? 'context reader' : 'memory reader') : MOE() ? 'expert' : 'knowledge group'; }
function partName(id) { const lb = labelOf(id), sym = symName(id); return sym || (lb && lb.cat ? (lb.cat === 'circuit' ? lb.label : CATN[lb.cat]) : null); }
async function homeAsk(prompt) {
  prompt = (prompt || '').trim(); if (!prompt) return;
  S.home = { prompt, busy: 'run' }; if (S.view === 'start') go('start');
  try {
    const tr = await api('/trace', { prompt, max_new: 60, frozen: {}, steer: [] });
    S.traces.unshift(tr); if (S.traces.length > 12) S.traces.pop(); setTrace(tr); renderSidebar();
    S.home = { prompt, tr };
    S.home.story = await api(`/trace/${tr.id}/story`);
  } catch (e) { toast(e.message, true); S.home = { prompt }; }
  if (S.view === 'start') { go('start'); const r = $('#hResult'); if (r) r.scrollIntoView({ behavior: 'smooth', block: 'start' }); }
}
const start = {
  html() {
    const st = S.struct, hp = HP(), H = S.home || {}, fam = st.family || {};
    const open = localStorage.getItem('periscope.primer') !== 'closed';
    const step = H.exp ? 3 : H.story ? 2 : H.tr ? 2 : 1;
    const ex = H.tr ? H.tr.pieces.slice(H.tr.n_prompt, H.tr.n_prompt + 9).filter((p, i) => !H.tr.special[H.tr.n_prompt + i]) : ['What', ' is', ' the', ' capital', ' of', ' France', '?'];
    return `
    <div class="vhead"><div><h1>Look inside ${esc(st.name)}</h1><p>${esc(fam.plain || '')}</p></div>
      <div class="tools"><button class="btn sm" id="togglePrimer">${open ? 'Hide' : 'Show'} the 60-second explainer</button></div></div>
    <div id="jobBanner" class="jobline">${jobHtml()}</div>
    <div class="hsteps">${[['Ask it something', 1], ['See how it picked a word', 2], ['Change one part and see what happens', 3]].map(([t, n]) => `<div class="hstep ${step > n ? 'done' : step === n ? 'cur' : ''}"><b>${step > n ? '✓' : n}</b>${t}</div>`).join('<span class="step-ar">→</span>')}</div>
    ${open ? `<div class="panel primer"><div class="panel-h"><span>How a language model works, in 60 seconds</span><span class="r">using ${esc(st.name)}'s real numbers · hover underlined words for more</span></div>
      <div class="pflow">
        <div class="pstep"><div class="pn">1</div><h4>Your text</h4><p>You type a message. The model only ever does one thing: guess the next little piece of text.</p></div><div class="par">→</div>
        <div class="pstep"><div class="pn">2</div><h4>Cut into ${term('token', 'tokens')}</h4><div class="ptoks">${ex.map((p) => `<span>${esc(nl(p))}</span>`).join('')}</div><p>Words, word pieces and symbols. It knows ${term('vocab', fmt(hp.vocab))} of them.</p></div><div class="par">→</div>
        <div class="pstep"><div class="pn">3</div><h4>Turned into numbers</h4><p>Each token becomes a list of ${fmt(hp.d_model)} numbers (its ${term('embedding', 'embedding')}), a rough "meaning".</p></div><div class="par">→</div>
        <div class="pstep wide"><div class="pn">4</div><h4>Up through ${hp.layers} ${term('layer', 'layers')}</h4><p>Each layer does two things. Its ${st.n_mix} ${term('mixer', 'context readers')} look back at the earlier words, then ${MOE() ? `a ${term('router', 'router')} sends the token to ${st.top_k} of its ${st.experts} ${term('expert', 'experts')}` : `its ${term('ffn', 'knowledge groups')} (${fmt(hp.ffn)} neurons)`} add what they know. Every layer adds its notes to a shared ${term('residual', 'scratchpad')}.</p></div><div class="par">→</div>
        <div class="pstep"><div class="pn">5</div><h4>Pick the next token</h4><p>The top layer gives every token a ${term('probability', 'probability')}. The most likely one is written, and the whole thing repeats for the next token.</p></div>
      </div>
      <div class="pnote">Periscope lets you watch steps 4 and 5 as they happen, see which parts did the work, and switch parts off to find out what they are for. Nothing here changes the model on disk unless you choose to save a copy.</div></div>` : ''}
    <div class="panel ask"><div class="panel-h"><span><b class="stepn">1</b> Ask it something</span><span class="r">short questions work best on small models</span></div>
      <div class="pb"><div class="askrow"><textarea class="prompt" id="hPrompt" rows="2" spellcheck="false">${esc(H.prompt || SUGGEST[0][1])}</textarea><button class="btn primary big" id="hRun">${H.busy === 'run' ? '<span class="spin"></span> Thinking…' : 'Ask ▶'}</button></div>
      <div class="chips">${SUGGEST.map(([k, v]) => `<button class="chip" data-sug="${esc(v)}"><b>${k}</b> ${esc(v)}</button>`).join('')}</div></div></div>
    <div id="hResult">${H.tr ? homeResultHtml() : ''}</div>
    <div class="panel"><div class="panel-h"><span>Where to go next</span><span class="r">the other screens, from simplest to most advanced</span></div><div class="nextgrid">
      ${[['atlas', 'Atlas', 'The map: every part of the model on one screen, coloured by what it seems to do.'], ['trace', 'Trace', 'The full recording of a run: activity for every word, layer and part.'], ['skills', 'Skills', 'Quizzes that measure what the model is good at, and which layers and parts that skill lives in.'], ['debug', 'Debug', 'Breakpoints and step-through, like a code debugger, over a recorded run.'], ['transplant', 'Transplant', 'Boost a skill, nudge the model toward it, or copy it into another model.'], ['weights', 'Weights', 'Edit the raw numbers and save the result as a new Ollama model.']].map(([v, n, d]) => `<button class="nextcard" data-go="${v}"><b>${n} →</b><span>${d}</span></button>`).join('')}</div></div>`;
  },
  mount() {
    const run = () => homeAsk($('#hPrompt').value);
    $('#hRun').onclick = run;
    $('#hPrompt').onkeydown = (e) => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); run(); } };
    $('#togglePrimer').onclick = () => { const open = localStorage.getItem('periscope.primer') !== 'closed'; localStorage.setItem('periscope.primer', open ? 'closed' : 'open'); go('start'); };
    $('#main').onclick = async (e) => {
      if (e.target.closest('a[href="#"]')) e.preventDefault();
      const sug = e.target.closest('[data-sug]'); if (sug) { $('#hPrompt').value = sug.dataset.sug; run(); return; }
      const g = e.target.closest('[data-go]'); if (g) { go(g.dataset.go); return; }
      const w = e.target.closest('[data-j]'); if (w && S.home && S.home.tr) { await homeStory(+w.dataset.j); return; }
      const p = e.target.closest('[data-part]'); if (p) { select({ type: 'cell', id: p.dataset.part }); return; }
      const x = e.target.closest('[data-exp]'); if (x) { await homeExperiment(x.dataset.exp, x.dataset.arg); return; }
      if (e.target.id === 'hLabel') { startLabeling(); return; }
      if (e.target.id === 'hTrace') { S.tok = S.home.story ? S.home.story.j : S.tok; go('trace'); return; }
    };
  },
};
async function homeStory(j) {
  const H = S.home; if (!H || !H.tr) return;
  try { H.story = await api(`/trace/${H.tr.id}/story?j=${j}`); } catch (e) { toast(e.message, true); return; }
  const r = $('#hResult'); if (r) r.innerHTML = homeResultHtml();
}
function homeResultHtml() {
  const H = S.home, tr = H.tr, s = H.story;
  const cand = new Set(s ? s.candidates.map((c) => c.j) : []);
  let ans = '';
  for (let i = tr.n_prompt; i < tr.T; i++) {
    if (tr.special[i]) continue;
    const p = tr.pieces[i];
    ans += cand.has(i) ? `<span class="aw ${s && s.j === i ? 'on' : ''}" data-j="${i}">${esc(p)}</span>` : `<span>${esc(p)}</span>`;
  }
  return `
    <div class="panel"><div class="panel-h"><span><b class="stepn">2</b> Here is what it said</span><span class="r">${tr.T - tr.n_prompt} tokens in ${tr.seconds}s · <a href="#" id="hTrace" style="color:var(--accent2)">open the full recording in Trace</a></span></div>
      <div class="pb"><div class="answer">${ans}</div><div class="hint">👆 Click any highlighted word to see how the model came up with it.</div></div></div>
    ${s ? storyHtml(s) : ''}
    ${s ? experimentsHtml(s) : ''}`;
}
function storyHtml(s) {
  const L = s.n_layers, d = s.decided_at, word = s.word || s.token;
  const top10 = s.layers.findIndex((x) => x.rank <= 10);
  let txt = `To write ${q(s.token)}, the model passed everything so far up through all ${L} layers. `;
  if (s.word_pieces && s.word_pieces.length > 1) txt += `(It spells ${q(word)} as ${s.word_pieces.length} tokens: ${s.word_pieces.map((p) => q(p)).join(' + ')}. This is the ${['first', 'second', 'third', 'fourth'][s.piece_index] || 'next'} one.) `;
  if (top10 > 0) txt += `For the first ${top10} layers it wasn’t even among the model’s top 10 guesses. `;
  else if (top10 === 0) txt += 'It was among the top guesses from the very first layer, which is typical for predictable words. ';
  if (d != null) {
    txt += `From layer ${d} on it was the model’s number-one choice, and it finished at ${pct(s.final_p)} ${term('probability', 'confidence')}. `;
    txt += d >= 0.75 * (L - 1) ? 'That decision came late, near the top of the stack, which is typical for facts and real answers.' : d <= 0.3 * (L - 1) ? 'That decision came early: an easy, predictable token.' : 'That decision came in the middle layers.';
  }
  const W = 600, Hh = 150, bw = W / L;
  const bars = s.layers.map((x, l) => { const h = Math.max(1.5, x.p * (Hh - 24)), on = d != null && l >= d; return `<g><title>Layer ${l}: ${JSON.stringify(s.token)} at ${pct(x.p)} (guess #${x.rank}) · top guess ${JSON.stringify(x.top)} ${pct(x.top_p)}</title><rect x="${(l * bw + 1).toFixed(1)}" y="${(Hh - 16 - h).toFixed(1)}" width="${(bw - 2).toFixed(1)}" height="${h.toFixed(1)}" rx="2" fill="${on ? '#5ee1c9' : '#3a4a66'}"/></g>`; }).join('');
  const xl = s.layers.map((x, l) => (l % Math.ceil(L / 12) === 0 || l === L - 1) ? `<text x="${(l * bw + bw / 2).toFixed(1)}" y="${Hh - 3}" text-anchor="middle">${l}</text>` : '').join('');
  const mk = d != null ? `<line x1="${(d * bw).toFixed(1)}" x2="${(d * bw).toFixed(1)}" y1="4" y2="${Hh - 16}" stroke="#f2b84b" stroke-dasharray="3 3"/><text x="${(d > L * 0.6 ? d * bw - 4 : d * bw + 4).toFixed(1)}" y="13" fill="#f2b84b" text-anchor="${d > L * 0.6 ? 'end' : 'start'}">${d > L * 0.6 ? 'decided here →' : '← decided here'}</text>` : '';
  const pick = []; const nPick = Math.min(8, L); for (let i = 0; i < nPick; i++) pick.push(Math.round(i * (L - 1) / (nPick - 1)));
  const guesses = [...new Set(pick)].map((l) => { const x = s.layers[l], hit = x.top === s.token; return `<div class="gs ${hit ? 'hit' : ''}"><span>layer ${l}</span><b>${esc(JSON.stringify(x.top))}</b><i>${pct(x.top_p)}</i></div>`; }).join('');
  const comps = s.components.slice(0, 5).map((c) => { const lb = labelOf(c.id), col = lb && lb.cat ? CATC[lb.cat] : '#566'; const name = partName(c.id); return `<div class="prow"><span class="sdot" style="background:${col}"></span><div class="grow" data-part="${c.id}" style="cursor:pointer"><b>${name ? esc(name) : '<span class="dim">no clear specialty</span>'}</b><span>${partKind(c.id)} in layer ${parseComp(c.id).l} · <span class="mono">${c.id}</span>${lb && lb.label && lb.cat !== 'circuit' ? ` · fires on ${esc(lb.label.split(': ')[1] || '')}` : ''}</span></div><button class="btn sm" data-exp="off" data-arg="${c.id}">Turn off &amp; re-ask</button></div>`; }).join('');
  let experts = '';
  if (s.experts) {
    const strip = s.experts.map((row, l) => { const top = row[0]; if (!top) return ''; const id = compId(l, 'ffn', top.e), lb = labelOf(id), col = lb && lb.cat ? CATC[lb.cat] : '#4a5568'; return `<span class="xchip" data-part="${id}" style="background:${col}${lb && lb.cat ? '55' : ''};border-color:${col}" title="${esc(`Layer ${l}: expert ${top.e} did ${pct(top.w)} of the work${lb && lb.label ? ' · ' + lb.label : ''}. Others: ${row.slice(1).map((r) => r.e).join(', ')}`)}"><i>L${l}</i>${top.e}</span>`; }).join('');
    experts = `<div class="sub-h">Which ${term('expert', 'experts')} handled it</div><div class="muted" style="font-size:11.5px;margin-bottom:6px">In every layer the router sent this token to ${S.struct.top_k} of ${S.struct.experts} experts. Shown: the one doing the most work in each layer (hover for the rest, click to inspect).</div><div class="xstrip">${strip}</div>`;
  }
  return `<div class="story-grid">
    <div class="panel"><div class="panel-h"><span>How did it come up with ${q(word)}?</span><span class="r">${term('logit_lens', 'peeking at each layer')}</span></div><div class="pb">
      <p class="story">${txt}</p>
      <div class="sub-h">Its confidence in ${q(s.token)} after each layer</div>
      <svg class="lchart" viewBox="0 0 ${W} ${Hh}" preserveAspectRatio="none"><line x1="0" x2="${W}" y1="${Hh - 16}" y2="${Hh - 16}" stroke="#2a3344"/>${bars}${mk}<g class="xl">${xl}</g></svg>
      <div class="dim" style="font-size:10.5px;margin-top:2px">layer → · bar height = probability · hover a bar for details</div>
      <div class="sub-h">What it was guessing along the way</div><div class="guesses">${guesses}</div></div></div>
    <div class="panel"><div class="panel-h"><span>Which parts were busiest</span><span class="r">while choosing ${q(s.token)}</span></div><div class="pb">
      ${S.struct.labels ? '' : `<div class="banner sm"><div class="grow">Parts don’t have names yet. <b>Map the model</b> first: Periscope reads about 100 sample texts (code, math, facts, other languages…) through it and notes which parts react to which kind of text. Under a minute on small models.</div><button class="btn primary" id="hLabel">Map the model</button></div>`}
      <div class="plist">${comps}</div>
      <div class="dim" style="font-size:10.5px;margin-top:6px">“Busiest” means most active compared with its usual level. Click a part to read about it in the right-hand panel.</div>
      ${experts}</div></div>
  </div>`;
}
function experimentsHtml(s) {
  const H = S.home, L = s.n_layers, top = s.components[0], d = s.decided_at;
  let bestE = null; if (s.experts) s.experts.forEach((row, l) => { if (l >= L / 2 && row[0] && (!bestE || row[0].w > bestE.w)) bestE = { l, e: row[0].e, w: row[0].w }; });
  const labeled = !!S.struct.labels;
  const cards = [
    top && ['off', top.id, '🔌', 'Turn off the busiest part', `Switch off ${partKind(top.id)} <span class="mono">${top.id}</span>${partName(top.id) ? ` (${esc(partName(top.id))})` : ''} and ask again.`],
    d != null && ['skip', String(d), '⤳', `Skip layer ${d}`, 'Skip the layer where the model made up its mind, and see whether a later layer can still get there.'],
    bestE && ['block', compId(bestE.l, 'ffn', bestE.e), '⛔', `Block expert ${bestE.e} in layer ${bestE.l}`, `It did ${pct(bestE.w)} of that layer’s work for ${q(s.token)}. Blocking it forces the router to pick a different expert.`],
    ['steer', 'code', '🧭', 'Nudge it toward a topic', `Push the model’s “mood” toward a topic while it answers. ${labeled ? '' : '<b>Needs the model map first.</b>'}<select id="steerCat" class="inp" style="margin-top:6px;width:100%">${['code', 'math', 'fact', 'lang', 'reason', 'safety'].map((c) => `<option value="${c}" ${c === (H.steerCat || 'code') ? 'selected' : ''}>${CATN[c]}</option>`).join('')}</select>`],
    !labeled && ['label', '', '🗺', 'Map the whole model', 'Find out what every part responds to, so parts get names everywhere in the app.'],
    ['skills', '', '🎯', 'What is it good at?', 'Run short quizzes (code, math, facts, languages…) and see which layers each skill depends on.'],
  ].filter(Boolean);
  const res = H.exp;
  return `<div class="panel"><div class="panel-h"><span><b class="stepn">3</b> Try an experiment</span><span class="r">each one re-asks your question with one change, then compares the two answers</span></div>
    <div class="expgrid">${cards.map(([k, arg, ic, t, dsc]) => `<div class="expcard"><div class="ei">${ic}</div><b>${t}</b><span>${dsc}</span><button class="btn ${k === 'label' || k === 'skills' ? '' : 'primary'} sm" data-exp="${k}" data-arg="${esc(arg)}" ${H.busy === 'exp' ? 'disabled' : ''}>${k === 'skills' ? 'Open Skills' : k === 'label' ? 'Map it' : 'Run'}</button></div>`).join('')}</div>
    <div id="expRes">${H.busy === 'exp' ? '<div class="empty"><span class="spin"></span> Asking again with your change…</div>' : res ? expResultHtml(res) : ''}</div></div>`;
}
function diffSide(pieces, ops, side) {
  return ops.map((o) => { const [a, b] = side === 'a' ? o.a : o.b; const t = esc(pieces.slice(a, b).join('')); return o.op === 'equal' ? t : t ? `<mark class="${side === 'a' ? 'del' : 'ins'}">${t}</mark>` : ''; }).join('');
}
function expResultHtml(r) {
  const n = Math.max(1, r.n, r.patched ? r.patched.length : 0, r.changed), frac = r.changed / n;
  const what = r.kind === 'steer' ? 'the nudge' : r.kind === 'skip' ? 'that layer' : r.kind === 'block' ? 'that expert' : 'that part';
  const verdict = r.kind === 'steer'
    ? (r.changed === 0 ? 'No visible change: the nudge was too weak to move this answer. Try another topic, or a stronger push in the Transplant screen.'
      : frac < 0.5 ? `The nudge changed ${r.changed} of ${n} tokens. Compare the two answers: does the new one drift toward the topic?`
      : `The nudge took over: ${r.changed} of ${n} tokens changed. A push this strong can also scramble the text; in the Transplant screen you can set a gentler strength.`)
    : r.changed === 0
    ? `No change at all. For this question the model doesn’t need ${what}, or other parts cover for it. Models carry a lot of backup, so this is common.`
    : frac < 0.25 ? `A small change: ${r.changed} of ${n} tokens differ. ${what[0].toUpperCase() + what.slice(1)} matters a little here.`
    : `A big change: ${r.changed} of ${n} tokens differ. ${what[0].toUpperCase() + what.slice(1)} matters for this question.`;
  return `<div class="expres"><div class="exp-h"><b>${esc(r.title)}</b><span class="badge ${r.changed ? 'acc' : ''}">${r.changed ? `${r.changed} tokens changed` : 'no change'}</span></div>
    <div class="verdict">${verdict} <span class="dim">(${term('kl', 'prediction shift')}: ${r.kl}; 0 means identical)</span></div>
    <div class="cmp2"><div><h5>Normal</h5><div class="answer sm">${diffSide(r.baseline, r.ops, 'a')}</div></div><div><h5>With your change</h5><div class="answer sm">${diffSide(r.patched, r.ops, 'b')}</div></div></div>
    <div class="dim" style="font-size:10.5px">The change only lasted for this comparison; the model is back to normal.${r.keep ? ` <a href="#" data-exp="keep" data-arg="${esc(r.keep)}" style="color:var(--accent2)">Keep this part switched off for the other screens</a>` : ''}</div></div>`;
}
async function homeExperiment(kind, arg) {
  const H = S.home; if (!H || !H.tr) return;
  if (kind === 'skills') { go('skills'); return; }
  if (kind === 'label') { startLabeling(); return; }
  if (kind === 'keep') { await toggleFreeze(arg); toast(`${arg} stays switched off (❄) in Trace, Debug and Skills until you unfreeze it`); return; }
  let frozen = {}, steer = [], title = '', keep = null;
  if (kind === 'off') { frozen = { [arg]: 'zero' }; title = `With ${partKind(arg)} ${arg} switched off`; keep = arg; }
  else if (kind === 'block') { frozen = { [arg]: 'zero' }; title = `With expert ${parseComp(arg).idx} in layer ${parseComp(arg).l} blocked`; keep = arg; }
  else if (kind === 'skip') { frozen = { ['layer:' + arg]: 'zero' }; title = `With layer ${arg} skipped`; }
  else if (kind === 'steer') {
    if (!S.struct.labels) { toast('Map the model first (it builds the topic directions)', true); return; }
    const cat = ($('#steerCat') || {}).value || 'code', layer = Math.round(HP().layers * 0.45);
    H.steerCat = cat; steer = [{ cat, layer, k: 4 }]; title = `Nudged toward ${CATN[cat]} at layer ${layer}`;
  }
  H.busy = 'exp'; const er = $('#expRes'); if (er) er.innerHTML = '<div class="empty"><span class="spin"></span> Asking again with your change…</div>';
  try { const r = await api('/compare', { prompt: H.prompt, frozen, steer, max_new: 60 }); H.exp = { ...r, title, keep, kind }; }
  catch (e) { toast(e.message, true); }
  H.busy = null;
  const box = $('#hResult'); if (box) { box.innerHTML = homeResultHtml(); const x = $('#expRes'); if (x) x.scrollIntoView({ behavior: 'smooth', block: 'nearest' }); }
}

/* =================================================================== ATLAS */
function cellBg(id) {
  const lb = labelOf(id);
  if (S.colorBy === 'label') return lb && lb.cat ? CATC[lb.cat] + aHex(.3 + .7 * lb.conf) : '#1a212c';
  if (S.colorBy === 'activation') { const a = S.trace ? traceAct(id, S.tok) : 0; return heat(a || 0); }
  if (frozenSpec(id)) return '#5ee1c9';
  if (symName(id)) return '#f2b84b';
  return '#161c26';
}
function editedLayers() { const s = new Set(); for (const e of P().edits) { const m = /^blk\.(\d+)\./.exec(e.tensor); if (m) s.add(+m[1]); } return s; }
const atlas = {
  html() {
    const hp = HP(), L = LAB();
    const nA = S.struct.layers.filter((x) => x.type === 'attn').length;
    const counts = {}; let unl = 0;
    if (L) for (const v of Object.values(L)) { if (v.cat) counts[v.cat] = (counts[v.cat] || 0) + 1; else unl++; }
    return `
    <div class="vhead"><div><h1>Model Atlas</h1><p>${S.plain ? `Every part of ${esc(S.struct.name)} on one screen. Columns are its ${term('layer', hp.layers + ' layers')}, run left to right (${typeLegend()}). Top rows: ${NMIX()} ${term('mixer', 'context readers')} per layer. Bottom rows: ${MOE() ? `${NFFN()} ${term('expert', 'experts')} per layer (the ${term('router', 'router')} sends each word to ${S.struct.top_k} of them)` : `${NFFN()} ${term('ffn', 'knowledge groups')} of ${S.struct.ffn_group_size} neurons`}. Colour = ${term('label', 'what it seems to do')}.` : `${esc(S.struct.name)} · ${hp.layers} blocks (${typeLegend()}). Rows are ${NMIX()} mixer heads${S.struct.layers[0].type === 'deltanet' ? ' (DeltaNet key groups / attention query heads)' : ''}, then ${MOE() ? `${NFFN()} experts (top-${S.struct.top_k} routing)` : `${NFFN()} FFN neuron clusters of ${S.struct.ffn_group_size}${L && S.struct.labels.clustered ? ', grouped by function' : ''}`}.`}</p></div>
      <div class="tools"><div class="seg" id="colorBy">${(S.plain ? [['label', 'What each part does'], ['activation', 'Activity for selected word'], ['edits', 'Your changes']] : [['label', 'Function labels'], ['activation', 'Activation · current trace'], ['edits', 'Freezes & symbols']]).map(([k, n]) => `<button data-k="${k}" class="${S.colorBy === k ? 'on' : ''}">${n}</button>`).join('')}</div></div></div>
    <div id="jobBanner">${jobHtml()}</div>
    ${L ? '' : `<div class="banner"><div class="grow"><b>Not labeled yet.</b> Labeling runs a built-in corpus through the model, scores every neuron and head for what it responds to, groups FFN neurons into functional clusters, and tests heads for induction / previous-token behaviour. It takes under a minute on small models.</div><button class="btn primary" id="labelBtn">Label components</button></div>`}
    ${S.colorBy === 'activation' && !S.trace ? '<div class="banner">Run a trace first (Trace view) to color the map by activation.</div>' : ''}
    <div class="legend" id="legend">${CATS.map((c) => `<button class="lg ${S.catOn.has(c) ? '' : 'off'}" data-k="${c}"><i style="background:${CATC[c]}"></i>${CATN[c]}<span>${counts[c] || 0}</span></button>`).join('')}<span class="lg-unl"><i></i>Unlabeled <span class="mono">${L ? unl : '—'}</span></span>
      ${S.colorBy === 'activation' && S.trace ? `<span class="badge acc">token ${esc(JSON.stringify(S.trace.pieces[S.tok]))} · trace “${esc(S.trace.prompt.slice(0, 30))}”</span>` : ''}
      ${L ? '<button class="btn sm" id="relabel" style="margin-left:auto">Re-run labeling</button>' : ''}</div>
    <div class="panel">
      <div class="flowline"><span class="fnode">token_embd<br><b>${fmt(hp.vocab)} × ${fmt(hp.d_model)}</b><em>${esc((S.struct.global.find((g) => g.name === 'token_embd.weight') || {}).dtype || '')}</em></span><span class="farrow">→</span><span class="fmid">${S.plain ? `words in → ${term('residual', 'shared scratchpad')} flows up through ${hp.layers} layers → next word out · click a column number to open that layer` : `residual stream · d_model ${fmt(hp.d_model)} · ${hp.layers} blocks · click a column header to inspect a layer`}</span><span class="farrow">→</span><span class="fnode">output_norm → LM head<br><b>${S.struct.tied_embeddings ? 'tied to token_embd' : 'output.weight'}</b><em>F32</em></span></div>
      <div class="atlas" id="atlas" style="grid-template-columns:62px repeat(${hp.layers},minmax(0,1fr))"></div>
    </div>
    <div class="panel" id="blockDetail"></div>`;
  },
  mount() {
    drawAtlas(); drawBlock();
    $('#colorBy').onclick = (e) => { const b = e.target.closest('button'); if (b) { S.colorBy = b.dataset.k; go('atlas'); } };
    $('#legend').onclick = (e) => {
      if (e.target.id === 'relabel') { startLabeling(); return; }
      const b = e.target.closest('.lg'); if (!b) return; const k = b.dataset.k;
      if (e.altKey || e.metaKey) S.catOn = new Set([k]); else S.catOn.has(k) ? S.catOn.delete(k) : S.catOn.add(k);
      go('atlas');
    };
    const lb = $('#labelBtn'); if (lb) lb.onclick = startLabeling;
    const A = $('#atlas');
    A.onmousemove = (e) => { const t = e.target.closest('.ac'); if (t) showTip(e, cellTip(t.dataset.id)); else hideTip(); };
    A.onmouseleave = hideTip;
    A.onclick = (e) => {
      const t = e.target.closest('.ac'); if (t) { select({ type: 'cell', id: t.dataset.id }); return; }
      const h = e.target.closest('.ah'); if (h) select({ type: 'layer', l: +h.dataset.l });
    };
  },
  onSelect() { drawAtlas(); drawBlock(); },
};
function cellTip(id) {
  const c = parseComp(id), lb = labelOf(id), sym = symName(id), fz = frozenSpec(id);
  const kind = c.kind === 'mixer' ? (isAttn(c.l) ? `${tyN(c.l)} head` : 'DeltaNet key group') : MOE() ? `Expert ${c.idx} (1 of ${S.struct.experts}; ${S.struct.top_k} run per word)` : `FFN neuron cluster (${S.struct.ffn_group_size} neurons)`;
  const act = S.trace ? traceAct(id, S.tok) : null;
  return `<b>${id}</b>${sym ? ` <span class="sym" style="color:var(--warn)">${esc(sym)}</span>` : ''}
    <div>${lb && lb.cat ? `<span style="color:${CATC[lb.cat]}">■</span> ${esc(lb.label)} <span class="s">(${(lb.conf * 100) | 0}%)</span>` : '<span class="s">Unlabeled</span>'}</div>
    <div class="s">${kind}${act != null ? ` · act on ${esc(JSON.stringify(S.trace.pieces[S.tok]))} ${act.toFixed(2)}` : ''}</div>${fz ? `<div style="color:var(--accent)">❄ ${fz.mode}${fz.mode === 'scale' || fz.mode === 'amplify' ? ' ×' + fz.k : ''}</div>` : ''}`;
}
function drawAtlas() {
  const hp = HP(), L = LAB();
  const ed = editedLayers();
  let h = '<div></div>';
  for (let l = 0; l < hp.layers; l++) h += `<div class="ah ${isAttn(l) ? 'attn' : ''} ${S.layer === l ? 'on' : ''}" data-l="${l}" title="${ed.has(l) ? 'has weight edits' : ''}"><b>${tyL(l)}</b>${l}${ed.has(l) ? '<span style="color:var(--danger)">•</span>' : ''}</div>`;
  const NM = NMIX(), NF = NFFN();
  for (let r = 0; r < NM + NF; r++) {
    if (r === NM) h += '<div class="asep"></div>';
    const kind = r < NM ? 'mixer' : 'ffn', idx = r < NM ? r : r - NM;
    const fl = MOE() ? 'e' : 'c';
    const lab = r === 0 ? (S.plain ? 'READERS' : 'MIXER h0') : r === NM ? (MOE() ? (S.plain ? 'EXPERTS' : 'EXPERT e0') : (S.plain ? 'KNOWLEDGE' : 'FFN c0')) : r < NM ? (r % 4 === 0 ? 'h' + r : '') : ((r - NM) % 4 === 0 ? fl + (r - NM) : '');
    h += `<div class="al ${r === 0 || r === NM ? 'sec' : ''}">${lab}</div>`;
    for (let l = 0; l < hp.layers; l++) {
      const id = compId(l, kind, idx), lb = L && L[id];
      const cls = ['ac'];
      if (S.sel && S.sel.type === 'cell' && S.sel.id === id) cls.push('sel');
      if (frozenSpec(id) && S.colorBy !== 'edits') cls.push('fz');
      if (symName(id)) cls.push('sym');
      if (S.colorBy === 'label' && lb && lb.cat && !S.catOn.has(lb.cat)) cls.push('dimd');
      if (S.colorBy === 'label' && (!lb || !lb.cat) && S.catOn.size < CATS.length) cls.push('dimd');
      if (P().frozen['layer:' + l]) cls.push('dimd');
      h += `<div class="${cls.join(' ')}" data-id="${id}" style="background:${cellBg(id)}"></div>`;
    }
  }
  $('#atlas').innerHTML = h;
}
const ORDER = ['attn_norm', 'attn_q', 'attn_k', 'attn_v', 'attn_qkv', 'attn_gate', 'attn_q_norm', 'attn_k_norm', 'ssm_conv1d', 'ssm_alpha', 'ssm_beta', 'ssm_a', 'ssm_dt', 'ssm_norm', 'attn_output', 'ssm_out', 'post_attention_norm', 'ffn_gate', 'ffn_up', 'ffn_down'];
function drawBlock() {
  const l = S.layer, Ld = S.struct.layers[l], L = LAB();
  const tn = (s) => s.split('.').slice(2).join('.').replace('.weight', '');
  const byShort = Object.fromEntries(Ld.tensors.map((t) => [tn(t.name), t]));
  const edited = new Set(P().edits.map((e) => e.tensor));
  const box = (k, cls) => { const t = byShort[k]; if (!t) return ''; const ed = edited.has(t.name); return `<div class="tbox ${cls} ${ed ? 'edited' : ''}" data-t="${t.name}"><b>${k}</b><span>${t.shape.join('×')} · ${t.dtype}${ed ? ' · edited' : ''}</span></div>`; };
  const op = (a, b = '') => `<div class="tbox op"><b>${a}</b>${b ? `<span>${b}</span>` : ''}</div>`;
  const ar = '<div class="barrow">→</div>', st = (...x) => `<div class="bstage">${x.filter(Boolean).join('')}</div>`;
  const hp = HP();
  const arch = S.struct.arch;
  let mix, ffnPart;
  if (arch === 'qwen35') {
    mix = Ld.type === 'attn'
      ? [st(box('attn_norm', 'mix')), ar, st(box('attn_q', 'mix'), box('attn_k', 'mix'), box('attn_v', 'mix')), ar, st(box('attn_q_norm', 'mix'), box('attn_k_norm', 'mix')), ar, st(op('Softmax attention', `GQA ${hp.heads} q / ${hp.kv_heads} kv · RoPE ${hp.rope_dim}d · gated`)), ar, st(box('attn_output', 'mix'))]
      : [st(box('attn_norm', 'mix')), ar, st(box('attn_qkv', 'mix'), box('attn_gate', 'mix')), ar, st(box('ssm_conv1d', 'mix')), ar, st(op('Gated Δ-rule recurrence', `${hp.ssm_key_heads} key heads · ${hp.ssm_value_heads} v-heads · state ${hp.ssm_state}`), box('ssm_alpha', 'mix'), box('ssm_beta', 'mix')), ar, st(box('ssm_norm', 'mix')), ar, st(box('ssm_out', 'mix'))];
    ffnPart = [st(box('post_attention_norm', 'ffn')), ar, st(box('ffn_gate', 'ffn'), box('ffn_up', 'ffn')), ar, st(op('SwiGLU', fmt(hp.ffn) + ' neurons')), ar, st(box('ffn_down', 'ffn')), ar, st(op('⊕ residual'))];
  } else if (arch === 'gemma3') {
    mix = [st(box('attn_norm', 'mix')), ar, st(box('attn_q', 'mix'), box('attn_k', 'mix'), box('attn_v', 'mix')), ar, st(box('attn_q_norm', 'mix'), box('attn_k_norm', 'mix')), ar,
      st(op(Ld.type === 'local' ? 'Sliding-window attention' : 'Global attention', `${Ld.type === 'local' ? `last ${hp.sliding_window} tokens · RoPE base ${fmt(hp.rope_base_local)}` : `all tokens · RoPE base ${fmt(hp.rope_base)}`} · ${hp.heads} q / ${hp.kv_heads} kv`)), ar, st(box('attn_output', 'mix')), ar, st(box('post_attention_norm', 'mix'))];
    ffnPart = [st(box('ffn_norm', 'ffn')), ar, st(box('ffn_gate', 'ffn'), box('ffn_up', 'ffn')), ar, st(op('GeGLU', fmt(hp.ffn) + ' neurons')), ar, st(box('ffn_down', 'ffn')), ar, st(box('post_ffw_norm', 'ffn')), ar, st(op('⊕ residual'))];
  } else {
    mix = [st(box('attn_norm', 'mix')), ar, st(box('attn_q', 'mix'), box('attn_k', 'mix'), box('attn_v', 'mix')), ar, st(op('Softmax attention', `GQA ${hp.heads} q / ${hp.kv_heads} kv · RoPE ${hp.rope_dim}d`)), ar, st(box('attn_output', 'mix')), ar, st(op(`× ${hp.residual_scale || 1}`))];
    ffnPart = [st(box('ffn_norm', 'ffn')), ar, st(box('ffn_gate_inp', 'ffn'), op('Router', `top ${S.struct.top_k} of ${S.struct.experts}`)), ar, st(box('ffn_gate_exps', 'ffn'), box('ffn_up_exps', 'ffn')), ar, st(op('SwiGLU experts', `${S.struct.experts} × ${fmt(hp.expert_ffn || hp.ffn)} neurons`)), ar, st(box('ffn_down_exps', 'ffn')), ar, st(op(`× ${hp.residual_scale || 1} ⊕ residual`))];
  }
  const flow = [...mix, ar, st(op('⊕ residual')), ar, ...ffnPart].join('');
  const cols = [];
  for (let r = 0; r < NMIX(); r++) cols.push(compId(l, 'mixer', r));
  for (let g = 0; g < NFFN(); g++) cols.push(compId(l, 'ffn', g));
  const nLab = L ? cols.filter((c) => L[c] && L[c].cat).length : 0;
  const cc = {}; if (L) cols.forEach((c) => { const x = L[c]; if (x && x.cat) cc[x.cat] = (cc[x.cat] || 0) + 1; });
  const top = Object.entries(cc).sort((a, b) => b[1] - a[1]).slice(0, 3);
  const bypass = !!P().frozen['layer:' + l];
  $('#blockDetail').innerHTML = `<div class="bd-head"><div><h2>Layer ${l} · ${S.struct.arch === 'qwen35' ? (Ld.type === 'attn' ? 'Full attention (gated, GQA)' : 'Gated DeltaNet (linear attention)') : tyN(l)}</h2>
    <div class="meta">${fmt(Ld.params)} params · ${Ld.tensors.length} tensors${L ? ` · ${nLab}/${cols.length} components labeled · ${top.map(([k, n]) => `<span style="color:${CATC[k]}">${CATN[k]}</span> ${n}`).join(', ')}` : ''}</div></div>
    <div class="tools"><button class="btn sm ${bypass ? 'on' : ''}" data-a="skipL">⤳ ${bypass ? 'Un-bypass' : 'Bypass'} layer</button><button class="btn sm" data-a="wL">▦ Open weights</button><button class="btn sm" data-a="skL">◎ Sweep skills</button></div></div>
    ${S.plain ? `<div class="pb plainsum" style="padding-top:0">${PL.layerBlurb(Ld.type, l, HP().layers)}</div>` : ''}
    <div class="bflow">${flow}</div>`;
  $('#blockDetail').onclick = async (e) => {
    const t = e.target.closest('.tbox[data-t]'); if (t) { S.tensor = t.dataset.t; S.wsel = null; S.wgroup = null; go('weights'); return; }
    const b = e.target.closest('[data-a]'); if (!b) return;
    if (b.dataset.a === 'wL') { S.tensor = ffnDown(l); S.wgroup = null; S.wsel = null; go('weights'); }
    else if (b.dataset.a === 'skL') go('skills');
    else { const fz = { ...P().frozen }; if (fz['layer:' + l]) delete fz['layer:' + l]; else fz['layer:' + l] = { mode: 'bypass', k: 0 }; await saveProject({ frozen: fz }); drawAtlas(); drawBlock(); toast(fz['layer:' + l] ? `Layer ${l} bypassed in traces & tests` : `Layer ${l} restored`); }
  };
}

/* =================================================================== TRACE */
const trace = {
  html() {
    const tr = S.trace;
    return `
    <div class="vhead"><div><h1>Trace</h1><p>Run a chat through the model with hooks on every block. See which heads and neuron clusters fire for each token, and what each layer predicts will come next.</p></div>
      <div class="tools">${S.steer ? `<span class="badge acc">steering: ${CATN[S.steer.cat]} @ L${S.steer.layer} ×${S.steer.k} <a href="#" id="unsteer" style="color:inherit">✕</a></span>` : ''}</div></div>
    <div class="grid2">
      <div>
        <div class="panel composer">
          <div class="msg"><span class="who">You</span><textarea class="prompt" id="prompt" rows="2" spellcheck="false">${esc(tr ? tr.prompt : 'Write a Python function that checks whether a number is prime.')}</textarea></div>
          <div class="composer-bar"><label>Max tokens <input class="inp" id="maxNew" type="number" value="160" min="1" max="1024" style="width:70px"></label><label><input type="checkbox" id="think">Thinking</label><label><input type="checkbox" id="applyFz" ${S.applyFreeze ? 'checked' : ''}>Apply <span id="nFz">${Object.keys(P().frozen).length}</span> freezes</label><span class="spacer"></span><button class="btn primary" id="runTrace">▶ Run trace</button></div>
        </div>
        ${tr ? `
        <div class="panel"><div class="panel-h"><span>Model output · ${tr.T - tr.n_prompt} tokens</span><span class="r">click any token · ${tr.tps} tok/s · <a href="#" id="togglePrompt" style="color:var(--accent2)">${S.showPrompt ? 'hide' : 'show'} prompt</a></span></div><pre class="tokens" id="tokens"></pre></div>
        <div class="panel"><div class="panel-h"><span>${term('heatmap', N('Activity heatmap · layer × token'))}</span><span class="r">mean normalized activity of all components${Object.keys(tr.frozen || {}).length ? ' · ❄ = layer has frozen parts' : ''}</span></div><div class="hm-wrap" id="hmWrap"><canvas id="hm"></canvas></div></div>
        ${MOE() ? `<div class="panel"><div class="panel-h"><span>${term('router', PT('Which experts handled', 'Expert routing for'))} <code id="routeTok" style="text-transform:none"></code></span><span class="r">${PT(`each layer sends the word to ${S.struct.top_k} of its ${S.struct.experts} experts · width = share of the work`, `top-${S.struct.top_k} of ${S.struct.experts} · router weight`)}</span></div><div id="route" class="route"></div>
          <div class="panel-h" style="border-top:1px solid var(--line)"><span>${PT('How often each expert was used across the whole answer', 'Expert usage over generated tokens')}</span><span class="r">${PT('rows = layers, columns = experts · click a square to inspect it', 'layer × expert · fraction of tokens routed')}</span></div><div class="hm-wrap"><canvas id="usage"></canvas></div></div>`
        : `<div class="panel"><div class="panel-h"><span>${term('dense', PT('Experts', 'Expert routing'))}</span><span class="badge">dense model</span></div><div class="moe-note" style="padding-bottom:12px">${esc(S.struct.name)} is a dense model: every word goes through every part, so there is no expert router to show. Open a mixture-of-experts model (for example <code>granite3.1-moe:1b</code>) to see which experts each word is sent to.</div></div>`}`
        : '<div class="banner">Run a trace to capture activations for every token, layer, head and neuron cluster.</div>'}
      </div>
      <div>${tr ? `
        <div class="panel"><div class="panel-h"><span>${term('activation', N('Fired on'))} <code id="tokName" style="text-transform:none"></code></span><span class="r">top components</span></div><div id="fired"><div class="empty"><span class="spin"></span></div></div></div>
        <div class="panel"><div class="panel-h"><span>${term('logit_lens', N('Logit lens'))}</span><span class="r">${PT('its best guess for the next word, layer by layer', 'next-token guess at each layer')}</span></div><div id="lens" style="padding:6px 0"><div class="empty"><span class="spin"></span></div></div></div>` : ''}
      </div>
    </div>`;
  },
  mount() {
    $('#runTrace').onclick = async () => { await runTrace($('#prompt').value, { max_new: +$('#maxNew').value || 160, think: $('#think').checked }); go('trace'); };
    $('#prompt').onkeydown = (e) => { if (e.key === 'Enter' && (e.metaKey || e.ctrlKey)) $('#runTrace').click(); };
    $('#applyFz').onchange = (e) => { S.applyFreeze = e.target.checked; };
    const us = $('#unsteer'); if (us) us.onclick = (e) => { e.preventDefault(); S.steer = null; go('trace'); renderStatus(); };
    if (!S.trace) return;
    $('#togglePrompt').onclick = (e) => { e.preventDefault(); S.showPrompt = !S.showPrompt; go('trace'); };
    drawTokens(); drawHM(); drawFired(); drawLens(); drawRoute(); drawUsage();
    $('#tokens').onclick = (e) => { const t = e.target.closest('.tk'); if (t) pickTok(+t.dataset.i); };
  },
  onSelect() { if (S.trace) drawFired(); },
};
function pickTok(i) { S.tok = i; S.cursor.t = i; drawTokens(); drawHM(); drawFired(); drawLens(); drawRoute(); renderInspector(); }
function routeAt(tr, l, t) { const E = S.struct.experts, o = (l * tr.T + t) * E, r = []; for (let e = 0; e < E; e++) { const w = tr._route[o + e]; if (w > 0) r.push({ e, w }); } return r.sort((a, b) => b.w - a.w); }
function drawRoute() {
  const tr = S.trace, el = $('#route'); if (!el || !tr || !tr.route) return;
  if (!tr._route) tr._route = f16(tr.route);
  const t = S.tok; // experts that processed this token (same position as the other Trace panels)
  $('#routeTok').textContent = JSON.stringify(tr.pieces[S.tok]);
  let h = '';
  for (let l = 0; l < tr.L; l++) {
    h += `<div class="rrow"><span class="mono dim">L${l}</span><div class="rchips">${routeAt(tr, l, t).map(({ e, w }) => { const id = compId(l, 'ffn', e), lb = labelOf(id), col = lb && lb.cat ? CATC[lb.cat] : '#4a5568'; return `<span class="xchip ${S.sel && S.sel.id === id ? 'on' : ''}" data-id="${id}" style="flex:${(w * 100).toFixed(1)} 1 0;background:${col}${lb && lb.cat ? '55' : ''};border-color:${col}" title="${esc(`Expert ${e} · ${(w * 100).toFixed(0)}% of this layer's work${lb && lb.label ? ' · ' + lb.label : ''}`)}">${e}</span>`; }).join('')}</div></div>`;
  }
  el.innerHTML = h + `<div class="dim" style="font-size:10.5px;padding:6px 2px 0">${PT('Each row is a layer. Every chip is one expert this word was sent to; wider = it did more of the work. Colour = the expert’s label (grey = no clear specialty).', 'Chip width ∝ normalized router weight; colour = expert label.')}</div>`;
  el.onclick = (e) => { const c = e.target.closest('.xchip'); if (c) select({ type: 'cell', id: c.dataset.id }); };
}
function drawUsage() {
  const tr = S.trace, cv = $('#usage'); if (!cv || !tr || !tr.route) return;
  if (!tr._route) tr._route = f16(tr.route);
  const E = S.struct.experts, L = tr.L, a = tr.n_prompt - 1, b = tr.T - 1, n = Math.max(1, b - a);
  const W = Math.max(320, cv.parentElement.clientWidth - 24), lw = 30, cw = (W - lw) / E, ch = Math.max(5, Math.min(9, 240 / L));
  const c = setupCanvas(cv, W, L * ch + 14); c.font = '9px ui-monospace,monospace';
  const U = new Float32Array(L * E);
  for (let l = 0; l < L; l++) for (let t = a; t < b; t++) for (let e = 0; e < E; e++) if (tr._route[(l * tr.T + t) * E + e] > 0) U[l * E + e] += 1 / n;
  for (let l = 0; l < L; l++) { c.fillStyle = '#5a6476'; if (l % 4 === 0 || l === L - 1) c.fillText('L' + l, 0, l * ch + ch); for (let e = 0; e < E; e++) { c.fillStyle = heat(U[l * E + e]); c.fillRect(lw + e * cw, l * ch, Math.max(1, cw - .5), ch - .5); } }
  c.fillStyle = '#8b95a7'; c.fillText('expert →', lw, L * ch + 11);
  const at = (ev) => { const r = cv.getBoundingClientRect(); return { e: Math.floor((ev.clientX - r.left - lw) / cw), l: Math.floor((ev.clientY - r.top) / ch) }; };
  cv.onmousemove = (ev) => { const p = at(ev); if (p.e >= 0 && p.e < E && p.l >= 0 && p.l < L) { const lb = labelOf(compId(p.l, 'ffn', p.e)); showTip(ev, `<b>L${p.l} · expert ${p.e}</b><div class="s">used for ${(U[p.l * E + p.e] * 100).toFixed(0)}% of the answer’s words${lb && lb.label ? '<br>' + esc(lb.label) : ''}</div>`); } else hideTip(); };
  cv.onmouseleave = hideTip;
  cv.onclick = (ev) => { const p = at(ev); if (p.e >= 0 && p.e < E && p.l >= 0 && p.l < L) select({ type: 'cell', id: compId(p.l, 'ffn', p.e) }); };
}
function tokRange() { const tr = S.trace; return S.showPrompt ? [0, tr.T] : [Math.min(tr.n_prompt, tr.T - 1), tr.T]; }
function drawTokens() {
  const tr = S.trace, [a, b] = tokRange();
  let h = '';
  for (let i = a; i < b; i++) {
    const p = tr.pieces[i], sp = tr.special[i], pr = i < tr.n_prompt;
    const txt = sp ? p : p;
    h += `<span class="tk ${S.tok === i ? 'on' : ''} ${pr ? 'pr' : ''} ${sp ? 'sp' : ''}" data-i="${i}">${sp ? esc(p) : esc(txt)}</span>`;
  }
  $('#tokens').innerHTML = h;
}
function drawHM() {
  const tr = S.trace, [a, b] = tokRange(), n = b - a, L = tr.L;
  const wrap = $('#hmWrap'), W = Math.max(420, wrap.clientWidth - 24), lw = 30, cw = (W - lw) / n, ch = Math.max(5, Math.min(9, 300 / L)), H = L * ch + 16;
  const cv = $('#hm'), c = setupCanvas(cv, W, H);
  c.font = '9px ui-monospace,monospace';
  const fzL = new Set(Object.keys(tr.frozen || {}).map((id) => id.startsWith('layer:') ? +id.split(':')[1] : (parseComp(id) || {}).l));
  let mx = 0; for (let l = 0; l < L; l++) for (let t = a; t < b; t++) mx = Math.max(mx, tr._la[l * tr.T + t]);
  for (let l = 0; l < L; l++) {
    c.fillStyle = '#5a6476'; if (l % 4 === 0 || l === L - 1) c.fillText('L' + l, 0, l * ch + ch);
    if (fzL.has(l)) { c.fillStyle = '#5ee1c9'; c.fillRect(lw - 5, l * ch + 1, 2, ch - 2); }
    for (let t = a; t < b; t++) { c.fillStyle = heat(tr._la[l * tr.T + t] / (mx || 1)); c.fillRect(lw + (t - a) * cw, l * ch, Math.max(1, cw - .5), ch - .5); }
  }
  if (S.tok >= a && S.tok < b) { c.strokeStyle = '#fff'; c.lineWidth = 1.5; c.strokeRect(lw + (S.tok - a) * cw - .5, .5, cw, L * ch); }
  c.fillStyle = '#8b95a7'; c.fillText('token →', lw, H - 3);
  const at = (e) => { const r = cv.getBoundingClientRect(); return { t: a + Math.floor((e.clientX - r.left - lw) / cw), l: Math.floor((e.clientY - r.top) / ch) }; };
  cv.onclick = (e) => { const p = at(e); if (p.t >= a && p.t < b) pickTok(p.t); };
  cv.onmousemove = (e) => { const p = at(e); if (p.t >= a && p.t < b && p.l >= 0 && p.l < L) showTip(e, `<b>L${p.l}</b> · ${esc(JSON.stringify(tr.pieces[p.t]))}<div class="s">activity ${(tr._la[p.l * tr.T + p.t]).toFixed(2)} · ${tyN(p.l)}</div>`); else hideTip(); };
  cv.onmouseleave = hideTip;
}
async function drawFired() {
  const tr = S.trace, t = S.tok; if (!$('#fired')) return;
  $('#tokName').textContent = JSON.stringify(tr.pieces[t]);
  const key = tr.id + ':' + t;
  if (!S.firedCache[key]) { try { S.firedCache[key] = await api(`/trace/${tr.id}/fired?t=${t}&n=14`); } catch (e) { $('#fired').innerHTML = `<div class="empty err">${esc(e.message)}</div>`; return; } }
  if (S.tok !== t || !$('#fired')) return;
  $('#fired').innerHTML = S.firedCache[key].map(({ id, act }) => { const lb = labelOf(id); return `<div class="fired-row" data-id="${id}" style="${S.sel && S.sel.id === id ? 'background:var(--panel3)' : ''}"><span class="sdot" style="background:${lb && lb.cat ? CATC[lb.cat] : '#555'}"></span><span class="mono">${id}</span><span class="lab">${symName(id) ? `<span class="sym" style="color:var(--warn)">${esc(symName(id))}</span> · ` : ''}${esc((lb && lb.label) || PT('no clear specialty', 'unlabeled'))}</span><span class="bar"><i style="width:${clamp(act / 1.5) * 100}%;background:${lb && lb.cat ? CATC[lb.cat] : '#666'}"></i></span><button class="ibtn ${frozenSpec(id) ? 'on' : ''}" data-fz="${id}" title="Freeze (zero)">❄</button></div>`; }).join('');
  $('#fired').onclick = async (e) => { const f = e.target.closest('[data-fz]'); if (f) { await toggleFreeze(f.dataset.fz); drawFired(); return; } const r = e.target.closest('.fired-row'); if (r) select({ type: 'cell', id: r.dataset.id }); };
}
async function drawLens() {
  const tr = S.trace, t = S.tok; if (!$('#lens')) return;
  const key = tr.id + ':' + t;
  if (!S.lensCache[key]) { try { S.lensCache[key] = await api(`/trace/${tr.id}/lens?t=${t}&k=3`); } catch (e) { $('#lens').innerHTML = `<div class="empty err">${esc(e.message)}</div>`; return; } }
  if (S.tok !== t || !$('#lens')) return;
  const d = S.lensCache[key];
  const rows = d.rows.filter((r) => r.layer % 2 === 1 || r.layer === 0 || r.layer === tr.L - 1);
  $('#lens').innerHTML = rows.map((r) => { const top = r.top[0], hit = d.next && top.id === d.next.id; return `<div class="lens-row ${hit ? 'hit' : ''}" title="${esc(r.top.map((x) => JSON.stringify(x.piece) + ' ' + (x.p * 100).toFixed(1) + '%').join('  '))}"><span class="mono dim">L${r.layer}</span><span class="ty ${isAttn(r.layer) ? 'a' : 'd'}" style="font-family:var(--mono);font-size:10px">${tyL(r.layer)}</span><span class="tok">${esc(JSON.stringify(top.piece))}</span><span class="bar"><i style="width:${top.p * 100}%;background:${hit ? '#5ee1c9' : '#3a4660'}"></i></span></div>`; }).join('')
    + `<div class="lens-row" style="margin-top:4px"><span></span><span></span><span class="dim">actual next: <span class="mono" style="color:var(--text)">${d.next ? esc(JSON.stringify(d.next.piece)) : '(end)'}</span></span><span></span></div>`;
}

/* =================================================================== DEBUG */
const MODES = { zero: 'Zero (ablate)', mean: 'Mean-ablate', clamp: 'Pin on (clamp)', scale: 'Scale ×k', amplify: 'Amplify ×k' };
const debug = {
  html() {
    const tr = S.trace, p = P();
    if (!tr) return `<div class="vhead"><div><h1>Debugger</h1><p>Break on components, freeze or ablate parts, and step through a recorded forward pass layer by layer.</p></div></div><div class="banner"><div class="grow">The debugger replays a recorded trace. Run one first.</div><button class="btn primary" id="goTrace">Go to Trace</button></div>${frozenPanel()}`;
    const c = S.cursor;
    return `
    <div class="vhead"><div><h1>Debugger</h1><p>Break on components, freeze or ablate parts, and step through the recorded forward pass layer by layer. Named components act as debug symbols in conditions, e.g. <code>act(${esc(Object.values(p.symbols)[0] || 'L15.H13')}) &gt; 0.8</code>.</p></div></div>
    <div class="panel dbg-bar">
      <button class="btn" data-d="cont">▶ Continue to next hit</button><button class="btn" data-d="tok">⤼ Step token</button><button class="btn" data-d="layer">↧ Step layer</button><button class="btn" data-d="back">↥ Step back</button><button class="btn" data-d="restart">↺ Restart</button>
      <div class="dbg-status"><span class="pulse"></span>Paused · token ${c.t} <code>${esc(JSON.stringify(tr.pieces[c.t]))}</code> · layer ${c.l} (${tyN(c.l)}) · trace “${esc(tr.prompt.slice(0, 28))}”</div>
    </div>
    <div class="dbg-grid">
      <div>
        <div class="panel"><div class="panel-h"><span>${term('breakpoint', 'Breakpoints')}</span><span class="r">conditions: act(X) &gt; v · token == " x" · layer &gt;= n · cat(code) &gt; v · join with &amp;&amp;</span></div>
          ${p.breakpoints.map((b, i) => { const h = S.bpHits.find((x) => x.id === b.id); return `<div class="li"><span class="bpdot ${b.on ? '' : 'off'}" data-bp="${i}" style="cursor:pointer" title="toggle"></span><div class="grow"><div class="cond">${esc(b.cond)}</div><div class="sub">${b.id} · ${h ? (h.error ? `<span class="err">${esc(h.error)}</span>` : `${h.hits.length} hit${h.hits.length === 1 ? '' : 's'} in this trace${h.hits.length ? ' · first at token ' + h.hits[0].t + ' L' + h.hits[0].layer : ''}`) : '—'}</div></div><button class="ibtn" data-bpdel="${i}" title="Delete">✕</button></div>`; }).join('') || '<div class="empty">No breakpoints yet</div>'}
          <div class="bpin"><input class="inp" id="bpNew" placeholder='act(L15.H13) > 0.6 && layer >= 10'><button class="btn sm" id="addBp">+ Add</button></div></div>
        ${frozenPanel()}
        <div class="panel"><div class="panel-h"><span>Watch</span><span class="r">evaluated at the cursor token</span></div>
          <div id="watch"></div>
          <div class="bpin"><input class="inp" id="watchNew" placeholder="act(L14.G2)"><button class="btn sm" id="addWatch">+ Watch</button></div></div>
      </div>
      <div class="panel"><div class="panel-h"><span>${N('Layer stack')} · token ${c.t}</span><span class="r">one forward pass, like a call stack</span></div>
        <div class="ls-row ls-head"><span></span><span>layer</span><span></span><span>mixer Δ‖x‖</span><span>FFN Δ‖x‖</span><span>logit lens</span><span></span></div>
        <div id="lstack"><div class="empty"><span class="spin"></span></div></div></div>
    </div>
    <div class="panel"><div class="panel-h"><span>Output diff · baseline vs. with current freezes${S.steer ? ' + steering' : ''}</span><button class="btn sm primary" id="runDiff">Run diff on this prompt</button></div><div id="diff">${diffHtml()}</div></div>`;
  },
  mount() {
    const gt = $('#goTrace'); if (gt) { gt.onclick = () => go('trace'); bindFrozen(); return; }
    drawStack(); drawWatch(); bindFrozen(); evalBps();
    $('#main').onclick = async (e) => {
      const b = e.target.closest('[data-d]'); const tr = S.trace, c = S.cursor, L = tr.L;
      if (b) {
        const a = b.dataset.d;
        if (a === 'layer') { c.l++; if (c.l >= L) { c.l = 0; c.t = Math.min(c.t + 1, tr.T - 1); } }
        else if (a === 'back') { c.l--; if (c.l < 0) { c.l = L - 1; c.t = Math.max(0, c.t - 1); } }
        else if (a === 'tok') { c.t = Math.min(c.t + 1, tr.T - 1); c.l = 0; }
        else if (a === 'restart') { c.t = Math.max(0, tr.n_prompt - 1); c.l = 0; }
        else if (a === 'cont') {
          const all = S.bpHits.flatMap((h) => h.hits.map((x) => ({ ...x, id: h.id }))).sort((x, y) => x.t - y.t || x.layer - y.layer);
          const nx = all.find((x) => x.t > c.t || (x.t === c.t && x.layer > c.l));
          if (nx) { c.t = nx.t; c.l = nx.layer; toast(`${nx.id} hit at token ${nx.t}, layer ${nx.layer}`); } else toast('No more breakpoint hits in this trace');
        }
        S.tok = c.t; go('debug'); return;
      }
      const bp = e.target.closest('[data-bp]'); if (bp) { const bps = P().breakpoints.map((x, i) => i === +bp.dataset.bp ? { ...x, on: !x.on } : x); await saveProject({ breakpoints: bps }); go('debug'); return; }
      const bd = e.target.closest('[data-bpdel]'); if (bd) { const bps = P().breakpoints.filter((_, i) => i !== +bd.dataset.bpdel); await saveProject({ breakpoints: bps }); go('debug'); return; }
      if (e.target.id === 'addBp') { const v = $('#bpNew').value.trim(); if (!v) return; const bps = [...P().breakpoints, { id: 'BP-' + (P().breakpoints.length + 1), on: true, cond: v }]; await saveProject({ breakpoints: bps }); go('debug'); return; }
      if (e.target.id === 'addWatch') { const v = $('#watchNew').value.trim(); if (v) { S.watch.push(v); drawWatch(); } return; }
      const wd = e.target.closest('[data-wdel]'); if (wd) { S.watch.splice(+wd.dataset.wdel, 1); drawWatch(); return; }
      if (e.target.id === 'runDiff') runDiff();
    };
  },
};
function frozenPanel() {
  const fz = P().frozen;
  return `<div class="panel" id="frozenPanel"><div class="panel-h"><span>${term('freeze', N('Frozen components'))}</span><span class="r">${Object.keys(fz).length} active · applied to traces, diffs and skill tests</span></div>
    ${Object.entries(fz).map(([id, spec]) => { spec = typeof spec === 'string' ? { mode: spec, k: 1 } : spec; const lb = labelOf(id); const isL = id.startsWith('layer:');
      return `<div class="li"><span class="sdot" style="background:${lb && lb.cat ? CATC[lb.cat] : '#555'}"></span><div class="grow"><div class="cond">${isL ? 'Layer ' + id.split(':')[1] + ' (bypassed)' : esc(symName(id) || id)} <span class="dim">${isL ? '' : id}</span></div><div class="sub">${esc(isL ? 'residual passes straight through' : (lb && lb.label) || 'unlabeled')}</div></div>
      ${isL ? '' : `<select data-fm="${id}">${Object.entries(S.plain ? PL.MODES_PLAIN : MODES).map(([k, n]) => `<option value="${k}" ${k === spec.mode ? 'selected' : ''}>${n}</option>`).join('')}</select>${spec.mode === 'scale' || spec.mode === 'amplify' || spec.mode === 'clamp' ? `<input class="inp" data-fk="${id}" type="number" step="0.1" value="${spec.k}" style="width:56px">` : ''}`}
      <button class="ibtn" data-unfz="${id}" title="Unfreeze">✕</button></div>`; }).join('') || '<div class="empty">Nothing frozen. Use ❄ in the inspector or on a fired component.</div>'}</div>`;
}
function bindFrozen() {
  const fp = $('#frozenPanel'); if (!fp) return;
  fp.onclick = async (e) => { const u = e.target.closest('[data-unfz]'); if (u) { e.stopPropagation(); const fz = { ...P().frozen }; delete fz[u.dataset.unfz]; await saveProject({ frozen: fz }); go(S.view); } };
  fp.onchange = async (e) => {
    const fz = { ...P().frozen };
    if (e.target.dataset.fm) { const id = e.target.dataset.fm, old = frozenSpec(id); const mode = e.target.value; fz[id] = { mode, k: mode === 'amplify' ? 2 : mode === 'scale' ? 0.5 : old.k || 1 }; }
    if (e.target.dataset.fk) { const id = e.target.dataset.fk; fz[id] = { ...frozenSpec(id), k: +e.target.value }; }
    await saveProject({ frozen: fz }); go(S.view);
  };
}
async function evalBps() {
  if (!S.trace) return;
  try { S.bpHits = await api(`/trace/${S.trace.id}/breakpoints`, { breakpoints: P().breakpoints }); } catch (e) { S.bpHits = []; }
  if (S.view === 'debug') {
    // refresh hit annotations without losing the stack
    const html = debug.html(); const tmp = document.createElement('div'); tmp.innerHTML = html;
    const a = $('#main .dbg-grid > div:first-child .panel'), b = tmp.querySelector('.dbg-grid > div:first-child .panel');
    if (a && b) a.innerHTML = b.innerHTML;
  }
}
async function drawStack() {
  const tr = S.trace, c = S.cursor;
  let d; try { d = await api(`/trace/${tr.id}/stack?t=${c.t}`); } catch (e) { $('#lstack').innerHTML = `<div class="empty err">${esc(e.message)}</div>`; return; }
  const mxm = Math.max(...d.mix_out, 1e-6), mxf = Math.max(...d.ffn_out, 1e-6);
  const fzL = new Set(Object.keys(P().frozen).map((id) => id.startsWith('layer:') ? +id.split(':')[1] : (parseComp(id) || {}).l));
  const hitL = new Set(S.bpHits.flatMap((h) => h.hits.filter((x) => x.t === c.t).map((x) => x.layer)));
  if (!$('#lstack')) return;
  $('#lstack').innerHTML = d.mix_out.map((mv, l) => { const ln = d.lens[l], hit = d.next && ln.piece === d.next.piece;
    return `<div class="ls-row ${l === c.l ? 'cur' : ''} ${l > c.l ? 'future' : ''} hitrow" data-l="${l}"><span style="color:var(--warn)">${l === c.l ? '▶' : ''}</span><span class="mono">L${l}</span><span class="ty ${isAttn(l) ? 'a' : 'd'}">${tyL(l)}</span><span class="bar" title="${mv.toFixed(2)}"><i style="width:${mv / mxm * 100}%;background:#3fa7ff"></i></span><span class="bar" title="${d.ffn_out[l].toFixed(2)}"><i style="width:${d.ffn_out[l] / mxf * 100}%;background:#7bd88f"></i></span><span class="mono" style="white-space:pre;overflow:hidden;text-overflow:ellipsis;${hit ? 'color:var(--accent)' : ''}">${esc(JSON.stringify(ln.piece))} ${(ln.p * 100) | 0}%</span><span>${fzL.has(l) ? '<span style="color:var(--accent)">❄</span>' : ''}${hitL.has(l) ? '<span style="color:var(--danger)">●</span>' : ''}</span></div>`; }).join('');
  $('#lstack').onclick = (e) => { const r = e.target.closest('[data-l]'); if (r) { S.cursor.l = +r.dataset.l; go('debug'); } };
}
function drawWatch() {
  const tr = S.trace, t = S.cursor.t, syms = Object.fromEntries(Object.entries(P().symbols).map(([k, v]) => [v, k]));
  $('#watch').innerHTML = S.watch.map((w, i) => {
    let v = '—';
    const m = /^act\(\s*(.+?)\s*\)$/.exec(w);
    if (m) { const id = (syms[m[1]] || m[1]).replace('·', '.'); const a = traceAct(id, t); v = a == null ? 'unknown component' : a.toFixed(3); }
    return `<div class="li"><div class="grow cond">${esc(w)}</div><span class="mono" style="color:var(--accent)">${v}</span><button class="ibtn" data-wdel="${i}">✕</button></div>`;
  }).join('') || '<div class="empty">Add act(component) or act(symbol)</div>';
}
function diffHtml() {
  const d = S.diff; if (!d) return '<div class="empty">Generates the prompt twice (with and without your freezes) and compares the outputs token by token.</div>';
  let A = '', B = '';
  for (const o of d.ops) {
    const a = d.baseline.slice(o.a[0], o.a[1]).join(''), b = d.patched.slice(o.b[0], o.b[1]).join('');
    if (o.op === 'equal') { A += esc(a); B += esc(b); }
    else { if (a) A += `<span class="del">${esc(a)}</span>`; if (b) B += `<span class="${o.op === 'insert' ? 'ins' : 'chg'}">${esc(b)}</span>`; }
  }
  return `<div class="diff"><pre><span class="h">Baseline</span>${A}</pre><pre><span class="h">Patched · ${Object.keys(d.frozen || {}).length} freezes${d.steer ? ' + steering' : ''}</span>${B}</pre></div>
    <div class="kpis"><div class="kpi"><b>${d.kl.toFixed(3)} nats</b><span>${term('kl', PT('how different the predictions got', 'KL (patched ‖ baseline)'))}</span></div><div class="kpi"><b>${(d.top1_agree * 100).toFixed(0)}%</b><span>${term('top1', PT('same top choice', 'top-1 agreement'))}</span></div><div class="kpi"><b>${d.changed} / ${d.n}</b><span>tokens changed</span></div></div>`;
}
async function runDiff() {
  const btn = $('#runDiff'); btn.disabled = true; btn.innerHTML = '<span class="spin"></span> Running';
  try { const fz = P().frozen; const d = await api('/compare', { prompt: S.trace.prompt, frozen: fz, steer: S.steer ? [S.steer] : [], max_new: 120 }); d.frozen = fz; d.steer = !!S.steer; S.diff = d; } catch (e) { toast(e.message, true); }
  if ($('#diff')) $('#diff').innerHTML = diffHtml();
  btn.disabled = false; btn.textContent = 'Run diff on this prompt';
}

/* =================================================================== SKILLS */
async function loadSkills() { try { S.skills = await api('/skills'); } catch (e) { toast(e.message, true); } }
const skills = {
  html() {
    const K = S.skills;
    if (!K) { loadSkills().then(() => S.view === 'skills' && go('skills')); return '<div class="empty"><span class="spin"></span></div>'; }
    const prof = K.results && K.results.profile, sk = K.probes[S.skill], comps = K.components[S.skill] || [];
    const sweep = K.results && K.results.sweeps && K.results.sweeps[S.skill];
    return `
    <div class="vhead"><div><h1>Capability profile</h1><p>Probe suites measure what the model is good at (multiple choice, scored by log-probability). The map shows where each skill lives: selectivity from labeling, or the causal drop when each layer is bypassed (layer sweep).</p></div>
      <div class="tools"><button class="btn primary" id="runProfile">▶ Run profile${Object.keys(P().frozen).length ? ' (baseline + freezes)' : ''}</button></div></div>
    <div id="jobBanner">${jobHtml()}</div>
    <div class="grid2" style="grid-template-columns:minmax(330px,.85fr) minmax(0,1.3fr)">
      <div class="panel"><div class="panel-h"><span>${term('probe', N('Capability radar'))}</span><span class="radar-legend"><span><i style="border-color:#5ee1c9"></i>baseline</span>${prof && Object.keys(K.results.frozen || {}).length ? `<span><i style="border-color:#f2768e;border-top-style:dashed"></i>with ${Object.keys(K.results.frozen).length} freezes</span>` : ''}</span></div>
        <div class="pb" style="display:flex;justify-content:center">${prof ? '<svg id="radar" width="420" height="330" viewBox="-20 0 420 330" style="max-width:100%;height:auto"></svg>' : '<div class="empty">Run the profile to score each skill (~25 s).</div>'}</div></div>
      <div class="panel"><div class="panel-h"><span>${PT('Which layers each skill depends on', 'Where skills live')} · ${sweep ? term('sweep', PT('measured by skipping layers', 'layer sweep (causal)')) : term('zscore', PT('how specialised each layer is', 'selectivity by layer'))}</span><span class="r">click a row · <a href="#" id="runSweep" style="color:var(--accent2)">${PT('measure it properly: skip each layer for', 'run layer sweep for')} ${esc(sk.name)}</a></span></div>
        <div class="hm-wrap" id="smWrap">${K.map ? '<canvas id="skillmap"></canvas>' : '<div class="empty">Label the model to see where skills live.</div>'}</div>
        <div class="panel-h" style="border-top:1px solid var(--line)"><span>Most responsible for <span style="color:${CATC[sk.cat]}">${esc(sk.name)}</span></span><span><button class="btn sm" id="verify" title="Turn these parts off and re-run every quiz">${PT('Prove it: turn them off', 'Verify by ablation')}</button> <button class="btn sm primary" id="isolate">Isolate as module →</button></span></div>
        <div id="skComps">${comps.length ? comps.map(({ id, score }) => { const lb = labelOf(id) || {}; return `<div class="fired-row" data-id="${id}"><span class="sdot" style="background:${lb.cat ? CATC[lb.cat] : '#555'}"></span><span class="mono">${id}</span><span class="lab">${symName(id) ? `<span class="sym" style="color:var(--warn)">${esc(symName(id))}</span> · ` : ''}${esc(lb.label || PT('no clear specialty', 'unlabeled'))}</span><span class="bar"><i style="width:${clamp(score / (comps[0].score || 1)) * 100}%;background:${lb.cat ? CATC[lb.cat] : '#666'}"></i></span><button class="ibtn ${frozenSpec(id) ? 'on' : ''}" data-fz="${id}">❄</button></div>`; }).join('') : '<div class="empty">Label the model first.</div>'}</div>
        ${S.verify ? verifyHtml() : ''}</div>
    </div>
    <div class="panel"><div class="panel-h"><span>${term('probe', N('Probe suites'))}</span><span class="r">accuracy · ${term('margin', 'margin')} = ${PT('how sure it was of the right answer', 'mean log-prob margin of the right answer over the best wrong one')}</span></div>
      <table><tr><th>Skill</th><th>Suite</th><th style="text-align:right">Items</th><th style="text-align:right">Accuracy</th><th style="text-align:right">Margin</th><th style="text-align:right">With freezes</th></tr>
      ${Object.entries(K.probes).map(([k, x]) => { const r = prof && prof[k]; return `<tr class="sk-row" data-k="${k}" style="${k === S.skill ? 'background:var(--panel2)' : ''}"><td><span class="sdot" style="display:inline-block;background:${CATC[x.cat]};margin-right:7px"></span>${esc(x.name)}</td><td class="muted">${esc(x.suite)}</td><td class="num">${x.n}</td><td class="num">${r ? (r.base.acc * 100).toFixed(0) + '%' : '—'}</td><td class="num">${r ? r.base.margin.toFixed(2) : '—'}</td><td class="num" style="color:${r && r.patched.margin < r.base.margin - .3 ? 'var(--danger)' : 'var(--mute)'}">${r && Object.keys(K.results.frozen || {}).length ? (r.patched.acc * 100).toFixed(0) + '% · ' + r.patched.margin.toFixed(2) : '—'}</td></tr>`; }).join('')}</table></div>`;
  },
  mount() {
    if (!S.skills) return;
    if ($('#radar')) drawRadar();
    if ($('#skillmap')) drawSkillMap();
    $('#runProfile').onclick = () => runJob(api('/skills/run', { mode: 'profile' }), 'Skill profile', async () => { await loadSkills(); go('skills'); });
    $('#main').onclick = async (e) => {
      const r = e.target.closest('.sk-row'); if (r) { S.skill = r.dataset.k; S.verify = null; go('skills'); return; }
      if (e.target.id === 'runSweep') { e.preventDefault(); runJob(api('/skills/run', { mode: 'sweep', skill: S.skill }), 'Layer sweep', async () => { await loadSkills(); go('skills'); }); return; }
      const f = e.target.closest('[data-fz]'); if (f) { await toggleFreeze(f.dataset.fz); go('skills'); return; }
      const c = e.target.closest('.fired-row'); if (c) { select({ type: 'cell', id: c.dataset.id }); return; }
      const comps = (S.skills.components[S.skill] || []).slice(0, 8).map((x) => x.id);
      if (e.target.id === 'verify') runJob(api('/skills/run', { mode: 'verify', components: comps }), 'Ablation check', async (j) => { S.verify = { skill: S.skill, ...j.result }; go('skills'); });
      if (e.target.id === 'isolate') { const name = `${S.skill}-module`; await api('/modules', { name, components: comps, source: `skills:${S.skill}` }); await refreshStruct(); S.module = name; S.targets = null; go('transplant'); toast(`Module “${name}” created from ${comps.length} components`); }
    };
  },
};
function verifyHtml() {
  const v = S.verify;
  return `<div class="panel-h" style="border-top:1px solid var(--line)"><span>Ablation check · top ${v.components.length} ${esc(S.skills.probes[v.skill].name)} components zeroed</span><span class="r">margin before → after</span></div>
    ${Object.keys(v.base).map((k) => { const a = v.base[k].margin, b = v.ablated[k].margin, d = b - a; return `<div class="vbar"><span>${esc(S.skills.probes[k].name)}</span><div class="track"><i style="width:${clamp(b / 10) * 100}%;background:${CATC[S.skills.probes[k].cat]}55"></i><i style="width:${clamp(a / 10) * 100}%;background:${CATC[S.skills.probes[k].cat]};height:4px;top:4px"></i></div><span class="mono" style="color:${d < -0.25 ? 'var(--danger)' : d > 0.25 ? 'var(--ok)' : 'var(--mute)'}">${a.toFixed(2)} → ${b.toFixed(2)}</span></div>`; }).join('')}`;
}
function drawRadar() {
  const K = S.skills, prof = K.results.profile, keys = Object.keys(K.probes), n = keys.length;
  const svg = $('#radar'), cx = 190, cy = 165, R = 120;
  const pt = (i, v) => { const a = -Math.PI / 2 + i * 2 * Math.PI / n; return [cx + Math.cos(a) * R * v, cy + Math.sin(a) * R * v]; };
  let h = '';
  for (const g of [.25, .5, .75, 1]) h += `<polygon points="${keys.map((_, i) => pt(i, g).join(',')).join(' ')}" fill="none" stroke="#212836"/>`;
  keys.forEach((k, i) => { const [x, y] = pt(i, 1); h += `<line x1="${cx}" y1="${cy}" x2="${x}" y2="${y}" stroke="#212836"/>`; const [lx, ly] = pt(i, 1.17); h += `<text x="${lx}" y="${ly}" fill="${k === S.skill ? '#fff' : '#8b95a7'}" font-size="11" text-anchor="middle" dominant-baseline="middle">${esc(K.probes[k].name)}</text>`; });
  h += `<polygon points="${keys.map((k, i) => pt(i, prof[k].base.acc).join(',')).join(' ')}" fill="rgba(94,225,201,.14)" stroke="#5ee1c9" stroke-width="2"/>`;
  if (Object.keys(K.results.frozen || {}).length) h += `<polygon points="${keys.map((k, i) => pt(i, prof[k].patched.acc).join(',')).join(' ')}" fill="rgba(242,118,142,.07)" stroke="#f2768e" stroke-width="1.6" stroke-dasharray="5 4"/>`;
  keys.forEach((k, i) => { const [x, y] = pt(i, prof[k].base.acc); h += `<circle cx="${x}" cy="${y}" r="3" fill="#5ee1c9"/>`; });
  svg.innerHTML = h;
}
function drawSkillMap() {
  const K = S.skills, keys = Object.keys(K.probes), L = HP().layers;
  const sweeps = (K.results && K.results.sweeps) || {};
  const wrap = $('#smWrap'), W = Math.max(300, wrap.clientWidth - 24), lw = 140, rh = 18, H = keys.length * rh + 16, cw = (W - lw) / L, cv = $('#skillmap'), c = setupCanvas(cv, W, H);
  c.font = '11px -apple-system,system-ui,sans-serif';
  keys.forEach((k, i) => {
    let row = K.map[k], tag = '';
    if (sweeps[k]) { const d = sweeps[k].drop, mx = Math.max(...d.map((x) => Math.abs(x)), 1e-6); row = d.map((x) => Math.max(0, x) / mx); tag = ' ⚡'; }
    c.fillStyle = k === S.skill ? '#fff' : '#8b95a7'; c.fillText(K.probes[k].name + tag, 0, i * rh + 12);
    for (let l = 0; l < L; l++) { c.fillStyle = heat(row[l]); c.fillRect(lw + l * cw, i * rh, cw - 1, rh - 2); }
    if (k === S.skill) { c.strokeStyle = '#fff'; c.strokeRect(lw - .5, i * rh - .5, L * cw, rh - 1); }
  });
  c.font = '9px ui-monospace,monospace'; c.fillStyle = '#5a6476'; for (let l = 0; l < L; l += 4) c.fillText('L' + l, lw + l * cw, H - 3);
  cv.onclick = (e) => { const r = cv.getBoundingClientRect(), i = Math.floor((e.clientY - r.top) / rh); if (keys[i]) { S.skill = keys[i]; S.verify = null; go('skills'); } };
  cv.onmousemove = (e) => { const r = cv.getBoundingClientRect(), i = Math.floor((e.clientY - r.top) / rh), l = Math.floor((e.clientX - r.left - lw) / cw); if (keys[i] && l >= 0 && l < L) { const k = keys[i]; const sw = sweeps[k]; showTip(e, `<b>${esc(K.probes[k].name)} · L${l}</b><div class="s">${sw ? `bypassing this layer changes the margin by ${(-sw.drop[l]).toFixed(2)}` : `selectivity ${(K.map[k][l] * 100).toFixed(0)}% of peak`}</div>`); } else hideTip(); };
  cv.onmouseleave = hideTip;
}

/* =================================================================== TRANSPLANT */
const METHODS = [
  { k: 'patch', name: 'Weight patch', tag: 'same shapes', desc: 'Copy the module’s exact weight slices (the FFN cluster’s gate/up rows and down columns, or the head’s projections) into the target. Needs a target with identical architecture and shapes, such as a fine-tune of the same base.' },
  { k: 'amplify', name: 'Amplify / dampen', tag: 'this model', desc: 'Write a copy of this model with the module’s weights scaled by k: above 1 strengthens the skill, below 1 weakens it.' },
  { k: 'steer', name: 'Steering vector', tag: 'runtime', desc: 'Add the skill’s direction in the residual stream (skill corpus minus neutral text) at one layer while generating. No weight changes, and you can toggle it.' },
  { k: 'distill', name: 'Targeted distillation', tag: 'planned', desc: 'Train an adapter on a different-architecture target, using this model with the module on vs. off as the teacher. Not implemented yet.' },
];
const transplant = {
  html() {
    const mods = P().modules || {}, names = Object.keys(mods);
    if (!S.module && names.length) S.module = names[0];
    const mod = mods[S.module];
    if (mod && !S.targets) api(`/transplant/targets?module=${encodeURIComponent(S.module)}`).then((t) => { S.targets = t; if (S.view === 'transplant') go('transplant'); }).catch((e) => toast(e.message, true));
    const layers = new Set(mod ? mod.components.map((c) => parseComp(c).l) : []);
    const tgts = S.targets ? S.targets.targets : [];
    const sc = S.steerCfg;
    return `
    <div class="vhead"><div><h1>Transplant</h1><p>Package a skill’s components into a module, then reapply it: patch it into another model with the same shapes, amplify it in a copy of this one, or steer at runtime. Each result is checked with the probes before you export it.</p></div>
      <div class="tools">${names.length ? `<select id="modSel">${names.map((n) => `<option ${n === S.module ? 'selected' : ''}>${esc(n)}</option>`).join('')}</select>` : ''}</div></div>
    ${!mod ? '<div class="banner"><div class="grow">No modules yet. In Skills, pick a skill and click “Isolate as module”.</div><button class="btn primary" id="goSkills">Go to Skills</button></div>' : `
    <div class="tp">
      <div class="panel mod-card"><div class="step">1 · Source module</div><h3>${esc(S.module)}</h3><div class="muted">from ${esc(S.struct.name)} · ${esc(mod.source || '')}</div>
        <div class="mini-stack" style="grid-template-columns:repeat(${HP().layers},1fr)">${Array.from({ length: HP().layers }, (_, l) => `<i style="background:${layers.has(l) ? '#7bd88f' : '#1a212c'}"></i>`).join('')}</div>
        <dl class="kv"><dt>Components</dt><dd>${mod.components.length}</dd><dt>Layers</dt><dd>${[...layers].sort((a, b) => a - b).map((l) => 'L' + l).join(', ')}</dd></dl>
        <div style="margin-top:10px;display:flex;flex-wrap:wrap;gap:5px">${mod.components.map((c) => `<span class="badge" data-sel="${c}" style="cursor:pointer">${esc(symName(c) || c)}</span>`).join('')}</div></div>
      <div class="arrow">→</div>
      <div class="panel"><div class="pb" style="padding-bottom:6px"><div class="step">2 · Method</div></div>
        ${METHODS.map((x) => `<div class="opt ${x.k === S.method ? 'on' : ''} ${x.k === 'distill' ? 'disabled' : ''}" data-m="${x.k}"><b>${({ patch: 'patch', steer: 'steer', distill: 'distill' })[x.k] ? term(({ patch: 'patch', steer: 'steer', distill: 'distill' })[x.k], x.name) : x.name}<span class="badge">${x.tag}</span></b><p>${x.desc}</p></div>`).join('')}
        ${S.method === 'amplify' ? `<div style="padding:0 12px 12px" class="muted">k <input class="inp" id="ampK" type="number" step="0.1" value="${S.ampK}" style="width:70px"></div>` : ''}
        ${S.method === 'steer' ? `<div style="padding:0 12px 12px;display:flex;gap:8px;align-items:center;flex-wrap:wrap" class="muted">skill <select id="stCat">${Object.keys(CATN).filter((k) => k !== 'circuit').map((k) => `<option value="${k}" ${k === sc.cat ? 'selected' : ''}>${CATN[k]}</option>`).join('')}</select> layer <input class="inp" id="stL" type="number" min="0" max="${HP().layers - 1}" value="${sc.layer}" style="width:56px"> strength <input class="inp" id="stK" type="number" step="0.5" value="${sc.k}" style="width:56px"></div>` : ''}</div>
      <div class="arrow">→</div>
      <div class="panel"><div class="pb" style="padding-bottom:6px"><div class="step">3 · Target model</div></div>
        ${S.method === 'steer' ? `<div class="tgt on"><div><b>${esc(S.struct.name)}</b><span>runtime steering on the loaded model</span></div><span class="badge ok">live</span></div>` :
        tgts.length ? tgts.map((t) => { const o = t.methods[S.method]; return `<div class="tgt ${t.name === S.target ? 'on' : ''} ${o !== 'ok' ? 'no' : ''}" data-t="${esc(t.name)}"><div><b>${esc(t.name)}</b><span>${esc(t.arch || '?')} · ${t.layers || '?'} layers · d_model ${t.d_model || '?'}${t.experts ? ' · MoE' : ''}</span></div><span class="badge ${o === 'ok' ? 'ok' : o === 'approx' ? 'warn' : 'bad'}">${o === 'ok' ? 'compatible' : o === 'approx' ? 'approximate' : o === 'planned' ? 'planned' : 'not compatible'}</span></div>`; }).join('') : '<div class="empty"><span class="spin"></span></div>'}
        <div class="note" style="margin-top:4px">Only models already pulled in Ollama are listed. Pull a same-family model (e.g. a fine-tune of the same base model) to patch modules into it.</div></div>
    </div>
    <div class="panel"><div class="panel-h"><span>4 · Build & validate</span></div>
      ${S.method === 'steer' ? `<div class="pb">Steering is applied live: turn it on, then run a trace or a skill profile to see the effect.<div style="margin-top:10px;display:flex;gap:8px"><button class="btn primary" id="steerOn">${S.steer ? 'Update steering' : 'Turn steering on'}</button>${S.steer ? '<button class="btn" id="steerOff">Turn off</button>' : ''}<button class="btn" id="steerTry">Try in Trace →</button></div></div>`
      : `<div class="pb" style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">New Ollama model name <input class="inp" id="outName" value="${esc((S.target || S.struct.name).split(':')[0])}-${esc(S.module)}${S.method === 'amplify' ? '-x' + S.ampK : ''}:latest" style="font-family:var(--mono);width:340px"><button class="btn primary" id="build" ${S.target && tgts.find((t) => t.name === S.target && t.methods[S.method] === 'ok') ? '' : 'disabled style="opacity:.4"'}>Build & register with Ollama</button></div>
        ${S.buildRes ? `<div class="note">Built <span class="mono">${esc(S.buildRes.ollama)}</span> (${S.buildRes.tensors} tensors patched) → <span class="mono">${esc(S.buildRes.path)}</span>. Open it from the model picker to profile it, or <code>ollama run ${esc(S.buildRes.ollama)}</code>.</div>` : ''}
        <div class="note">Moving a skill between models is an open research problem. A weight patch between fine-tunes of the same base usually transfers part of the behaviour. Across architectures, distillation is the only reliable route. Always re-run the Skills profile on the result.</div>`}</div>`}`;
  },
  mount() {
    const gs = $('#goSkills'); if (gs) gs.onclick = () => go('skills');
    const ms = $('#modSel'); if (ms) ms.onchange = (e) => { S.module = e.target.value; S.targets = null; go('transplant'); };
    $('#main').onchange = (e) => {
      if (e.target.id === 'ampK') S.ampK = +e.target.value;
      if (e.target.id === 'stCat') S.steerCfg.cat = e.target.value;
      if (e.target.id === 'stL') S.steerCfg.layer = +e.target.value;
      if (e.target.id === 'stK') S.steerCfg.k = +e.target.value;
    };
    $('#main').onclick = async (e) => {
      const m = e.target.closest('[data-m]'); if (m) { S.method = m.dataset.m; S.buildRes = null; if (S.method === 'amplify') S.target = S.struct.name; go('transplant'); return; }
      const t = e.target.closest('.tgt[data-t]'); if (t && !t.classList.contains('no')) { S.target = t.dataset.t; go('transplant'); return; }
      const sb = e.target.closest('[data-sel]'); if (sb) { select({ type: 'cell', id: sb.dataset.sel }); return; }
      if (e.target.id === 'steerOn') { S.steer = { ...S.steerCfg }; renderStatus(); toast(`Steering on: ${CATN[S.steer.cat]} at L${S.steer.layer} ×${S.steer.k}`); go('transplant'); }
      if (e.target.id === 'steerOff') { S.steer = null; renderStatus(); go('transplant'); }
      if (e.target.id === 'steerTry') { S.steer = { ...S.steerCfg }; renderStatus(); go('trace'); }
      if (e.target.id === 'build') {
        const b = e.target; b.disabled = true; b.innerHTML = '<span class="spin"></span> Building (writes a full GGUF copy)…';
        try { S.buildRes = await api('/transplant/build', { module: S.module, target: S.target, method: S.method, k: S.ampK, out_name: $('#outName').value.trim() }); toast('Registered ' + S.buildRes.ollama); }
        catch (er) { toast(er.message, true); }
        go('transplant');
      }
    };
  },
};

/* =================================================================== STRANDS */
const ago = (t) => { const s = Date.now() / 1000 - t; return s < 90 ? 'just now' : s < 5400 ? `${Math.round(s / 60)} min ago` : s < 129600 ? `${Math.round(s / 3600)} h ago` : `${Math.round(s / 86400)} days ago`; };
async function loadStrands() { try { S.strands = await api('/strands'); } catch (e) { toast(e.message, true); S.strands = { strands: [], documents: [], captures: [], status: {}, settings: { reader: {} } }; } renderStatus(); if (S.view === 'strands') go('strands'); }
function strandDetail() {
  const d = S.strandSel && S.strandSel.detail; if (!d) return '';
  const fits = Object.entries(d.fits || {}), live = S.strands.status.live, here = d.applies || {};
  const isLive = live && live.id === d.id, merged = (S.strands.status.merged || []).some((m) => m.id === d.id);
  const an = (d.fits[here.key] && d.fits[here.key].analysis) || d.analysis || {};
  const sal = Object.entries(an.saliency || {}).sort((a, b) => (+a[0].split('.')[1]) - (+b[0].split('.')[1]));
  const targets = new Set(an.targets || []);
  const fit = d.fits[here.key];
  const curve = fit ? fit.curve || [] : [];
  return `<div class="panel"><div class="panel-h"><span>${esc(d.name)}</span><span class="r">${isLive ? '<span class="badge ok">live</span> ' : ''}${merged ? '<span class="badge warn">merged into the weights</span> ' : ''}learned from ${d.evidence.examples} examples</span></div><div class="pb">
    <div class="muted" style="margin-bottom:8px">${esc(d.evidence.accepted || 0)} accepted answers · ${esc(d.evidence.pairs || 0)} corrected→accepted pairs · ${esc(d.evidence.docs || 0)} document pages · ${esc(d.evidence.qa || 0)} questions from documents</div>
    <div style="margin-bottom:10px"><b>On ${esc(S.struct.name)}:</b> ${here.key ? esc(here.why) : `<span class="wrn">${esc(here.why)}</span>`}</div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
      ${here.key ? `<button class="btn ${isLive ? 'on' : 'primary'}" data-sa="live">${isLive ? 'Live ✓ (update strength)' : 'Run it live'}</button>
        ${isLive ? '<button class="btn" data-sa="off">Turn off</button>' : ''}
        <span class="muted">strength <input class="inp" id="strandK" type="number" step="0.25" min="0" max="3" value="${S.strandK}" style="width:62px"></span>
        <button class="btn" data-sa="merge" title="Write the delta into the weights as an edit: the Weights screen shows it, Export saves a new GGUF/Ollama model">Merge into the weights</button>
        ${merged ? '<button class="btn" data-go-weights="1">Export from Weights →</button>' : ''}`
      : `<button class="btn primary" data-sa="refit">Re-fit on ${esc(S.struct.name)}</button><span class="muted">Learns a delta for this model from the strand's own evidence.</span>`}
      <span class="spacer" style="flex:1"></span>
      <button class="btn" data-sa="export">Export .strand</button><button class="btn" data-sa="delete">Delete</button>
    </div>
    ${here.key ? `<div style="margin-top:14px;display:flex;gap:8px;align-items:center"><input class="inp" id="strandPrompt" placeholder="Try it: ask something the evidence is about…" style="flex:1" value="${esc((S.strandTry && S.strandTry.prompt) || '')}"><button class="btn" data-sa="try">Compare with and without</button></div>
      ${S.strandTry && S.strandTry.id === d.id ? `<div class="cmp" style="display:grid;grid-template-columns:1fr 1fr;gap:10px;margin-top:10px"><div class="panel"><div class="panel-h"><span>Without</span></div><div class="pb mono" style="white-space:pre-wrap;font-size:11px;max-height:260px;overflow:auto">${esc(S.strandTry.without)}</div></div><div class="panel"><div class="panel-h"><span>With ${esc(d.name)}</span><span class="r">${S.strandTry.changed} of ${S.strandTry.n} tokens differ</span></div><div class="pb mono" style="white-space:pre-wrap;font-size:11px;max-height:260px;overflow:auto">${esc(S.strandTry.with)}</div></div></div>` : ''}` : ''}
  </div></div>
  <div class="panel"><div class="panel-h"><span>${PT('Where it lives (what the hooks found)', 'Analysis')}</span><span class="r">${targets.size} projections trained · ${esc(an.pairs || 0)} pairs contrasted</span></div><div class="pb">
    <div class="muted" style="margin-bottom:6px">${PT('How hard the accepted answers pull on each layer’s outputs (a gradient probe). The strand was trained where the bars are green.', 'Normalised ‖∂L/∂B‖ per projection (gradient probe, zero delta); green = trained.')}</div>
    <div style="display:grid;grid-template-columns:repeat(${Math.max(1, sal.length)},1fr);gap:2px;align-items:end;height:70px">${sal.map(([n, v]) => `<i title="${esc(n)} · ${(v * 100).toFixed(0)}%" style="display:block;height:${Math.max(3, v * 70)}px;background:${targets.has(n) ? '#7bd88f' : '#2a3342'}"></i>`).join('')}</div>
    ${(an.components || []).length ? `<div class="muted" style="margin:12px 0 6px">${PT('Parts most active while writing the accepted answers (compared with reading the question)', 'Top components by target/context activation lift')}</div><div style="display:flex;flex-wrap:wrap;gap:5px">${an.components.slice(0, 12).map((c) => `<span class="badge" data-sel="${esc(c.id)}" style="cursor:pointer" title="×${c.lift}">${esc(symName(c.id) || c.id)}${c.label ? ' · ' + esc(c.label) : ''}</span>`).join('')}</div>` : ''}
    ${curve.length ? `<div class="muted" style="margin:12px 0 4px">Training loss (${curve.length} steps): ${curve[0]} → ${curve[curve.length - 1]}</div>` : ''}
    <div class="muted" style="margin-top:10px">Fitted on: ${fits.map(([k, f]) => `<span class="badge">${esc(f.signature.name)} · ${esc(f.how)} · r${f.rank}</span>`).join(' ')}</div>
  </div></div>`;
}
const strands = {
  html() {
    if (!S.strands) { loadStrands(); return '<div class="vhead"><div><h1>Strands</h1></div></div><div class="empty"><span class="spin"></span></div>'; }
    const R = S.strands, pick = S.strandPick, rd = (R.settings || {}).reader || {};
    const caps = R.captures || [], docs = R.documents || [], list = R.strands || [];
    return `
    <div class="vhead"><div><h1>Strands</h1><p>${PT('Weights learned from what you actually accepted. Pick conversations Vision recorded (where you said “that’s it” or corrected the model) and PDFs, and Periscope works out where in the model that behaviour lives, trains a small weight change there, and keeps it as a strand you can switch on, merge into the weights, or carry to another model.', 'LoRA deltas fitted on accepted Vision turns (SFT) and corrected→accepted pairs (DPO), with target projections picked by a gradient probe; portable across same-shape models, re-fitted from stored evidence elsewhere.')}</p></div>
      <div class="tools"><button class="btn" id="strandImport">Open a .strand…</button><button class="btn" id="strandRefresh">Refresh</button></div></div>
    <div class="tp" style="grid-template-columns:1fr 1fr">
      <div class="panel"><div class="panel-h"><span>1 · Conversations from Vision</span><span class="r">${caps.length} capture${caps.length === 1 ? '' : 's'}</span></div><div class="pb">
        ${caps.length ? caps.map((c) => `<label class="tgt ${pick.captures.has(c.path) ? 'on' : ''}" style="cursor:pointer"><input type="checkbox" data-cap="${esc(c.path)}" ${pick.captures.has(c.path) ? 'checked' : ''} style="margin-right:8px"><div style="flex:1"><b>${esc(c.title)}</b><span>${esc(c.model || '?')} · ${c.episodes} turns · ${c.verdicts.accepted || 0} accepted · ${c.pairs} corrected→accepted · ${ago(c.modified)}</span></div></label>`).join('')
        : `<div class="muted">No captures yet. In Vision, turn on <b>Settings ▸ Periscope ▸ Record open-model chats</b> (or type <code>/periscope on</code>), chat with an open model, and say when an answer is right or wrong. Captures land in:<br>${(R.settings.scanned || []).map((p) => `<code>${esc(p)}</code>`).join('<br>')}</div>`}
      </div></div>
      <div class="panel"><div class="panel-h"><span>2 · Documents (PDFs)</span><span class="r">${docs.length} set${docs.length === 1 ? '' : 's'}</span></div><div class="pb">
        ${docs.map((d) => `<label class="tgt ${pick.sources.has(d.id) ? 'on' : ''}" style="cursor:pointer"><input type="checkbox" data-src="${esc(d.id)}" ${pick.sources.has(d.id) ? 'checked' : ''} style="margin-right:8px"><div style="flex:1"><b>${esc(d.name)}</b><span>${d.pages} pages (${d.vision} read with vision) · ${d.qa} questions · ${ago(d.created)}</span></div><button class="btn sm" data-del-src="${esc(d.id)}">✕</button></label>`).join('')}
        <div style="display:flex;gap:8px;align-items:center;margin-top:8px;flex-wrap:wrap"><button class="btn primary" id="addPdfs">Add PDFs…</button><span class="muted">Each page is read by <b>${esc(rd.model || 'no model')}</b> (vision), which also writes questions from it.</span></div>
        <details style="margin-top:10px"><summary class="muted" style="cursor:pointer">Reader model (any OpenAI-compatible server: Ollama, LM Studio, Spark Swapper…)</summary>
          <div style="display:grid;grid-template-columns:auto 1fr;gap:6px 8px;margin-top:8px;align-items:center">
            <span class="muted">Server</span><input class="inp" id="rdUrl" value="${esc(rd.base_url || '')}" placeholder="http://127.0.0.1:11434/v1">
            <span class="muted">Model</span><input class="inp" id="rdModel" value="${esc(rd.model || '')}" placeholder="gemma3:4b (must read images)">
            <span class="muted">API key</span><input class="inp" id="rdKey" type="password" placeholder="${rd.api_key ? esc(rd.api_key) : 'none (local servers)'}">
          </div><div style="margin-top:8px;display:flex;gap:8px;align-items:center"><button class="btn sm" id="rdSave">Save</button><label class="muted"><input type="checkbox" id="rdQa" checked> write questions per page</label></div></details>
      </div></div>
    </div>
    <div class="panel"><div class="panel-h"><span>3 · Build a strand on ${esc(S.struct.name)}</span><span class="r">${pick.captures.size + pick.sources.size} selected</span></div><div class="pb" style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
      <input class="inp" id="strandName" placeholder="Name (e.g. “my code review taste”)" style="width:280px">
      <span class="muted">rank <input class="inp" id="strandRank" type="number" value="8" min="1" max="64" style="width:56px"></span>
      <span class="muted">steps <input class="inp" id="strandSteps" type="number" value="60" min="5" max="2000" style="width:68px"></span>
      <span class="muted">learning rate <input class="inp" id="strandLr" value="3e-4" style="width:70px"></span>
      <label class="muted"><input type="checkbox" id="strandUnrated"> include unrated turns (weak)</label>
      <button class="btn primary" id="strandBuild" ${pick.captures.size + pick.sources.size ? '' : 'disabled style="opacity:.4"'}>Analyse & train</button>
      <div class="note" style="width:100%">Training runs on this computer with Periscope's own copy of the model (the base weights stay frozen; only a small low-rank delta is learned). A 1–4B model takes minutes; it shows progress in the status bar.</div>
    </div></div>
    <div class="panel"><div class="panel-h"><span>Your strands</span><span class="r">${list.length}</span></div><div class="pb">
      ${list.length ? list.map((x) => { const live = R.status.live && R.status.live.id === x.id; return `<div class="tgt ${S.strandSel && S.strandSel.id === x.id ? 'on' : ''}" data-strand="${esc(x.id)}" style="cursor:pointer"><div><b>${esc(x.name)}</b><span>${x.evidence.examples} examples · fitted on ${Object.values(x.fits || {}).map((f) => esc(f.signature.name)).join(', ')} · ${ago(x.updated || x.created)}</span></div>${live ? '<span class="badge ok">live</span>' : ''}</div>`; }).join('') : '<div class="muted">None yet: pick some evidence above and build one.</div>'}
    </div></div>
    ${strandDetail()}`;
  },
  mount() {
    const reload = async () => { await loadStrands(); };
    const showStrand = async (id) => { try { S.strandSel = { id, detail: await api(`/strands/${id}`) }; } catch (e) { toast(e.message, true); } go('strands'); };
    $('#main').onchange = (e) => {
      const c = e.target.dataset.cap, sr = e.target.dataset.src;
      if (c) { e.target.checked ? S.strandPick.captures.add(c) : S.strandPick.captures.delete(c); go('strands'); }
      if (sr) { e.target.checked ? S.strandPick.sources.add(sr) : S.strandPick.sources.delete(sr); go('strands'); }
      if (e.target.id === 'strandK') S.strandK = +e.target.value || 1;
    };
    $('#main').onclick = async (e) => {
      const t = e.target;
      if (t.id === 'strandRefresh') return reload();
      if (t.id === 'strandImport') { const p = window.periscope && window.periscope.pickStrandFile ? await window.periscope.pickStrandFile() : prompt('Path to a .strand file:'); if (!p) return; try { await api('/strands/import', { path: p }); toast('Strand opened'); reload(); } catch (er) { toast(er.message, true); } return; }
      if (t.id === 'rdSave') { try { await api('/strands/settings', { base_url: $('#rdUrl').value.trim(), model: $('#rdModel').value.trim(), ...($('#rdKey').value ? { api_key: $('#rdKey').value } : {}) }); toast('Reader saved'); reload(); } catch (er) { toast(er.message, true); } return; }
      if (t.id === 'addPdfs') {
        const paths = window.periscope && window.periscope.pickPdfs ? await window.periscope.pickPdfs() : (prompt('PDF paths (separate with ;):') || '').split(';').map((x) => x.trim()).filter(Boolean);
        if (!paths || !paths.length) return;
        runJob(api('/strands/documents/pdf', { paths, qa_per_page: $('#rdQa') && !$('#rdQa').checked ? 0 : 3 }), 'Reading PDFs', async (j) => { if (j.result) S.strandPick.sources.add(j.result.id); await reload(); });
        return;
      }
      const ds = t.closest('[data-del-src]'); if (ds) { e.preventDefault(); await api(`/strands/documents/${ds.dataset.delSrc}/delete`, {}); S.strandPick.sources.delete(ds.dataset.delSrc); return reload(); }
      if (t.id === 'strandBuild') {
        const body = { name: $('#strandName').value.trim(), captures: [...S.strandPick.captures], sources: [...S.strandPick.sources], rank: +$('#strandRank').value || 8, steps: +$('#strandSteps').value || 60, lr: +$('#strandLr').value || 3e-4, include_unrated: $('#strandUnrated').checked };
        runJob(api('/strands/build', body), 'Building strand', async (j) => { await reload(); if (j.result) showStrand(j.result.id); });
        toast('Analysing the evidence, then training… you can keep exploring.');
        return;
      }
      const st_ = t.closest('[data-strand]'); if (st_) return showStrand(st_.dataset.strand);
      const sb = t.closest('[data-sel]'); if (sb) { select({ type: 'cell', id: sb.dataset.sel }); return; }
      if (t.dataset.goWeights) { go('weights'); return; }
      const a = t.dataset.sa, id = S.strandSel && S.strandSel.id;
      if (!a || !id) return;
      try {
        if (a === 'live' || a === 'off' || a === 'merge') {
          const r = await api(`/strands/${id}/apply`, { mode: a, k: S.strandK });
          if (r.needs_refit) toast(r.why, true);
          else toast(a === 'live' ? `Live at strength ${S.strandK}: traces, tests and Start now run with it` : a === 'off' ? 'Strand off' : `Merged into ${r.merged.length} tensors: export it from Weights`);
          if (a === 'merge') await refreshStruct();
          await reload(); return showStrand(id);
        }
        if (a === 'refit') { runJob(api(`/strands/${id}/refit`, { steps: +($('#strandSteps') || {}).value || 60 }), 'Re-fitting strand', async () => { await reload(); showStrand(id); }); return; }
        if (a === 'try') { const prompt_ = $('#strandPrompt').value.trim(); if (!prompt_) return; t.disabled = true; t.innerHTML = '<span class="spin"></span> Asking twice…'; S.strandTry = { id, ...(await api(`/strands/${id}/try`, { prompt: prompt_, k: S.strandK })) }; return go('strands'); }
        if (a === 'export') { const r = await api(`/strands/${id}/export`, {}); toast('Saved ' + r.path); if (window.periscope && window.periscope.revealPath) window.periscope.revealPath(r.path); return; }
        if (a === 'delete') { if (!confirm('Delete this strand and every fit of it?')) return; await api(`/strands/${id}/delete`, {}); S.strandSel = null; return reload(); }
      } catch (er) { toast(er.message, true); go('strands'); }
    };
  },
};

/* =================================================================== WEIGHTS */
const weights = {
  html() {
    const name = S.tensor, l = /^blk\.(\d+)\./.test(name) ? +name.split('.')[1] : S.layer;
    const edits = P().edits;
    const isFfn = /ffn_(down|gate|up)/.test(name);
    const isExp = /_exps\.weight$/.test(name);
    return `
    <div class="vhead"><div><h1>Weight editor</h1><p>Browse every tensor in the GGUF, select a region or a functional neuron cluster, and zero, scale, prune, add noise to or mean-fill it. Edits apply to the live model immediately, so traces and skill tests reflect them, and they're saved with the project. Export writes a new GGUF and registers it with Ollama.</p></div>
      <div class="tools"><div class="seg" id="wmode">${['original', 'edited', 'diff'].map((k) => `<button data-k="${k}" class="${S.wmode === k ? 'on' : ''}">${k[0].toUpperCase() + k.slice(1)}</button>`).join('')}</div></div></div>
    <div class="w-grid">
      <div class="panel"><div class="panel-h"><span>${term('tensor', N('Tensors'))}</span><span class="r">${fmt(S.struct.n_tensors)} total</span></div><div class="tree" id="tree">
        ${S.struct.global.map((g) => `<div class="tn ${g.name === name ? 'on' : ''}" data-t="${g.name}">${g.name.replace('.weight', '')}<span>${g.dtype}</span></div>`).join('')}
        ${S.struct.layers.map((L) => `<div class="blk ${L.l === l ? 'open' : ''}" data-b="${L.l}"><span>${L.l === l ? '▾' : '▸'} blk.${L.l}</span><span class="dim">${{ attn: 'attn', deltanet: 'Δnet', local: 'sliding', global: 'global', moe: 'MoE' }[L.type] || L.type}${edits.some((e) => e.tensor.startsWith(`blk.${L.l}.`)) ? ' <span style="color:var(--danger)">●</span>' : ''}</span></div>${L.l === l ? L.tensors.map((x) => `<div class="tn ${x.name === name ? 'on' : ''} ${edits.some((e) => e.tensor === x.name) ? 'ed' : ''}" data-t="${x.name}">${x.name.split('.').slice(2).join('.').replace('.weight', '')}<span>${x.dtype}</span></div>`).join('') : ''}`).join('')}
      </div></div>
      <div>
        <div class="panel"><div class="panel-h"><span class="mono" style="text-transform:none;letter-spacing:0;color:var(--text);font-size:12px">${esc(name)}</span><span class="r" id="tinfo"></span></div>
          <div class="wcv" id="wcvWrap"><div class="empty"><span class="spin"></span> Dequantizing…</div></div>
          <div class="wread"><span id="wread">hover to read values · drag to select a region</span><span>x = ne0 (input) · y = ne1 (output) · <span style="color:#58a6ff">■</span> negative <span style="color:#ff8c50">■</span> positive · max-|w| pooled</span></div>
          <div class="stats" id="wstats"></div></div>
        <div class="panel"><div class="panel-h"><span>${N('Value distribution')}</span><span class="r">log counts · grey = original</span></div><div class="hm-wrap" id="histWrap"><canvas id="hist"></canvas></div></div>
      </div>
      <div>
        <div class="panel"><div class="panel-h"><span>Selection</span></div><div class="pb" id="wselInfo" style="padding-bottom:4px"></div>
          ${isFfn && (isExp || !MOE()) ? `<div class="pb" style="padding-top:4px;padding-bottom:0"><select id="grpSel" style="width:100%"><option value="">${MOE() ? 'Select an expert…' : PT('Select a knowledge group…', 'Select a neuron cluster…')}</option>${Array.from({ length: NFFN() }, (_, g) => { const id = compId(l, 'ffn', g), lb = labelOf(id); return `<option value="${g}" ${S.wgroup && S.wgroup.g === g ? 'selected' : ''}>${MOE() ? 'expert ' : 'c'}${g} · ${esc(symName(id) || (lb && lb.label) || PT('no clear specialty', 'unlabeled'))}</option>`; }).join('')}</select></div>` : ''}
          <div class="opgrid"><button class="btn danger" data-op="zero">⌀ Zero</button><button class="btn" data-op="scale">× Scale <input id="opK" class="inp kbtn" value="0.5" style="width:38px"></button><button class="btn" data-op="prune">✂ Prune small</button><button class="btn" data-op="noise">≈ Add noise</button><button class="btn" data-op="mean">μ Mean-fill</button><button class="btn" data-op="restore">↺ Restore tensor</button></div></div>
        <div class="panel"><div class="panel-h"><span>Edit log</span><span class="r">${edits.length} active</span></div><div class="elog">
          ${edits.map((e) => `<div class="li"><span class="sdot" style="background:var(--danger)"></span><div class="grow"><div class="cond" title="${esc(e.note || '')}">${esc(e.note || e.op)}</div><div class="sub mono">${esc(e.tensor.replace('.weight', ''))} · ${e.op}${e.k != null && e.op === 'scale' ? ' ×' + e.k : ''}</div></div><button class="ibtn" data-undo="${e.id}" title="Undo">↶</button></div>`).join('') || '<div class="empty">No edits yet</div>'}</div></div>
        <div class="panel"><div class="panel-h"><span>Export</span></div><div class="pb" style="display:grid;gap:7px">
          <input class="inp" id="expName" value="${esc(S.struct.name.split(':')[0])}-periscope:edit-${edits.length}" style="font-family:var(--mono)">
          <button class="btn primary" id="export" style="justify-content:center" ${edits.length ? '' : 'disabled'}>Save as new Ollama model</button>
          <div class="dim" style="font-size:10.5px">The original model is never modified. Edited tensors are written as F16, so the edit is exact; all other tensors are copied byte-for-byte.</div><div id="expRes"></div></div></div>
      </div>
    </div>`;
  },
  mount() {
    loadTensor();
    $('#tree').onclick = (e) => { const t = e.target.closest('.tn'); if (t) { S.tensor = t.dataset.t; S.wsel = null; S.wgroup = null; go('weights'); return; } const b = e.target.closest('.blk'); if (b) { S.layer = +b.dataset.b; S.tensor = ffnDown(S.layer); S.wsel = null; S.wgroup = null; go('weights'); } };
    $('#wmode').onclick = (e) => { const b = e.target.closest('button'); if (b) { S.wmode = b.dataset.k; $('#wmode').querySelectorAll('button').forEach((x) => x.classList.toggle('on', x === b)); drawW(); drawHist(); } };
    const gs = $('#grpSel'); if (gs) gs.onchange = async (e) => {
      if (e.target.value === '') { S.wgroup = null; drawW(); selInfo(); return; }
      const l = +S.tensor.split('.')[1], g = +e.target.value;
      S.wgroup = await groupFor(l, g, S.tensor); S.wsel = null; drawW(); selInfo();
    };
    $('#main').onclick = async (e) => {
      if (e.target.id === 'opK') return;
      const o = e.target.closest('[data-op]');
      if (o) {
        const op = o.dataset.op;
        try {
          if (op === 'restore') { await api('/edits/remove', { tensor: S.tensor }); }
          else {
            if (!S.wsel && !S.wgroup) { toast('Select a region or a neuron cluster first'); return; }
            const k = op === 'scale' ? +($('#opK').value || 0.5) : op === 'noise' ? 0.5 : 0;
            const body = S.wgroup ? { tensor: S.tensor, idx: S.wgroup.neurons, axis: S.wgroup.axis, op, k, note: `${op} ${S.tensor.replace('.weight', '')} ${S.wgroup.expert ? 'expert ' : 'cluster c'}${S.wgroup.g}${labelOf(compId(S.wgroup.l, 'ffn', S.wgroup.g)) && labelOf(compId(S.wgroup.l, 'ffn', S.wgroup.g)).label ? ' (' + labelOf(compId(S.wgroup.l, 'ffn', S.wgroup.g)).label + ')' : ''}` }
              : { tensor: S.tensor, ...S.wsel, op, k, note: `${op} ${S.tensor.replace('.weight', '')} [${S.wsel.x0}–${S.wsel.x1}, ${S.wsel.y0}–${S.wsel.y1}]` };
            await api('/edits', body);
          }
          S.struct.project = await api('/project', {});
          S.tview = null; renderStatus(); go('weights');
        } catch (er) { toast(er.message, true); }
        return;
      }
      const u = e.target.closest('[data-undo]'); if (u) { await api('/edits/remove', { id: u.dataset.undo }); S.struct.project = await api('/project', {}); S.tview = null; renderStatus(); go('weights'); return; }
      if (e.target.id === 'export') {
        const b = e.target; b.disabled = true; b.innerHTML = '<span class="spin"></span> Writing GGUF & registering…';
        try { const r = await api('/export', { name: $('#expName').value.trim() }); $('#expRes').innerHTML = `<div class="note">Saved <span class="mono">${esc(r.ollama)}</span>. Try it: <code>ollama run ${esc(r.ollama)}</code></div>`; toast('Exported ' + r.ollama); }
        catch (er) { toast(er.message, true); }
        b.disabled = false; b.textContent = 'Save as new Ollama model';
      }
    };
  },
};
async function loadTensor() {
  const name = S.tensor;
  if (!S.tview || S.tview.name !== name) {
    try { S.tview = await api(`/tensor?name=${encodeURIComponent(name)}`); } catch (e) { $('#wcvWrap').innerHTML = `<div class="empty err">${esc(e.message)}</div>`; return; }
    S.tview._cur = f16(S.tview.grid.cur); S.tview._orig = f16(S.tview.grid.orig);
  }
  if (S.view !== 'weights' || S.tensor !== name) return;
  const v = S.tview;
  $('#tinfo').textContent = `${v.shape.join(' × ')} · ${v.dtype} · ${fmt(v.n)} params${v.edited ? ' · edited' : ''}`;
  $('#wstats').innerHTML = `<div><b>${v.stats.mean.toExponential(2)}</b><span>mean</span></div><div><b>${v.stats.std.toExponential(2)}</b><span>std</span></div><div><b>${(v.stats.zeros * 100).toFixed(2)}%</b><span>zeros</span></div><div><b>${v.stats.min.toFixed(4)}</b><span>min</span></div><div><b>${v.stats.max.toFixed(4)}</b><span>max</span></div><div><b>${v.dtype}</b><span>stored type</span></div>`;
  $('#wcvWrap').innerHTML = '<canvas id="wcv"></canvas>';
  drawW(); drawHist(); selInfo(); renderInspector();
}
// Rows/columns that belong to one FFN cluster (dense) or one expert (MoE: its rows in the stacked expert tensor).
async function groupFor(l, g, tensor) {
  if (MOE()) {
    const t = S.struct.layers[l].tensors.find((x) => x.name === tensor), per = t ? t.shape[1] : HP().d_model;
    return { l, g, neurons: Array.from({ length: per }, (_, i) => g * per + i), axis: 'y', expert: true };
  }
  const r = await api(`/group?l=${l}&g=${g}`);
  return { l, g, neurons: r.neurons, axis: /ffn_down/.test(tensor) ? 'x' : 'y' };
}
function drawW() {
  const v = S.tview; if (!v || !$('#wcv')) return;
  const sh = v.experts ? v.vshape : v.shape;
  const gw = v.grid.w, gh = v.grid.h, ne0 = sh[0], ne1 = sh[1] || 1;
  const wrap = $('#wcvWrap'), W = Math.min(Math.max(gw, 300), wrap.clientWidth - 24), H = v.shape.length > 1 ? Math.max(24, Math.round(gh * W / gw)) : 28;
  const off = document.createElement('canvas'); off.width = gw; off.height = gh;
  const oc = off.getContext('2d'), img = oc.createImageData(gw, gh);
  const sc = (v.shape.length === 1 ? Math.max(...Array.from(v._orig).map(Math.abs)) : v.sd * 3.2) || 1;
  for (let i = 0; i < gw * gh; i++) {
    const raw = S.wmode === 'original' ? v._orig[i] : S.wmode === 'diff' ? v._cur[i] - v._orig[i] : v._cur[i];
    const x = clamp(raw / sc, -1, 1), a = Math.abs(x), c = x >= 0 ? [255, 140, 80] : [80, 160, 255];
    img.data[i * 4] = 14 + (c[0] - 14) * a; img.data[i * 4 + 1] = 18 + (c[1] - 18) * a; img.data[i * 4 + 2] = 26 + (c[2] - 26) * a; img.data[i * 4 + 3] = 255;
  }
  oc.putImageData(img, 0, 0);
  const cv = $('#wcv'), c = setupCanvas(cv, W, H); c.imageSmoothingEnabled = false; c.drawImage(off, 0, 0, W, H);
  const toPx = (s) => ({ x: s.x0 / ne0 * W, y: s.y0 / ne1 * H, w: (s.x1 - s.x0 + 1) / ne0 * W, h: (s.y1 - s.y0 + 1) / ne1 * H });
  for (const e of P().edits.filter((e) => e.tensor === S.tensor && e.idx == null && e.x0 != null)) { const p = toPx(e); c.strokeStyle = '#f2768e'; c.setLineDash([3, 3]); c.strokeRect(p.x + .5, p.y + .5, Math.max(1, p.w - 1), Math.max(1, p.h - 1)); c.setLineDash([]); }
  if (S.wgroup && S.wgroup.expert) { const n = S.wgroup.neurons, y0 = n[0] / ne1 * H, y1 = (n[n.length - 1] + 1) / ne1 * H; c.fillStyle = 'rgba(94,225,201,.18)'; c.fillRect(0, y0, W, y1 - y0); c.strokeStyle = '#5ee1c9'; c.lineWidth = 1.5; c.strokeRect(.5, y0 + .5, W - 1, Math.max(1, y1 - y0 - 1)); }
  else if (S.wgroup) { c.fillStyle = 'rgba(94,225,201,.55)'; for (const n of S.wgroup.neurons) { if (S.wgroup.axis === 'x') c.fillRect(n / ne0 * W, 0, Math.max(1, W / ne0), 4); else c.fillRect(0, n / ne1 * H, 4, Math.max(1, H / ne1)); } }
  if (S.wsel) { const p = toPx(S.wsel); c.fillStyle = 'rgba(94,225,201,.12)'; c.fillRect(p.x, p.y, p.w, p.h); c.strokeStyle = '#5ee1c9'; c.lineWidth = 1.5; c.strokeRect(p.x + .5, p.y + .5, p.w - 1, p.h - 1); }
  let drag = null;
  const at = (e) => { const r = cv.getBoundingClientRect(); return { x: clamp(Math.floor((e.clientX - r.left) / W * ne0), 0, ne0 - 1), y: clamp(Math.floor((e.clientY - r.top) / H * ne1), 0, ne1 - 1), gx: clamp(Math.floor((e.clientX - r.left) / W * gw), 0, gw - 1), gy: clamp(Math.floor((e.clientY - r.top) / H * gh), 0, gh - 1) }; };
  cv.onmousedown = (e) => { drag = at(e); S.wgroup = null; };
  cv.onmousemove = (e) => { const p = at(e), val = v._cur[p.gy * gw + p.gx]; $('#wread').textContent = `in ${p.x}, out ${p.y} · pooled w = ${val >= 0 ? ' ' : ''}${val.toFixed(5)}`; if (drag) { S.wsel = { x0: Math.min(drag.x, p.x), x1: Math.max(drag.x, p.x), y0: Math.min(drag.y, p.y), y1: Math.max(drag.y, p.y) }; drawW(); selInfo(); } };
  cv.onmouseup = () => { drag = null; }; cv.onmouseleave = () => { drag = null; };
}
function drawHist() {
  const v = S.tview; if (!v || !$('#hist')) return;
  const wrap = $('#histWrap'), W = Math.max(300, wrap.clientWidth - 24), H = 110, c = setupCanvas($('#hist'), W, H);
  const h0 = v.hist.orig, h1 = S.wmode === 'original' ? v.hist.orig : v.hist.cur, B = h0.length, bw = W / B;
  const mx = Math.log1p(Math.max(...h0, ...h1));
  h0.forEach((n, i) => { const y = Math.log1p(n) / mx * (H - 16); c.fillStyle = '#2b3446'; c.fillRect(i * bw, H - 14 - y, bw - 1, y); });
  h1.forEach((n, i) => { const y = Math.log1p(n) / mx * (H - 16); c.fillStyle = n > h0[i] * 1.2 + 5 ? '#f2768e' : '#3fa7ff'; c.globalAlpha = .75; c.fillRect(i * bw + 1, H - 14 - y, Math.max(1, bw - 3), y); c.globalAlpha = 1; });
  c.fillStyle = '#5a6476'; c.font = '9px ui-monospace,monospace'; c.fillText(v.hist.lo.toFixed(3), 0, H - 2); c.fillText('0', W / 2 - 3, H - 2); c.fillText(v.hist.hi.toFixed(3), W - 40, H - 2);
}
function selInfo() {
  const s = S.wsel, g = S.wgroup, el = $('#wselInfo'); if (!el) return;
  if (g) { const lb = labelOf(compId(g.l, 'ffn', g.g)); el.innerHTML = `<dl class="kv"><dt>${g.expert ? 'expert' : 'cluster'}</dt><dd>L${g.l}.G${g.g}</dd><dt>${g.expert ? 'rows' : 'neurons'}</dt><dd>${g.neurons.length} (${g.axis === 'x' ? 'columns' : 'rows'})</dd><dt>label</dt><dd>${esc((lb && lb.label) || PT('no clear specialty', 'unlabeled'))}</dd><dt>first</dt><dd>${g.neurons.slice(0, 5).join(', ')}…</dd></dl>`; return; }
  el.innerHTML = s ? `<dl class="kv"><dt>in (ne0)</dt><dd>${s.x0} – ${s.x1}</dd><dt>out (ne1)</dt><dd>${s.y0} – ${s.y1}</dd><dt>weights</dt><dd>${fmt((s.x1 - s.x0 + 1) * (s.y1 - s.y0 + 1))}</dd></dl>` : '<div class="dim">Drag on the matrix to select a region, or pick a functional neuron cluster.</div>';
}

/* =================================================================== INSPECTOR */
function renderInspector() {
  const el = $('#inspector');
  if (!S.struct) { el.innerHTML = ''; return; }
  if (S.view === 'weights' && S.tview) {
    const v = S.tview, m = /^blk\.(\d+)\.ffn_/.exec(S.tensor), L = LAB();
    el.innerHTML = `<div class="in-sec"><h4>Tensor</h4><div class="in-title" style="font-size:12.5px;word-break:break-all">${esc(S.tensor)}</div><div class="in-kind">${v.dtype} · ${v.shape.join(' × ')}</div></div>
      <div class="in-sec"><dl class="kv"><dt>Parameters</dt><dd>${fmt(v.n)}</dd><dt>Edited</dt><dd>${v.edited ? 'yes' : 'no'}</dd><dt>Std</dt><dd>${v.sd.toExponential(2)}</dd></dl></div>
      ${m && L ? `<div class="in-sec"><h4>${MOE() ? 'Labeled experts in this layer' : 'Functional clusters in this layer'}</h4>${Array.from({ length: NFFN() }, (_, g) => compId(+m[1], 'ffn', g)).filter((id) => L[id] && L[id].cat).map((id) => `<div class="li" style="padding:4px 0;border:0;cursor:pointer" data-cl="${id}"><span class="sdot" style="background:${CATC[L[id].cat]}"></span><div class="grow"><span class="mono">${MOE() ? 'e' : 'c'}${parseComp(id).idx}</span> ${esc(symName(id) || L[id].label)}</div></div>`).join('') || '<div class="dim">None labeled</div>'}</div>` : ''}
      <div class="in-sec"><h4>Tip</h4><div class="muted">${MOE() ? 'Expert tensors hold all experts stacked on top of each other: each expert is one horizontal band. Pick an expert above to select its band, then Zero it to remove that expert from the saved model.' : 'In <span class="mono">ffn_down</span>, each input column is one neuron\'s write to the residual stream. Zeroing a cluster\'s columns is the permanent version of “Zero (ablate)” in the Debugger.'}</div></div>`;
    el.onclick = async (e) => { const r = e.target.closest('[data-cl]'); if (r) { const c = parseComp(r.dataset.cl); const gs = $('#grpSel'); if (gs) { gs.value = String(c.idx); gs.dispatchEvent(new Event('change')); } } };
    return;
  }
  el.onclick = null;
  if (!S.sel) { el.innerHTML = `<div class="in-sec"><h4>Inspector</h4><div class="muted">Click a component in the Atlas, a fired component in Trace, or a cluster in Skills to see what it does and act on it.</div></div>${LAB() ? '' : '<div class="in-sec"><div class="muted">Tip: label the model first (Atlas → Label components).</div></div>'}`; return; }
  if (S.sel.type === 'layer') {
    const L = S.struct.layers[S.sel.l];
    el.innerHTML = `<div class="in-sec"><h4>Layer</h4><div class="in-title">L${L.l}</div><div class="in-kind">${tyN(L.l)}</div></div><div class="in-sec"><dl class="kv"><dt>Parameters</dt><dd>${fmt(L.params)}</dd><dt>Tensors</dt><dd>${L.tensors.length}</dd></dl></div><div class="in-sec"><div class="muted">Click a cell in this column to inspect a head or neuron cluster.</div></div>`;
    return;
  }
  const id = S.sel.id, c = parseComp(id), lb = labelOf(id), sym = symName(id) || '', fz = frozenSpec(id);
  const hp = HP();
  const kind = c.kind === 'mixer' ? (isAttn(c.l) ? `${tyN(c.l)} · query head ${c.idx} (kv head ${Math.floor(c.idx / (hp.heads / hp.kv_heads))})` : `DeltaNet key group ${c.idx} (value heads ${c.idx} & ${c.idx + hp.ssm_key_heads})`) : MOE() ? `Expert ${c.idx} of ${S.struct.experts}${lb && lb.expert ? ` · handled ${(lb.expert.usage * 100).toFixed(0)}% of test words` : ''}` : `FFN neuron cluster ${c.idx} · ${S.struct.ffn_group_size} neurons${S.struct.labels && S.struct.labels.clustered ? ' grouped by function' : ''}`;
  const act = S.trace ? traceAct(id, S.tok) : null;
  const zs = lb && lb.z ? Object.entries(lb.z).sort((a, b) => b[1] - a[1]) : [];
  el.innerHTML = `
    ${S.plain ? `<div class="in-sec"><h4>In plain English</h4><div class="plainsum">${PL.summary(id, c, lb, { layers: hp.layers, groupSize: S.struct.ffn_group_size, moe: MOE(), experts: S.struct.experts, topk: S.struct.top_k })}</div><div class="plaintry"><b>Try:</b> ${PL.tryNext(c, lb)}</div></div>` : ''}
    <div class="in-sec"><h4>Component</h4><div class="in-title">${id}</div><div class="in-kind">Layer ${c.l} · ${kind}</div>
      <div class="symin" style="margin-top:9px"><input class="inp" id="symName" placeholder="name this symbol…" value="${esc(sym)}"><button class="btn sm" id="symSave">Save</button></div></div>
    <div class="in-sec"><h4>Label</h4>${lb && lb.cat ? `<span class="catchip" style="background:${CATC[lb.cat]}22;color:${CATC[lb.cat]};border:1px solid ${CATC[lb.cat]}55">${CATN[lb.cat]}</span><div class="labelbig">${esc(lb.label)}</div>
      <div class="conf"><span>${term('confidence', 'confidence')}</span><span class="bar"><i style="width:${lb.conf * 100}%;background:${CATC[lb.cat]}"></i></span><span class="mono">${(lb.conf * 100) | 0}%</span></div>`
      : lb ? '<div class="muted">Unlabeled: no category makes it fire selectively on the corpus.</div>' : '<div class="muted">Not labeled yet. Run labeling from the Atlas.</div>'}
      ${lb ? `<div class="dim" style="font-size:10.5px;margin-top:6px">Method: ${esc(lb.method)}${lb.circuit ? ` · induction ${lb.circuit.induction} · prev-token ${lb.circuit.prev}` : ''}</div><button class="btn sm" id="nameLLM" style="margin-top:8px">✦ Name it with the model</button>` : ''}</div>
    ${zs.length ? `<div class="in-sec"><h4>${term('zscore', PT('What it responds to (vs. its average)', 'Selectivity by category (z-score)'))}</h4><div class="zbars">${zs.map(([k, z]) => `<span>${CATN[k]}</span><span class="bar"><i style="width:${clamp(z / 2.5) * 100}%;background:${CATC[k]}"></i></span><span class="mono" style="text-align:right">${z.toFixed(2)}</span>`).join('')}</div>${lb.neurons ? `<div class="dim" style="font-size:10.5px;margin-top:6px">Neurons: ${Object.entries(lb.neurons.mix).map(([k, n]) => `${CATN[k] || k} ${n}`).join(' · ')}</div>` : ''}</div>` : ''}
    ${lb && lb.examples ? `<div class="in-sec"><h4>Top activating examples</h4>${lb.examples.slice(0, 6).map((x) => `<div class="ex" title="${esc(x.pre + x.tok + x.post)}">${esc(nl(x.pre).slice(-28))}<mark style="background:${lb.cat ? CATC[lb.cat] : '#5ee1c9'}88">${esc(nl(x.tok))}</mark>${esc(nl(x.post))}</div>`).join('')}</div>` : ''}
    ${lb && lb.promotes ? `<div class="in-sec"><h4>Promotes → next tokens</h4><div class="toks">${lb.promotes.map((t) => `<span>${esc(JSON.stringify(t))}</span>`).join('')}</div><h4 style="margin-top:10px">Suppresses</h4><div class="toks neg">${(lb.suppresses || []).map((t) => `<span>${esc(JSON.stringify(t))}</span>`).join('')}</div></div>` : ''}
    <div class="in-sec"><h4>Live</h4><dl class="kv">${act != null ? `<dt>Activation on ${esc(JSON.stringify(S.trace.pieces[S.tok]))}</dt><dd style="color:var(--accent)">${act.toFixed(3)}</dd>` : '<dt>Activation</dt><dd>run a trace</dd>'}<dt>State</dt><dd>${fz ? `<span style="color:var(--accent)">❄ ${fz.mode}</span>` : 'live'}</dd></dl></div>
    <div class="in-sec"><h4>Actions</h4><div class="acts">
      <button class="btn ${fz ? 'on' : ''}" id="aFz">❄ ${fz ? 'Unfreeze' : 'Freeze'}</button><button class="btn" id="aAmp">⇡ Amplify ×2</button>
      <button class="btn" id="aBp">● Breakpoint</button><button class="btn" id="aW">▦ Open weights</button>
      <button class="btn" id="aMod">+ Add to module</button><button class="btn" id="aTr" ${S.trace ? '' : 'disabled'}>∿ Find in trace</button></div></div>`;
  $('#symSave').onclick = async () => { const v = $('#symName').value.trim(); const s = { ...P().symbols }; if (v) s[id] = v; else delete s[id]; await saveProject({ symbols: s }); toast(v ? `Symbol “${v}” → ${id}` : 'Symbol removed'); const vi = VIEWS_IMPL[S.view]; vi.onSelect && vi.onSelect(); };
  $('#aFz').onclick = async () => { await toggleFreeze(id); renderInspector(); const vi = VIEWS_IMPL[S.view]; vi.onSelect && vi.onSelect(); };
  $('#aAmp').onclick = async () => { const f = { ...P().frozen, [id]: { mode: 'amplify', k: 2 } }; await saveProject({ frozen: f }); renderInspector(); toast(`${id} amplified ×2 in traces & tests`); };
  $('#aBp').onclick = async () => { const bps = [...P().breakpoints, { id: 'BP-' + (P().breakpoints.length + 1), on: true, cond: `act(${sym || id}) > 0.8` }]; await saveProject({ breakpoints: bps }); go('debug'); };
  $('#aW').onclick = async () => {
    if (c.kind === 'ffn') { S.tensor = ffnDown(c.l); S.wgroup = await groupFor(c.l, c.idx, S.tensor); }
    else { S.tensor = `blk.${c.l}.${isAttn(c.l) ? 'attn_output' : 'ssm_out'}.weight`; const w = isAttn(c.l) ? hp.head_dim : hp.ssm_state; S.wgroup = null; S.wsel = { x0: c.idx * w, x1: c.idx * w + w - 1, y0: 0, y1: hp.d_model - 1 }; }
    S.tview = null; go('weights');
  };
  $('#aMod').onclick = async () => { const name = prompt('Add to module (name):', Object.keys(P().modules || {})[0] || 'my-module'); if (!name) return; const m = (P().modules || {})[name]; await api('/modules', { name, components: [...new Set([...(m ? m.components : []), id])], source: m ? m.source : 'manual' }); await refreshStruct(); toast(`${id} added to ${name}`); };
  const tr = $('#aTr'); if (tr) tr.onclick = () => { let best = S.trace.n_prompt, bv = -1; for (let t = S.trace.n_prompt - 1; t < S.trace.T; t++) { const a = traceAct(id, t); if (a > bv) { bv = a; best = t; } } S.tok = best; go('trace'); };
  const nlb = $('#nameLLM'); if (nlb) nlb.onclick = async () => { nlb.disabled = true; nlb.innerHTML = '<span class="spin"></span> Asking the model…'; try { const r = await api('/labels/name', { id }); S.struct.labels.components[id] = r; renderInspector(); const vi = VIEWS_IMPL[S.view]; vi.onSelect && vi.onSelect(); } catch (e) { toast(e.message, true); nlb.disabled = false; } };
}

const VIEWS_IMPL = { start, atlas, trace, debug, skills, transplant, weights, strands };
window.addEventListener('resize', () => { clearTimeout(window._rz); window._rz = setTimeout(() => S.struct && go(S.view), 150); });
boot();
