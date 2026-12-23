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
function toast(msg, err) { const t = document.createElement('div'); t.className = 'toast'; if (err) { t.style.background = '#3a1820'; t.style.borderColor = '#6d2a39'; t.style.color = '#ffc6d1'; } t.textContent = msg; let box = $('.toasts'); if (!box) { box = document.createElement('div'); box.className = 'toasts'; document.body.appendChild(box); } box.appendChild(t); setTimeout(() => { t.style.opacity = 0; setTimeout(() => t.remove(), 300); }, err ? 4200 : 2200); }

// Draws `html` into an element by changing only what is different from what is there, so the box you are typing in, the button
// under the pointer and the place you scrolled to stay as they are. Things that move in a list carry an id or a data-key.
function morph(to, from) {
  const key = (n) => (n.nodeType === 1 ? n.id || n.dataset.key || '' : ''), like = (a, b) => a.nodeType === b.nodeType && a.nodeName === b.nodeName && key(a) === key(b) && (a.nodeName !== 'INPUT' || a.type === b.type);
  let at = to.firstChild;
  for (const n of [...from.childNodes]) {
    if (key(n)) for (let x = at; x; x = x.nextSibling) if (like(x, n)) { if (x !== at) to.insertBefore(x, at); at = x; break; }
    if (!at || !like(at, n)) { to.insertBefore(n, at); continue; }
    const x = at; at = at.nextSibling;
    if (n.nodeType !== 1) { if (x.nodeValue !== n.nodeValue) x.nodeValue = n.nodeValue; continue; }
    const own = x.nodeName === 'DETAILS' ? 'open' : '';                    // you open and close those yourself
    for (const a of [...x.attributes]) if (!n.hasAttribute(a.name) && a.name !== own) x.removeAttribute(a.name);
    for (const a of n.attributes) if (a.name !== own && x.getAttribute(a.name) !== a.value) x.setAttribute(a.name, a.value);
    if (x.nodeName !== 'TEXTAREA') morph(x, n);
    if (x === document.activeElement && /^(INPUT|TEXTAREA)$/.test(x.nodeName) && !/^(checkbox|radio|range)$/.test(x.type)) continue;
    if (x.type === 'checkbox' || x.type === 'radio') x.checked = n.hasAttribute('checked');
    else if (x.nodeName === 'INPUT' && x.type !== 'file') { if (x.value !== n.value) x.value = n.value; }
    else if (x.nodeName === 'TEXTAREA') { if (x.value !== n.value) x.value = n.value; }
    else if (x.nodeName === 'SELECT') { const o = n.querySelector('option[selected]'); if (o && x.value !== o.value) x.value = o.value; }
  }
  while (at) { const x = at; at = at.nextSibling; x.remove(); }
}
function paint(sel, html) {
  const el = typeof sel === 'string' ? $(sel) : sel; if (!el || el._h === html) return;
  el._h = html; const t = document.createElement('template'); t.innerHTML = html; morph(el, t.content);
}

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
  gen: 0, open: null, draft: {},   // which opened model the screens are about (see forgetModel), and prompts typed but not sent yet
  live: null, opening: null, est: {}, wexp: 0,   // an answer arriving, the model being opened, engine estimates by question, the expert shown in Weights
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
const LX = (l) => S.struct.layers[l];
const LT = (l) => LX(l).type;
// Every model but five families runs on the general engine: its /structure says what each layer is made of, and nothing
// on the screens depends on the model's name. The five keep the words and the drawings made for them.
const GRAPH = () => !!(S.struct && S.struct.engine === 'graph');
const LY = window.LAYERS, KD = (l) => LY.kind(LT(l), S.struct.layer_types);
const isAttn = (l) => KD(l).back;   // looks back at the text itself, instead of a running memory
const MOE = () => !!(S.struct && (S.struct.moe || (GRAPH() && S.struct.layers.some((x) => x.ffn && x.ffn.kind === 'expert'))));
// Models that answer word by word with a job for everything that takes long (Qwen4, GLM-5.3 and all of the general
// engine's): the engine says how long things take. Whether one is read from the drive as it runs is another question.
const BIG = () => !!(S.struct && S.struct.big);
const STREAMED = () => !!(BIG() && !(S.struct.plan && S.struct.plan.fits));
// What a layer's lower half is made of: {n, kind: 'expert' | 'cluster'}. Only big models say it per layer (GLM's first
// layers have knowledge groups where the others have experts); in the rest every layer is the same.
const LF = (l) => LX(l).ffn || (GRAPH() ? { n: 0, kind: 'none' } : { n: NFFN(), kind: MOE() ? 'expert' : 'cluster' });
const expL = (l) => LF(l).kind === 'expert';
const layersOf = (yes) => S.struct.layers.map((x) => x.l).filter(yes);
const denseLs = () => (MOE() ? layersOf((l) => !expL(l) && (!GRAPH() || LF(l).n)) : []);
// What reads the text in a layer: {n, dim, unit: 'head' | 'channel' | 'group'}; n is 0 where a layer has no such parts.
const LM = (l) => { const m = LX(l).mixer; return GRAPH() ? (m && !Array.isArray(m) ? m : { n: 0, dim: 0, unit: 'head' }) : { n: NMIX(), dim: HP().head_dim, unit: 'head' }; };
const partsN = () => S.struct.layers.reduce((a, x, l) => a + LM(l).n + LF(l).n, 0);
const experts = (l) => (l != null && expL(l) ? LF(l).n : S.struct.experts || Math.max(0, ...layersOf(expL).map((x) => LF(x).n)));
const topK = (l) => (l != null && LF(l).k) || S.struct.top_k;
const paramsText = (d) => { const n = S.struct.params || 0; return n >= 1e12 ? `${(n / 1e12).toFixed(d)}T` : n >= 5e7 || !n ? `${(n / 1e9).toFixed(d)}B` : `${(n / 1e6).toFixed(d)}M`; };
const missing = (what, l) => esc(PL.missing(what, LX(l), KD(l)));   // why a layer has nothing to show there
const range = (xs) => { const a = Math.min(...xs), b = Math.max(...xs); return !xs.length ? '0' : a === b ? fmt(a) : `${fmt(a)} to ${fmt(b)}`; };
const UNIT = { head: ['context reader', 'context readers'], channel: ['channel', 'channels'], group: ['group of channels', 'groups of channels'] };
const unitWords = () => (S.plain ? UNIT : { ...UNIT, head: ['head', 'heads'] });
const engramL = () => S.struct.layers.findIndex((x) => x.engram);
const tyL = (l) => KD(l).short;
const tyN = (l) => KD(l).name;
// The weight that "Open weights" and the first look at Weights use: what a layer's lower half writes, or whatever it has.
const ffnDown = (l) => { const g = S.struct.global[0], n = `blk.${l}.${MOE() && expL(l) ? 'ffn_down_exps' : 'ffn_down'}.weight`; return !GRAPH() || LX(l).tensors.some((t) => t.name === n) ? n : LY.mainTensor(LX(l)) || (g ? g.name : n); };
function typeLegend() { const seen = [...new Set(S.struct.layers.map((x) => x.type))]; return seen.map((t) => { const y = LY.kind(t, S.struct.layer_types); return `${esc(y.short)} = ${S.plain ? (y.term ? term(y.term, esc(y.word)) : esc(y.word)) : esc(y.name)}`; }).join(', '); }
const NMIX = () => S.struct.n_mix, NFFN = () => S.struct.n_ffn_groups;
const compId = (l, kind, i) => `L${l}.${kind === 'mixer' ? 'H' : 'G'}${i}`;
function parseComp(id) { const m = /^L(\d+)\.([HG])(\d+)$/.exec(id); return m ? { l: +m[1], kind: m[2] === 'H' ? 'mixer' : 'ffn', idx: +m[3] } : null; }
const symName = (id) => P().symbols[id];
const labelOf = (id) => { const L = LAB(); return L ? L[id] : null; };
// Two parts this model really has, for examples and to start with: one that reads the text, one lower half.
const realPart = (id) => { const c = parseComp(id); return !!c && c.l < HP().layers && c.idx < (c.kind === 'mixer' ? LM(c.l) : LF(c.l)).n; };
function examples() {
  const near = (yes) => layersOf(yes).sort((a, b) => Math.abs(a - HP().layers / 2) - Math.abs(b - HP().layers / 2))[0], m = near((l) => LM(l).n), g = near((l) => LF(l).n);
  return { mix: realPart('L15.H13') ? 'L15.H13' : m == null ? null : compId(m, 'mixer', LM(m).n >> 1), ffn: realPart('L14.G2') ? 'L14.G2' : g == null ? null : compId(g, 'ffn', LF(g).n >> 1) };
}
function frozenSpec(id) { const f = P().frozen[id]; return f == null ? null : typeof f === 'string' ? { mode: f, k: 1 } : f; }

async function saveProject(patch) {
  const here = still(), p = await api('/project', patch); if (!here()) return;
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
  gmPoll(); tnAdopt();        // downloads that go on, and a training that was running when this window opened
}
// Which opening of which file the engine is at. Its name isn't enough: two files can have the same one, and a file can be
// opened again, by another window or a program, which clears what the engine had recorded of it.
const openedKey = (st) => [st.model, st.path, st.opened, st.pid].join('|');
// Another model is opened: what was found out about the one before goes, all of it. An answer, a comparison or a test that was
// still on its way then belongs to no screen: whoever waits for one asks `still()` first, and drops what comes too late.
function forgetModel() {
  S.gen++;
  Object.assign(S, { sel: null, trace: null, traces: [], tok: 0, home: null, live: null, busy: null, lensCache: {}, firedCache: {}, cursor: { t: 0, l: 0 }, bpHits: [], diff: null, routeOpen: null,
    skills: null, verify: null, module: null, targets: null, target: null, buildRes: null, steer: null,
    strands: null, strandSel: null, strandTry: null, tensor: null, tview: null, wgroup: null, wsel: null, wexp: 0,
    maxNew: null, exportRes: null, exportForm: null, exporting: false, est: {} });
}
const still = () => { const g = S.gen; return () => g === S.gen; };
async function pollStatus() {
  try { S.status = await api('/status'); } catch (e) { S.status = { state: 'error', msg: 'Engine unreachable' }; }
  const st = S.status.state;
  if (st === 'ready' && (!S.struct || S.open !== openedKey(S.status))) {
    const key = openedKey(S.status);
    let struct = null; try { struct = await api('/structure'); } catch (_) { /* closed again meanwhile: the next look says how it is */ }
    if (!struct) { clearTimeout(S._poll); S._poll = setTimeout(pollStatus, 700); return; }
    forgetModel(); S.struct = struct; S.open = key; S.opening = null; PL.setModel(S.struct);
    S.layer = Math.min(S.layer, S.struct.hp.layers - 1); S.tensor = ffnDown(Math.floor(S.struct.hp.layers / 2));
    S.steerCfg.layer = Math.min(S.struct.hp.layers - 1, BIG() ? Math.round(0.45 * S.struct.hp.layers) : 14);
    // what was watched belongs to the model before: parts this one doesn't have go, and an example takes their place
    const ex = examples(), ids = (w) => w.match(/L\d+\.[HG]\d+/g) || [];
    S.watch = S.watch.filter((w) => ids(w).every(realPart) && w !== S._watchEg);
    if (!S.watch.length) { S._watchEg = `act(${ex.mix || ex.ffn})`; if (ex.mix || ex.ffn) S.watch = [S._watchEg]; }
    $('#overlay').innerHTML = ''; S._pickerHtml = null; if (S.view === 'get') gmState().opened = key;
    tnModel();
    renderAll();
  } else if (st !== 'ready') {
    // The engine has no model any more (the next one couldn't be opened, say): what the screens showed was about the one before.
    if (S.struct && (st === 'idle' || st === 'error') && S.status.pid && !S.status.model) {
      forgetModel(); S.struct = null; S.open = null; S.opening = null; tnModel();
      if (!NO_MODEL_VIEWS.has(S.view)) $('#main').innerHTML = '';
      renderSidebar(); renderInspector();
    }
    // Some screens work without a model: don't cover them with the picker unless the person opened the picker.
    if (!(NO_MODEL_VIEWS.has(S.view) && !$('#overlay .picker'))) renderPicker();
  }
  renderStatus(); if (S.view === 'get' || S.view === 'tune') VIEWS_IMPL[S.view].redraw();
  clearTimeout(S._poll); S._poll = setTimeout(pollStatus, st === 'loading' ? 700 : 3000);
}
const pollSoon = () => { clearTimeout(S._poll); S._poll = setTimeout(pollStatus, 50); };   // after "Open": show at once that it is opening
// How a model will run on this computer, in a few words. The engine says it with fits and tokens_per_second; where only
// its sentence is there, that says it too. null: nothing is known (small models that always ran in memory).
function runsHow(m) {
  const t = m.plan_text || '', tps = m.tokens_per_second, slow = tps && tps[1] < 1;
  const fits = m.fits != null ? m.fits : /\breads? (up to|about)\b.*\bdrive\b|from (your|the) drive/i.test(t) ? false : /\bfits?\b/.test(t) ? true : null;
  if (fits == null) return null;
  const each = slow ? ` · a word every ${spanText([1 / tps[1], 1 / tps[0]]).replace(/^about /, '')}` : '';
  return { fits, slow, text: `${fits ? 'Fits in memory' : 'Read from the drive'}${each}`, tip: fits ? 'All of it fits in this computer’s memory, so nothing is read again after the first use.' : 'It is bigger than this computer’s memory allows, so the parts each word needs are read from the drive as it goes. It gives the same answers, more slowly.' };
}
// Two files in different folders can have the same name: then the folder says which is which, as much of it as it takes.
function twinPlace(list) {
  const by = new Map(); for (const m of list) if (m.path) by.set(m.name, [...(by.get(m.name) || []), m.path]);
  const at = (p, k) => { const xs = String(p).split(/[\\/]/).filter(Boolean).slice(0, -1); return `${xs.length > k ? '…/' : ''}${xs.slice(-k).join('/')}`; };
  return (m) => { const ps = by.get(m.name) || []; if (!m.path || ps.length < 2) return ''; let k = 1; while (k < 12 && ps.filter((p) => at(p, k) === at(m.path, k)).length > 1) k++; return at(m.path, k); };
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
  const nm = (k) => `${k} ${k === 1 ? 'file' : 'files'}`, twin = twinPlace(ms);
  // A model that runs piece by piece from its files: what it takes on the drive, and the engine's sentence on how it will run here.
  const size = (m) => { const all = m.size_bytes_total || m.size; return !all ? '' : m.big || m.split ? `${gb(all)} on disk${m.split ? ` in ${nm(m.split)}` : ''}` : gb(all) + ' file'; };
  const missing = (m) => { const x = m.missing_parts || []; return x.length ? `<span class="why miss"><b>${x.length === 1 ? 'One of its files is' : `${x.length} of its files are`} missing</b> (${x.slice(0, 3).map((n) => `<span class="mono">${esc(tail(n))}</span>`).join(', ')}${x.length > 3 ? ` and ${x.length - 3} more` : ''}). Download ${x.length === 1 ? 'it' : 'them'} from the same place into the same folder, then open the model.</span>` : ''; };
  const row = (m) => `<div class="mrow ${m.supported || m.needs === 'convert' ? '' : 'off'}"><div><b>${esc(m.name)}</b>${twin(m) ? ` <span class="twin">in ${esc(twin(m))}</span>` : ''}${m.family ? ` <span class="fam fam-${m.family.kind}">${esc(m.family.name)} · ${m.family.kind === 'moe' ? 'mixture of experts' : m.family.kind}</span>` : ''}${m.supported && runsHow(m) ? ((h) => ` <span class="fam how ${h.slow ? 'slow' : h.fits ? 'fits' : 'reads'}" title="${esc(h.tip)}">${esc(h.text)}</span>`)(runsHow(m)) : ''}
      <span>${[m.parameter_size, m.layers ? `${m.layers} layer${m.layers === 1 ? '' : 's'}` : '', m.experts ? `${fmt(m.experts)} experts per layer` : '', m.quantization, m.format === 'safetensors' ? 'safetensors' : '', size(m)].filter(Boolean).map(esc).join(' · ')}</span>
      ${m.family && m.supported ? `<span class="fam-plain">${esc(m.family.plain)}</span>` : ''}
      ${m.supported && m.plan_text ? `<span class="runs"><b>How it runs here:</b> ${esc(m.plan_text)}</span>` : ''}
      ${missing(m) || (m.why ? `<span class="why">${esc(m.why)}</span>` : '')}
      ${m.source === 'disk' ? '<span class="dim">Found in Ollama’s model folder (Ollama isn’t listing it right now). You can still open it; saving edited copies back into Ollama needs Ollama to see it.</span>' : ''}
      ${m.source === 'file' ? `<span class="dim mono path" title="${esc(m.path)}">${esc(tail(m.path))}${native ? ` · <a href="#" data-reveal="${esc(m.path)}">show in folder</a>` : ''}</span>` : ''}</div>
      ${m.needs === 'convert' ? `<button class="btn primary" data-conv="${esc(m.path)}">Make it ready…</button></div>` : `<button class="btn ${m.supported ? 'primary' : ''}" data-load="${esc(m.name)}" ${m.source === 'file' ? `data-path="${esc(m.path)}"` : ''} ${m.supported && !busy ? '' : 'disabled style="opacity:.4"'}>${m.loaded ? 'Loaded' : 'Open'}</button></div>`}`;
  const GROUP_NOTE = {
    Ollama: 'Models you pulled with <code>ollama pull</code>.',
    'Hugging Face': 'GGUF files in your Hugging Face download cache.',
    'Atomic Chat': 'Models downloaded in Atomic Chat.',
    'Opened before': 'Files you opened from elsewhere on disk.',
    'Your folder': 'Folders you asked Periscope to look in.',
  };
  const known = F.known || [], custom = F.custom || [];
  // While a model opens: its plan, from the list (or the engine, if it says it)
  const now = busy && (ms.find((m) => S.opening && (S.opening.path ? m.path === S.opening.path : m.name === S.opening.name)) || null);
  const nowPlan = busy ? (st.plan && st.plan.text) || st.plan_text || (now && now.plan_text) : null;
  const html = `<div class="overlay"><div class="picker">
    <h1>Open a model</h1>
    <form class="pk-get" id="pkGet"><div class="grow"><b>${ms.length ? 'Get a new one' : 'You have no models yet. Get one first'}</b><span>Search, or paste a link. Periscope says which size fits this computer, and downloads it.</span></div><div class="pk-row"><input class="inp" id="pkQ" type="search" placeholder="qwen4, gemma, a huggingface.co link…" spellcheck="false" autocomplete="off" aria-label="Search for a model to download"><button class="btn primary">Search</button><button class="btn" type="button" id="pkGood">Show me good ones</button></div></form>
    <p class="muted">Or pick a model you’ve downloaded with Ollama, Hugging Face, Atomic Chat, LM Studio or Jan, or open any <b>.gguf</b> file on your computer: every text model llama.cpp can open works. Periscope reads its weights from disk and runs it itself, with a window into every layer. A model doesn’t have to fit in memory: what doesn’t fit is read from the drive as it runs, which is slower, and the list says how each one will run here. Nothing is uploaded anywhere.</p>
    <div class="ws-door"><div class="grow"><b>Want your own version of a model?</b> The Workshop builds one from a model file and the knowledge you choose (the Godot docs, books you own, answers you liked). You don’t need to open a model first.</div><button class="btn" id="goWorkshop">Open the Workshop →</button></div>
    <div class="ptools">${native
      ? '<button class="btn primary" id="pickFile">Open a model file…</button><button class="btn" id="pickFolder">Add a folder of models…</button>'
      : '<input class="inp" id="pathIn" placeholder="Full path to a .gguf file, or a folder of models" spellcheck="false"><button class="btn primary" id="openPath">Open file</button><button class="btn" id="addPath">Add folder</button>'}</div>
    ${busy ? `<div class="banner loading"><span class="spin"></span><div class="grow">${now ? `<b class="mono">${esc(now.name)}</b> · ` : ''}${esc(st.msg)}${nowPlan ? `<div class="runs">${esc(nowPlan)}</div>` : ''}</div><div class="prog"><i style="width:${(st.progress * 100).toFixed(0)}%"></i></div></div>` : ''}
    ${st.state === 'error' ? `<div class="banner err">${esc(st.msg)}</div>` : ''}
    ${groups.map((g) => `<div class="pgroup"><div class="pg-h"><b>${esc(g)}</b><span>${GROUP_NOTE[g] || ''}</span></div>${ms.filter((m) => groupOf(m) === g).map(row).join('')}</div>`).join('')}
    ${ms.length ? '' : `<div class="banner">No models found yet. Either open a .gguf file you downloaded (for example from Hugging Face), or install Ollama from ollama.com and download a small model in a terminal, for example <code>ollama pull gemma3:1b</code> (0.8 GB), <code>ollama pull granite3.1-moe:1b</code> (1.4 GB, mixture of experts) or <code>ollama pull qwen3.5:4b</code> (3.4 GB). Any other text model works the same way.</div>`}
    <div class="pfoot">
      <div><b>Where Periscope looks:</b> Ollama’s model folder${known.map((k) => `, <span title="${esc(k.path)}">${esc(k.label)}</span>`).join('')}${custom.map((c) => `, <span class="mono" title="${esc(c)}">${esc(tail(c))}</span> <a href="#" data-unfolder="${esc(c)}" title="Stop looking in this folder">✕</a>`).join('')}.</div>
      <div><b>Downloading by hand?</b> Periscope opens <b>GGUF</b> files (<code>.gguf</code>). Big models often come in several (<code>…-00001-of-00004.gguf</code>): download all of them into one folder and open the first. A model that comes as <code>.safetensors</code> has to be made ready first: Periscope does that too, from its folder. You can also drop a file on this window.</div>
    </div>
  </div></div>`;
  if (S._pickerHtml !== html || !$('#overlay .picker')) { const t = document.createElement('template'); t.innerHTML = html; morph($('#overlay'), t.content); S._pickerHtml = html; }   // (what you are typing stays)
  const openPath = (path) => openFile(path);
  const addFolder = async (path) => {
    if (!path) return;
    try { S.folders = await api('/models/folders', { add: path }); S.models = null; renderPicker(); toast('Added. Models in that folder are listed under “Your folder”.'); } catch (er) { toast(er.message, true); }
  };
  $('#overlay').onclick = async (e) => {
    if (e.target.closest('a[href="#"]')) e.preventDefault();
    if (e.target.id === 'goWorkshop' || (e.target.classList.contains('overlay') && (S.struct || NO_MODEL_VIEWS.has(S.view)))) {
      $('#overlay').innerHTML = ''; S._pickerHtml = null;
      if (e.target.id === 'goWorkshop') { go('workshop'); renderSidebar(); }
      return;
    }
    if (e.target.id === 'pickFile') return openPath(await window.periscope.pickModelFile());
    if (e.target.id === 'pickFolder') return addFolder(await window.periscope.pickModelFolder());
    if (e.target.id === 'openPath') return openPath($('#pathIn').value.trim());
    if (e.target.id === 'addPath') return addFolder($('#pathIn').value.trim());
    if (e.target.id === 'pkGood') return getGo({ q: '' });
    const cv = e.target.closest('[data-conv]'); if (cv) return getGo({ convert: cv.dataset.conv });
    const rv = e.target.closest('[data-reveal]'); if (rv) return window.periscope.revealPath(rv.dataset.reveal);
    const uf = e.target.closest('[data-unfolder]'); if (uf) { S.folders = await api('/models/folders', { remove: uf.dataset.unfolder }); S.models = null; return renderPicker(); }
    const b = e.target.closest('[data-load]'); if (!b) return;
    openFile(b.dataset.path, b.dataset.load);
  };
  $('#pkGet').onsubmit = (e) => { e.preventDefault(); getGo({ q: $('#pkQ').value }); };
  const pi = $('#pathIn'); if (pi) pi.onkeydown = (e) => { if (e.key === 'Enter') openPath(pi.value.trim()); };
}

/* ------------------------------------------------------------------ jobs */
// GET /jobs/{id} as the engine sends it. Unlike api(), a job whose `error` is set is a good answer here: it is how a
// job says it failed (and why), so the caller can show that instead of losing it.
async function jobGet(id) {
  const r = await fetch(`${API}/jobs/${encodeURIComponent(id)}`);
  let j = null;
  try { j = await r.json(); } catch (_) { /* not JSON: handled below */ }
  if (!r.ok || !j || typeof j !== 'object' || !('done' in j)) throw new Error((j && (j.error || j.detail)) || `the engine answered ${r.status} ${r.statusText}`);
  return j;
}
// How long something takes, in words: 0.4 s, 12 s, 14 min, 2.3 h.
const secs = (s) => (s == null || !isFinite(s) ? '' : s < 10 ? `${s < 1 ? s.toFixed(1) : +s.toFixed(1)} s` : s < 90 ? `${Math.round(s)} s` : s < 5400 ? `${Math.round(s / 60)} min` : s < 129600 ? `${(s / 3600).toFixed(s < 35820 ? 1 : 0)} h` : `${(s / 86400).toFixed(1)} days`);
const etaText = (j) => (j.eta > 0 && !j.done ? `about ${secs(Math.max(1, j.eta))} left` : '');
// Jobs that take a while on a big model can be stopped (POST /jobs/{id}/stop). A stopped job ends "stopped": true (or
// with an error saying so); a trace that is stopped keeps the words it has.
S.stopping = new Set();
async function stopJob(id) {
  if (!id || S.stopping.has(id)) return;
  S.stopping.add(id); paintJobs(); renderStatus();
  try { await api(`/jobs/${encodeURIComponent(id)}/stop`, {}); }
  catch (e) { S.stopping.delete(id); paintJobs(); renderStatus(); toast(`It couldn’t be stopped: ${e.message}`, true); }
}
// A stop button can be redrawn while the pointer is down on it, which loses its click: the press and the release count too.
let stopDown = null;
const stopAt = (e) => { const b = e.target.closest && e.target.closest('[data-jobstop]'); return b ? b.dataset.jobstop : null; };
document.addEventListener('pointerdown', (e) => { stopDown = stopAt(e); });
document.addEventListener('pointerup', (e) => { const id = stopAt(e); if (id && id === stopDown) stopJob(id); stopDown = null; });
document.addEventListener('click', (e) => { const id = stopAt(e); if (id) { e.preventDefault(); stopJob(id); } });
const stopBtn = (id) => (S.stopping.has(id) ? '<span class="dim">stopping…</span>' : `<button class="btn sm jstop" data-jobstop="${esc(id)}" title="Stop this. What it has finished so far is kept where that is possible.">Stop</button>`);
// The engine says which jobs can be stopped. Those of small models are over before a button would help, except the Workshop's
// trainings, which may be for a big model while none (or another) is open.
const canStop = (j) => j.stoppable !== false && (BIG() || j.eta != null || (j.stoppable && /^(variant-|pack-compile)/.test(j.kind)));

// onFail (optional) is called when the job can't start, can't be followed, is stopped (error.stopped), or ends with an
// error; each case is also shown as a toast. opt: {onTick(job), every: ms between questions, quiet: no toast at the end}
async function runJob(startPromise, label, onDone, onFail, opt = {}) {
  let j;
  const told = (e, x) => Object.assign(e, { told: true }, x);   // the toast has said it: a caller needn't again
  try { j = await startPromise; } catch (e) { toast(e.message, true); onFail && onFail(told(e)); return; }
  if (!j || j.id == null) { const e = new Error(`${label}: the engine didn’t start a job`); toast(e.message, true); onFail && onFail(told(e)); return; }
  S.jobs[j.id] = { ...j, label };
  renderStatus(); paintJobs();
  let misses = 0;
  const tick = async () => {
    try { j = await jobGet(j.id); misses = 0; }
    catch (e) {
      if (++misses < 3) { setTimeout(tick, 900 * misses); return; }   // a busy or restarting engine: ask again
      delete S.jobs[j.id]; renderStatus(); paintJobs();
      const err = new Error(`lost track of the job (${e.message})`);
      toast(`${label}: ${err.message}`, true); onFail && onFail(told(err)); return;
    }
    S.jobs[j.id] = { ...j, label };
    renderStatus(); paintJobs();
    if (S.view === 'workshop') wsTick();
    const hl = $('#hLabel'); if (hl && label === 'Labeling' && !j.done) { hl.disabled = true; hl.innerHTML = `<span class="spin"></span> Mapping ${Math.round(j.progress * 100)}%`; }
    if (opt.onTick) opt.onTick(j);
    if (!j.done) return setTimeout(tick, opt.every || 900);
    const asked = S.stopping.delete(j.id);
    delete S.jobs[j.id];
    renderStatus(); paintJobs();
    if (/^variant-/.test(j.kind)) strandsChanged(); else if (/^strand/.test(j.kind) && S.view !== 'strands') S.strands = null;
    if (j.stopped || (asked && (j.error || j.result == null))) {
      if (opt.quiet && j.result != null) { onDone && await onDone(j); return; }
      toast(`${label}: stopped`); onFail && onFail(told(new Error('stopped'), { stopped: true })); return;
    }
    if (j.error) { toast(`${label} failed: ${j.error}`, true); onFail && onFail(told(new Error(j.error))); return; }
    if (!opt.quiet) toast(`${label}: ${j.msg}`);
    onDone && await onDone(j);
  };
  tick();
}
// Some routes answer at once on a small model and with a job on a big one: either way, the result.
const isJob = (r) => !!r && typeof r === 'object' && r.id != null && 'done' in r && 'kind' in r;
function follow(r, label, opt) { return isJob(r) ? new Promise((ok, no) => runJob(Promise.resolve(r), label, (j) => ok(j.result), no, { quiet: true, ...opt })) : Promise.resolve(r); }
function jobRow(j) {
  return `<div class="jobrow" data-job="${esc(j.id)}"><span class="spin"></span> <span class="jl">${esc(j.label)} · <span class="jm">${esc(j.msg || 'starting')}</span></span> <span class="prog"><i style="width:${(j.progress * 100).toFixed(0)}%"></i></span> <span class="je dim">${etaText(j)}</span> <span class="js">${canStop(j) ? stopBtn(j.id) : ''}</span></div>`;
}
function jobHtml() { return Object.values(S.jobs).map(jobRow).join(''); }
// The banner's rows are changed in place, so a Stop button keeps the focus and its place under the pointer.
function paintJobs() {
  const runs = (l) => Object.values(S.jobs).some((j) => j.label === l);
  const lb = $('#labelBtn'); if (lb) lb.disabled = runs('Labeling');
  // A big model takes minutes to hours for these: a second click would line up the same work again.
  if (BIG()) {
    if (lb) lb.classList.toggle('busy', lb.disabled);
    for (const [id, l] of [['#runProfile', 'Skill profile'], ['#strandBuild', 'Building strand']]) {
      const el = $(id); if (!el) continue;
      if (runs(l)) { el.disabled = true; el.classList.add('busy'); } else if (el.classList.contains('busy')) { el.disabled = false; el.classList.remove('busy'); }
    }
  }
  const b = $('#jobBanner'); if (!b) return;
  b.querySelectorAll('[data-job]').forEach((r) => { if (!S.jobs[r.dataset.job]) r.remove(); });
  for (const j of Object.values(S.jobs)) {
    const r = [...b.querySelectorAll('[data-job]')].find((x) => x.dataset.job === String(j.id));
    if (r) paintRow(r, j); else b.insertAdjacentHTML('beforeend', jobRow(j));
  }
}
function paintRow(r, j) {
  r.querySelector('.jm').textContent = j.msg || 'starting'; r.querySelector('.je').textContent = etaText(j);
  r.querySelector('.prog i').style.width = `${(j.progress * 100).toFixed(0)}%`;
  const s = r.querySelector('.js'), want = canStop(j) ? (S.stopping.has(j.id) ? 'off' : 'on') : 'none';
  if (s.dataset.k !== want) { s.dataset.k = want; if (want !== 'on' || !s.querySelector('button')) s.innerHTML = want === 'none' ? '' : stopBtn(j.id); }
}

/* ------------------------------------------------------------------ how long things take on a big model */
// The speed measured when the model opened; before that (or on an older engine), the slow end of the plan's estimate.
function wordsPerSecond() {
  const sp = S.struct.speed, pl = S.struct.plan;
  return sp && sp.tokens_per_second ? { v: sp.tokens_per_second, measured: true } : pl && pl.tokens_per_second ? { v: pl.tokens_per_second[0], hi: pl.tokens_per_second[1], measured: false } : null;
}
// Answers are short unless you ask for more when every word takes a while: about a minute's worth, at least 16.
function answerLen(dflt) {
  const w = BIG() && wordsPerSecond(); if (!BIG()) return dflt;
  return Math.min(dflt, w ? [16, 24, 32, 48, 64, 96, 128, 160].filter((n) => n <= Math.max(16, 75 * w.v)).pop() : 32);
}
// GET /estimate: {seconds: [low, high], text, measured}. null for small models, and when the engine can't say.
async function estimate(op, q = {}) {
  if (!BIG()) return null;
  const key = `${op}|${Object.entries(q).join('&')}|${S.gen}`;
  if (S.est[key] === undefined) {
    try { const r = await api(`/estimate?op=${op}${Object.entries(q).map(([k, v]) => `&${k}=${encodeURIComponent(v)}`).join('')}`); S.est[key] = r && Array.isArray(r.seconds) ? r : null; } catch (_) { return null; }
  }
  return S.est[key];
}
const spanText = ([a, b]) => { const x = secs(a), y = secs(b); return b < 1 ? 'under a second' : x === y ? `about ${x}` : x.split(' ')[1] === y.split(' ')[1] ? `${x.split(' ')[0]} to ${y}` : `${x} to ${y}`; };
const estLine = (r) => (r ? `${spanText(r.seconds)} <span class="dim">${r.measured ? '(from the speed measured on this computer)' : '(an estimate: nothing has been measured on this computer yet)'}</span>` : '<span class="dim">no estimate from the engine</span>');
// Several things in a row: [[op, query, how often], ...]. null when the engine can't say one of them.
async function estSum(op, q) {
  const list = Array.isArray(op) ? op : [[op, q]], rs = await Promise.all(list.map(([o, x]) => estimate(o, x)));
  return rs.every(Boolean) ? { seconds: [0, 1].map((i) => rs.reduce((a, r, k) => a + r.seconds[i] * (list[k][2] || 1), 0)), measured: rs.every((r) => r.measured) } : null;
}
// Fills an element with "Takes ..." once the engine has answered. `q` may be a function, read when it is asked.
async function putEst(sel, op, q, lead = 'Takes ') {
  const el = $(sel); if (!el) return;
  if (!BIG()) { el.textContent = ''; return; }
  const sum = await estSum(op, q); if (!el.isConnected) return;
  el.innerHTML = cap(`${lead}${estLine(sum)}`);
}
// Before something that takes more than 20 seconds on a big model: what it does, how long, and a way out.
async function askTime(title, what, op, q, button = 'Start') {
  if (!BIG()) return true;
  const r = await estSum(op, q);
  if (r && r.seconds[1] <= 20) return true;
  const back = document.activeElement;
  return new Promise((ok) => {
    $('#askTime') && $('#askTime').remove();
    document.body.insertAdjacentHTML('beforeend', `<div class="ws-modal-bg" id="askTime"><div class="ws-modal" role="dialog" aria-modal="true" aria-labelledby="askTimeT"><h3 id="askTimeT">${esc(title)}</h3><p>${what}</p>
      <p class="est-big">${r ? `<b>${spanText(r.seconds)}</b><span class="dim">${r.measured ? 'from the speed measured on this computer when the model opened' : 'an estimate: nothing has been measured on this computer yet'}</span>` : '<b>Time unknown</b><span class="dim">the engine has no estimate for this one; on a model this size it can take from minutes to hours</span>'}</p>
      <p class="muted">You’ll see the time left while it runs, and you can stop it at any moment. The model can’t answer anything else until it’s done.</p>
      <div class="row" style="justify-content:flex-end;gap:8px"><button class="btn" data-ask="0">Not now</button><button class="btn primary" data-ask="1">${esc(button)}</button></div></div></div>`);
    const m = $('#askTime'), end = (v) => { document.removeEventListener('keydown', key, true); m.remove(); if (back && back.isConnected) back.focus(); ok(v); };
    const key = (e) => { if (e.key === 'Escape') { e.stopPropagation(); end(false); } else if (e.key === 'Tab') { const bs = [...m.querySelectorAll('button')], i = bs.indexOf(document.activeElement); e.preventDefault(); bs[(i + (e.shiftKey ? bs.length - 1 : 1)) % bs.length].focus(); } else if (/^[1-9]$/.test(e.key)) e.stopPropagation(); };
    document.addEventListener('keydown', key, true);
    m.onclick = (e) => { const b = e.target.closest('[data-ask]'); if (b) end(b.dataset.ask === '1'); else if (e.target === m) end(false); };
    m.querySelector('[data-ask="1"]').focus();
  });
}

/* ------------------------------------------------------------------ an answer that arrives word by word */
// POST /trace on a big model asks for "stream": the engine answers with a job whose "partial" ({pieces, seconds} of the
// answer so far) grows, and whose result is the trace. An engine that ignores it sends the whole trace, as for small ones.
async function traceRun(body, label) {
  if (!BIG()) return api('/trace', body);
  const t0 = Date.now(), id = {};
  S.live = { id, prompt: body.prompt, max: body.max_new, pieces: [], seconds: [], label, t0, job: null }; paintLive();
  try {
    const r = await api('/trace', { ...body, stream: true });
    if (!isJob(r)) return r;
    if (S.live && S.live.id === id) { S.live.job = r.id; paintLive(); }
    return await follow(r, label, { every: 350, onTick: (j) => {
      const p = j.partial; if (!S.live || S.live.id !== id) return;
      S.live.msg = j.msg; S.live.eta = j.eta;
      if (p && Array.isArray(p.pieces)) {
        const now = (Date.now() - t0) / 1000, seen = S.live.at || (S.live.at = []);
        for (let i = seen.length; i < p.pieces.length; i++) seen.push(now);
        S.live.pieces = p.pieces; S.live.seconds = p.pieces.map((_, i) => (p.seconds && p.seconds[i] != null ? p.seconds[i] : seen[i] - (i ? seen[i - 1] : 0)));
      }
      paintLive();
    } });
  } finally {
    if (S.live && S.live.id === id) { S.live = null; paintLive(); }
    const b = $('#runTrace'); if (b) { b.disabled = false; b.innerHTML = '▶ Run trace'; }
  }
}
const wordTime = (a) => { const x = a.slice(1).filter((v) => v > 0).sort((p, q) => p - q); return x.length ? x[x.length >> 1] : a[0]; };
function liveHtml() {
  const v = S.live; if (!v) return '';
  const n = v.pieces.length, each = n ? wordTime(v.seconds) : null;
  return `<div class="live"><div class="live-h"><span class="spin"></span><div class="grow">${n ? `Word ${n} of at most ${v.max}` : esc(v.msg && v.msg !== 'starting' ? v.msg : 'Reading your prompt')}${each != null ? ` · <b>${secs(each)} a word</b>` : ''}${v.eta > 0 ? ` · up to ${secs(v.eta)} left` : ''}</div><span class="ls">${v.job ? stopBtn(v.job) : ''}</span></div>
    <div class="live-t">${v.pieces.map((p, i) => `<span class="lw" title="${secs(v.seconds[i])}">${esc(nl(p).trim() || '·')}<i>${secs(v.seconds[i])}</i></span>`).join('')}<span class="lw next"></span></div>
    ${n ? '' : `<div class="dim live-n">${PT('The first word takes longest: the model has to read your whole prompt before it can write.', 'Prefill: the whole prompt goes through every layer first.')}</div>`}</div>`;
}
function paintLive() {
  const el = $('#live'); if (!el) return;
  const html = liveHtml(), t = el.querySelector('.live-t'), at = t && t.scrollTop + t.clientHeight >= t.scrollHeight - 8;
  if (el._h === html) return; el._h = html; el.innerHTML = html;
  const t2 = el.querySelector('.live-t'); if (t2 && at !== false) t2.scrollTop = t2.scrollHeight;
}
// "0.3 tok/s" says little when a word takes seconds
const perSec = (v) => (v >= 10 ? fmt(Math.round(v)) : String(+(+v || 0).toFixed(1)));
const paceText = (tr) => (tr.tps < 2 && tr.T > tr.n_prompt ? `${secs(tr.tps > 0 ? 1 / tr.tps : tr.seconds / (tr.T - tr.n_prompt))} a word` : `${perSec(tr.tps)} tok/s`);
async function refreshStruct() {
  const here = still(), st = await api('/structure'); if (!here()) return;
  S.struct = st; PL.setModel(st); renderSidebar(); renderStatus(); redraw(S.view);
}
async function startLabeling() {
  if (!await askTime('Map what each part does', `Periscope runs about 50 short sample texts through the model and notes which of its ${fmt(partsN())} parts respond to what. You only do this once per model: the names are kept.`, 'label', {}, 'Start mapping')) return;
  const here = still();
  runJob(api('/labels/run', {}), 'Labeling', async () => {
    if (!here()) return;
    S.trace = null; S.traces = [];
    const again = S.home && S.home.tr ? S.home.prompt : null;  // recordings made before mapping are cleared by the engine
    if (again) S.home = { prompt: again };
    await refreshStruct();
    if (again && here()) await homeAsk(again, true);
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
  get: '<path d="M12 3v11M7.5 10l4.5 4.5L16.500 10M4 15v3a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2v-3"/>',
  tune: '<path d="M3 9l9-4.500L21 9l-9 4.500zM7 11.500v4.500c0 1.500 2.500 2.500 5 2.500s5-1 5-2.500v-4.500M21 9v5.500"/>',
  workshop: '<path d="M14.7 6.3a4 4 0 0 0-5.2 5.2L3.6 17.4a1.4 1.4 0 0 0 0 2l1 1a1.4 1.4 0 0 0 2 0l5.9-5.9a4 4 0 0 0 5.2-5.2l-2.6 2.6-2.3-.5-.5-2.3z"/>',
};
const VIEWS = [['start', 'Start'], ['get', 'Get'], ['tune', 'Fine-tune'], ['atlas', 'Atlas'], ['trace', 'Trace'], ['debug', 'Debug'], ['skills', 'Skills'], ['transplant', 'Transplant'], ['weights', 'Weights'], ['strands', 'Strands'], ['workshop', 'Workshop']];
// Screens that work with no model open (everything else looks inside the loaded model).
const NO_MODEL_VIEWS = new Set(['get', 'tune', 'workshop']);
// The key that opens a screen: a number, as ever, and a letter for the two that came later.
const VIEW_KEYS = { get: 'g', tune: 'f' }, VIEW_NAMES = { get: 'Get a model', tune: 'Fine-tune: teach the model with your own data' };
VIEWS.filter(([k]) => !VIEW_KEYS[k]).forEach(([k], i) => { VIEW_KEYS[k] = String(i + 1); });
function renderRail() { $('#rail').innerHTML = VIEWS.map(([k, n]) => `<button data-v="${k}" class="${S.view === k ? 'on' : ''}"${VIEW_NAMES[k] ? ` title="${VIEW_NAMES[k]}"` : ''}><span class="k">${VIEW_KEYS[k].toUpperCase()}</span><svg width="20" height="20" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linecap="round" stroke-linejoin="round">${IC[k]}</svg>${n}</button>`).join(''); }
$('#rail').onclick = (e) => { const b = e.target.closest('button'); if (b) go(b.dataset.v); };
document.addEventListener('keydown', (e) => {
  if ((e.metaKey || e.ctrlKey) && e.key === 'k') { e.preventDefault(); $('#search').focus(); return; }
  if (e.target.isContentEditable || /INPUT|TEXTAREA|SELECT/.test(e.target.tagName)) return;
  if (document.getElementById('wsModal') || document.getElementById('askTime')) return;   // the credentials dialog is open: keys don't switch screens behind it
  if (e.metaKey || e.ctrlKey || e.altKey) return;
  const v = VIEWS.find(([k]) => VIEW_KEYS[k] === e.key.toLowerCase()); if (v) { e.preventDefault(); go(v[0]); }      // (or the letter would be typed into the box that screen begins with)
});
$('#dlChip').onclick = () => { if (S.view !== 'get') getGo(); };
// The picker: opened from the title bar, also with the keyboard; closed with Escape or a click beside it, once a model is open.
$('#modelPill').onclick = async () => { S.models = null; await renderPicker(); const q = $('#pkQ'); if (q) q.focus({ preventScroll: true }); };
$('#modelPill').onkeydown = (e) => { if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); $('#modelPill').click(); } };
const pickerClose = () => { if (S.struct) $('#overlay').innerHTML = ''; };
$('#overlay').addEventListener('click', (e) => { if (e.target.classList.contains('overlay')) pickerClose(); });
document.addEventListener('keydown', (e) => { if (e.key !== 'Escape' || !S.struct || !$('#overlay .picker') || $('.ws-modal-bg')) return; pickerClose(); $('#modelPill').focus(); });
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
  if (!S.struct) { $('#sidebar').innerHTML = NO_MODEL_VIEWS.has(S.view) ? '<div class="sb-h">Model</div><div class="sb-open" id="openOther">Open a model to look inside it…</div>' : ''; return; }
  const p = P();
  const syms = Object.entries(p.symbols).map(([id, name]) => { const lb = labelOf(id); const fz = frozenSpec(id); return `<div class="sb-item ${S.sel && S.sel.id === id ? 'on' : ''}" data-sel="${id}"><span class="sdot" style="background:${lb && lb.cat ? CATC[lb.cat] : '#555'}"></span><div class="t"><b class="sym">${esc(name)}</b><span>${id} · ${esc((lb && lb.label) || PT('no clear specialty', 'unlabeled'))}${fz ? ' · ❄ ' + fz.mode : ''}</span></div></div>`; }).join('') || '<div class="sb-item"><div class="t"><span>Name a component in the inspector to add a symbol.</span></div></div>';
  const mods = Object.entries(p.modules || {}).map(([n, m]) => `<div class="sb-item" data-mod="${esc(n)}"><span class="sdot" style="background:#7bd88f"></span><div class="t"><b class="mono">${esc(n)}</b><span>${m.components.length} components · ${esc(m.source || '')}</span></div></div>`).join('') || '<div class="sb-item"><div class="t"><span>None yet. Create one from Skills.</span></div></div>';
  const trs = S.traces.map((t) => `<div class="sb-item ${S.trace && S.trace.id === t.id ? 'on' : ''}" data-tr="${t.id}"><div class="t"><b>${esc(t.prompt.slice(0, 40))}</b><span>${t.T} tokens · ${Object.keys(t.frozen || {}).length} freezes${t.steer && t.steer.length ? ' · steered' : ''}</span></div></div>`).join('') || '<div class="sb-item"><div class="t"><span>No traces yet</span></div></div>';
  $('#sidebar').innerHTML = `
    <div class="sb-h">Model</div>
    <div class="sb-item on" data-v="atlas"><span class="sdot" style="background:#7bd88f"></span><div class="t"><b class="mono">${esc(S.struct.name)}</b><span>${esc((S.struct.family || {}).name || S.struct.arch)} · ${HP().layers} layer${HP().layers === 1 ? '' : 's'}${MOE() ? ` · ${fmt(experts())} experts` : ''} · ${paramsText(2)}</span></div></div>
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
  else if (it.dataset.tr) { const t = S.traces.find((x) => x.id === it.dataset.tr); if (t) { delete S.draft.prompt; setTrace(t); go('trace'); } }
  else if (it.dataset.v) go(it.dataset.v);
};

function renderStatus() {
  const st = S.status || {};
  const js = Object.values(S.jobs);
  const L = LAB();
  $('#modelPill').classList.toggle('none', !S.struct);      // (its dot is green only while a model is open)
  $('#pillName').textContent = S.struct ? S.struct.name : (st.model || 'No model');
  $('#pillSub').textContent = S.struct ? `${paramsText(1)} · ${(S.struct.family || {}).name || S.struct.arch} · ${S.struct.device}` : '';
  $('#statusbar').innerHTML = `<span class="${st.state === 'ready' ? 'ok' : st.state === 'error' ? 'wrn' : ''}">● ${esc(st.msg || 'Connecting to engine…')}</span>
    ${st.gpu_bytes ? `<span>GPU memory ${(st.gpu_bytes / 1e9).toFixed(1)} GB</span>` : ''}
    ${S.struct ? `<span class="acc">❄ ${Object.keys(P().frozen).length} frozen</span><span class="${P().edits.length ? 'wrn' : ''}">✎ ${P().edits.length} weight edit${P().edits.length === 1 ? '' : 's'}</span>` : ''}
    ${S.steer ? '<span class="acc">⇢ steering on</span>' : ''}
    ${S.strands && S.strands.status && S.strands.status.live ? '<span class="acc">≋ strand live</span>' : ''}
    ${js.map((j) => `<span><span class="spin"></span> ${esc(j.label)} ${(j.progress * 100).toFixed(0)}%${etaText(j) ? ` · ${etaText(j)}` : ''}${canStop(j) ? ` ${stopBtn(j.id)}` : ''}</span>`).join('')}
    ${S.busy ? `<span><span class="spin"></span> ${esc(S.busy)}</span>` : ''}
    <span class="spacer"></span>
    ${S.struct ? `<span>${L ? `Labels: ${S.struct.labels.n_labeled}/${S.struct.labels.n_total} components` : 'Not labeled yet'}</span>` : ''}`;
}

function go(v) {
  if (!S.struct && !NO_MODEL_VIEWS.has(v)) {
    // Leaving such a screen with no model open: show the picker; the screen asked for opens once a model is loaded.
    if (NO_MODEL_VIEWS.has(S.view) && S.status && S.status.state !== 'ready') { S.view = v; renderRail(); renderSidebar(); renderPicker(); }
    return;
  }
  // Coming to a no-model screen from elsewhere with no model open: the picker that screen left up goes away.
  const clearPicker = !S.struct && S.view !== v;
  if (clearPicker) { $('#overlay').innerHTML = ''; S._pickerHtml = null; }
  S.view = v; renderRail();
  if (clearPicker) renderSidebar();
  const fn = VIEWS_IMPL[v];
  $('#main').onclick = null; $('#main').onchange = null; $('#main').oninput = null;
  $('#main').innerHTML = fn.html();
  const vh = $('#main .vhead');
  if (vh) {
    vh.insertAdjacentHTML('afterend', guideHtml(v));
    // In plain mode the guide card replaces the technical intro paragraph.
    const vp = vh.querySelector('p');
    if (S.plain && vp && v !== 'atlas' && PL.GUIDES[v]) vp.textContent = PL.GUIDES[v].title.replace(/([^?!.])$/, '$1.');
  }
  $('#main').scrollTop = 0;
  fn.mount && fn.mount();
  if (BIG()) paintJobs();
  renderInspector();
}
function renderAll() { renderSidebar(); renderStatus(); const v = VIEWS_IMPL[S.view]; if (v.redraw && $('#main').firstChild) { v.redraw(); renderInspector(); } else go(S.view); }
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
$('#plainToggle').onclick = (e) => { const b = e.target.closest('button'); if (!b) return; S.plain = b.dataset.p === '1'; localStorage.setItem('periscope.plain', S.plain ? '1' : '0'); renderPlainToggle(); hideTip(); if (S.struct) renderAll(); else if (NO_MODEL_VIEWS.has(S.view)) go(S.view); };
renderPlainToggle();

/* ------------------------------------------------------------------ trace helpers */
function setTrace(tr) {
  if (!tr._mix) { tr._mix = f16(tr.mix); tr._ffn = f16(tr.ffn); tr._la = GRAPH() ? busyOf(tr) : f16(tr.layer_act); }
  S.trace = tr; S.lensCache = {}; S.firedCache = {};
  if (S.tok < tr.n_prompt - 1 || S.tok >= tr.T) S.tok = Math.min(tr.T - 1, tr.n_prompt);
  S.cursor = { t: S.tok, l: 0 };
}
function traceAct(id, t) {
  const tr = S.trace; if (!tr) return null;
  const c = parseComp(id); if (!c) return null;
  const n = c.kind === 'mixer' ? mixRow(tr) : ffnRow(tr); if (c.l >= tr.L || c.idx >= n) return null;
  return (c.kind === 'mixer' ? tr._mix : tr._ffn)[(c.l * tr.T + t) * n + c.idx];
}
// How many numbers a recording keeps for each layer and word: as many as the layer with the most parts has. Layers with
// fewer fill the rest with zeros.
// How busy a layer was with a word: the average of the parts that worked on it. (An expert the word wasn't sent to doesn't
// count: with hundreds of them every other layer would look asleep next to one that has none.)
function busyOf(tr) {
  const out = new Float32Array(tr.L * tr.T), M = mixRow(tr), F = ffnRow(tr);
  for (let l = 0; l < tr.L; l++) {
    const nm = Math.min(LM(l).n, M), nf = Math.min(LF(l).n, F), pool = expL(l);
    for (let t = 0; t < tr.T; t++) {
      const at = l * tr.T + t; let sum = 0, n = nm + (pool ? 0 : nf);
      for (let i = at * M; i < at * M + nm; i++) sum += tr._mix[i];
      for (let i = at * F; i < at * F + nf; i++) if (tr._ffn[i]) { sum += tr._ffn[i]; if (pool) n++; }
      out[at] = n ? sum / n : 0;
    }
  }
  return out;
}
const mixRow = (tr) => (tr.shape && tr.shape.mix ? tr.shape.mix[2] : NMIX()), ffnRow = (tr) => (tr.shape && tr.shape.ffn ? tr.shape.ffn[2] : NFFN());
async function runTrace(prompt, opts = {}) {
  const here = still();
  if (S.live) { toast('One answer at a time: stop this one first, or wait for it.', true); return; }
  if (S.view === 'trace') typedRead();
  S.busy = BIG() ? null : 'Generating with hooks…'; renderStatus();   // (a big model's words show their own progress)
  const btn = $('#runTrace'); if (btn) { btn.disabled = true; btn.innerHTML = '<span class="spin"></span> Running'; }
  try {
    const tr = await traceRun({ prompt, max_new: lookFor(prompt, opts.max_new || answerLen(160)), think: !!opts.think, frozen: S.applyFreeze ? P().frozen : {}, steer: S.steer ? [S.steer] : [] }, 'Trace');
    if (!here()) return;
    S.traces.unshift(tr); if (S.traces.length > 12) S.traces.pop();
    S.tok = tr.n_prompt; setTrace(tr);
    S.bpHits = [];
  } catch (e) { if (here() && !e.told) toast(e.message, true); }
  if (here()) S.busy = null;
  renderStatus(); renderSidebar();
}

/* =================================================================== START (guided walkthrough for newcomers) */
const SUGGEST = [['A fact', 'What is the capital of France?'], ['Math', 'What is 17 times 23?'], ['Code', 'Write a Python function that reverses a string.'],
  ['Translation', 'Translate "good morning" into French.'], ['Creative', 'Write a haiku about the ocean.']];
const pct = (p) => (p >= 0.995 ? '>99' : p < 0.01 ? (p > 0 ? '<1' : '0') : Math.round(p * 100)) + '%';
const q = (s) => `“${esc(String(s).trim() || s)}”`;
const unitOf = (c) => LY.unitAt(LM(c.l), c.idx);
const backOf = (c) => { const u = unitOf(c); return u.back != null ? u.back : isAttn(c.l); };   // does this part look back at the words, or keep a memory?
function partKind(id) { const c = parseComp(id); return c.kind === 'mixer' ? (unitOf(c).unit !== 'head' ? UNIT[unitOf(c).unit][0] : backOf(c) ? 'context reader' : 'memory reader') : expL(c.l) ? 'expert' : 'knowledge group'; }
function partName(id) { const lb = labelOf(id), sym = symName(id); return sym || (lb && lb.cat ? (lb.cat === 'circuit' ? lb.label : CATN[lb.cat]) : null); }
// An answer can take long enough to write the next question meanwhile: when it arrives and the screen is drawn again, what
// you typed since you asked stays, and so does the cursor. A prompt you typed is still there when you come back to its screen.
const DRAFTS = new Set(['hPrompt', 'prompt']);
document.addEventListener('input', (e) => { const t = e.target; if (t.id && t.closest && t.closest('#main')) { t._typed = true; if (DRAFTS.has(t.id)) S.draft[t.id] = t.value; } });
const typedRead = () => $('#main').querySelectorAll('input[id],textarea[id]').forEach((x) => { x._typed = false; delete S.draft[x.id]; });   // it has been sent
// Something finished: its screen is drawn again if you are still on it, where you had scrolled to. It never takes you there.
function redraw(v) { if (S.view !== v) return; const y = $('#main').scrollTop; goKeep(v); $('#main').scrollTop = y; }
function goKeep(v) {
  if (S.view !== v) return go(v);
  const kept = [...$('#main').querySelectorAll('input[id],textarea[id]')].filter((x) => x._typed).map((x) => [x.id, x.type === 'checkbox' ? 'checked' : 'value', x.type === 'checkbox' ? x.checked : x.value]);
  const a = document.activeElement, on = a && a.id && $('#main').contains(a) ? [a.id, a.selectionStart, a.selectionEnd] : null, y = $('#main').scrollTop;
  go(v);
  for (const [id, k, x] of kept) { const el = document.getElementById(id); if (el) { el[k] = x; el._typed = true; } }
  if (on && kept.length) { const el = document.getElementById(on[0]); if (el) { el.focus({ preventScroll: true }); if (on[1] != null) el.setSelectionRange(on[1], on[2]); $('#main').scrollTop = y; } }
}
// again: Periscope asks it once more by itself (after mapping): what you are writing meanwhile is not that question.
async function homeAsk(prompt, again) {
  prompt = (prompt || '').trim(); if (!prompt) return;
  if (S.live) { toast('One answer at a time: stop this one first, or wait for it.', true); return; }
  if (S.view === 'start' && !again) typedRead();
  const here = still();
  S.home = { prompt, busy: 'run' }; if (S.view === 'start') { if (again) redraw('start'); else go('start'); }
  try {
    const tr = await traceRun({ prompt, max_new: lookFor(prompt, S.maxNew || answerLen(60)), frozen: {}, steer: [] }, 'Answer');
    if (!here()) return;
    S.traces.unshift(tr); if (S.traces.length > 12) S.traces.pop(); setTrace(tr); renderSidebar();
    S.home = { prompt, tr };
    if (BIG() && ['start', 'trace', 'debug'].includes(S.view)) goKeep(S.view);
    if (saidSomething(tr)) { const story = await api(`/trace/${tr.id}/story`); if (!here()) return; S.home.story = story; }
  } catch (e) { if (!here()) return; if (!e.told) toast(e.message, true); S.home = { prompt, tr: S.home && S.home.tr }; }
  if (S.view === 'start') { goKeep('start'); const r = $('#hResult'); if (r && !again) r.scrollIntoView({ behavior: 'smooth', block: 'start' }); }
}
// Whether an answer has a word in it that can be looked at. A model can end its answer at once, or write only blanks.
const saidSomething = (tr) => tr.pieces.slice(tr.n_prompt, tr.T).some((p, i) => !tr.special[tr.n_prompt + i] && p.trim());
// "Layers 0 to 2 have ... instead": where a mixture of experts has layers without experts (GLM's first three)
const wsPlanBytes = () => { const z = (S.struct.plan || {}).sizes; return z ? z.file : null; };
const denseText = (say) => { const d = denseLs(); return d.length ? say(LY.which(d, HP().layers), d.length) : ''; };
// A big model on this computer: the engine's sentence about it, the speed measured when it opened, what is new inside.
function planHtml() {
  if (!BIG()) return '';
  const st = S.struct, hp = HP(), pl = st.plan || {}, sp = st.speed, ty = new Set(st.layers.map((x) => x.type));
  const parts = GRAPH() ? madeOf() : [['streamed', 'weights read from your drive'], hp.streams > 1 && ['streams', `${hp.streams} parallel scratchpads`], ty.has('kda') && ['kda', 'KDA memory layers'], ty.has('mla') && ['mla', 'MLA look-back layers'], ty.has('deltanet') && ['deltanet', 'DeltaNet memory layers'],
    (hp.sparse_attention_budget || hp.attention_budget) && ['indexer', 'an indexer for long texts'], engramL() >= 0 && ['engram', `an engram in layer ${engramL()}`], denseLs().length && ['dense_layers', `${denseLs().length} dense layers first`]].filter(Boolean);
  return `<div class="panel bigplan"><div class="panel-h"><span>${PT('How it runs on this computer', 'Memory plan')}</span><span class="r">${pl.sizes && pl.sizes.file ? `${wsGB(pl.sizes.file)} on disk` : ''}</span></div><div class="pb"><p>${esc(pl.text || (GRAPH() && !STREAMED() ? 'It fits in this computer’s memory.' : 'Its weights are read from your drive as words need them.'))}</p>${st.causal === false ? '<p>This model doesn’t write from left to right: it sees a whole text at once, later words included. Periscope lets it write one word at a time all the same, so its answers are rougher than in a program made for it.</p>' : ''}
    ${sp && sp.tokens_per_second ? `<p><b>Measured when it opened: ${sp.tokens_per_second < 2 ? `${secs(1 / sp.tokens_per_second)} a word` : `${perSec(sp.tokens_per_second)} words a second`}.</b> <span class="muted">Answers stop after ${S.maxNew || answerLen(60)} words here unless you ask for more.</span></p>` : ''}
    ${st.chat && st.chat.problem ? `<p class="chatwhy">${esc(st.chat.problem)} Its answers can be odd because of that.</p>` : ''}
    <div class="newparts"><span class="muted">${GRAPH() ? 'What it is made of:' : 'New in this model:'}</span>${parts.map(([k, t], i) => `<span>${k ? term(k, t) : t}${i < parts.length - 1 ? ' <i>·</i>' : ''}</span>`).join('')}</div></div></div>`;
}
// The kinds of layers and the special parts a model has, each with the glossary entry that explains it (or none).
function madeOf() {
  const st = S.struct, hp = HP(), L = st.layers.length, codes = [...new Set(st.layers.map((x) => x.type))], of = (c) => layersOf((l) => LT(l) === c), ex = layersOf(expL), dn = layersOf((l) => LF(l).n && !expL(l)), no = layersOf((l) => !LF(l).n);
  const many = (ls, one, more) => `${ls.length === L ? 'all ' : ''}${ls.length} ${ls.length === 1 ? one : more}`;
  return [STREAMED() && ['streamed', 'weights read from your drive'],
    ...codes.slice(0, 5).map((c) => { const k = LY.kind(c, st.layer_types); return [k.term, `${many(of(c), k.word, k.word.replace(/\blayer\b/, 'layers'))}`]; }),
    ex.length && ['expert', `${range(ex.map(experts))} experts in ${ex.length === L ? 'every layer' : LY.which(ex, L)}`], ex.length && dn.length && ['ffn_dense', `one shared network in ${LY.which(dn, L)}`],
    no.length && [null, no.length === L ? 'layers without a network of their own' : `${LY.which(no, L)} without a network of ${no.length === 1 ? 'its' : 'their'} own`],
    hp.streams > 1 && ['streams', `${hp.streams} parallel scratchpads`], (hp.sparse_attention_budget || hp.attention_budget) && ['indexer', 'an indexer for long texts'], engramL() >= 0 && ['engram', `an engram in layer ${engramL()}`]].filter(Boolean).map(([k, t]) => [k, esc(t)]);
}
/* A look at a text keeps, for every layer, which word looked at which: twice the words is four times the work and the room.
   The engine says how many tokens one look can take (limits.look: the prompt and the answer together). The screens warn while
   you type and keep the answer within it; a token is about 3.6 characters of ordinary text, so the engine has the last word. */
const lookMost = () => (S.struct.limits && S.struct.limits.look) || 0;
const tokensIn = (s) => Math.ceil(String(s || '').length / 3.6);
const lookFor = (prompt, want) => { const m = lookMost(); return m ? Math.max(1, Math.min(want, m - tokensIn(prompt) - 24)) : want; };
function promptRoom(sel, note) {
  const el = $(sel), out = $(note), m = lookMost(); if (!el || !out || !m) return;
  const say = () => { const n = tokensIn(el.value), t = S.struct.limits.text; out.className = `room ${n > m ? 'over' : ''}`; out.textContent = n < 0.4 * m ? '' : n > m ? `This text is about ${fmt(n)} tokens long. Periscope can record up to ${fmt(m)} here, the answer included.${t ? ` ${t}` : ''} Shorten it to look inside.` : `About ${fmt(n)} tokens. Periscope can record up to ${fmt(m)} here, the answer included, and long texts take much longer.`; };
  el.addEventListener('input', say); say();
}
// Step 4 of the explainer, from what the layers of this model are
function primerLayers() {
  const st = S.struct, L = st.layers.length, back = layersOf(isAttn), mem = layersOf((l) => /^(deltanet|kda|linear|ssm|rwkv)$/.test(LT(l))), near = layersOf((l) => LT(l) === 'conv'), ex = layersOf(expL), cl = layersOf((l) => LF(l).n && !expL(l)), no = layersOf((l) => !LF(l).n);
  const ns = (ls) => range(ls.map((l) => LM(l).n).filter(Boolean)), heads = (ls) => ls.some((l) => LY.ways(LM(l)).some((p) => p.unit === 'head')), who = (ls) => (ls.length === L ? 'all of them' : `${ls.length} of them`);
  const read = [back.length && `${who(back)} look back at the earlier words${heads(back) ? `, with ${ns(back)} ${term('mixer', 'context readers')} each` : ''}`, mem.length && `${who(mem)} keep a running ${term('memory', 'memory')} of the text${heads(mem) ? '' : mem.some((l) => LM(l).n) ? ` in many ${term('channel', 'channels')}` : ''}`, near.length && `${who(near)} ${term('conv', 'blend')} each word with its neighbours`].filter(Boolean);
  const know = [ex.length && `${ex.length === L ? '' : `in ${LY.which(ex, L)} `}a ${term('router', 'router')} sends the token to ${topK() ? fmt(topK()) : 'a few'} of ${range(ex.map(experts))} ${term('expert', 'experts')}`, cl.length && `${ex.length ? `in ${LY.which(cl, L)} ` : ''}its ${term('ffn', 'knowledge groups')} add what they know`].filter(Boolean);
  return `${L === 1 ? 'Its one layer reads' : 'The layers read'} the text first: ${read.join('; ') || 'here each word is worked on by itself'}. ${know.length ? `Then ${know.join('; ')}.` : 'They have no separate knowledge part.'}${know.length && no.length && no.length < L ? ` (${LY.which(no, L)[0].toUpperCase() + LY.which(no, L).slice(1)} ${no.length === 1 ? 'has' : 'have'} no such part.)` : ''} Every layer adds its notes to a shared ${term('residual', 'scratchpad')}.`;
}
const lenPick = (id, dflt) => { const v = S.maxNew || answerLen(dflt); return `<label class="lenpick">up to <input id="${id}" class="inp" type="number" min="1" max="1000" value="${v}" style="width:62px"> ${PT('words', 'tokens')}</label>`; };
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
    <div class="doors"><button class="door" data-go="tune"><b>Teach it something →</b><span>Fine-tune it with your own questions and answers, documents or chats.</span></button><button class="door" data-go="get"><b>Get another model →</b><span>Search, pick a size that fits this computer, download it.</span></button></div>
    ${planHtml()}
    <div class="hsteps">${[['Ask it something', 1], ['See how it picked a word', 2], ['Change one part and see what happens', 3]].map(([t, n]) => `<div class="hstep ${step > n ? 'done' : step === n ? 'cur' : ''}"><b>${step > n ? '✓' : n}</b>${t}</div>`).join('<span class="step-ar">→</span>')}</div>
    ${open ? `<div class="panel primer"><div class="panel-h"><span>How a language model works, in 60 seconds</span><span class="r">using ${esc(st.name)}'s real numbers · hover underlined words for more</span></div>
      <div class="pflow">
        <div class="pstep"><div class="pn">1</div><h4>Your text</h4><p>You type a message. The model only ever does one thing: guess the next little piece of text.</p></div><div class="par">→</div>
        <div class="pstep"><div class="pn">2</div><h4>Cut into ${term('token', 'tokens')}</h4><div class="ptoks">${ex.map((p) => `<span>${esc(nl(p))}</span>`).join('')}</div><p>Words, word pieces and symbols. It knows ${term('vocab', fmt(hp.vocab))} of them.</p></div><div class="par">→</div>
        <div class="pstep"><div class="pn">3</div><h4>Turned into numbers</h4><p>Each token becomes a list of ${fmt(hp.d_model)} numbers (its ${term('embedding', 'embedding')}), a rough "meaning".</p></div><div class="par">→</div>
        <div class="pstep wide"><div class="pn">4</div><h4>Up through ${hp.layers} ${term('layer', hp.layers === 1 ? 'layer' : 'layers')}</h4><p>${GRAPH() ? primerLayers() : `Each layer does two things. Its ${st.n_mix} ${term('mixer', 'context readers')} look back at the earlier words, then ${MOE() ? `a ${term('router', 'router')} sends the token to ${st.top_k} of its ${st.experts} ${term('expert', 'experts')}${denseText((l) => ` (${l} have ${term('ffn_dense', 'knowledge groups')} instead)`)}, which` : `its ${term('ffn', 'knowledge groups')} (${fmt(hp.ffn)} neurons)`} add what they know. Every layer adds its notes to a shared ${term('residual', 'scratchpad')}.`}</p></div><div class="par">→</div>
        <div class="pstep"><div class="pn">5</div><h4>Pick the next token</h4><p>The top layer gives every token a ${term('probability', 'probability')}. The most likely one is written, and the whole thing repeats for the next token.</p></div>
      </div>
      <div class="pnote">Periscope lets you watch steps 4 and 5 as they happen, see which parts did the work, and switch parts off to find out what they are for. Nothing here changes the model on disk unless you choose to save a copy.</div></div>` : ''}
    <div class="panel ask"><div class="panel-h"><span><b class="stepn">1</b> Ask it something</span><span class="r">${BIG() ? `<span id="hEst"></span>` : 'short questions work best on small models'}</span></div>
      <div class="pb"><div class="askrow"><textarea class="prompt" id="hPrompt" rows="2" spellcheck="false">${esc(S.draft.hPrompt != null ? S.draft.hPrompt : H.prompt || SUGGEST[0][1])}</textarea><button class="btn primary big" id="hRun" ${H.busy === 'run' && BIG() ? 'disabled' : ''}>${H.busy === 'run' ? '<span class="spin"></span> Thinking…' : 'Ask ▶'}</button></div>
      <div id="hRoom" class="room"></div>
      ${BIG() ? `<div class="lenrow">Answer ${lenPick('hMax', 60)}<span class="dim">Every word it writes takes about as long as the last one, so short answers come sooner.</span></div>` : ''}
      <div class="chips">${SUGGEST.map(([k, v]) => `<button class="chip" data-sug="${esc(v)}"><b>${k}</b> ${esc(v)}</button>`).join('')}</div></div></div>
    <div id="live">${H.busy === 'run' ? liveHtml() : ''}</div>
    <div id="hResult">${H.tr ? homeResultHtml() : ''}</div>
    <div class="panel"><div class="panel-h"><span>Where to go next</span><span class="r">the other screens, from simplest to most advanced</span></div><div class="nextgrid">
      ${[['atlas', 'Atlas', 'The map: every part of the model on one screen, coloured by what it seems to do.'], ['trace', 'Trace', 'The full recording of a run: activity for every word, layer and part.'], ['skills', 'Skills', 'Quizzes that measure what the model is good at, and which layers and parts that skill lives in.'], ['debug', 'Debug', 'Breakpoints and step-through, like a code debugger, over a recorded run.'], ['transplant', 'Transplant', 'Boost a skill, nudge the model toward it, or copy it into another model.'], ['weights', 'Weights', BIG() ? `Look at the raw numbers${MOE() ? ', one expert at a time' : ''}, change them, and save your version as a small adapter or a full copy.` : 'Edit the raw numbers and save the result as a new Ollama model.'], ['workshop', 'Workshop', 'Build your own version of a model file: teach it the Godot 4.8 docs, books you own and answers you liked, test it, keep it, and benchmark it at Godot.']].map(([v, n, d]) => `<button class="nextcard" data-go="${v}"><b>${n} →</b><span>${d}</span></button>`).join('')}</div></div>`;
  },
  mount() {
    const run = () => homeAsk($('#hPrompt').value);
    promptRoom('#hPrompt', '#hRoom');
    $('#hRun').onclick = run;
    const hm = $('#hMax'), est = () => putEst('#hEst', 'trace', { tokens: S.maxNew || answerLen(60) }, 'An answer takes ');
    if (hm) { hm.onchange = () => { S.maxNew = Math.max(1, Math.min(1000, Math.round(+hm.value) || answerLen(60))); hm.value = S.maxNew; est(); }; est(); }
    if (BIG() && !S.struct.labels) putEst('#hLabelEst', 'label', {}, 'It takes ');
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
  const H = S.home, here = still(); if (!H || !H.tr) return;
  try { H.story = await api(`/trace/${H.tr.id}/story?j=${j}`); } catch (e) { if (here()) toast(e.message, true); return; }
  const r = $('#hResult'); if (r && here() && S.home === H) { r.innerHTML = homeResultHtml(); putEst('#hLabelEst', 'label', {}, 'It takes '); }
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
    <div class="panel"><div class="panel-h"><span><b class="stepn">2</b> Here is what it said</span><span class="r">${tr.T - tr.n_prompt} tokens in ${BIG() ? secs(tr.seconds) + `, ${paceText(tr)}` : tr.seconds + 's'} · <a href="#" id="hTrace" style="color:var(--accent2)">open the full recording in Trace</a></span></div>
      <div class="pb">${saidSomething(tr) ? `<div class="answer">${ans}</div><div class="hint">👆 Click any highlighted word to see how the model came up with it.</div>` : '<div class="muted noans">It ended its answer at once, without writing a word. Try another question, or word this one differently.</div>'}</div></div>
    ${s ? storyHtml(s) : ''}
    ${s ? experimentsHtml(s) : ''}`;
}
function storyHtml(s) {
  const L = s.n_layers, d = s.decided_at, word = s.word || s.token;
  const seen = s.layers.map((x) => x && x.p != null && x.top != null);   // layers whose guess can be read out: all of them in most models
  const top10 = s.layers.findIndex((x, l) => seen[l] && x.rank <= 10), blind = seen.map((v, l) => (v ? -1 : l)).filter((l) => l >= 0);
  let txt = `To write ${q(s.token)}, the model passed everything so far up through ${L === 1 ? 'its one layer' : `all ${L} layers`}. `;
  if (s.word_pieces && s.word_pieces.length > 1) txt += `(It spells ${q(word)} as ${s.word_pieces.length} tokens: ${s.word_pieces.map((p) => q(p)).join(' + ')}. This is the ${['first', 'second', 'third', 'fourth'][s.piece_index] || 'next'} one.) `;
  if (blind.length === L) txt += `What it would have answered after each layer can’t be read out of this model, so only its final choice is known: ${pct(s.final_p)} ${term('probability', 'confidence')}. `;
  if (top10 > 0) txt += `For the first ${top10} layers it wasn’t even among the model’s top 10 guesses. `;
  else if (top10 === 0) txt += 'It was among the top guesses from the very first layer, which is typical for predictable words. ';
  if (d != null) {
    txt += `From layer ${d} on it was the model’s number-one choice, and it finished at ${pct(s.final_p)} ${term('probability', 'confidence')}. `;
    txt += d >= 0.75 * (L - 1) ? 'That decision came late, near the top of the stack, which is typical for facts and real answers.' : d <= 0.3 * (L - 1) ? 'That decision came early: an easy, predictable token.' : 'That decision came in the middle layers.';
  }
  if (blind.length && blind.length < L) txt += ` (The guess after ${LY.which(blind, L)} can’t be read out, so ${blind.length === 1 ? 'it is' : 'they are'} left empty below.)`;
  const W = 600, Hh = 150, bw = W / L, thin = bw < 5 ? 0.5 : 1, wide = Math.min(bw - 2 * thin, 60), step = Math.ceil(L / 12);
  const bars = s.layers.map((x, l) => { if (!seen[l]) return `<g><title>Layer ${l}: ${esc(PL.missing('lens', LX(l), KD(l)))}</title><rect x="${(l * bw + (bw - wide) / 2).toFixed(1)}" y="${Hh - 18}" width="${wide.toFixed(1)}" height="1.5" fill="#2a3344"/></g>`; const h = Math.max(1.5, x.p * (Hh - 24)), on = d != null && l >= d; return `<g><title>${esc(`Layer ${l}: ${JSON.stringify(s.token)} at ${pct(x.p)} (guess #${x.rank}) · top guess ${JSON.stringify(x.top)} ${pct(x.top_p)}`)}</title><rect x="${(l * bw + (bw - wide) / 2).toFixed(1)}" y="${(Hh - 16 - h).toFixed(1)}" width="${wide.toFixed(1)}" height="${h.toFixed(1)}" rx="2" fill="${on ? '#5ee1c9' : '#3a4a66'}"/></g>`; }).join('');
  const xl = s.layers.map((x, l) => (l === L - 1 || (l % step === 0 && (L < 40 || L - 1 - l >= step * 0.6))) ? `<text x="${(l * bw + bw / 2).toFixed(1)}" y="${Hh - 3}" text-anchor="middle">${l}</text>` : '').join('');
  const mk = d != null ? `<line x1="${(d * bw).toFixed(1)}" x2="${(d * bw).toFixed(1)}" y1="4" y2="${Hh - 16}" stroke="#f2b84b" stroke-dasharray="3 3"/><text x="${(d > L * 0.6 ? d * bw - 4 : d * bw + 4).toFixed(1)}" y="13" fill="#f2b84b" text-anchor="${d > L * 0.6 ? 'end' : 'start'}">${d > L * 0.6 ? 'decided here →' : '← decided here'}</text>` : '';
  const pick = []; const nPick = Math.min(8, L); for (let i = 0; i < nPick; i++) pick.push(nPick < 2 ? 0 : Math.round(i * (L - 1) / (nPick - 1)));
  const guesses = [...new Set(pick)].filter((l) => seen[l]).map((l) => { const x = s.layers[l], hit = x.top === s.token; return `<div class="gs ${hit ? 'hit' : ''}"><span>layer ${l}</span><b>${esc(JSON.stringify(x.top))}</b><i>${pct(x.top_p)}</i></div>`; }).join('');
  const comps = s.components.slice(0, 5).map((c) => { const lb = labelOf(c.id), col = lb && lb.cat ? CATC[lb.cat] : '#566'; const name = partName(c.id); return `<div class="prow"><span class="sdot" style="background:${col}"></span><div class="grow" data-part="${c.id}" style="cursor:pointer"><b>${name ? esc(name) : '<span class="dim">no clear specialty</span>'}</b><span>${partKind(c.id)} in layer ${parseComp(c.id).l} · <span class="mono">${c.id}</span>${lb && lb.label && lb.cat !== 'circuit' ? ` · fires on ${esc(lb.label.split(': ')[1] || '')}` : ''}</span></div><button class="btn sm" data-exp="off" data-arg="${c.id}">Turn off &amp; re-ask</button></div>`; }).join('');
  let used = '';
  if (s.experts && MOE()) {
    const strip = s.experts.map((row, l) => { const top = row && row[0]; if (!top || !expL(l)) return ''; const id = compId(l, 'ffn', top.e), lb = labelOf(id), col = lb && lb.cat ? CATC[lb.cat] : '#4a5568'; return `<span class="xchip" data-part="${id}" style="background:${col}${lb && lb.cat ? '55' : ''};border-color:${col}" title="${esc(`Layer ${l}: expert ${top.e} did ${pct(top.w)} of the work${lb && lb.label ? ' · ' + lb.label : ''}. Others: ${row.slice(1).map((r) => r.e).join(', ')}`)}"><i>L${l}</i>${top.e}</span>`; }).join('');
    used = `<div class="sub-h">Which ${term('expert', 'experts')} handled it</div><div class="muted" style="font-size:11.5px;margin-bottom:6px">In ${GRAPH() && layersOf(expL).length < L ? LY.which(layersOf(expL), L) : `every layer${GRAPH() ? '' : denseText((l) => ` (except ${l}, which have none)`)}`} the router sent this token to ${topK() ? fmt(topK()) : 'a few'} of ${GRAPH() ? range(layersOf(expL).map(experts)) : S.struct.experts} experts. Shown: the one doing the most work in each layer (hover for the rest, click to inspect).</div><div class="xstrip">${strip}</div>`;
  }
  return `<div class="story-grid">
    <div class="panel"><div class="panel-h"><span>How did it come up with ${q(word)}?</span><span class="r">${term('logit_lens', 'peeking at each layer')}</span></div><div class="pb">
      <p class="story">${txt}</p>
      ${blind.length === L ? '' : `<div class="sub-h">Its confidence in ${q(s.token)} after each layer</div>
      <svg class="lchart" viewBox="0 0 ${W} ${Hh}" preserveAspectRatio="none"><line x1="0" x2="${W}" y1="${Hh - 16}" y2="${Hh - 16}" stroke="#2a3344"/>${bars}${mk}<g class="xl">${xl}</g></svg>
      <div class="dim" style="font-size:10.5px;margin-top:2px">layer → · bar height = probability · hover a bar for details</div>
      <div class="sub-h">What it was guessing along the way</div><div class="guesses">${guesses}</div>`}</div></div>
    <div class="panel"><div class="panel-h"><span>Which parts were busiest</span><span class="r">while choosing ${q(s.token)}</span></div><div class="pb">
      ${S.struct.labels ? '' : `<div class="banner sm"><div class="grow">Parts don’t have names yet. <b>Map the model</b> first: Periscope reads about 50 sample texts (code, math, facts, other languages…) through it and notes which parts react to which kind of text. ${BIG() ? '<span id="hLabelEst"></span>' : 'Under a minute on small models.'}</div><button class="btn primary" id="hLabel">Map the model</button></div>`}
      ${comps ? '' : '<div class="muted">This model has no heads, channels, knowledge groups or experts that Periscope could show one by one, so there is no ranking here.</div>'}<div class="plist">${comps}</div>
      <div class="dim" style="font-size:10.5px;margin-top:6px"${comps ? '' : ' hidden'}>“Busiest” means most active compared with its usual level. Click a part to read about it in the right-hand panel.</div>
      ${used}</div></div>
  </div>`;
}
function experimentsHtml(s) {
  const H = S.home, L = s.n_layers, top = s.components[0], d = s.decided_at;
  let bestE = null; if (s.experts) s.experts.forEach((row, l) => { if (l >= Math.floor(L / 2) && expL(l) && row && row[0] && (!bestE || row[0].w > bestE.w)) bestE = { l, e: row[0].e, w: row[0].w }; });
  const labeled = !!S.struct.labels;
  const cards = [
    top && ['off', top.id, '🔌', 'Turn off the busiest part', `Switch off ${partKind(top.id)} <span class="mono">${top.id}</span>${partName(top.id) ? ` (${esc(partName(top.id))})` : ''} and ask again.`],
    d != null && L > 1 && ['skip', String(d), '⤳', `Skip layer ${d}`, 'Skip the layer where the model made up its mind, and see whether a later layer can still get there.'],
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
  const H = S.home, here = still(); if (!H || !H.tr) return;
  if (kind === 'skills') { go('skills'); return; }
  if (kind === 'label') { startLabeling(); return; }
  if (kind === 'keep') { await toggleFreeze(arg); toast(`${arg} stays switched off (❄) in Trace, Debug and Skills until you unfreeze it`); return; }
  let frozen = {}, steer = [], title = '', keep = null;
  if (kind === 'off') { frozen = { [arg]: 'zero' }; title = `With ${partKind(arg)} ${arg} switched off`; keep = arg; }
  else if (kind === 'block') { frozen = { [arg]: 'zero' }; title = `With expert ${parseComp(arg).idx} in layer ${parseComp(arg).l} blocked`; keep = arg; }
  else if (kind === 'skip') { frozen = { ['layer:' + arg]: 'zero' }; title = `With layer ${arg} skipped`; }
  else if (kind === 'steer') {
    if (!S.struct.labels) { toast('Map the model first (it builds the topic directions)', true); return; }
    const cat = ($('#steerCat') || {}).value || 'code', layer = Math.min(HP().layers - 1, Math.round(HP().layers * 0.45));
    H.steerCat = cat; steer = [{ cat, layer, k: 4 }]; title = `Nudged toward ${CATN[cat]} at layer ${layer}`;
  }
  const n = BIG() ? Math.max(1, H.tr.T - H.tr.n_prompt) : 60;
  if (!await askTime('Ask it again, twice', `Periscope writes the answer once as normal and once with your change (up to ${n} words each), then compares the two.`, [['trace', { tokens: n }, 2]], {}, 'Ask again')) return;
  H.busy = 'exp'; const er = $('#expRes'); if (er) er.innerHTML = '<div class="empty"><span class="spin"></span> Asking again with your change…</div>';
  try { const r = await follow(await api('/compare', { prompt: H.prompt, frozen, steer, max_new: n, ...(BIG() ? { stream: true } : {}) }), 'Comparing'); if (r) H.exp = { ...r, title, keep, kind }; }
  catch (e) { if (here() && !e.told) toast(e.message, true); }
  H.busy = null;
  const box = $('#hResult'); if (box && here() && S.view === 'start' && S.home === H) { box.innerHTML = homeResultHtml(); const x = $('#expRes'); if (x) x.scrollIntoView({ behavior: 'smooth', block: 'nearest' }); }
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
    <div class="vhead"><div><h1>Model Atlas</h1><p>${GRAPH() ? atlasIntro() : S.plain ? `Every part of ${esc(S.struct.name)} on one screen. Columns are its ${term('layer', hp.layers + ' layers')}, run left to right (${typeLegend()}). Top rows: ${NMIX()} ${term('mixer', 'context readers')} per layer. Bottom rows: ${MOE() ? `${NFFN()} ${term('expert', 'experts')} per layer (the ${term('router', 'router')} sends each word to ${S.struct.top_k} of them)${denseText((x, n) => `; ${x} ${n === 1 ? 'has' : 'have'} ${LF(denseLs()[0]).n} ${term('ffn_dense', 'knowledge groups')} instead, drawn as tall blocks`)}` : `${NFFN()} ${term('ffn', 'knowledge groups')} of ${S.struct.ffn_group_size} neurons`}.${engramL() >= 0 ? ` <span class="egm">◆</span> marks layer ${engramL()}, which also looks words up in the ${term('engram', 'engram')}.` : ''} Colour = ${term('label', 'what it seems to do')}.` : `${esc(S.struct.name)} · ${hp.layers} blocks (${typeLegend()}). Rows are ${NMIX()} mixer heads${S.struct.layers[0].type === 'deltanet' ? BIG() ? ' (DeltaNet value-head groups / attention heads)' : ' (DeltaNet key groups / attention query heads)' : ''}, then ${MOE() ? `${NFFN()} experts (top-${S.struct.top_k} routing)${denseText((x) => `, or ${LF(denseLs()[0]).n} neuron clusters in ${x} (dense)`)}${engramL() >= 0 ? `. ◆ engram (PLE n-gram table) at layer ${engramL()}` : ''}` : `${NFFN()} FFN neuron clusters of ${S.struct.ffn_group_size}${L && S.struct.labels.clustered ? ', grouped by function' : ''}`}.`}</p></div>
      <div class="tools"><div class="seg" id="colorBy">${(S.plain ? [['label', 'What each part does'], ['activation', 'Activity for selected word'], ['edits', 'Your changes']] : [['label', 'Function labels'], ['activation', 'Activation · current trace'], ['edits', 'Freezes & symbols']]).map(([k, n]) => `<button data-k="${k}" class="${S.colorBy === k ? 'on' : ''}">${n}</button>`).join('')}</div></div></div>
    <div id="jobBanner" class="jobline">${jobHtml()}</div>
    ${L ? '' : `<div class="banner"><div class="grow"><b>Not labeled yet.</b> Labeling runs a built-in corpus through the model, scores every neuron and head for what it responds to, groups FFN neurons into functional clusters, and tests heads for induction / previous-token behaviour. ${BIG() ? '<span id="lbEst"></span>' : 'It takes under a minute on small models.'}</div><button class="btn primary" id="labelBtn">Label components</button></div>`}
    ${S.colorBy === 'activation' && !S.trace ? '<div class="banner">Run a trace first (Trace view) to color the map by activation.</div>' : ''}
    <div class="legend" id="legend">${CATS.map((c) => `<button class="lg ${S.catOn.has(c) ? '' : 'off'}" data-k="${c}"><i style="background:${CATC[c]}"></i>${CATN[c]}<span>${counts[c] || 0}</span></button>`).join('')}<span class="lg-unl"><i></i>Unlabeled <span class="mono">${L ? unl : '—'}</span></span>
      ${S.colorBy === 'activation' && S.trace ? `<span class="badge acc">token ${esc(JSON.stringify(S.trace.pieces[S.tok]))} · trace “${esc(S.trace.prompt.slice(0, 30))}”</span>` : ''}
      ${L ? '<button class="btn sm" id="relabel" style="margin-left:auto">Re-run labeling</button>' : ''}</div>
    <div class="panel">
      <div class="flowline"><span class="fnode">token_embd<br><b>${fmt(hp.vocab)} × ${fmt(hp.d_model)}</b><em>${esc((S.struct.global.find((g) => g.name === 'token_embd.weight') || {}).dtype || '')}</em></span><span class="farrow">→</span><span class="fmid">${S.plain ? `words in → ${term('residual', 'shared scratchpad')} flows up through ${hp.layers === 1 ? 'one layer' : `${hp.layers} layers`} → next word out · click a column number to open that layer` : `residual stream · d_model ${fmt(hp.d_model)} · ${hp.layers} block${hp.layers === 1 ? '' : 's'} · click a column header to inspect a layer`}</span><span class="farrow">→</span><span class="fnode">${GRAPH() && !S.struct.global.some((g) => /^output_norm/.test(g.name)) ? 'LM head' : 'output_norm → LM head'}<br><b>${S.struct.tied_embeddings ? 'tied to token_embd' : 'output.weight'}</b><em>${GRAPH() ? esc((S.struct.global.find((g) => g.name === 'output.weight') || {}).dtype || '') : 'F32'}</em></span></div>
      <div class="atlas" id="atlas" style="grid-template-columns:62px repeat(${hp.layers},minmax(0,1fr))"></div>
    </div>
    <div class="panel" id="blockDetail"></div>`;
  },
  mount() {
    drawAtlas(); drawBlock(); putEst('#lbEst', 'label', {}, 'It takes ');
    $('#colorBy').onclick = (e) => { const b = e.target.closest('button'); if (b) { S.colorBy = b.dataset.k; go('atlas'); } };
    $('#legend').onclick = (e) => {
      if (e.target.id === 'relabel') { startLabeling(); return; }
      const b = e.target.closest('.lg'); if (!b) return; const k = b.dataset.k;
      if (e.altKey || e.metaKey) S.catOn = new Set([k]); else S.catOn.has(k) ? S.catOn.delete(k) : S.catOn.add(k);
      go('atlas');
    };
    const lb = $('#labelBtn'); if (lb) { lb.onclick = startLabeling; paintJobs(); }
    if (BIG()) return;      // the big map handles its own pointer (bigAtlas)
    const A = $('#atlas');
    A.onmousemove = (e) => { const t = e.target.closest('.ac'); if (t) showTip(e, cellTip(t.dataset.id)); else hideTip(); };
    A.onmouseleave = hideTip;
    A.onclick = (e) => {
      const t = e.target.closest('.ac'); if (t) { select({ type: 'cell', id: t.dataset.id }); return; }
      const h = e.target.closest('.ah'); if (h) select({ type: 'layer', l: +h.dataset.l });
    };
  },
  onSelect() { if (BIG()) bigMap().mark(); else drawAtlas(); drawBlock(); },
};
// The line over the map of any model: what its columns and rows are, from what its layers have.
function atlasIntro() {
  const st = S.struct, L = HP().layers, at = (ls) => (ls.length === L ? '' : ` in ${LY.which(ls, L)}`), T = (k, t) => (S.plain ? term(k, t) : t), units = ['head', 'group', 'channel'], or = (xs) => xs.join('; ');
  // (heads beside heads, as in Falcon-H1, are two kinds: those that look back and those that keep a memory)
  const words = unitWords(), mine = (l, [u, tw, bk]) => LY.named(LM(l), UNIT).find((p) => p.unit === u && p.twin === tw && (!tw || p.back === bk)), top = units.flatMap((u) => [[u, false], [u, true, true], [u, true, false]]).map((k) => [k, layersOf((l) => mine(l, k))]).filter(([, ls]) => ls.length).map(([k, ls]) => { const u = k[0], n = range(ls.map((l) => mine(l, k).n)), w = words[u], d = range(ls.map((l) => mine(l, k).dim)), tail = k[1] ? ` that ${k[2] ? (n === '1' ? 'looks back' : 'look back') : n === '1' ? 'keeps a memory' : 'keep a memory'}` : ''; return `${n} ${T(u === 'head' ? 'mixer' : 'channel', n === '1' ? w[0] : w[1])}${tail}${u === 'group' ? ` (${d} in each)` : ''}${at(ls)}`; });
  const ex = layersOf(expL), cl = layersOf((l) => LF(l).n && !expL(l)), no = layersOf((l) => !LF(l).n), bare = layersOf((l) => !LM(l).n), size = groupSizes(cl);
  const low = [ex.length && `${range(ex.map(experts))} ${T('expert', 'experts')}${at(ex)} (${topK() ? `the ${T('router', 'router')} sends each word to ${fmt(topK())} of them` : `a ${T('router', 'router')} picks some for each word`})`, cl.length && `${range(cl.map((l) => LF(l).n))} ${T('ffn', 'knowledge groups')}${size ? ` of ${size} neurons` : ''}${at(cl)}`].filter(Boolean);
  return `${S.plain ? `Every part of ${esc(st.name)} on one screen. ` : `${esc(st.name)} · `}${L === 1 ? 'It has one column, for its one layer' : `Columns are its ${T('layer', `${L} layers`)}, run left to right`} (${typeLegend()}). ${top.length ? `Top rows: ${or(top)}.` : `There are no top rows: ${esc(PL.missing('mixer', LX(0), KD(0))).replace(/^This layer has/, 'its layers have')}`} ${low.length ? `Bottom rows: ${or(low)}.` : 'There are no bottom rows: its layers have no network of their own.'}${top.length && bare.length ? ` ${cap(LY.which(bare, L))} ${bare.length === 1 ? 'has' : 'have'} nothing at the top.` : ''}${low.length && no.length ? ` ${cap(LY.which(no, L))} ${no.length === 1 ? 'has' : 'have'} no bottom part.` : ''} Colour = ${T('label', 'what it seems to do')}.`;
}
const cap = (t) => t[0].toUpperCase() + t.slice(1);
const groupSizes = (ls) => { const s = ls.map((l) => LF(l).size || S.struct.ffn_group_size).filter(Boolean); return s.length ? range(s) : ''; };
// What a mixer component is, in one or two words
// (a layer that reads in two ways is called after the first of them: its memory half has a name of its own)
const wayN = (l, u) => (u.back === false && isAttn(l) ? 'Running memory' : tyN(l));
const mixKind = (l, u = LY.unitAt(LM(l), 0)) => (GRAPH() ? `${wayN(l, u)} · ${u.unit === 'head' ? 'head' : u.unit === 'group' ? `a group of ${fmt(u.dim)} channels` : 'channel'}, one of ${fmt(u.n)}` : LT(l) === 'kda' ? 'KDA memory head' : LT(l) === 'mla' ? 'MLA head' : isAttn(l) ? `${tyN(l)} head` : BIG() ? 'DeltaNet head group' : 'DeltaNet key group');
function cellTip(id) {
  const c = parseComp(id), lb = labelOf(id), sym = symName(id), fz = frozenSpec(id);
  const kind = c.kind === 'mixer' ? esc(mixKind(c.l, unitOf(c))) : GRAPH() ? (expL(c.l) ? `Expert ${c.idx}, one of ${fmt(LF(c.l).n)}${topK(c.l) ? `; ${fmt(topK(c.l))} run for each word` : ''}` : `Knowledge group ${c.idx}, one of ${fmt(LF(c.l).n)}${groupSizes([c.l]) ? ` (${groupSizes([c.l])} neurons)` : ''}`) : !expL(c.l) && MOE() ? `Knowledge group ${c.idx} (1 of ${LF(c.l).n} neuron clusters; this layer has no experts)` : MOE() ? `Expert ${c.idx} (1 of ${S.struct.experts}; ${S.struct.top_k} run per word)` : `FFN neuron cluster (${S.struct.ffn_group_size} neurons)`;
  const act = S.trace ? traceAct(id, S.tok) : null;
  return `<b>${id}</b>${sym ? ` <span class="sym" style="color:var(--warn)">${esc(sym)}</span>` : ''}
    <div>${lb && lb.cat ? `<span style="color:${CATC[lb.cat]}">■</span> ${esc(lb.label)} <span class="s">(${(lb.conf * 100) | 0}%)</span>` : '<span class="s">Unlabeled</span>'}</div>
    <div class="s">${kind}${act != null ? ` · act on ${esc(JSON.stringify(S.trace.pieces[S.tok]))} ${act.toFixed(2)}` : ''}</div>${fz ? `<div style="color:var(--accent)">❄ ${fz.mode}${fz.mode === 'scale' || fz.mode === 'amplify' ? ' ×' + fz.k : ''}</div>` : ''}`;
}
/* The map of a big model: 42 layers of 288 experts are 12,000 cells, too many for one element each. It is drawn on a
   canvas instead, in two sizes. "Whole map" folds each layer's cells into a few columns so all of it fits on the
   screen; "Large cells" gives every expert its own row, and only draws the rows in view (plus some to scroll into).
   Header, hover frame and selection are ordinary elements on top. */
const bigAtlas = {
  zoom: false, order: 'kind', geo: null, drawn: null, cache: null, ms: 0,
  // category and confidence of every cell, read once per labelled structure
  data() {
    const st = S.struct, c = this.cache; if (c && c.st === st) return c;
    const NM = NMIX(), NF = NFFN(), n = NM + NF, cat = new Uint8Array(st.layers.length * n).fill(255), conf = new Float32Array(cat.length), L = LAB();
    if (L) for (let l = 0; l < st.layers.length; l++) for (let i = 0; i < n; i++) {
      const lb = L[i < NM ? compId(l, 'mixer', i) : compId(l, 'ffn', i - NM)];
      if (lb && lb.cat) { cat[l * n + i] = CATS.indexOf(lb.cat); conf[l * n + i] = lb.conf; }
    }
    const byKind = L ? st.layers.map((x, l) => Array.from({ length: LF(l).n }, (_, g) => g).sort((a, b) => cat[l * n + NM + a] - cat[l * n + NM + b] || conf[l * n + NM + b] - conf[l * n + NM + a] || a - b)) : null;
    const rank = byKind && byKind.map((o) => { const r = new Uint16Array(o.length); o.forEach((g, i) => { r[g] = i; }); return r; });
    return (this.cache = { st, n, cat, conf, byKind, rank });
  },
  sorted() { return this.order === 'kind' && !!LAB(); },
  tip: (id) => cellTip(id),
  empty: () => null,
  html() {
    const lab = !!LAB(), b = (k, v, t, on) => `<button data-${k}="${v}" class="${on ? 'on' : ''}">${t}</button>`;
    return `<div class="bam-bar"><div class="seg small" data-seg="zoom">${b('zoom', 0, 'Whole map', !this.zoom)}${b('zoom', 1, 'Large cells', this.zoom)}</div>
      ${lab ? `<div class="seg small" data-seg="order">${b('order', 'kind', PT('Alike together', 'Sort by function'), this.order === 'kind')}${b('order', 'num', PT('By number', 'Sort by index'), this.order !== 'kind')}</div>` : ''}
      <span class="dim">${this.zoom ? 'One row per part; scroll down for the rest.' : `Each layer’s ${NFFN()} experts are folded into <span id="bamFold">${this.folds().ef}</span> columns.`} ${lab && this.order === 'kind' ? PT('Within a layer, experts for the same thing are next to each other.', 'Experts are sorted by category within each layer.') : ''} Arrow keys move the selection.</span></div>
      <div class="bam-head" id="bamHead"></div><div class="bam" id="bam" tabindex="0" role="application" aria-label="Map of ${HP().layers} layers"><canvas></canvas><div class="bam-box sel" id="bamSel"></div><div class="bam-box" id="bamHov"></div></div>`;
  },
  // As many columns per layer as leave each cell about 4 pixels wide: 4 in a wide window, down to 2 in a narrow one.
  folds(cw = 16) { return this.zoom ? { rf: 1, ef: 1, df: 1 } : { rf: NMIX() <= 16 ? 2 : cw < 14 ? 2 : 4, ef: clamp(Math.floor(cw / 3.9), 2, 4), df: 2 }; },
  layout(W) {
    const L = HP().layers, thin = W < 600, lab = thin ? 48 : 62, gap = this.zoom || thin ? 2 : 3, cw = (W - lab - gap * L - (thin ? 4 : 0)) / L, { rf, ef, df } = this.folds(cw);
    const rows = Math.ceil(NFFN() / ef), rh = this.zoom ? 13 : 9, eh = this.zoom ? 13 : clamp(Math.round(620 / rows), 4, 9), rH = Math.ceil(NMIX() / rf) * rh, ey = rH + 12, eH = rows * eh;
    return (this.geo = { W, L, lab, gap, cw, rf, ef, df, rows, rh, eh, rH, ey, eH, H: ey + eH });
  },
  colX(l) { const g = this.geo; return g.lab + g.gap + l * (g.cw + g.gap); },
  rect(id) {
    const c = parseComp(id), g = this.geo; if (!c || !g || c.l >= g.L) return null;
    const x = this.colX(c.l);
    if (c.kind === 'mixer') { const w = g.cw / g.rf; return [x + (c.idx % g.rf) * w, Math.floor(c.idx / g.rf) * g.rh, w, g.rh]; }
    if (c.idx >= LF(c.l).n) return null;
    const p = this.sorted() ? this.data().rank[c.l][c.idx] : c.idx;
    if (MOE() && !expL(c.l)) { const w = g.cw / g.df, h = g.eH / Math.ceil(LF(c.l).n / g.df); return [x + (p % g.df) * w, g.ey + Math.floor(p / g.df) * h, w, h]; }
    const w = g.cw / g.ef; return [x + (p % g.ef) * w, g.ey + Math.floor(p / g.ef) * g.eh, w, g.eh];
  },
  hit(x, y) {
    const g = this.geo, l = Math.floor((x - g.lab - g.gap) / (g.cw + g.gap)); if (l < 0 || l >= g.L || y < 0 || y >= g.H) return null;
    const f = clamp((x - this.colX(l)) / g.cw, 0, 0.9999);
    if (y < g.rH) { const i = Math.floor(y / g.rh) * g.rf + Math.floor(f * g.rf); return i < NMIX() ? compId(l, 'mixer', i) : null; }
    if (y < g.ey) return null;
    const dense = MOE() && !expL(l), n = LF(l).n, k = dense ? g.df : g.ef, h = dense ? g.eH / Math.ceil(n / k) : g.eh, p = Math.floor((y - g.ey) / h) * k + Math.floor(f * k);
    return p < n ? compId(l, 'ffn', this.sorted() ? this.data().byKind[l][p] : p) : null;
  },
  mount() {
    const el = $('#bam'), W = Math.max(320, el.clientWidth); this.layout(W); const fd = $('#bamFold'); if (fd) fd.textContent = this.geo.ef; this.drawn = null; el.style.height = `${this.geo.H}px`;
    this.shown = this.sig(); this.head(); this.draw(); this.mark();
    const at = (e) => { const r = el.getBoundingClientRect(); return this.hit(e.clientX - r.left, e.clientY - r.top); };
    el.onmousemove = (e) => { const id = at(e); this.box('#bamHov', id); const t = id ? this.tip(id) : this.empty(e); if (t) showTip(e, t); else hideTip(); };
    el.onmouseleave = () => { this.box('#bamHov', null); hideTip(); };
    el.onclick = (e) => { const id = at(e); if (id) select({ type: 'cell', id }); };
    el.onkeydown = (e) => { const d = { ArrowLeft: [-1, 0], ArrowRight: [1, 0], ArrowUp: [0, -1], ArrowDown: [0, 1] }[e.key]; if (d) { e.preventDefault(); this.step(...d); } };
    $('#bamHead').onclick = (e) => { const h = e.target.closest('.ah'); if (h) select({ type: 'layer', l: +h.dataset.l }); };
    $('.bam-bar').onclick = (e) => { const b = e.target.closest('button'); if (!b) return; if (b.dataset.zoom != null) this.zoom = b.dataset.zoom === '1'; else this.order = b.dataset.order; const m = $('#main'), y = m.scrollTop; drawAtlas(); m.scrollTop = y; };
    const m = $('#main'); let raf = 0;
    m.onscroll = () => { if (!raf) raf = requestAnimationFrame(() => { raf = 0; if (S.view === 'atlas' && BIG()) this.draw(); }); };
    this.wire(el);
  },
  wire() {},
  // Move the selection by a layer, or by one cell up or down in what is drawn.
  step(dx, dy) {
    const cur = S.sel && S.sel.type === 'cell' ? this.rect(S.sel.id) : null, g = this.geo;
    if (!cur) { select({ type: 'cell', id: this.hit(this.colX(S.layer) + 1, g.ey + 1) }); return; }
    const x = cur[0] + cur[2] / 2 + dx * (g.cw + g.gap); let y = cur[1] + cur[3] / 2 + dy * cur[3]; if (y > g.rH && y < g.ey) y = dy > 0 ? g.ey + 1 : g.rH - 1;
    const id = this.hit(x, y); if (id) select({ type: 'cell', id });
  },
  head() {
    const g = this.geo, ed = editedLayers(), eg = engramL(), every = g.cw + g.gap < 13 ? 2 : 1;   // no room for each number: every second one
    $('#bamHead').classList.toggle('thin', every > 1);
    $('#bamHead').innerHTML = S.struct.layers.map((x, l) => `<div class="ah ${isAttn(l) ? 'attn' : ''} ${MOE() && !expL(l) ? 'dn' : ''} ${S.layer === l ? 'on' : ''}" data-l="${l}" style="left:${this.colX(l).toFixed(2)}px;width:${g.cw.toFixed(2)}px" title="${esc(`Layer ${l}: ${tyN(l)}${MOE() && !expL(l) ? ' · dense, no experts' : ''}${l === eg ? ' · engram' : ''}${ed.has(l) ? ' · has weight edits' : ''}`)}"><b>${tyL(l)}</b>${l % every ? '' : l}${l === eg ? '<i class="egm">◆</i>' : ''}${ed.has(l) ? '<i class="edm">•</i>' : ''}</div>`).join('');
  },
  box(sel, id) { const el = $(sel), r = id && this.rect(id); if (!el) return; el.style.display = r ? 'block' : 'none'; if (r) { el.style.left = `${r[0] - 1}px`; el.style.top = `${r[1] - 1}px`; el.style.width = `${r[2] + 1}px`; el.style.height = `${r[3] + 1}px`; } },
  sig: () => JSON.stringify([P().frozen, P().symbols, P().edits.map((e) => e.id)]),
  mark() { if (this.shown !== this.sig()) { this.shown = this.sig(); this.head(); this.draw(true); } document.querySelectorAll('#bamHead .ah').forEach((h) => h.classList.toggle('on', +h.dataset.l === S.layer)); this.box('#bamSel', S.sel && S.sel.type === 'cell' ? S.sel.id : null); },
  draw(force) {
    const el = $('#bam'); if (!el) return;
    const g = this.geo, main = $('#main'), t0 = performance.now(), pad = 500;
    const top = el.getBoundingClientRect().top - main.getBoundingClientRect().top, v0 = Math.max(0, -top), v1 = Math.min(g.H, -top + main.clientHeight);
    if (v1 <= v0) return;
    if (!force && this.drawn && this.drawn[0] <= v0 && this.drawn[1] >= v1) return;
    const y0 = Math.max(0, Math.floor(v0 - pad)), y1 = Math.min(g.H, Math.ceil(v1 + pad)), cv = el.querySelector('canvas'), c = setupCanvas(cv, g.W, y1 - y0);
    this.drawn = [y0, y1]; cv.style.top = `${y0}px`; c.translate(0, -y0);
    const { n, cat, conf, byKind } = this.data(), NM = NMIX(), NF = NFFN(), by = S.colorBy, tr = S.trace, off = CATS.map((k) => !S.catOn.has(k)), some = off.some(Boolean), sorted = this.sorted();
    const pal = CATS.map((k) => Array.from({ length: 16 }, (_, i) => CATC[k] + aHex(0.3 + 0.7 * (i / 15)))), hot = Array.from({ length: 64 }, (_, i) => heat(i / 63));
    let last = null; const fill = (x, y, w, h, s, a) => { if (s !== last) { c.fillStyle = s; last = s; } c.globalAlpha = a; c.fillRect(x, y, w, h); };
    const at = (l, i) => {      // [colour, opacity] of cell i of layer l (readers first)
      if (by === 'activation') { const a = tr ? (i < NM ? tr._mix[(l * tr.T + S.tok) * NM + i] : tr._ffn[(l * tr.T + S.tok) * NF + i - NM]) : 0; return [hot[Math.round(clamp(a || 0) * 63)], 1]; }
      if (by !== 'label') return ['#161c26', 1];
      const k = cat[l * n + i]; return k === 255 ? ['#1a212c', some ? 0.35 : 1] : [pal[k][Math.round(clamp(conf[l * n + i]) * 15)], off[k] ? 0.12 : 1];
    };
    for (let l = 0; l < g.L; l++) {
      const x = this.colX(l), dim = P().frozen['layer:' + l] ? 0.15 : 1, dense = MOE() && !expL(l), N = LF(l).n;
      const block = (cnt, k, h, oy, base, order, gy) => {
        const w = g.cw / k, gx = w >= 6 ? 1.5 : w >= 4 ? 0.8 : 0.5, r0 = Math.max(0, Math.floor((y0 - oy) / h)), r1 = Math.min(Math.ceil(cnt / k), Math.ceil((y1 - oy) / h));
        for (let r = r0; r < r1; r++) for (let j = 0; j < k; j++) { const p = r * k + j; if (p >= cnt) break; const [s, a] = at(l, base + (order ? order[p] : p)); fill(x + j * w, oy + r * h, w - gx, h - gy, s, a * dim); }
      };
      block(NM, g.rf, g.rh, 0, 0, null, 1.5);
      if (dense) block(N, g.df, g.eH / Math.ceil(N / g.df), g.ey, NM, sorted ? byKind[l] : null, 2); else block(N, g.ef, g.eh, g.ey, NM, sorted ? byKind[l] : null, g.eh > 5 ? 1.5 : 1);
    }
    c.globalAlpha = 1;
    // what you changed or named: a frame or a dot, in every colouring
    for (const id of Object.keys(P().frozen)) { const r = this.rect(id); if (r) { if (by === 'edits') { c.fillStyle = '#5ee1c9'; c.fillRect(...r); } c.strokeStyle = '#5ee1c9'; c.lineWidth = 1.5; c.strokeRect(r[0] + 0.5, r[1] + 0.5, r[2] - 1, r[3] - 1); } }
    for (const id of Object.keys(P().symbols)) { const r = this.rect(id); if (r) { c.fillStyle = by === 'edits' ? '#f2b84b' : '#fff'; c.fillRect(r[0] + r[2] - 3, r[1], 2.5, 2.5); if (by === 'edits') c.fillRect(...r); } }
    // the row names
    c.font = '9px "SF Mono", ui-monospace, Menlo, Consolas, monospace'; c.textAlign = 'right'; c.textBaseline = 'middle';
    const say = (t, y, strong) => { c.fillStyle = strong ? '#8b95a7' : '#5a6476'; c.fillText(t, g.lab - 4, y); };
    say(S.plain ? 'READERS' : 'HEADS', 6, true); say(S.plain || g.lab < 60 ? 'EXPERTS' : 'EXPERTS e0', g.ey + 6, true);
    const every = Math.max(1, Math.ceil(26 / g.eh)), er = Math.max(1, Math.ceil(26 / g.rh));
    for (let r = er; r * g.rh < g.rH - 4; r += er) say('h' + r * g.rf, r * g.rh + g.rh / 2);
    if (!sorted) for (let r = every; r < g.rows; r += every) { const y = g.ey + r * g.eh + g.eh / 2; if (y > y0 && y < y1) say('e' + r * g.ef, y); }
    this.ms = performance.now() - t0;
  },
};
/* The same map for any model: 1 to hundreds of layers, each with its own number of heads or channels and of experts or
   knowledge groups, or without them. sec() says how one half of one layer is drawn; everything else follows from it.
   Where a layer has more parts than there is room for, "Whole map" lets a cell stand for several neighbours and shows the
   strongest of them, and says so; "Large cells" always has one row for each part. */
const TYC = ['#6ea8fe', '#7bd88f', '#f2b84b', '#b392f0', '#f2768e', '#4cc9e0', '#ff9f5a', '#e879c7'];
const anyAtlas = Object.assign(Object.create(bigAtlas), {
  cache: null, zoom: false, order: 'kind',
  data() {
    const st = S.struct, c = this.cache; if (c && c.st === st) return c;
    const L = LAB(), K = { mixer: (l) => LM(l).n, ffn: (l) => LF(l).n }, out = { st };
    for (const kind of ['mixer', 'ffn']) out[kind] = st.layers.map((x, l) => {
      const n = K[kind](l), cat = new Uint8Array(n).fill(255), conf = new Float32Array(n);
      if (L) for (let i = 0; i < n; i++) { const lb = L[compId(l, kind, i)]; if (lb && lb.cat) { cat[i] = CATS.indexOf(lb.cat); conf[i] = lb.conf; } }
      // heads keep their number's place; there are few of them. The rest can be put next to those like them.
      const byKind = L && (kind === 'ffn' || LM(l).unit !== 'head') ? Array.from({ length: n }, (_, g) => g).sort((a, b) => cat[a] - cat[b] || conf[b] - conf[a] || a - b) : null, rank = byKind && new Uint32Array(n);
      if (byKind) byKind.forEach((g, i) => { rank[g] = i; });
      return { cat, conf, byKind, rank };
    });
    return (this.cache = out);
  },
  most: (kind) => Math.max(0, ...S.struct.layers.map((x, l) => (kind === 'mixer' ? LM(l) : LF(l)).n)),
  html() {
    const lab = !!LAB(), b = (k, v, t, on) => `<button data-${k}="${v}" class="${on ? 'on' : ''}">${t}</button>`;
    return `<div class="bam-bar"><div class="seg small" data-seg="zoom">${b('zoom', 0, 'Whole map', !this.zoom)}${b('zoom', 1, 'Large cells', this.zoom)}</div>
      ${lab ? `<div class="seg small" data-seg="order">${b('order', 'kind', PT('Alike together', 'Sort by function'), this.order === 'kind')}${b('order', 'num', PT('By number', 'Sort by index'), this.order !== 'kind')}</div>` : ''}
      <span class="dim grow"><span id="bamSay"></span> Arrow keys move the selection.</span><span class="bam-types" id="bamTypes"></span></div>
      <div class="bam-head" id="bamHead"><div></div></div><div class="bam-wrap" id="bamWrap"><div class="bam" id="bam" tabindex="0" role="application" aria-label="Map of ${HP().layers} layer${HP().layers === 1 ? '' : 's'}"><canvas></canvas><div class="bam-box sel" id="bamSel"></div><div class="bam-box" id="bamHov"></div></div></div>`;
  },
  layout(W) {
    const L = HP().layers, thin = W < 600, lab = thin ? 48 : 62, room = W - lab - 4, z = this.zoom, pitch = Math.min(z ? 70 : 66, Math.max(z ? 16 : 3.2, room / L)), gap = pitch < 5 ? 0.8 : pitch < 9 ? 1 : pitch < 16 ? 2 : 3, cw = pitch - gap, wide = Math.max(W, Math.ceil(lab + gap + pitch * L + 2));
    const half = (kind, target, low, high) => {
      const N = this.most(kind), kmax = Math.max(1, Math.floor(cw / 3.9)); if (!N) return { N, k: 1, per: 1, rows: 0, h: 0, H: 0 };
      if (z) return { N, k: 1, per: 1, rows: N, h: 13, H: N * 13 };
      let k = 1; while (k < kmax && Math.ceil(N / k) * low > target) k++;
      const most = Math.floor(target / low), per = Math.max(1, Math.ceil(N / (k * most))), rows = Math.ceil(Math.ceil(N / per) / k), h = clamp(Math.floor(target / rows), low, high);
      return { N, k, per, rows, h, H: rows * h };
    };
    const mixer = half('mixer', 250, 5, 11), ffn = half('ffn', 600, 4, 11), ey = mixer.H ? mixer.H + (ffn.H ? 12 : 0) : 0;
    return (this.geo = { W: wide, view: W, L, lab, gap, cw, pitch, mixer: { ...mixer, y: 0 }, ffn: { ...ffn, y: ey }, rH: mixer.H, ey, eH: ffn.H, H: Math.max(24, ey + ffn.H) });
  },
  // One half of layer l: n parts in cells of `per` parts, k beside each other, w x h large, from y down. Layers with far
  // fewer parts than the others get taller cells, so that they can be seen and hit.
  sec(l, kind) {
    const g = this.geo, s = g[kind], n = (kind === 'mixer' ? LM(l) : LF(l)).n;
    if (!n) return { n, y: s.y, H: s.H };
    if (n * 3 <= s.N && !this.zoom) { const k = Math.min(n, g.cw >= 8 ? 2 : 1), rows = Math.ceil(n / k); return { n, per: 1, k, rows, w: g.cw / k, h: s.H / rows, y: s.y, cells: n }; }
    const cells = Math.ceil(n / s.per); return { n, per: s.per, k: s.k, rows: Math.ceil(cells / s.k), w: g.cw / s.k, h: s.h, y: s.y, cells };
  },
  order_(l, kind) { return this.sorted() ? this.data()[kind][l].byKind : null; },
  value(l, kind, i) {      // how strong part i is in what the map shows now
    if (S.colorBy === 'activation') { const tr = S.trace; if (!tr) return 0; const n = kind === 'mixer' ? mixRow(tr) : ffnRow(tr); return (kind === 'mixer' ? tr._mix : tr._ffn)[(l * tr.T + S.tok) * n + i] || 0; }
    const d = this.data()[kind][l]; return S.colorBy === 'label' && d.cat[i] !== 255 ? 1 + d.conf[i] + (S.catOn.has(CATS[d.cat[i]]) ? 2 : 0) : 0;
  },
  // The part a cell shows: the strongest of those it stands for.
  shows(l, kind, s, p) {
    const o = this.order_(l, kind); if (s.per === 1) return o ? o[p] : p;
    let best = -1, v = -1; for (let j = p * s.per; j < Math.min(s.n, (p + 1) * s.per); j++) { const i = o ? o[j] : j, x = this.value(l, kind, i); if (x > v) { v = x; best = i; } }
    return best;
  },
  rect(id) {
    const c = parseComp(id), g = this.geo; if (!c || !g || c.l >= g.L) return null;
    const s = this.sec(c.l, c.kind); if (c.idx >= s.n) return null;
    const o = this.sorted() && this.data()[c.kind][c.l].rank, p = Math.floor((o ? o[c.idx] : c.idx) / s.per);
    return [this.colX(c.l) + (p % s.k) * s.w, s.y + Math.floor(p / s.k) * s.h, s.w, s.h];
  },
  at(x, y) {
    const g = this.geo, l = Math.floor((x - g.lab - g.gap) / g.pitch); if (l < 0 || l >= g.L || y < 0 || y >= g.H) return null;
    return { l, kind: y < g.rH ? 'mixer' : y >= g.ey && g.eH ? 'ffn' : null, f: clamp((x - this.colX(l)) / g.cw, 0, 0.9999) };
  },
  hit(x, y) {
    const a = this.at(x, y); if (!a || !a.kind) return null;
    const s = this.sec(a.l, a.kind); if (!s.n) return null;
    const p = Math.floor((y - s.y) / s.h) * s.k + Math.floor(a.f * s.k); return p >= 0 && p < s.cells ? compId(a.l, a.kind, this.shows(a.l, a.kind, s, p)) : null;
  },
  tip(id) { const c = parseComp(id), s = this.sec(c.l, c.kind); return cellTip(id) + (s.per > 1 ? `<div class="s">The strongest of the ${s.per} ${c.kind === 'ffn' ? (expL(c.l) ? 'experts' : 'groups') : UNIT[LM(c.l).unit][1]} this cell stands for.</div>` : ''); },
  empty(e) { const b = $('#bam').getBoundingClientRect(), a = this.at(e.clientX - b.left, e.clientY - b.top); if (!a || !a.kind || this.sec(a.l, a.kind).n) return null; return `<b>Layer ${a.l} · ${esc(tyN(a.l))}</b><div class="s">${missing(a.kind, a.l)}</div>`; },
  step(dx, dy) {
    const g = this.geo, sel = S.sel && S.sel.type === 'cell' && this.rect(S.sel.id) ? S.sel.id : null, c = sel && parseComp(sel), go_ = (id) => { select({ type: 'cell', id }); const r = this.rect(id), w = $('#bamWrap'); if (r && w) { if (r[0] < w.scrollLeft + 8) w.scrollLeft = r[0] - 40; else if (r[0] + r[2] > w.scrollLeft + g.view - 8) w.scrollLeft = r[0] + r[2] - g.view + 40; } };
    if (!sel) { for (let i = 0; i < g.L; i++) { const l = (S.layer + i) % g.L; for (const kind of ['ffn', 'mixer']) if (this.sec(l, kind).n) return go_(compId(l, kind, this.shows(l, kind, this.sec(l, kind), 0))); } return; }
    const s = this.sec(c.l, c.kind), r = this.rect(sel), row = Math.round((r[1] - s.y) / s.h), col = Math.round((r[0] - this.colX(c.l)) / s.w);
    if (dy) {
      const p = (row + dy) * s.k + col; if (row + dy >= 0 && p < s.cells) return go_(compId(c.l, c.kind, this.shows(c.l, c.kind, s, p)));
      const other = dy > 0 ? 'ffn' : 'mixer', t = c.kind !== other && this.sec(c.l, other); if (t && t.n) go_(compId(c.l, other, this.shows(c.l, other, t, dy > 0 ? 0 : t.cells - 1)));
      return;
    }
    for (let l = c.l + dx; l >= 0 && l < g.L; l += dx) { const t = this.sec(l, c.kind); if (t.n) return go_(compId(l, c.kind, this.shows(l, c.kind, t, Math.min(t.cells - 1, Math.min(t.rows - 1, Math.floor((r[1] - s.y) / t.h)) * t.k + Math.min(t.k - 1, col))))); }
  },
  head() {
    const g = this.geo, ed = editedLayers(), eg = engramL(), codes = [...new Set(S.struct.layers.map((x) => x.type))], kinds = codes.map((c) => LY.kind(c, S.struct.layer_types)), letters = g.cw + g.gap * 0.6 >= 6 * Math.max(...kinds.map((k) => k.short.length)), num_ = String(g.L - 1).length * 6 + 3, every = [1, 2, 5, 10, 20, 50, 100].find((n) => n * g.pitch >= num_) || 200;
    const h = $('#bamHead'), col = (l) => TYC[codes.indexOf(LT(l)) % TYC.length]; h.classList.toggle('thin', every > 1 || !letters); h.classList.toggle('ticks', !letters); h.toggleAttribute('data-scrolls', g.W > g.view);
    h.firstChild.style.cssText = `position:relative;width:${g.W}px;height:29px;transform:translateX(${-($('#bamWrap').scrollLeft || 0)}px)`;
    h.firstChild.innerHTML = S.struct.layers.map((x, l) => `<div class="ah ${isAttn(l) ? 'attn' : ''} ${MOE() && !expL(l) && LF(l).n ? 'dn' : ''} ${S.layer === l ? 'on' : ''}" data-l="${l}" style="left:${this.colX(l).toFixed(2)}px;width:${g.cw.toFixed(2)}px" title="${esc(`Layer ${l}: ${tyN(l)}${!LF(l).n ? ' · no network of its own' : MOE() && !expL(l) ? ' · no experts' : ''}${l === eg ? ' · engram' : ''}${ed.has(l) ? ' · has weight edits' : ''}`)}"><b${letters ? '' : ` style="background:${col(l)}"`}>${letters ? esc(tyL(l)) : ''}</b>${l % every || (l && this.colX(l) + g.cw / 2 + (num_ - 3) / 2 > g.W + 1) ? '' : `<span>${l}</span>`}${l === eg ? '<i class="egm">◆</i>' : ''}${ed.has(l) ? '<i class="edm">•</i>' : ''}</div>`).join('');
    $('#bamTypes').innerHTML = letters || kinds.length < 2 ? '' : kinds.map((k, i) => `<span><i style="background:${TYC[i % TYC.length]}"></i>${esc(S.plain ? k.word : k.name)}</span>`).join('');
  },
  wire(el) {
    const g = this.geo, w = $('#bamWrap'); el.style.width = `${g.W}px`;
    w.onscroll = () => { $('#bamHead').firstChild.style.transform = `translateX(${-w.scrollLeft}px)`; };
    $('#bamHead').onclick = (e) => { const h = e.target.closest('.ah'); if (h) select({ type: 'layer', l: +h.dataset.l }); };
    const said = ['mixer', 'ffn'].filter((k) => g[k].per > 1).map((k) => `${g[k].per} ${k === 'ffn' ? (MOE() ? 'experts' : 'knowledge groups') : layersOf((l) => LM(l).unit !== 'head').length ? 'channels or groups of them' : UNIT.head[1]}`);
    $('#bamSay').innerHTML = this.zoom ? `One row for each part; scroll down for the rest${g.W > g.view ? ', and sideways for more layers' : ''}.` : said.length ? `There are more parts than fit: a cell stands for ${said.join(', or ')} next to each other and shows the strongest. “Large cells” shows each one.` : this.sorted() ? PT('Within a layer, parts for the same thing are next to each other.', 'Parts are sorted by category within each layer.') : 'Each cell is one part.';
  },
  draw(force) {
    const el = $('#bam'); if (!el) return;
    const g = this.geo, main = $('#main'), t0 = performance.now(), pad = 500;
    const top = el.getBoundingClientRect().top - main.getBoundingClientRect().top, v0 = Math.max(0, -top), v1 = Math.min(g.H, -top + main.clientHeight);
    if (v1 <= v0) return;
    if (!force && this.drawn && this.drawn[0] <= v0 && this.drawn[1] >= v1) return;
    const y0 = Math.max(0, Math.floor(v0 - pad)), y1 = Math.min(g.H, Math.ceil(v1 + pad)), cv = el.querySelector('canvas'), c = setupCanvas(cv, g.W, y1 - y0);
    this.drawn = [y0, y1]; cv.style.top = `${y0}px`; c.translate(0, -y0);
    const d = this.data(), by = S.colorBy, off = CATS.map((k) => !S.catOn.has(k)), some = off.some(Boolean);
    const pal = CATS.map((k) => Array.from({ length: 16 }, (_, i) => CATC[k] + aHex(0.3 + 0.7 * (i / 15)))), hot = Array.from({ length: 64 }, (_, i) => heat(i / 63));
    let last = null; const fill = (x, y, w, h, s, a) => { if (s !== last) { c.fillStyle = s; last = s; } c.globalAlpha = a; c.fillRect(x, y, w, h); };
    for (let l = 0; l < g.L; l++) {
      const x = this.colX(l), dim = P().frozen['layer:' + l] ? 0.15 : 1;
      for (const kind of ['mixer', 'ffn']) {
        const s = this.sec(l, kind); if (!g[kind].H) continue;
        if (!s.n) { fill(x + g.cw / 2 - 0.5, s.y + 3, 1, s.H - 6, '#222b38', 1); fill(x + g.cw * 0.2, s.y + 1, g.cw * 0.6, 1.5, '#3a4557', 1); continue; }
        const { cat, conf } = d[kind][l], gx = s.w >= 6 ? 1.5 : s.w >= 4 ? 0.8 : 0.5, gy = s.h > 5 ? 1.5 : 1, r0 = Math.max(0, Math.floor((y0 - s.y) / s.h)), r1 = Math.min(s.rows, Math.ceil((y1 - s.y) / s.h));
        for (let r = r0; r < r1; r++) for (let j = 0; j < s.k; j++) {
          const p = r * s.k + j; if (p >= s.cells) break;
          const i = this.shows(l, kind, s, p), k = cat[i], [col, a] = by === 'activation' ? [hot[Math.round(clamp(this.value(l, kind, i)) * 63)], 1] : by !== 'label' ? ['#161c26', 1] : k === 255 ? ['#1a212c', some ? 0.35 : 1] : [pal[k][Math.round(clamp(conf[i]) * 15)], off[k] ? 0.12 : 1];
          fill(x + j * s.w, s.y + r * s.h, s.w - gx, s.h - gy, col, a * dim);
        }
      }
    }
    c.globalAlpha = 1;
    for (const id of Object.keys(P().frozen)) { const r = this.rect(id); if (r) { if (by === 'edits') { c.fillStyle = '#5ee1c9'; c.fillRect(...r); } c.strokeStyle = '#5ee1c9'; c.lineWidth = Math.min(1.5, r[2] / 3); c.strokeRect(r[0] + 0.5, r[1] + 0.5, r[2] - 1, r[3] - 1); } }
    for (const id of Object.keys(P().symbols)) { const r = this.rect(id); if (r) { c.fillStyle = by === 'edits' ? '#f2b84b' : '#fff'; c.fillRect(r[0] + r[2] - 3, r[1], 2.5, 2.5); if (by === 'edits') c.fillRect(...r); } }
    c.font = '9px "SF Mono", ui-monospace, Menlo, Consolas, monospace'; c.textAlign = 'right'; c.textBaseline = 'middle';
    const say = (t, y, strong) => { c.fillStyle = strong ? '#8b95a7' : '#5a6476'; c.fillText(t, g.lab - 4, y); }, slim = g.lab < 60, heads = layersOf((l) => LM(l).n && LM(l).unit === 'head').length;
    if (g.rH) say(heads ? (S.plain ? 'READERS' : 'HEADS') : 'CHANNELS', 6, true);
    if (g.eH) say(MOE() ? 'EXPERTS' : slim ? 'GROUPS' : 'KNOWLEDGE', g.ey + 6, true);
    for (const [kind, a] of [['mixer', 'h'], ['ffn', MOE() ? 'e' : 'g']]) {
      const s = g[kind]; if (!s.H || (this.sorted() && (kind === 'ffn' || !heads))) continue;
      const every = Math.max(1, Math.ceil(26 / s.h)); for (let r = every; r < s.rows; r += every) { const y = s.y + r * s.h + s.h / 2; if (y > y0 && y < y1) say(a + r * s.k * s.per, y); }
    }
    this.ms = performance.now() - t0;
  },
});
const bigMap = () => (GRAPH() ? anyAtlas : bigAtlas);
function drawAtlas() {
  if (BIG()) { $('#atlas').className = 'atlas-big'; $('#atlas').style.gridTemplateColumns = ''; $('#atlas').innerHTML = bigMap().html(); bigMap().mount(); return; }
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
  let mix, ffnPart, any = null;
  if (GRAPH()) any = blockFlow(l, edited, { box: (b, cls) => { const t = b.tensors[0], ed = b.tensors.some((x) => edited.has(x.name)), sh = (t.shape || []).map(fmt).join('×'); return `<div class="tbox ${cls} ${ed ? 'edited' : ''}" data-t="${esc(t.name)}" title="${esc(`${b.name}: ${b.say}`)}"><b>${esc(b.name)}</b><span>${sh}${t.dtype ? ` · ${esc(t.dtype)}` : ''}${b.tensors.length > 1 ? ' + bias' : ''}${ed ? ' · edited' : ''}</span></div>`; }, op, ar, st });
  else if (BIG()) {
    // stages with nothing in them (a file that names its tensors another way) are left out, with their arrow
    const chain = (...xs) => xs.filter((x) => x && x !== '<div class="bstage"></div>').flatMap((x, i) => (i ? [ar, x] : [x]));
    const hc = hp.streams || 1, inn = (w) => st(op(`${hc} streams → 1`, 'weighed together'), box(`hc_${w}_norm`, w === 'attn' ? 'mix' : 'ffn'), box(`hc_${w}_down_inject`, w === 'attn' ? 'mix' : 'ffn'), box(`hc_${w}_down`, w === 'attn' ? 'mix' : 'ffn'), box(`hc_${w}_up`, w === 'attn' ? 'mix' : 'ffn'), box(`hc_${w}_fn`, w === 'attn' ? 'mix' : 'ffn'));
    const back = st(op(`⊕ ${hc} streams`)), budget = hp.sparse_attention_budget || hp.attention_budget;
    const idx = st(...Object.keys(byShort).filter((k) => /^indexer/.test(k) && !/norm/.test(k)).slice(0, 3).map((k) => box(k, 'mix')), Object.keys(byShort).some((k) => /^indexer/.test(k)) || Ld.type === 'mla' ? op('Indexer', `past ${fmt(budget || 2048)} tokens: the best pieces only`) : '');
    const eng = Ld.engram ? [st(op('◆ Engram', `a table of ${fmt(hp.engram_rows || 0)} rows`), box('ple_key', 'mix'), box('ple_value', 'mix'), box('ple_conv1d', 'mix'))] : [];
    mix = Ld.type === 'deltanet' ? chain(...eng, inn('attn'), st(box('attn_qkv_gate', 'mix'), box('attn_qkv', 'mix'), box('attn_gate', 'mix')), st(box('ssm_conv1d', 'mix')), st(op('Gated Δ-rule memory', `${hp.ssm_value_heads} heads · ${hp.ssm_state}×${hp.ssm_state} each`), box('ssm_beta_alpha', 'mix'), box('ssm_alpha', 'mix'), box('ssm_beta', 'mix')), st(box('ssm_norm', 'mix')), st(box('ssm_out', 'mix')))
      : Ld.type === 'kda' ? chain(...eng, inn('attn'), st(box('attn_norm', 'mix')), st(box('attn_q', 'mix'), box('attn_k', 'mix'), box('attn_v', 'mix')), st(box('ssm_conv1d_q', 'mix'), box('ssm_conv1d_k', 'mix'), box('ssm_conv1d_v', 'mix')), st(op('KDA memory', `${hp.heads} heads · ${hp.kda_head_dim}×${hp.kda_head_dim} each`), box('ssm_f_b', 'mix'), box('ssm_g_b', 'mix')), st(box('attn_output', 'mix')))
      : Ld.type === 'mla' ? chain(...eng, inn('attn'), st(box('attn_norm', 'mix')), st(box('attn_q_a', 'mix'), box('attn_kv_a_mqa', 'mix')), st(box('attn_q_b', 'mix'), box('attn_k_b', 'mix'), box('attn_v_b', 'mix')), idx, st(op('Latent attention', `${hp.heads} heads · ${hp.kv_rank} numbers kept per word`)), st(box('attn_output', 'mix')))
      : chain(...eng, inn('attn'), st(box('attn_q', 'mix'), box('attn_k', 'mix'), box('attn_v', 'mix')), idx, st(op('Softmax attention', `GQA ${hp.heads} q / ${hp.kv_heads} kv · RoPE ${hp.rope_dim}d`)), st(box('attn_output', 'mix')));
    ffnPart = expL(l) ? chain(inn('ffn'), st(box('ffn_norm', 'ffn'), box('ffn_gate_inp', 'ffn'), op('Router', `top ${S.struct.top_k} of ${S.struct.experts}`)), st(box('ffn_gate_exps', 'ffn'), box('ffn_up_exps', 'ffn')), st(op('SwiGLU experts', `${S.struct.experts} × ${fmt(hp.expert_ffn || hp.ffn)} neurons`)), st(box('ffn_down_exps', 'ffn')), st(box('ffn_down_shexp', 'ffn'), op('+ shared expert', 'runs for every word')), back)
      : chain(inn('ffn'), st(box('ffn_norm', 'ffn')), st(box('ffn_gate', 'ffn'), box('ffn_up', 'ffn')), st(op('SwiGLU', `${fmt(hp.ffn)} neurons, no router`)), st(box('ffn_down', 'ffn')), back);
  } else if (arch === 'qwen35') {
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
  // a big model's layer is too long for one line: its two halves are drawn one below the other
  const flow = any != null ? any : BIG() ? `<div class="bflow bfw"><span class="bhalf">${PT('1 · look back', 'mixer')}</span>${[...mix, ar, st(op(`⊕ ${hp.streams || 1} streams`))].join('')}</div><div class="bflow bfw bfl2"><span class="bhalf">${expL(l) ? PT('2 · ask experts', 'moe ffn') : PT('2 · look up', 'ffn')}</span>${ffnPart.join('')}</div>`
    : `<div class="bflow">${[...mix, ar, st(op('⊕ residual')), ar, ...ffnPart].join('')}</div>`;
  const cols = [];
  for (let r = 0; r < LM(l).n; r++) cols.push(compId(l, 'mixer', r));
  for (let g = 0; g < LF(l).n; g++) cols.push(compId(l, 'ffn', g));
  const nLab = L ? cols.filter((c) => L[c] && L[c].cat).length : 0;
  const cc = {}; if (L) cols.forEach((c) => { const x = L[c]; if (x && x.cat) cc[x.cat] = (cc[x.cat] || 0) + 1; });
  const top = Object.entries(cc).sort((a, b) => b[1] - a[1]).slice(0, 3);
  const bypass = !!P().frozen['layer:' + l];
  const nav = GRAPH() && HP().layers > 1 ? `<button class="btn sm" data-a="prevL" title="The layer before" aria-label="The layer before" ${l ? '' : 'disabled'}>←</button><button class="btn sm" data-a="nextL" title="The next layer" aria-label="The next layer" ${l < HP().layers - 1 ? '' : 'disabled'}>→</button>` : '';
  const lower = (f) => (expL(l) ? `${fmt(f.n)} experts` : f.n ? `${GRAPH() ? '' : 'dense: '}${fmt(f.n)} knowledge groups` : 'no network of its own');
  $('#blockDetail').innerHTML = `<div class="bd-head"><div><h2>Layer ${l} · ${GRAPH() ? esc(tyN(l)) : S.struct.arch === 'qwen35' ? (Ld.type === 'attn' ? 'Full attention (gated, GQA)' : 'Gated DeltaNet (linear attention)') : tyN(l)}${BIG() ? `<span class="muted"> · ${GRAPH() && LM(l).n ? `${LY.and(LY.named(LM(l), unitWords()).map((p) => `${fmt(p.n)} ${p.n === 1 ? p.one : p.many}`))} · ` : ''}${lower(LF(l))}${Ld.engram ? ' · <span class="egm">◆</span> engram' : ''}</span>` : ''}</h2>
    <div class="meta">${Ld.params == null ? '' : `${fmt(Ld.params)} params · `} ${Ld.tensors.length} tensors${L && cols.length ? ` · ${nLab}/${cols.length} components labeled${top.length ? ' · ' : ''}${top.map(([k, n]) => `<span style="color:${CATC[k]}">${CATN[k]}</span> ${n}`).join(', ')}` : ''}</div></div>
    <div class="tools">${nav}<button class="btn sm ${bypass ? 'on' : ''}" data-a="skipL">⤳ ${bypass ? 'Un-bypass' : 'Bypass'} layer</button><button class="btn sm" data-a="wL">▦ Open weights</button><button class="btn sm" data-a="skL">◎ Sweep skills</button></div></div>
    ${S.plain ? `<div class="pb plainsum" style="padding-top:0">${GRAPH() ? PL.layerText(l, S.struct) : PL.layerBlurb(Ld.type, l, HP().layers, { ffn: BIG() ? LF(l) : null, engram: !!Ld.engram, indexer: BIG() && (Ld.type === 'mla' || Ld.type === 'attn') })}</div>` : ''}
    ${flow}`;
  $('#blockDetail').onclick = async (e) => {
    const more = e.target.closest('[data-more]'); if (more) { more.closest('.bstage').classList.add('all'); return; }
    const t = e.target.closest('.tbox[data-t]'); if (t) { S.tensor = t.dataset.t; S.wsel = null; S.wgroup = null; go('weights'); return; }
    const b = e.target.closest('[data-a]'); if (!b) return;
    if (b.dataset.a === 'prevL' || b.dataset.a === 'nextL') { const y = $('#main').scrollTop, a = b.dataset.a; select({ type: 'layer', l: l + (a === 'nextL' ? 1 : -1) }); $('#main').scrollTop = y; const n = $(`#blockDetail [data-a="${a}"]`); if (n) n.focus({ preventScroll: true }); return; }
    if (b.dataset.a === 'wL') { S.tensor = ffnDown(l); S.wgroup = null; S.wsel = null; go('weights'); }
    else if (b.dataset.a === 'skL') go('skills');
    else { const fz = { ...P().frozen }; if (fz['layer:' + l]) delete fz['layer:' + l]; else fz['layer:' + l] = { mode: 'bypass', k: 0 }; await saveProject({ frozen: fz }); drawAtlas(); drawBlock(); toast(fz['layer:' + l] ? `Layer ${l} bypassed in traces & tests` : `Layer ${l} restored`); }
  };
}

// The drawing of a layer of any model: its weights by name, in the order they are used (layers.js), one row for each way
// it reads the text and one for its network or experts. More than four weights at one step fold into "+3 more".
function blockFlow(l, edited, { box, op, ar, st }) {
  const Ld = LX(l), hp = HP(), rows = LY.rows(Ld, { streams: hp.streams || 1, topK: topK(l), window: Ld.window != null ? Ld.window : LT(l) === 'local' ? hp.sliding_window || 0 : 0 });
  const name = { first: ['before that', 'side inputs'], look: ['look back', 'attention'], memory: ['keep a memory', 'recurrence'], blend: ['blend neighbours', 'convolution'], ffn: expL(l) ? ['ask experts', 'moe ffn'] : ['look up', 'ffn'], more: ['also here', 'other weights'] };
  const halves = [...new Set(rows.map((x) => x.half))].filter((h) => h === 1 || h === 2);
  const draw = (row) => row.stages.map((xs) => { const cls = row.key === 'ffn' ? 'ffn' : row.key === 'more' || row.key === 'first' ? '' : 'mix', bs = xs.filter((x) => !x.op).map((x) => box(x, cls)), os = xs.filter((x) => x.op).map((x) => op(esc(x.op), esc(x.sub || ''))), cut = bs.length > 4 && row.key !== 'more';
    return row.key === 'more' ? bs.join('') : st(...bs.slice(0, cut ? 3 : bs.length), cut ? `<div class="rest">${bs.slice(3).join('')}</div><button class="tbox op morebtn" data-more="1"><b>+${bs.length - 3} more</b></button>` : '', ...os); }).filter(Boolean).join(row.key === 'more' ? '' : ar);
  const say = [!LM(l).n && LT(l) !== 'none' && missing('mixer', l), !S.plain && !LM(l).n && LT(l) === 'none' && missing('mixer', l), !S.plain && !LF(l).n && missing('ffn', l)].filter(Boolean);
  return (rows.length ? rows.map((x, i) => `<div class="bflow bfw any ${i ? 'bfl2' : ''}"><span class="bhalf">${halves.length > 1 && halves.includes(x.half) ? `${halves.indexOf(x.half) + 1} · ` : ''}${esc(name[x.key][S.plain ? 0 : 1])}</span>${draw(x)}</div>`).join('') : '<div class="note">The file has no weights of its own for this layer: it works with those of another one.</div>') + (say.length ? `<div class="note">${say.join(' ')}</div>` : '');
}

/* =================================================================== TRACE */
const trace = {
  html() {
    const tr = S.trace;
    return `
    <div class="vhead"><div><h1>Trace</h1><p>Run a chat through the model with hooks on every block. See which ${GRAPH() ? 'parts' : 'heads and neuron clusters'} fire for each token, and what each layer predicts will come next.</p></div>
      <div class="tools">${S.steer ? `<span class="badge acc">steering: ${CATN[S.steer.cat]} @ L${S.steer.layer} ×${S.steer.k} <a href="#" id="unsteer" style="color:inherit">✕</a></span>` : ''}</div></div>
    <div class="grid2 ${BIG() ? 'tr-big' : ''}">
      <div>
        <div class="panel composer">
          <div class="msg"><span class="who">You</span><textarea class="prompt" id="prompt" rows="2" spellcheck="false">${esc(S.draft.prompt != null ? S.draft.prompt : tr ? tr.prompt : 'Write a Python function that checks whether a number is prime.')}</textarea></div>
          <div id="trRoom" class="room" style="padding:0 12px"></div>
          <div class="composer-bar"><label>Max tokens <input class="inp" id="maxNew" type="number" value="${BIG() ? S.maxNew || answerLen(160) : 160}" min="1" max="1024" style="width:70px"></label><label><input type="checkbox" id="think">Thinking</label><label><input type="checkbox" id="applyFz" ${S.applyFreeze ? 'checked' : ''}>Apply <span id="nFz">${Object.keys(P().frozen).length}</span> freezes</label><span class="spacer"></span><button class="btn primary" id="runTrace" ${S.live ? 'disabled' : ''}>${S.live ? '<span class="spin"></span> Running' : '▶ Run trace'}</button>${BIG() ? '<span id="trEst" class="est"></span>' : ''}</div>
        </div>
        <div id="live">${liveHtml()}</div>
        ${tr ? `
        <div class="panel"><div class="panel-h"><span>Model output · ${tr.T - tr.n_prompt} tokens</span><span class="r">click any token · ${BIG() ? paceText(tr) : `${tr.tps} tok/s`} · <a href="#" id="togglePrompt" style="color:var(--accent2)">${S.showPrompt ? 'hide' : 'show'} prompt</a></span></div><pre class="tokens" id="tokens"></pre></div>
        <div class="panel"><div class="panel-h"><span>${term('heatmap', N('Activity heatmap · layer × token'))}</span><span class="r">${GRAPH() ? 'average of the parts at work' : 'mean normalized activity of all components'}${Object.keys(tr.frozen || {}).length ? ' · ❄ = layer has frozen parts' : ''}</span></div><div class="hm-wrap" id="hmWrap"><canvas id="hm"></canvas></div><div class="dim hm-say" id="hmSay"></div></div>
        ${MOE() ? `<div class="panel"><div class="panel-h"><span>${term('router', PT('Which experts handled', 'Expert routing for'))} <code id="routeTok" style="text-transform:none"></code></span><span class="r">${GRAPH() ? PT(`${layersOf(expL).length === tr.L ? 'each layer' : LY.which(layersOf(expL), tr.L)}: ${topK() ? fmt(topK()) : 'some'} of ${range(layersOf(expL).map(experts))} experts for each word · width = share of the work`, `${topK() ? `top-${fmt(topK())} of ` : ''}${range(layersOf(expL).map(experts))} · router weight`) : PT(`each layer${denseText((x) => ` after ${x.replace('layers ', '')}`)} sends the word to ${S.struct.top_k} of its ${S.struct.experts} experts · width = share of the work`, `top-${S.struct.top_k} of ${S.struct.experts} · router weight`)}</span></div><div id="route" class="route ${tr.L > 40 && GRAPH() ? 'long' : ''}"></div>
          <div class="panel-h" style="border-top:1px solid var(--line)"><span>${PT('How often each expert was used across the whole answer', 'Expert usage over generated tokens')}</span><span class="r">${PT('rows = layers, columns = experts · click a square to inspect it', 'layer × expert · fraction of tokens routed')}</span></div><div class="hm-wrap"><canvas id="usage"></canvas></div></div>`
        : `<div class="panel"><div class="panel-h"><span>${term('dense', PT('Experts', 'Expert routing'))}</span><span class="badge">dense model</span></div><div class="moe-note" style="padding-bottom:12px">${esc(S.struct.name)} is a dense model: ${GRAPH() && layersOf((l) => !LF(l).n).length === tr.L ? 'its layers have no experts, and' : 'every word goes through every part, so'} there is no expert router to show. Open a mixture-of-experts model (for example <code>granite3.1-moe:1b</code>) to see which experts each word is sent to.</div></div>`}`
        : `<div class="banner">Run a trace to capture activations for every token, layer${GRAPH() ? ' and part' : ', head and neuron cluster'}.</div>`}
      </div>
      <div>${tr ? `
        <div class="panel"><div class="panel-h"><span>${term('activation', N('Fired on'))} <code id="tokName" style="text-transform:none"></code></span><span class="r">top components</span></div><div id="fired"><div class="empty"><span class="spin"></span></div></div></div>
        <div class="panel"><div class="panel-h"><span>${term('logit_lens', N('Logit lens'))}</span><span class="r">${PT('its best guess for the next word, layer by layer', 'next-token guess at each layer')}</span></div><div id="lens" style="padding:6px 0"><div class="empty"><span class="spin"></span></div></div></div>` : ''}
      </div>
    </div>`;
  },
  mount() {
    // a long run may end while you're looking at another screen: it doesn't pull you back
    $('#runTrace').onclick = async () => { await runTrace($('#prompt').value, { max_new: +$('#maxNew').value || answerLen(160), think: $('#think').checked }); if (S.view === 'trace') goKeep('trace'); };
    const est = () => putEst('#trEst', 'trace', { tokens: +$('#maxNew').value || answerLen(160) }, '');
    if (BIG()) { $('#maxNew').onchange = (e) => { S.maxNew = Math.max(1, Math.min(1024, Math.round(+e.target.value) || answerLen(160))); e.target.value = S.maxNew; est(); }; est(); }
    promptRoom('#prompt', '#trRoom');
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
function routeAt(tr, l, t) { const E = ffnRow(tr), o = (l * tr.T + t) * E, r = []; for (let e = 0; e < LF(l).n; e++) { const w = tr._route[o + e]; if (w > 0) r.push({ e, w }); } return r.sort((a, b) => b.w - a.w); }
function drawRoute() {
  const tr = S.trace, el = $('#route'); if (!el || !tr || !tr.route) return;
  if (!tr._route) tr._route = f16(tr.route);
  const t = S.tok; // experts that processed this token (same position as the other Trace panels)
  $('#routeTok').textContent = JSON.stringify(tr.pieces[S.tok]);
  // where each word uses more experts than fit in a line, the ones that did most and one chip for the rest
  const fit = GRAPH() ? Math.max(4, Math.floor((el.clientWidth - 60) / 32)) : Infinity, open = S.routeOpen || (S.routeOpen = new Set());
  const shown = (r, l) => (r.length <= fit || open.has(l) ? r : [...r.slice(0, fit - 1), { rest: r.slice(fit - 1), w: r.slice(fit - 1).reduce((a, x) => a + x.w, 0) }]);
  let h = '';
  for (let l = 0; l < tr.L; l++) {
    if (!expL(l) && GRAPH()) {      // layers without experts, one line for each run of them
      let b = l; while (b + 1 < tr.L && !expL(b + 1) && !LF(b + 1).n === !LF(l).n) b++;
      const all = range(layersOf((x) => x >= l && x <= b).map((x) => LF(x).n));
      h += `<div class="rrow ${b > l ? 'run' : ''}"><span class="mono dim">L${l}${b > l ? `–${b}` : ''}</span><div class="rchips"><span class="dim norouter">${LF(l).n ? PT(`no experts here: all ${all} knowledge groups work on every word`, 'no router') : PT(`no network of ${b > l ? 'their' : 'its'} own, so no experts`, 'no ffn')}</span></div></div>`; l = b; continue;
    }
    if (!expL(l)) { h += `<div class="rrow"><span class="mono dim">L${l}</span><div class="rchips"><span class="dim norouter">${PT(`no experts here: all ${LF(l).n} knowledge groups work on every word`, 'dense: no router')}</span></div></div>`; continue; }
    h += `<div class="rrow"><span class="mono dim">L${l}</span><div class="rchips">${shown(routeAt(tr, l, t), l).map(({ e, w, rest }) => { if (rest) return `<span class="xchip more" data-rest="${l}" style="flex:${(w * 100).toFixed(1)} 1 0" title="${esc(`${rest.length} more experts, together ${(w * 100).toFixed(0)}% of this layer's work: ${rest.map((x) => x.e).join(', ')}. Click to see them.`)}">+${rest.length}</span>`; const id = compId(l, 'ffn', e), lb = labelOf(id), col = lb && lb.cat ? CATC[lb.cat] : '#4a5568'; return `<span class="xchip ${S.sel && S.sel.id === id ? 'on' : ''}" data-id="${id}" style="flex:${(w * 100).toFixed(1)} 1 0;background:${col}${lb && lb.cat ? '55' : ''};border-color:${col}" title="${esc(`Expert ${e} · ${(w * 100).toFixed(0)}% of this layer's work${lb && lb.label ? ' · ' + lb.label : ''}`)}">${e}</span>`; }).join('')}</div></div>`;
  }
  el.innerHTML = h + `<div class="dim" style="font-size:10.5px;padding:6px 2px 0">${PT('Each row is a layer. Every chip is one expert this word was sent to; wider = it did more of the work. Colour = the expert’s label (grey = no clear specialty).', 'Chip width ∝ normalized router weight; colour = expert label.')}</div>`;
  el.onclick = (e) => { const c = e.target.closest('.xchip'); if (c && c.dataset.rest) { S.routeOpen.add(+c.dataset.rest); return drawRoute(); } if (c) select({ type: 'cell', id: c.dataset.id }); };
}
function drawUsage() {
  const tr = S.trace, cv = $('#usage'); if (!cv || !tr || !tr.route) return;
  if (!tr._route) tr._route = f16(tr.route);
  const R = ffnRow(tr), E = GRAPH() ? Math.max(...layersOf(expL).map(experts)) : S.struct.experts, L = tr.L, a = tr.n_prompt - 1, b = tr.T - 1, n = Math.max(1, b - a);
  const W = Math.max(320, cv.parentElement.clientWidth - 24), lw = 30, cw = Math.max(E > 128 ? 2 : 0, (W - lw) / E), ch = Math.max(5, Math.min(9, 240 / L));   // hundreds of experts: wider than the panel, which scrolls
  const c = setupCanvas(cv, lw + E * cw, L * ch + 14); c.font = '9px ui-monospace,monospace';
  const U = new Float32Array(L * E);
  for (let l = 0; l < L; l++) if (expL(l)) for (let t = a; t < b; t++) for (let e = 0; e < LF(l).n; e++) if (tr._route[(l * tr.T + t) * R + e] > 0) U[l * E + e] += 1 / n;
  for (let l = 0; l < L; l++) { c.fillStyle = '#5a6476'; if (l % 4 === 0 || l === L - 1) c.fillText('L' + l, 0, Math.max(8, l * ch + ch)); if (!expL(l)) { c.fillStyle = '#141a25'; c.fillRect(lw, l * ch, E * cw - .5, ch - .5); continue; } for (let e = 0; e < LF(l).n; e++) { c.fillStyle = heat(U[l * E + e]); c.fillRect(lw + e * cw, l * ch, Math.max(1, cw - .5), ch - .5); } }
  c.fillStyle = '#8b95a7'; c.fillText('expert →', lw, L * ch + 11);
  const at = (ev) => { const r = cv.getBoundingClientRect(); return { e: Math.floor((ev.clientX - r.left - lw) / cw), l: Math.floor((ev.clientY - r.top) / ch) }; };
  cv.onmousemove = (ev) => { const p = at(ev); if (p.e >= 0 && p.e < E && p.l >= 0 && p.l < L && !expL(p.l)) showTip(ev, `<b>L${p.l}</b><div class="s">${LF(p.l).n ? 'no experts in this layer: every knowledge group works on every word' : missing('ffn', p.l)}</div>`); else if (p.l >= 0 && p.l < L && p.e >= 0 && p.e < LF(p.l).n) { const lb = labelOf(compId(p.l, 'ffn', p.e)); showTip(ev, `<b>L${p.l} · expert ${p.e}</b><div class="s">used for ${(U[p.l * E + p.e] * 100).toFixed(0)}% of the answer’s words${lb && lb.label ? '<br>' + esc(lb.label) : ''}</div>`); } else hideTip(); };
  cv.onmouseleave = hideTip;
  cv.onclick = (ev) => { const p = at(ev); if (p.e >= 0 && p.e < E && p.l >= 0 && p.l < L && expL(p.l) && p.e < LF(p.l).n) select({ type: 'cell', id: compId(p.l, 'ffn', p.e) }); };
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
  const cv = $('#hm'), c = setupCanvas(cv, W, H), at_ = (l, t) => tr._la[l * tr.T + t] || 0;
  const per = Math.max(1, Math.ceil((2 * n) / (W - lw))), cols = Math.ceil(n / per), bw = per > 1 ? (W - lw) / cols : cw;   // a long text: a column stands for several words and shows the busiest
  $('#hmSay').textContent = per > 1 ? `This text is long: each column stands for ${per} words next to each other and shows the busiest of them.` : '';
  c.font = '9px ui-monospace,monospace';
  const fzL = new Set(Object.keys(tr.frozen || {}).map((id) => id.startsWith('layer:') ? +id.split(':')[1] : (parseComp(id) || {}).l));
  let mx = 0; for (let l = 0; l < L; l++) for (let t = a; t < b; t++) mx = Math.max(mx, at_(l, t));
  for (let l = 0; l < L; l++) {
    c.fillStyle = '#5a6476'; if (l % 4 === 0 || l === L - 1) c.fillText('L' + l, 0, Math.max(8, l * ch + ch));
    if (fzL.has(l)) { c.fillStyle = '#5ee1c9'; c.fillRect(lw - 5, l * ch + 1, 2, ch - 2); }
    for (let i = 0; i < cols; i++) { let v = 0; for (let t = a + i * per; t < Math.min(b, a + (i + 1) * per); t++) v = Math.max(v, at_(l, t)); c.fillStyle = heat(v / (mx || 1)); c.fillRect(lw + i * bw, l * ch, Math.max(1, bw - .5), ch - .5); }
  }
  if (S.tok >= a && S.tok < b) { c.strokeStyle = '#fff'; c.lineWidth = 1.5; c.strokeRect(lw + Math.floor((S.tok - a) / per) * bw - .5, .5, Math.max(2, bw), L * ch); }
  c.fillStyle = '#8b95a7'; c.fillText('token →', lw, H - 3);
  const at = (e) => { const r = cv.getBoundingClientRect(); return { t: a + Math.floor((e.clientX - r.left - lw) / cw), l: Math.floor((e.clientY - r.top) / ch) }; };
  cv.onclick = (e) => { const p = at(e); if (p.t >= a && p.t < b) pickTok(p.t); };
  cv.onmousemove = (e) => { const p = at(e); if (p.t >= a && p.t < b && p.l >= 0 && p.l < L) showTip(e, `<b>L${p.l}</b> · ${esc(JSON.stringify(tr.pieces[p.t]))}<div class="s">${LM(p.l).n || LF(p.l).n ? `activity ${at_(p.l, p.t).toFixed(2)}` : 'no separate parts to watch'} · ${esc(tyN(p.l))}</div>`); else hideTip(); };
  cv.onmouseleave = hideTip;
}
async function drawFired() {
  const tr = S.trace, t = S.tok; if (!$('#fired')) return;
  $('#tokName').textContent = JSON.stringify(tr.pieces[t]);
  const key = tr.id + ':' + t;
  if (!S.firedCache[key]) { try { S.firedCache[key] = await api(`/trace/${tr.id}/fired?t=${t}&n=14`); } catch (e) { $('#fired').innerHTML = `<div class="empty err">${esc(e.message)}</div>`; return; } }
  if (S.tok !== t || !$('#fired')) return;
  $('#fired').innerHTML = !S.firedCache[key].length ? '<div class="empty">This model has no heads, channels, knowledge groups or experts that could be listed here.</div>' : S.firedCache[key].map(({ id, act }) => { const lb = labelOf(id); return `<div class="fired-row" data-id="${id}" style="${S.sel && S.sel.id === id ? 'background:var(--panel3)' : ''}"><span class="sdot" style="background:${lb && lb.cat ? CATC[lb.cat] : '#555'}"></span><span class="mono">${id}</span><span class="lab">${symName(id) ? `<span class="sym" style="color:var(--warn)">${esc(symName(id))}</span> · ` : ''}${esc((lb && lb.label) || PT('no clear specialty', 'unlabeled'))}</span><span class="bar"><i style="width:${clamp(act / 1.5) * 100}%;background:${lb && lb.cat ? CATC[lb.cat] : '#666'}"></i></span><button class="ibtn ${frozenSpec(id) ? 'on' : ''}" data-fz="${id}" title="Freeze (zero)">❄</button></div>`; }).join('');
  $('#fired').onclick = async (e) => { const f = e.target.closest('[data-fz]'); if (f) { await toggleFreeze(f.dataset.fz); drawFired(); return; } const r = e.target.closest('.fired-row'); if (r) select({ type: 'cell', id: r.dataset.id }); };
}
async function drawLens() {
  const tr = S.trace, t = S.tok; if (!$('#lens')) return;
  const key = tr.id + ':' + t;
  if (!S.lensCache[key]) { try { S.lensCache[key] = await api(`/trace/${tr.id}/lens?t=${t}&k=3`); } catch (e) { $('#lens').innerHTML = `<div class="empty err">${esc(e.message)}</div>`; return; } }
  if (S.tok !== t || !$('#lens')) return;
  const d = S.lensCache[key];
  // every layer when there are few, else evenly spaced ones; layers whose guess can't be read out are left out, and said
  const step = GRAPH() ? Math.max(1, Math.ceil(tr.L / 20)) : 2, blind = d.rows.filter((r) => !(r.top && r.top[0])).map((r) => r.layer);
  const rows = d.rows.filter((r) => (GRAPH() ? r.layer % step === 0 : r.layer % 2 === 1 || r.layer === 0) || r.layer === tr.L - 1).filter((r) => r.top && r.top[0]);
  const say = blind.length >= tr.L ? 'What this model would answer after each layer can’t be read out.' : [step > 2 && `Every ${step}th layer is shown.`, blind.length && `The guess after ${LY.which(blind, tr.L)} can’t be read out.`].filter(Boolean).join(' ');
  $('#lens').innerHTML = rows.map((r) => { const top = r.top[0], hit = d.next && top.id === d.next.id; return `<div class="lens-row ${hit ? 'hit' : ''}" title="${esc(r.top.map((x) => JSON.stringify(x.piece) + ' ' + (x.p * 100).toFixed(1) + '%').join('  '))}"><span class="mono dim">L${r.layer}</span><span class="ty ${isAttn(r.layer) ? 'a' : 'd'}" style="font-family:var(--mono);font-size:10px">${esc(tyL(r.layer))}</span><span class="tok">${esc(JSON.stringify(top.piece))}</span><span class="bar"><i style="width:${top.p * 100}%;background:${hit ? '#5ee1c9' : '#3a4660'}"></i></span></div>`; }).join('')
    + (say ? `<div class="dim lens-say">${say}</div>` : '')
    + `<div class="lens-row" style="margin-top:4px"><span></span><span></span><span class="dim" style="white-space:nowrap;overflow:hidden;text-overflow:ellipsis" title="${d.next ? esc(JSON.stringify(d.next.piece)) : ''}">actual next: <span class="mono" style="color:var(--text)">${d.next ? esc(JSON.stringify(d.next.piece)) : '(end)'}</span></span><span></span></div>`;
}

/* =================================================================== DEBUG */
const MODES = { zero: 'Zero (ablate)', mean: 'Mean-ablate', clamp: 'Pin on (clamp)', scale: 'Scale ×k', amplify: 'Amplify ×k' };
const debug = {
  html() {
    const tr = S.trace, p = P();
    if (!tr) return `<div class="vhead"><div><h1>Debugger</h1><p>Break on components, freeze or ablate parts, and step through a recorded forward pass layer by layer.</p></div></div><div class="banner"><div class="grow">The debugger replays a recorded trace. Run one first.</div><button class="btn primary" id="goTrace">Go to Trace</button></div>${frozenPanel()}`;
    const c = S.cursor, eg = examples();
    return `
    <div class="vhead"><div><h1>Debugger</h1><p>Break on components, freeze or ablate parts, and step through the recorded forward pass layer by layer. Named components act as debug symbols in conditions, e.g. <code>act(${esc(Object.values(p.symbols)[0] || eg.mix || eg.ffn || 'name')}) &gt; 0.8</code>.</p></div></div>
    <div class="panel dbg-bar">
      <button class="btn" data-d="cont">▶ Continue to next hit</button><button class="btn" data-d="tok">⤼ Step token</button><button class="btn" data-d="layer">↧ Step layer</button><button class="btn" data-d="back">↥ Step back</button><button class="btn" data-d="restart">↺ Restart</button>
      <div class="dbg-status"><span class="pulse"></span>Paused · token ${c.t} <code>${esc(JSON.stringify(tr.pieces[c.t]))}</code> · layer ${c.l}${BIG() ? `: ${esc(tyN(c.l))}` : ` (${tyN(c.l)})`} · trace “${esc(tr.prompt.slice(0, 28))}”</div>
    </div>
    <div class="dbg-grid">
      <div>
        <div class="panel"><div class="panel-h"><span>${term('breakpoint', 'Breakpoints')}</span><span class="r">conditions: act(X) &gt; v · token == " x" · layer &gt;= n · cat(code) &gt; v · join with &amp;&amp;</span></div>
          ${p.breakpoints.map((b, i) => { const h = S.bpHits.find((x) => x.id === b.id); return `<div class="li"><span class="bpdot ${b.on ? '' : 'off'}" data-bp="${i}" style="cursor:pointer" title="toggle"></span><div class="grow"><div class="cond">${esc(b.cond)}</div><div class="sub">${b.id} · ${h ? (h.error ? `<span class="err">${esc(h.error)}</span>` : `${h.hits.length} hit${h.hits.length === 1 ? '' : 's'} in this trace${h.hits.length ? ' · first at token ' + h.hits[0].t + ' L' + h.hits[0].layer : ''}`) : '—'}</div></div><button class="ibtn" data-bpdel="${i}" title="Delete">✕</button></div>`; }).join('') || '<div class="empty">No breakpoints yet</div>'}
          <div class="bpin"><input class="inp" id="bpNew" placeholder='act(${eg.mix || eg.ffn || 'name'}) > 0.6${GRAPH() ? '' : ` && layer >= ${Math.min(10, tr.L - 1)}`}'><button class="btn sm" id="addBp">+ Add</button></div></div>
        ${frozenPanel()}
        <div class="panel"><div class="panel-h"><span>Watch</span><span class="r">evaluated at the cursor token</span></div>
          <div id="watch"></div>
          <div class="bpin"><input class="inp" id="watchNew" placeholder="act(${eg.ffn || eg.mix || 'name'})"><button class="btn sm" id="addWatch">+ Watch</button></div></div>
      </div>
      <div class="panel"><div class="panel-h"><span>${N('Layer stack')} · token ${c.t}</span><span class="r">one forward pass, like a call stack</span></div>
        <div class="ls-row ls-head"><span></span><span>layer</span><span></span><span title="${PT('How much the part that reads the text changed the scratchpad', 'mixer output norm')}">mixer Δ‖x‖</span><span title="${PT('How much the network or the experts changed it', 'ffn output norm')}">FFN Δ‖x‖</span><span>logit lens</span><span></span></div>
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
  const mxm = Math.max(...d.mix_out.map((v) => v || 0), 1e-6), mxf = Math.max(...d.ffn_out.map((v) => v || 0), 1e-6);
  const bar = (v, mx, col, none) => (none || v == null ? `<span class="dim" title="${none || 'not measured'}">–</span>` : `<span class="bar" title="${v.toFixed(2)}"><i style="width:${v / mx * 100}%;background:${col}"></i></span>`);
  const fzL = new Set(Object.keys(P().frozen).map((id) => id.startsWith('layer:') ? +id.split(':')[1] : (parseComp(id) || {}).l));
  const hitL = new Set(S.bpHits.flatMap((h) => h.hits.filter((x) => x.t === c.t).map((x) => x.layer)));
  if (!$('#lstack')) return;
  $('#lstack').innerHTML = d.mix_out.map((mv, l) => { const ln = d.lens[l], hit = d.next && ln && ln.piece === d.next.piece;
    return `<div class="ls-row ${l === c.l ? 'cur' : ''} ${l > c.l ? 'future' : ''} hitrow" data-l="${l}"><span style="color:var(--warn)">${l === c.l ? '▶' : ''}</span><span class="mono">L${l}</span><span class="ty ${isAttn(l) ? 'a' : 'd'}">${esc(tyL(l))}</span>${bar(mv, mxm, '#3fa7ff', LT(l) === 'none' ? missing('mixer', l) : '')}${bar(d.ffn_out[l], mxf, '#7bd88f', LF(l).kind === 'none' ? missing('ffn', l) : '')}<span class="mono" style="white-space:pre;overflow:hidden;text-overflow:ellipsis;${hit ? 'color:var(--accent)' : ''}">${ln ? `${esc(JSON.stringify(ln.piece))} ${(ln.p * 100) | 0}%` : `<span class="dim" title="${missing('lens', l)}">–</span>`}</span><span>${fzL.has(l) ? '<span style="color:var(--accent)">❄</span>' : ''}${hitL.has(l) ? '<span style="color:var(--danger)">●</span>' : ''}</span></div>`; }).join('');
  $('#lstack').onclick = (e) => { const r = e.target.closest('[data-l]'); if (r) { S.cursor.l = +r.dataset.l; go('debug'); } };
}
function drawWatch() {
  const tr = S.trace, t = S.cursor.t, syms = Object.fromEntries(Object.entries(P().symbols).map(([k, v]) => [v, k]));
  $('#watch').innerHTML = S.watch.map((w, i) => {
    let v = '—';
    const m = /^act\(\s*(.+?)\s*\)$/.exec(w);
    if (m) { const id = (syms[m[1]] || m[1]).replace('·', '.'); const a = traceAct(id, t); v = a == null || !isFinite(a) ? 'unknown component' : a.toFixed(3); }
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
  const n = answerLen(120), here = still(), prompt = S.trace.prompt;
  if (!await askTime('Run the diff', `The prompt is answered twice, with and without your changes (up to ${n} words each), and the two answers are compared.`, [['trace', { tokens: n }, 2]], {}, 'Run diff')) return;
  const btn = $('#runDiff'); btn.disabled = true; btn.innerHTML = '<span class="spin"></span> Running';
  try { const fz = P().frozen; const d = await follow(await api('/compare', { prompt, frozen: fz, steer: S.steer ? [S.steer] : [], max_new: n, ...(BIG() ? { stream: true } : {}) }), 'Output diff'); if (d && here()) { d.frozen = fz; d.steer = !!S.steer; S.diff = d; } } catch (e) { if (here() && !e.told) toast(e.message, true); }
  if (!here()) return;
  if ($('#diff')) $('#diff').innerHTML = diffHtml();
  btn.disabled = false; btn.textContent = 'Run diff on this prompt';
}

/* =================================================================== SKILLS */
async function loadSkills() { const here = still(); try { const k = await api('/skills'); if (here()) S.skills = k; } catch (e) { if (here()) toast(e.message, true); } }
const skills = {
  html() {
    const K = S.skills;
    if (!K) { loadSkills().then(() => S.view === 'skills' && go('skills')); return '<div class="empty"><span class="spin"></span></div>'; }
    const prof = K.results && K.results.profile, sk = K.probes[S.skill], comps = K.components[S.skill] || [];
    const sweep = K.results && K.results.sweeps && K.results.sweeps[S.skill];
    return `
    <div class="vhead"><div><h1>Capability profile</h1><p>Probe suites measure what the model is good at (multiple choice, scored by log-probability). The map shows where each skill lives: selectivity from labeling, or the causal drop when each layer is bypassed (layer sweep).</p></div>
      <div class="tools"><button class="btn primary" id="runProfile">▶ Run profile${Object.keys(P().frozen).length ? ' (baseline + freezes)' : ''}</button></div></div>
    <div id="jobBanner" class="jobline">${jobHtml()}</div>
    <div class="grid2 sk-grid">
      <div class="panel"><div class="panel-h"><span>${term('probe', N('Capability radar'))}</span><span class="radar-legend"><span><i style="border-color:#5ee1c9"></i>baseline</span>${prof && Object.keys(K.results.frozen || {}).length ? `<span><i style="border-color:#f2768e;border-top-style:dashed"></i>with ${Object.keys(K.results.frozen).length} freezes</span>` : ''}</span></div>
        <div class="pb" style="display:flex;justify-content:center">${prof ? '<svg id="radar" width="420" height="330" viewBox="-20 0 420 330" style="max-width:100%;height:auto"></svg>' : `<div class="empty">Run the profile to score each skill${BIG() ? '.<br><span id="skEst"></span>' : ' (~25 s).'}</div>`}</div></div>
      <div class="panel"><div class="panel-h"><span>${PT('Which layers each skill depends on', 'Where skills live')} · ${sweep ? term('sweep', PT('measured by skipping layers', 'layer sweep (causal)')) : term('zscore', PT('how specialised each layer is', 'selectivity by layer'))}</span><span class="r">click a row · <a href="#" id="runSweep" style="color:var(--accent2)">${PT('measure it properly: skip each layer for', 'run layer sweep for')} ${esc(sk.name)}</a></span></div>
        <div class="hm-wrap" id="smWrap">${K.map ? '<canvas id="skillmap"></canvas>' : '<div class="empty">Label the model to see where skills live.</div>'}</div>
        <div class="panel-h" style="border-top:1px solid var(--line)"><span>Most responsible for <span style="color:${CATC[sk.cat]}">${esc(sk.name)}</span></span><span><button class="btn sm" id="verify" ${comps.length ? '' : 'disabled'} title="Turn these parts off and re-run every quiz">${PT('Prove it: turn them off', 'Verify by ablation')}</button> <button class="btn sm primary" id="isolate" ${comps.length ? '' : 'disabled'}>Isolate as module →</button></span></div>
        <div id="skComps">${comps.length ? comps.map(({ id, score }) => { const lb = labelOf(id) || {}; return `<div class="fired-row" data-id="${id}"><span class="sdot" style="background:${lb.cat ? CATC[lb.cat] : '#555'}"></span><span class="mono">${id}</span><span class="lab">${symName(id) ? `<span class="sym" style="color:var(--warn)">${esc(symName(id))}</span> · ` : ''}${esc(lb.label || PT('no clear specialty', 'unlabeled'))}</span><span class="bar"><i style="width:${clamp(score / (comps[0].score || 1)) * 100}%;background:${lb.cat ? CATC[lb.cat] : '#666'}"></i></span><button class="ibtn ${frozenSpec(id) ? 'on' : ''}" data-fz="${id}">❄</button></div>`; }).join('') : `<div class="empty">${LAB() ? 'No part of this model stands out for this skill.' : 'Label the model first.'}</div>`}</div>
        ${S.verify ? verifyHtml() : ''}</div>
    </div>
    <div class="panel"><div class="panel-h"><span>${term('probe', N('Probe suites'))}</span><span class="r">accuracy · ${term('margin', 'margin')} = ${PT('how sure it was of the right answer', 'mean log-prob margin of the right answer over the best wrong one')}</span></div>
      <div class="usage-scroll"><table><tr><th>Skill</th><th>Suite</th><th style="text-align:right">Items</th><th style="text-align:right">Accuracy</th><th style="text-align:right">Margin</th><th style="text-align:right">With freezes</th></tr>
      ${Object.entries(K.probes).map(([k, x]) => { const r = prof && prof[k]; return `<tr class="sk-row" data-k="${k}" style="${k === S.skill ? 'background:var(--panel2)' : ''}"><td><span class="sdot" style="display:inline-block;background:${CATC[x.cat]};margin-right:7px"></span>${esc(x.name)}</td><td class="muted">${esc(x.suite)}</td><td class="num">${x.n}</td><td class="num">${r ? (r.base.acc * 100).toFixed(0) + '%' : '—'}</td><td class="num">${r ? r.base.margin.toFixed(2) : '—'}</td><td class="num" style="color:${r && r.patched.margin < r.base.margin - .3 ? 'var(--danger)' : 'var(--mute)'}">${r && Object.keys(K.results.frozen || {}).length ? (r.patched.acc * 100).toFixed(0) + '% · ' + r.patched.margin.toFixed(2) : '—'}</td></tr>`; }).join('')}</table></div></div>`;
  },
  mount() {
    if (!S.skills) return;
    if ($('#radar')) drawRadar();
    if ($('#skillmap')) drawSkillMap();
    const nf = Object.keys(P().frozen).length ? 2 : 1, here = still(), scored = async () => { if (!here()) return; await loadSkills(); redraw('skills'); };
    putEst('#skEst', 'skills', { mode: 'profile', frozen: nf - 1 }, 'It takes ');
    $('#runProfile').onclick = async () => await askTime('Run the skill profile', `Periscope asks the model ${Object.values(S.skills.probes).reduce((a, x) => a + x.n, 0)} short multiple-choice questions${nf === 2 ? ', once as it is and once with your frozen parts' : ''}.`, 'skills', { mode: 'profile', frozen: nf - 1 }, 'Run profile') && runJob(api('/skills/run', { mode: 'profile' }), 'Skill profile', scored);
    $('#main').onclick = async (e) => {
      const r = e.target.closest('.sk-row'); if (r) { S.skill = r.dataset.k; S.verify = null; go('skills'); return; }
      if (e.target.id === 'runSweep') { e.preventDefault(); if (!await askTime(`Skip each layer once, for ${S.skills.probes[S.skill].name}`, `The ${S.skills.probes[S.skill].name} quiz runs ${HP().layers + 1} times: once normally, then ${HP().layers === 1 ? 'once with its one layer' : 'once with each layer'} left out.`, 'skills', { mode: 'sweep', skill: S.skill }, 'Start')) return; runJob(api('/skills/run', { mode: 'sweep', skill: S.skill }), 'Layer sweep', scored); return; }
      const f = e.target.closest('[data-fz]'); if (f) { await toggleFreeze(f.dataset.fz); go('skills'); return; }
      const c = e.target.closest('.fired-row'); if (c) { select({ type: 'cell', id: c.dataset.id }); return; }
      const comps = (S.skills.components[S.skill] || []).slice(0, 8).map((x) => x.id), skill = S.skill;
      if (e.target.id === 'verify' && await askTime('Turn these parts off and test again', `Every quiz runs twice: normally, and with the top ${comps.length} parts switched off.`, 'skills', { mode: 'verify' }, 'Start')) runJob(api('/skills/run', { mode: 'verify', components: comps }), 'Ablation check', async (j) => { if (here()) { S.verify = { skill, ...j.result }; redraw('skills'); } });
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
    for (let l = 0; l < L; l++) { c.fillStyle = heat((row && row[l]) || 0); c.fillRect(lw + l * cw, i * rh, Math.max(1, cw > 4 ? cw - 1 : cw - 0.5), rh - 2); }
    if (k === S.skill) { c.strokeStyle = '#fff'; c.strokeRect(lw - .5, i * rh - .5, L * cw, rh - 1); }
  });
  c.font = '9px ui-monospace,monospace'; c.fillStyle = '#5a6476'; for (let l = 0; l < L; l += Math.max(4, Math.ceil(26 / cw / 4) * 4)) { const t = 'L' + l; c.fillText(t, Math.min(lw + l * cw, W - c.measureText(t).width - 1), H - 3); }
  cv.onclick = (e) => { const r = cv.getBoundingClientRect(), i = Math.floor((e.clientY - r.top) / rh); if (keys[i]) { S.skill = keys[i]; S.verify = null; go('skills'); } };
  cv.onmousemove = (e) => { const r = cv.getBoundingClientRect(), i = Math.floor((e.clientY - r.top) / rh), l = Math.floor((e.clientX - r.left - lw) / cw); if (keys[i] && l >= 0 && l < L) { const k = keys[i]; const sw = sweeps[k]; showTip(e, `<b>${esc(K.probes[k].name)} · L${l}</b><div class="s">${sw ? `bypassing this layer changes the margin by ${(-sw.drop[l]).toFixed(2)}` : `selectivity ${(((K.map[k] || [])[l] || 0) * 100).toFixed(0)}% of peak`}</div>`); } else hideTip(); };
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
    const mod = mods[S.module], here = still();
    if (mod && !S.targets) api(`/transplant/targets?module=${encodeURIComponent(S.module)}`).then((t) => { if (here()) { S.targets = t; redraw('transplant'); } }).catch((e) => { if (here()) toast(e.message, true); });
    const layers = new Set(mod ? mod.components.map((c) => parseComp(c).l) : []);
    const tgts = S.targets ? S.targets.targets : [], to = targetNow(tgts), twin = twinPlace(tgts), into = !BIG() && !!to && to.source === 'ollama';      // (into: the engine adds the copy to Ollama when it is made of a model from there)
    const sc = S.steerCfg;
    return `
    <div class="vhead"><div><h1>Transplant</h1><p>Package a skill’s components into a module, then reapply it: patch it into another model with the same shapes, amplify it in a copy of this one, or steer at runtime. Each result is checked with the probes before you export it.</p></div>
      <div class="tools">${names.length ? `<select id="modSel">${names.map((n) => `<option ${n === S.module ? 'selected' : ''}>${esc(n)}</option>`).join('')}</select>` : ''}</div></div>
    ${!mod ? '<div class="banner"><div class="grow">No modules yet. In Skills, pick a skill and click “Isolate as module”.</div><button class="btn primary" id="goSkills">Go to Skills</button></div>' : `
    ${BIG() ? `<div class="note" style="margin:0 0 12px">On ${esc(S.struct.name)}, the quickest ways to try a module are <b>Steering</b> here, or turning its parts up or down with ❄ in Debug: both work while the model runs and write nothing. Building writes a whole new model file${wsPlanBytes() ? ` of about ${wsGB(wsPlanBytes())}` : ''}.</div>` : ''}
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
        tgts.length ? tgts.map((t) => { const o = t.methods[S.method]; return `<div class="tgt ${t === to ? 'on' : ''} ${o !== 'ok' ? 'no' : ''}" data-t="${esc(tgtId(t))}"><div><b>${esc(t.name)}</b><span>${twin(t) ? `in ${esc(twin(t))} · ` : ''}${esc(t.arch || '?')} · ${t.layers || '?'} layers · d_model ${t.d_model || '?'}${t.experts ? ' · MoE' : ''}</span></div><span class="badge ${o === 'ok' ? 'ok' : o === 'approx' ? 'warn' : 'bad'}">${o === 'ok' ? 'compatible' : o === 'approx' ? 'approximate' : o === 'planned' ? 'planned' : 'not compatible'}</span></div>`; }).join('') : '<div class="empty"><span class="spin"></span></div>'}
        <div class="note" style="margin-top:4px">${BIG() ? 'A weight patch needs a target with exactly the same shapes: a fine-tune of this very model.' : 'These are the models in Ollama, and the files of this model’s family that Periscope knows of. A weight patch needs one of the same shapes: pull or download a fine-tune of the same base model to patch modules into it.'}</div></div>
    </div>
    <div class="panel"><div class="panel-h"><span>4 · Build & validate</span></div>
      ${S.method === 'steer' ? `<div class="pb">Steering is applied live: turn it on, then run a trace or a skill profile to see the effect.<div style="margin-top:10px;display:flex;gap:8px"><button class="btn primary" id="steerOn">${S.steer ? 'Update steering' : 'Turn steering on'}</button>${S.steer ? '<button class="btn" id="steerOff">Turn off</button>' : ''}<button class="btn" id="steerTry">Try in Trace →</button></div></div>`
      : `<div class="pb" style="display:flex;gap:8px;align-items:center;flex-wrap:wrap">${into ? 'New Ollama model name' : 'Name of the copy'} <input class="inp" id="outName" value="${esc((to ? to.name : S.struct.name).split(':')[0])}-${esc(S.module)}${S.method === 'amplify' ? '-x' + S.ampK : ''}${into ? ':latest' : ''}" style="font-family:var(--mono);width:340px"><button class="btn primary" id="build" ${to && to.methods[S.method] === 'ok' ? '' : 'disabled style="opacity:.4"'}>${BIG() ? `Write a full copy${wsPlanBytes() ? ` (${wsGB(wsPlanBytes())})` : ''}` : into ? 'Build & register with Ollama' : 'Build a copy'}</button></div>
        ${S.buildRes && !S.buildRes.ollama ? `<div class="note">Built ${S.buildRes.tensors != null ? `(${S.buildRes.tensors} tensors patched) ` : ''}→ <span class="mono wrapany">${esc(S.buildRes.path)}</span>. Open it from the model picker to profile it.${fileOnly(S.buildRes)}</div>` : ''}
        ${S.buildRes && S.buildRes.ollama ? `<div class="note">Built <span class="mono">${esc(S.buildRes.ollama)}</span> (${S.buildRes.tensors} tensors patched) → <span class="mono">${esc(S.buildRes.path)}</span>. Open it from the model picker to profile it, or <code>ollama run ${esc(S.buildRes.ollama)}</code>.</div>` : ''}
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
      const cp = e.target.closest('[data-copy]'); if (cp) { copyText(cp.dataset.copy); return; }
      const m = e.target.closest('[data-m]'); if (m) { S.method = m.dataset.m; S.buildRes = null; if (S.method === 'amplify') S.target = null; go('transplant'); return; }
      const t = e.target.closest('.tgt[data-t]'); if (t && !t.classList.contains('no')) { S.target = t.dataset.t; go('transplant'); return; }
      const sb = e.target.closest('[data-sel]'); if (sb) { select({ type: 'cell', id: sb.dataset.sel }); return; }
      if (e.target.id === 'steerOn') { S.steer = { ...S.steerCfg }; renderStatus(); toast(`Steering on: ${CATN[S.steer.cat]} at L${S.steer.layer} ×${S.steer.k}`); go('transplant'); }
      if (e.target.id === 'steerOff') { S.steer = null; renderStatus(); go('transplant'); }
      if (e.target.id === 'steerTry') { S.steer = { ...S.steerCfg }; renderStatus(); go('trace'); }
      if (e.target.id === 'build') {
        const b = e.target; b.disabled = true; b.innerHTML = '<span class="spin"></span> Building (writes a full GGUF copy)…';
        const here = still();
        try { const res = await follow(await api('/transplant/build', { module: S.module, target: tgtId(targetNow(S.targets.targets)), method: S.method, k: S.ampK, out_name: $('#outName').value.trim() }), 'Building'); toast(res.ollama ? 'Registered ' + res.ollama : 'Built ' + res.path); if (here()) S.buildRes = res; }
        catch (er) { if (!er.told) toast(er.message, true); }
        redraw('transplant');
      }
    };
  },
};

// A file is meant by where it is (its name may not be the only one), an Ollama model by its name.
const tgtId = (t) => (t.source === 'file' && t.path) || t.name;
// The target chosen, or for a stronger copy of the open model, that one.
function targetNow(list) {
  const own = (t) => t.methods.amplify === 'ok';
  return list.find((t) => tgtId(t) === S.target) || (S.method === 'amplify' ? list.find((t) => own(t) && t.name === S.struct.name) || list.find(own) : null) || null;
}
// A finished file that isn't in Ollama: why, and how to chat with it all the same.
const fileOnly = (r) => `${r.note ? `<div class="filenote">${esc(r.note)}</div>` : ''}${r.serve ? `<div class="filenote">To chat with it, run this in a terminal, then open http://127.0.0.1:8080:</div>${wsCopyRow(r.serve)}` : ''}`;

/* =================================================================== STRANDS */
const ago = (t) => { const s = Date.now() / 1000 - t; return s < 90 ? 'just now' : s < 5400 ? `${Math.round(s / 60)} min ago` : s < 129600 ? `${Math.round(s / 3600)} h ago` : `${Math.round(s / 86400)} days ago`; };
// A variant's training makes a strand too: the list read before it is out of date, on Strands and in Weights' export.
function strandsChanged() { S.strands = null; if (S.view === 'strands') loadStrands(); else if (S.view === 'weights' && BIG()) loadStrands().then(() => redraw('weights')); }
async function loadStrands() { const here = still(); try { const all = await api('/strands'); if (!here()) return; S.strands = all; } catch (e) { if (!here()) return; toast(e.message, true); S.strands = { strands: [], documents: [], captures: [], status: {}, settings: { reader: {} } }; } renderStatus(); redraw('strands'); }
function strandDetail() {
  const d = S.strandSel && S.strandSel.detail; if (!d) return '';
  const fits = Object.entries(d.fits || {}), live = S.strands.status.live, here = d.applies || {};
  const isLive = live && live.id === d.id, merged = (S.strands.status.merged || []).some((m) => m.id === d.id);
  const an = (d.fits[here.key] && d.fits[here.key].analysis) || d.analysis || {};
  let sal = Object.entries(an.saliency || {}).sort((a, b) => (+a[0].split('.')[1]) - (+b[0].split('.')[1])), perLayer = false;
  const targets = new Set(an.targets || []);
  if (sal.length > 160) {      // many layers with several weights each: one bar for each layer, its strongest
    const by = {}; for (const [n, v] of sal) { const l = n.split('.')[1], b = by[l] = by[l] || { v: 0, on: false }; if (v >= b.v) { b.v = v; b.n = n; } b.on = b.on || targets.has(n); }
    sal = Object.entries(by).sort((a, b) => a[0] - b[0]).map(([l, b]) => [`layer ${l}: ${b.n}`, b.v, b.on]); perLayer = true;
  }
  const fit = d.fits[here.key];
  const curve = fit ? fit.curve || [] : [];
  return `<div class="panel"><div class="panel-h"><span>${esc(d.name)}</span><span class="r">${isLive ? '<span class="badge ok">live</span> ' : ''}${merged ? '<span class="badge warn">merged into the weights</span> ' : ''}learned from ${d.evidence.examples} examples</span></div><div class="pb">
    <div class="muted" style="margin-bottom:8px">${esc(d.evidence.accepted || 0)} accepted answers · ${esc(d.evidence.pairs || 0)} corrected→accepted pairs · ${esc(d.evidence.docs || 0)} document pages · ${esc(d.evidence.qa || 0)} questions from documents</div>
    <div style="margin-bottom:10px"><b>On ${esc(S.struct.name)}:</b> ${here.key ? esc(here.why) : `<span class="wrn">${esc(here.why)}</span>`}</div>
    <div style="display:flex;gap:8px;flex-wrap:wrap;align-items:center">
      ${here.key ? `${merged ? '' : `<button class="btn ${isLive ? 'on' : 'primary'}" data-sa="live">${isLive ? 'Live ✓ (update strength)' : 'Run it live'}</button>`}
        ${isLive ? '<button class="btn" data-sa="off">Turn off</button>' : ''}
        <span class="muted">strength <input class="inp" id="strandK" type="number" step="0.25" min="0" max="3" value="${S.strandK}" style="width:62px"></span>
        <button class="btn" data-sa="merge" title="Write the delta into the weights as an edit: the Weights screen shows it, Export saves ${BIG() ? 'it as a small adapter, or a full copy' : 'a new GGUF/Ollama model'}">Merge into the weights</button>
        ${merged ? '<button class="btn" data-go-weights="1">Export from Weights →</button>' : ''}`
      : `<button class="btn primary" data-sa="refit">Re-fit on ${esc(S.struct.name)}</button><span class="muted">Learns a delta for this model from the strand's own evidence. <span id="rfEst"></span></span>`}
      <span class="spacer" style="flex:1"></span>
      <button class="btn" data-sa="export">Export .strand</button><button class="btn" data-sa="delete">Delete</button>
    </div>
    ${here.key && !merged ? `<div style="margin-top:14px;display:flex;gap:8px;align-items:center"><input class="inp" id="strandPrompt" placeholder="Try it: ask something the evidence is about…" style="flex:1" value="${esc((S.strandTry && S.strandTry.prompt) || '')}"><button class="btn" data-sa="try">Compare with and without</button></div>
      ${S.strandTry && S.strandTry.id === d.id ? `<div class="cmp" style="display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:10px;margin-top:10px"><div class="panel"><div class="panel-h"><span>Without</span></div><div class="pb mono" style="white-space:pre-wrap;overflow-wrap:anywhere;font-size:11px;max-height:260px;overflow:auto">${esc(S.strandTry.without)}</div></div><div class="panel"><div class="panel-h"><span>With ${esc(d.name)}</span><span class="r">${S.strandTry.changed} of ${S.strandTry.n} tokens differ</span></div><div class="pb mono" style="white-space:pre-wrap;overflow-wrap:anywhere;font-size:11px;max-height:260px;overflow:auto">${esc(S.strandTry.with)}</div></div></div>` : ''}` : ''}
  </div></div>
  <div class="panel"><div class="panel-h"><span>${PT('Where it lives (what the hooks found)', 'Analysis')}</span><span class="r">${targets.size} projections trained · ${esc(an.pairs || 0)} pairs contrasted</span></div><div class="pb">
    <div class="muted" style="margin-bottom:6px">${PT('How hard the accepted answers pull on each layer’s outputs (a gradient probe). The strand was trained where the bars are green.', 'Normalised ‖∂L/∂B‖ per projection (gradient probe, zero delta); green = trained.')}${perLayer ? ' One bar for each layer: its strongest weight.' : ''}</div>
    <div style="display:grid;grid-template-columns:repeat(${Math.max(1, sal.length)},minmax(0,1fr));gap:${sal.length > 80 ? 1 : 2}px;align-items:end;height:70px">${sal.map(([n, v, on]) => `<i title="${esc(n)} · ${(v * 100).toFixed(0)}%" style="display:block;height:${Math.max(3, v * 70)}px;background:${on || targets.has(n) ? '#7bd88f' : '#2a3342'}"></i>`).join('')}</div>
    ${(an.components || []).length ? `<div class="muted" style="margin:12px 0 6px">${PT('Parts most active while writing the accepted answers (compared with reading the question)', 'Top components by target/context activation lift')}</div><div style="display:flex;flex-wrap:wrap;gap:5px">${an.components.slice(0, 12).map((c) => `<span class="badge" data-sel="${esc(c.id)}" style="cursor:pointer" title="×${c.lift}">${esc(symName(c.id) || c.id)}${c.label ? ' · ' + esc(c.label) : ''}</span>`).join('')}</div>` : ''}
    ${BIG() && fit && fit.training && fit.training.text ? `<div class="note" style="margin:12px 0 0">${esc(fit.training.text)}${fit.training.stopped ? ' Build it again with the same evidence and settings to go on from there.' : ''}</div>` : ''}
    ${curve.length ? `<div class="muted" style="margin:12px 0 4px">Training loss (${curve.length} steps): ${curve[0]} → ${curve[curve.length - 1]}</div>` : ''}
    <div class="muted" style="margin-top:10px">Fitted on: ${fits.map(([k, f]) => `<span class="badge">${esc(f.signature.name)} · ${esc(f.how)} · r${f.rank}</span>`).join(' ')}</div>
  </div></div>`;
}
const strands = {
  html() {
    if (!S.strands) { loadStrands(); return '<div class="vhead"><div><h1>Strands</h1></div></div><div class="empty"><span class="spin"></span></div>'; }
    const R = S.strands, pick = S.strandPick, rd = (R.settings || {}).reader || {};
    const caps = R.captures || [], docs = R.documents || [], list = R.strands || [], left = R.unfinished || [];
    const form = S.strandForm || {};      // what was typed: training again with the same settings goes on where it stopped
    return `
    <div class="vhead"><div><h1>Strands</h1><p>${PT('Weights learned from what you actually accepted. Pick conversations Vision recorded (where you said “that’s it” or corrected the model) and PDFs, and Periscope works out where in the model that behaviour lives, trains a small weight change there, and keeps it as a strand you can switch on, merge into the weights, or carry to another model.', 'LoRA deltas fitted on accepted Vision turns (SFT) and corrected→accepted pairs (DPO), with target projections picked by a gradient probe; portable across same-shape models, re-fitted from stored evidence elsewhere.')}</p></div>
      <div class="tools"><button class="btn" id="strandImport">Open a .strand…</button><button class="btn" id="strandRefresh">Refresh</button></div></div>
    <div id="jobBanner" class="jobline">${jobHtml()}</div>
    <div class="tp" style="grid-template-columns:1fr 1fr">
      <div class="panel"><div class="panel-h"><span>1 · Conversations from Vision</span><span class="r">${caps.length} capture${caps.length === 1 ? '' : 's'}</span></div><div class="pb">
        ${caps.length ? caps.map((c) => `<label class="tgt ${pick.captures.has(c.path) ? 'on' : ''}" style="cursor:pointer"><input type="checkbox" data-cap="${esc(c.path)}" ${pick.captures.has(c.path) ? 'checked' : ''} style="margin-right:8px"><div style="flex:1"><b>${esc(c.title)}</b><span>${esc(c.model || '?')} · ${c.episodes} turns · ${c.verdicts.accepted || 0} accepted · ${c.pairs} corrected→accepted · ${ago(c.modified)}</span></div></label>`).join('')
        : `<div class="muted">No captures yet. In Vision, turn on <b>Settings ▸ Periscope ▸ Record open-model chats</b> (or type <code>/periscope on</code>), chat with an open model, and say when an answer is right or wrong. Captures land in:<br>${(R.settings.scanned || []).map((p) => `<code>${esc(p)}</code>`).join('<br>')}</div>`}
      </div></div>
      <div class="panel"><div class="panel-h"><span>2 · Documents (PDFs)</span><span class="r">${docs.length} set${docs.length === 1 ? '' : 's'}</span></div><div class="pb">
        ${docs.map((d) => `<label class="tgt ${pick.sources.has(d.id) ? 'on' : ''}" style="cursor:pointer"><input type="checkbox" data-src="${esc(d.id)}" ${pick.sources.has(d.id) ? 'checked' : ''} style="margin-right:8px"><div style="flex:1"><b>${esc(d.name)}</b><span>${d.pages} pages (${d.vision} read with vision) · ${d.qa} questions · ${ago(d.created)}</span></div><button class="btn sm" data-del-src="${esc(d.id)}">✕</button></label>`).join('')}
        <div style="display:flex;gap:8px;align-items:center;margin-top:8px;flex-wrap:wrap"><button class="btn primary" id="addPdfs">Add PDFs…</button><span class="muted">${rd.saved === false ? 'No reader is set, so only the text in each PDF is used (scanned pages come out empty). Set a reader below, or in the Workshop’s Helpers.' : `Each page is read by <b>${esc(rd.model || 'no model')}</b> (vision), which also writes questions from it.`}</span></div>
        <details style="margin-top:10px"><summary class="muted" style="cursor:pointer">Reader model (any OpenAI-compatible server: Ollama, LM Studio, Spark Swapper…)</summary>
          <div style="display:grid;grid-template-columns:auto 1fr;gap:6px 8px;margin-top:8px;align-items:center">
            <span class="muted">Server</span><input class="inp" id="rdUrl" value="${esc(rd.base_url || '')}" placeholder="http://127.0.0.1:11434/v1">
            <span class="muted">Model</span><input class="inp" id="rdModel" value="${esc(rd.model || '')}" placeholder="gemma3:4b (must read images)">
            <span class="muted">API key</span><input class="inp" id="rdKey" type="password" placeholder="${rd.api_key ? esc(rd.api_key) : 'none (local servers)'}">
          </div><div style="margin-top:8px;display:flex;gap:8px;align-items:center"><button class="btn sm" id="rdSave">Save</button><label class="muted"><input type="checkbox" id="rdQa" checked> write questions per page</label></div></details>
      </div></div>
    </div>
    <div class="panel"><div class="panel-h"><span>3 · Build a strand on ${esc(S.struct.name)}</span><span class="r">${pick.captures.size + pick.sources.size} selected</span></div><div class="pb" style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">
      <input class="inp" id="strandName" placeholder="Name (e.g. “my code review taste”)" value="${esc(form.name || '')}" style="width:280px">
      <span class="muted">rank <input class="inp" id="strandRank" type="number" value="${esc(form.rank || (BIG() ? 16 : 8))}" min="1" max="64" style="width:56px"></span>
      <span class="muted">steps <input class="inp" id="strandSteps" type="number" ${BIG() ? `value="${esc(S.strandSteps || '')}" placeholder="auto" title="Empty: 40 to 300, by how much evidence there is"` : 'value="60"'} min="5" max="2000" style="width:68px"></span>
      <span class="muted">learning rate <input class="inp" id="strandLr" value="${esc(form.lr || '3e-4')}" style="width:70px"></span>
      <label class="muted"><input type="checkbox" id="strandUnrated" ${form.unrated ? 'checked' : ''}> include unrated turns (weak)</label>
      <button class="btn primary" id="strandBuild" ${pick.captures.size + pick.sources.size ? '' : 'disabled style="opacity:.4"'}>Analyse & train</button>
      ${BIG() ? `<div class="estbox" style="width:100%"><span id="sbEst"></span></div>` : ''}
      <div class="note" style="width:100%">Training runs on this computer with Periscope's own copy of the model (the base weights stay frozen; only a small low-rank delta is learned). ${BIG() ? 'Every step passes through all of this model’s weights and learns from up to 8 examples at once, so fewer steps means less waiting. Leave steps empty and Periscope picks 40 to 300. You see the time left while it runs. If you stop it, you keep what it learned so far, and building again with the same evidence and settings goes on from there. The result is a small change of a few dozen MB: export it from Weights as an adapter and your model file stays as it is. ' + untried(S.struct.arch) : 'A 1–4B model takes minutes; it shows progress in the status bar.'}</div>
    </div></div>
    ${left.length ? `<div class="panel"><div class="panel-h"><span>Not finished</span><span class="r">${left.length}</span></div><div class="pb">
      ${left.map((x) => `<div class="tgt"><div style="flex:1"><b>${esc(x.name || 'training')}</b><span>${esc(x.model || '')} · stopped after ${x.step} of ${x.steps} steps · ${ago(x.updated)}</span></div>${!x.here ? '<span class="muted">Open that model to go on.</span>' : x.kind === 'pack' ? '<span class="muted">Build it again in the Workshop with the same settings: it goes on from there.</span>' : `<button class="btn sm" data-goon="${esc(x.id)}" ${S.jobs && Object.keys(S.jobs).length ? 'disabled' : ''}>Go on</button>`}</div>`).join('')}
    </div></div>` : ''}
    <div class="panel"><div class="panel-h"><span>Your strands</span><span class="r">${list.length}</span></div><div class="pb">
      ${list.length ? list.map((x) => { const live = R.status.live && R.status.live.id === x.id; return `<div class="tgt ${S.strandSel && S.strandSel.id === x.id ? 'on' : ''}" data-strand="${esc(x.id)}" style="cursor:pointer"><div><b>${esc(x.name)}</b><span>${x.evidence.examples} examples · fitted on ${Object.values(x.fits || {}).map((f) => esc(f.signature.name)).join(', ')} · ${ago(x.updated || x.created)}</span></div>${live ? '<span class="badge ok">live</span>' : ''}</div>`; }).join('') : '<div class="muted">None yet: pick some evidence above and build one.</div>'}
    </div></div>
    ${strandDetail()}`;
  },
  mount() {
    const reload = async () => { await loadStrands(); };
    // steps left empty on a big model: the engine picks them by the same rule (three rounds, eight examples a step)
    const asked = () => +($('#strandSteps') || {}).value || (BIG() ? 0 : 60);
    const est = () => {
      if (!BIG()) return;
      const w = ($('#strandUnrated') || {}).checked, pk = S.strandPick, d = S.strandSel && S.strandSel.detail;
      const n = (S.strands.captures || []).filter((c) => pk.captures.has(c.path)).reduce((s, c) => s + (c.verdicts.accepted || 0) + (c.verdicts.corrected || 0) + (w ? c.verdicts.unrated || 0 : 0), 0) + (S.strands.documents || []).filter((x) => pk.sources.has(x.id)).reduce((s, x) => s + (x.pages || 0) + (x.qa || 0), 0);
      const plan = (k) => { const s = asked() || clamp(Math.ceil((3 * k) / 8), 40, 300); return [s, [['saliency', {}], ['train', { steps: s, tokens: 256 * clamp(k, 1, 8) }]]]; };
      const [s1, q1] = plan(n), [s2, q2] = plan(d ? d.evidence.examples : n);
      putEst('#sbEst', q1, {}, `Finding where it lives and training for about ${s1} steps: `); putEst('#rfEst', q2, {}, `About ${s2} steps, `);
    };
    if ($('#strandSteps')) { $('#strandSteps').oninput = () => { if (BIG()) S.strandSteps = $('#strandSteps').value; est(); }; $('#strandUnrated').addEventListener('change', est); est(); }
    const typed = () => { if ($('#strandName')) S.strandForm = { name: $('#strandName').value, rank: $('#strandRank').value, lr: $('#strandLr').value, unrated: $('#strandUnrated').checked }; };
    ['#strandName', '#strandRank', '#strandLr', '#strandUnrated'].forEach((q) => { const el = $(q); if (el) el.addEventListener('input', typed); });
    const here = still(), showStrand = async (id) => { try { const detail = await api(`/strands/${id}`); if (!here()) return; S.strandSel = { id, detail }; } catch (e) { toast(e.message, true); } redraw('strands'); };
    $('#main').onchange = (e) => {
      const c = e.target.dataset.cap, sr = e.target.dataset.src;
      if (c) { e.target.checked ? S.strandPick.captures.add(c) : S.strandPick.captures.delete(c); redraw('strands'); }
      if (sr) { e.target.checked ? S.strandPick.sources.add(sr) : S.strandPick.sources.delete(sr); redraw('strands'); }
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
        const rd = (S.strands.settings || {}).reader || {}, qa = $('#rdQa') && !$('#rdQa').checked ? 0 : 3;
        const may = rd.model ? await tnMay('read pictures', paths.map((p) => p.split(/[\\/]/).pop()).join(', '), rd) : {}; if (!may) return;
        runJob(api('/strands/documents/pdf', { paths, qa_per_page: qa, ...may }), 'Reading PDFs', async (j) => { if (j.result) S.strandPick.sources.add(j.result.id); await reload(); });
        return;
      }
      const ds = t.closest('[data-del-src]'); if (ds) { e.preventDefault(); await api(`/strands/documents/${ds.dataset.delSrc}/delete`, {}); S.strandPick.sources.delete(ds.dataset.delSrc); return reload(); }
      if (t.id === 'strandBuild') {
        const body = { name: $('#strandName').value.trim(), captures: [...S.strandPick.captures], sources: [...S.strandPick.sources], rank: +$('#strandRank').value || (BIG() ? 16 : 8), ...(asked() ? { steps: asked() } : {}), lr: +$('#strandLr').value || 3e-4, include_unrated: $('#strandUnrated').checked };
        runJob(api('/strands/build', body), 'Building strand', async (j) => { await reload(); if (j.result) showStrand(j.result.id); });
        toast('Analysing the evidence, then training… you can keep exploring.');
        return;
      }
      if (t.dataset.goon) { runJob(api('/strands/resume', { id: t.dataset.goon }), 'Building strand', async (j) => { await reload(); if (j.result) showStrand(j.result.id); }, reload); return; }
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
        if (a === 'refit') { runJob(api(`/strands/${id}/refit`, asked() ? { steps: asked() } : {}), 'Re-fitting strand', async () => { await reload(); showStrand(id); }); return; }
        if (a === 'try') { const prompt_ = $('#strandPrompt').value.trim(); if (!prompt_) return; const n = answerLen(120); if (!await askTime('Ask with and without the strand', `The question is answered twice, up to ${n} words each.`, [['trace', { tokens: n }, 2]], {}, 'Ask twice')) return; t.disabled = true; t.innerHTML = '<span class="spin"></span> Asking twice…'; const res = await follow(await api(`/strands/${id}/try`, { prompt: prompt_, k: S.strandK, ...(BIG() ? { max_new: n, stream: true } : {}) }), 'Asking twice'); if (here()) { S.strandTry = { id, prompt: prompt_, ...res }; redraw('strands'); } return; }
        if (a === 'export') { const r = await api(`/strands/${id}/export`, {}); toast('Saved ' + r.path); if (window.periscope && window.periscope.revealPath) window.periscope.revealPath(r.path); return; }
        if (a === 'delete') { if (!confirm('Delete this strand and every fit of it?')) return; await api(`/strands/${id}/delete`, {}); S.strandSel = null; return reload(); }
      } catch (er) { if (!er.told) toast(er.message, true); redraw('strands'); }
    };
  },
};

/* =================================================================== WORKSHOP (build your own variant from a model file) */
// The front door for making a private variant: a model file on disk + knowledge packs -> a plan -> a build, kept as a
// recipe that can be rebuilt on a newer model file. Works with no model open: it only talks to the engine's /packs,
// /variants, /godot, /teacher and /helpers routes. Typed values live in S.ws so a re-render (job progress, a reply
// arriving) never loses them; parts of the screen are re-rendered on their own (wsPart) so focus and scroll stay put.
const WS_SRC = { packs: '/packs', models: '/models', variants: '/variants', godot: '/godot', teacher: '/teacher', tasks: '/godot/tasks' };
const WS_PARTS = ['helpers', 'model', 'packs', 'plan', 'lora', 'build', 'variants', 'bench'];
function wsLoadJSON(k, dflt) { try { const v = JSON.parse(localStorage.getItem(k)); return v == null ? dflt : v; } catch (_) { return dflt; } }
// What localStorage holds may come from another version of the app, or be damaged: anything of the wrong shape is
// ignored rather than allowed to stop the whole window from starting.
function wsInit() {
  const model = wsLoadJSON('periscope.ws.model', null), picked = wsLoadJSON('periscope.ws.packs', []);
  return {
    loaded: false, loading: false, errs: {}, running: {}, picking: false,
    packs: null, roots: [], meta: {}, models: null, variants: null, godot: null, teacher: null, tasks: null,
    // the helper models (GET /helpers): Periscope's helper and reader, each pack's own (hpack: GET /helpers?pack=
    // per pack), and the Helpers panel (open: the two cards shown; form: the one being changed; pack: the pack
    // "Only for this pack" saves to; busy: a save or clear on its way, so a second click sends nothing; routes: the
    // last Vision listing's routes, with which ones Vision calls private). hpErr: why /helpers couldn't be read
    // (hpOld: because the engine is older and has no such route; else a passing failure, and the last good answer
    // stays on screen).
    helpers: null, hpack: {}, hpErr: null, hpOld: false, hp: { open: false, form: null, pack: '', busy: '', routes: null },
    model: model && typeof model === 'object' && typeof model.path === 'string' && model.path
      ? { path: model.path, name: typeof model.name === 'string' && model.name ? model.name : model.path.split(/[\\/]/).pop() } : null,
    pathIn: '',
    picked: new Set(Array.isArray(picked) ? picked.filter((x) => typeof x === 'string') : []),
    plan: null, planErr: null, planBusy: false, planFor: '', explain: null, explainBusy: false, explainTok: null,
    name: '', nameTouched: false, register: localStorage.getItem('periscope.ws.register') !== '0', force: false,
    build: null, form: null, last: null,
    way: null,   // for the two big models: how the variant is made ('local-lora', 'retrieval', 'external-lora'); null: the engine's first choice
    big: { steps: null, questions: null, godot_tasks: null },   // training an adapter here: how long, and how much is asked to judge it
    // consentFor: the reader signature (wsBookPrivacy().sig) the person ticked "send these pages" for; any change of
    // reader, teacher or target pack makes it stale. refused: the engine refused a reader the screen thought local.
    book: { target: '', newName: '', paths: '', consentFor: null, refused: null },
    teach: { task: '', n: 4, target: '', base_url: '', model: '' },
    // More Godot knowledge (official manual, demos, game feel, the suite's reference answers)
    more: { demos: 'curated', refresh: false, confirm: false, refPack: '', verify: true, checklist: null, checklistErr: null, checklistBusy: false, checklistOpen: false },
    // Check a script: the code, where it came from, and the last answers (for: the code they are about)
    check: { code: '', file: '', strict: 'typed', busy: false, godot: null, godotErr: null, lint: null, lintErr: null, for: null, line: null },
    bench: wsBenchInit(),
    lora: wsLoraInit(),
    extra: {},   // errors of the lists only some engines have (bench reports, recipes, cloud): shown where they are used
  };
}
// The benchmark's and the judge's target servers are remembered: URL, model, kind and the NAME of the environment
// variable that holds the API key (never a key).
function wsBenchInit() {
  const t = wsLoadJSON('periscope.ws.bench', {}), s = (k, d) => (t && typeof t[k] === 'string' ? t[k] : d);
  return {
    url: s('url', ''), model: s('model', ''), kind: ['openai', 'llama-server', 'tensorfold'].includes(s('kind')) ? s('kind') : 'openai', keyEnv: s('keyEnv', ''),
    category: '', n: 3, conds: ['closed', 'rules', 'retrieval'], thinking: false,
    // refused: the engine refused a target this screen took for local (it asks Vision about its routes); see wsHosted
    report: null, reports: null, open: '', a: '', b: '', cmp: null, cmpBusy: false, allowFor: null, refused: null, err: null,
  };
}
function wsLoraInit() {
  const t = wsLoadJSON('periscope.ws.judge', {}), s = (k, d) => (t && typeof t[k] === 'string' ? t[k] : d);
  return {
    open: false, tab: 'recipe', model: 'auto', baseGguf: '', baseHf: '', route: 'auto', made: null,
    recipes: null, recipe: '',
    providers: null, provider: '', opts: { flavor: '', host: '', user: '', port: '', gpus: '', base_model_id: '', more: '' },
    plan: null, planFor: '', planBusy: false, planErr: null, okUploads: false, okBooks: false, submitBusy: false,
    jobs: null, job: '', jst: {}, logs: {}, fetched: {}, forgot: {}, actBusy: '', login: null, forgetOpts: {},
    // recipe: the recipe the judge uses, only as chosen in its own tab ('' = none: the packs' tests as they are)
    judge: { mode: 'toggle', url: s('url', ''), model: s('model', ''), aurl: s('aurl', ''), amodel: s('amodel', ''), keyEnv: s('keyEnv', ''), akeyEnv: s('akeyEnv', ''),
      kind: ['openai', 'llama-server', 'tensorfold'].includes(s('kind')) ? s('kind') : 'openai', against: 'latest', godot: true, n: 3, recipe: '', result: null, allowFor: null, refused: null },
  };
}
S.ws = wsInit();

// Like api(), with messages a person can act on: an engine without these routes yet answers 404 "Not Found".
async function wsApi(path, body) {
  let r;
  try { r = await fetch(API + path, body === undefined ? {} : { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }); }
  catch (_) { throw new Error('Periscope’s engine isn’t answering. Is it still running?'); }
  let j = null;
  try { j = await r.json(); } catch (_) { /* not JSON: handled below */ }
  const route = path.split('?')[0];
  // e.missing: the engine has no such route (an older engine); e.status: the HTTP status of any other failure
  if (r.status === 404 && !(j && j.error)) throw Object.assign(new Error(`This Periscope engine doesn’t offer ${route} yet. Update the engine, then try again.`), { missing: true, status: 404 });
  if (!r.ok || (j && j.error)) {
    const d = j && (j.error || j.detail);
    throw Object.assign(new Error(typeof d === 'string' ? d : d ? JSON.stringify(d).slice(0, 300) : `${route}: ${r.status} ${r.statusText}`), { status: r.status });
  }
  if (j === null) throw new Error(`${route} sent an answer Periscope can’t read.`);
  return j;
}
const wsEnc = encodeURIComponent;
const wsKey = (p) => p.slug || p.id || p.key || p.name;
const wsBase = (p) => String(p || '').split(/[\\/]/).pop().replace(/\.gguf$/i, '');
const wsTail = (p) => { const parts = String(p || '').split(/[\\/]/); return (parts.length > 3 ? '…/' : '') + parts.slice(-3).join('/'); };
const wsGB = (b) => (b >= 1e9 ? (b / 1e9).toFixed(1) + ' GB' : Math.round(b / 1e6) + ' MB');
const wsSlug = (s) => String(s || '').toLowerCase().replace(/\.gguf$/, '').replace(/[^a-z0-9._-]+/g, '-').replace(/^-+|-+$/g, '');
const wsNative = (fn) => !!(window.periscope && window.periscope[fn]);
function wsPackName(k) { const p = (S.ws.packs || []).find((x) => wsKey(x) === k || x.id === k || x.slug === k); return p ? p.name || k : k; }
function wsSavePick() { localStorage.setItem('periscope.ws.packs', JSON.stringify([...S.ws.picked])); }
function wsWhen(t) { const s = typeof t === 'number' ? (t > 1e12 ? t / 1000 : t) : Date.parse(t) / 1000; return isFinite(s) ? ago(s) : esc(String(t)); }
function wsPct(a) { return a == null || !isFinite(a) ? '—' : Math.round(a * 100) + '%'; }
// A count typed in a number box, checked against the engine's own limits for that route (WS_COUNTS: default, lowest,
// highest). A blank box means the default; anything else must be a whole number in range. Returns {n} or {n: null,
// why}: a number out of range is refused with the limit named, never quietly changed, so the line that says how
// many runs there will be and the request always agree.
const WS_COUNTS = { bench: [3, 1, 50, 'Tries per task'], judge: [3, 1, 50, 'Tries per Godot task'], loop: [4, 1, 64, 'Drafts per round'] };
function wsCount(kind, v) {
  const [dflt, lo, hi, what] = WS_COUNTS[kind], s = String(v ?? '').trim();
  if (!s) return { n: dflt, dflt: true };
  const x = Number(s);
  if (!Number.isInteger(x) || x < lo || x > hi) return { n: null, why: `${what} is a whole number from ${lo} to ${hi} (you typed ${s})` };
  return { n: x };
}
const WS_ENV_NAME = /^[A-Za-z_][A-Za-z0-9_]*$/;   // server.py _ENV_NAME
const wsBadKeyEnv = (v) => !!v && !WS_ENV_NAME.test(v);
const WS_KEY_ENV_WHY = 'The API key variable is the NAME of an environment variable (like SPARK_API_KEY), not the key itself';
/* ---- where book pages would go. A line-by-line port of the engine's periscope.packs.books.is_local_url and
   reader_privacy (Python's urllib.parse.urlsplit and ipaddress rules included), so the note on screen and the gate
   on the Import button agree with what the engine will accept. The engine stays the gatekeeper: it refuses a hosted
   reader without allow_hosted whatever this screen thinks, and app/tests/workshop.test.js checks this port against
   the Python functions. */
const WS_LAN_SUFFIXES = ['.local', '.lan', '.home.arpa', '.internal', '.localdomain', '.ts.net'];
const WS_VISION_PORT = 8337;
const WS_HOSTED_MODEL = /(^|[/:\s])(claude|anthropic|gpt-(?!oss)|chatgpt|openai|o[1345](-|$)|gemini|grok|kimi|moonshot|sonnet|opus|haiku|command-r|mistral-(large|medium)|deepseek-(chat|reasoner)|sonar|perplexity)/i;
// ipaddress.IPv4Address: four decimal parts 0-255, no leading zeros -> [a, b, c, d], else null.
function wsIPv4(s) {
  const p = String(s).split('.'); if (p.length !== 4) return null;
  const out = [];
  for (const x of p) { if (!/^[0-9]{1,3}$/.test(x) || (x.length > 1 && x[0] === '0') || +x > 255) return null; out.push(+x); }
  return out;
}
// ipaddress.IPv6Address (with an optional %scope) -> eight 16-bit groups, else null.
function wsIPv6(s) {
  let a = String(s);
  const pc = a.indexOf('%');
  if (pc >= 0) { const sc = a.slice(pc + 1); if (!sc || sc.includes('%')) return null; a = a.slice(0, pc); }
  if (!a || a.length > 45) return null;
  const parts = a.split(':');
  if (parts.length < 3) return null;
  if (parts[parts.length - 1].includes('.')) {
    const v4 = wsIPv4(parts.pop()); if (!v4) return null;
    parts.push(((v4[0] << 8) | v4[1]).toString(16), ((v4[2] << 8) | v4[3]).toString(16));
  }
  if (parts.length > 9) return null;
  let skip = -1;
  for (let i = 1; i < parts.length - 1; i++) if (!parts[i]) { if (skip >= 0) return null; skip = i; }
  let hi, lo;
  if (skip >= 0) {
    hi = skip; lo = parts.length - skip - 1;
    if (!parts[0] && --hi) return null;
    if (!parts[parts.length - 1] && --lo) return null;
    if (8 - (hi + lo) < 1) return null;
  } else {
    if (parts.length !== 8 || !parts[0] || !parts[7]) return null;
    hi = 8; lo = 0;
  }
  const hex = (x) => (/^[0-9a-fA-F]{1,4}$/.test(x) ? parseInt(x, 16) : NaN);
  const head = parts.slice(0, hi).map(hex), tail = lo ? parts.slice(parts.length - lo).map(hex) : [];
  const out = [...head, ...new Array(8 - head.length - tail.length).fill(0), ...tail];
  return out.some((x) => Number.isNaN(x)) ? null : out;
}
// {v: 4, b: [4 bytes]} or {v: 6, b: [16 bytes]} (ipaddress.ip_address), or null when `s` isn't an IP address.
function wsIP(s) {
  const v4 = wsIPv4(s); if (v4) return { v: 4, b: v4 };
  const v6 = wsIPv6(s); if (!v6) return null;
  return { v: 6, b: v6.flatMap((h) => [h >> 8, h & 255]) };
}
const WS_NETS = new Map();   // 'addr/len' -> parsed address bytes
function wsInNet(b, net) {
  const [addr, len] = net.split('/');
  if (!WS_NETS.has(addr)) WS_NETS.set(addr, wsIP(addr).b);
  const n = WS_NETS.get(addr);
  if (n.length !== b.length) return false;
  for (let i = 0, left = +len; left > 0; i++, left -= 8) { const m = left >= 8 ? 255 : (0xff << (8 - left)) & 255; if ((b[i] & m) !== (n[i] & m)) return false; }
  return true;
}
// books.url_location's words for where a local URL points.
const WS_WHERE = { computer: 'on this computer', lan: 'on your local network', own: 'on your own network' };
// ipaddress's is_private networks (Python 3.12/3.13), with their exceptions.
const WS_PRIVATE = {
  4: [['0.0.0.0/8', '10.0.0.0/8', '127.0.0.0/8', '169.254.0.0/16', '172.16.0.0/12', '192.0.0.0/24', '192.0.0.170/31', '192.0.2.0/24', '192.168.0.0/16', '198.18.0.0/15', '198.51.100.0/24', '203.0.113.0/24', '240.0.0.0/4', '255.255.255.255/32'],
    ['192.0.0.9/32', '192.0.0.10/32']],
  6: [['::1/128', '::/128', '::ffff:0:0/96', '64:ff9b:1::/48', '100::/64', '2001::/23', '2001:db8::/32', '2002::/16', '3fff::/20', 'fc00::/7', 'fe80::/10'],
    ['2001:1::1/128', '2001:1::2/128', '2001:3::/32', '2001:4:112::/48', '2001:20::/28', '2001:30::/28']],
};
// Loopback, private, link-local or unspecified (or in the tailnet range 100.64/10), as is_local_url checks an IP.
function wsIPLocal(ip) {
  let { v, b } = ip;
  if (v === 6 && b.slice(0, 10).every((x) => x === 0) && b[10] === 255 && b[11] === 255) { v = 4; b = b.slice(12); }   // ipv4_mapped
  const [nets, except] = WS_PRIVATE[v];
  const priv = nets.some((n) => wsInNet(b, n)) && !except.some((n) => wsInNet(b, n));
  const loop = wsInNet(b, v === 4 ? '127.0.0.0/8' : '::1/128'), link = wsInNet(b, v === 4 ? '169.254.0.0/16' : 'fe80::/10');
  const unspec = b.every((x) => x === 0), tail = v === 4 && wsInNet(b, '100.64.0.0/10');
  // where: books._ip_where (loopback/unspecified, then the tailnet, then private or link-local)
  const where = loop || unspec ? 'computer' : tail ? 'own' : priv || link ? 'lan' : null;
  return { local: !!where, here: loop || unspec, where };
}
// urllib.parse.urlsplit, as far as hostname and port go: {hostname, port} or {error}; port is null, a number, or
// NaN when urlsplit(...).port would raise.
function wsUrlSplit(url) {
  let u = String(url ?? '').replace(/^[\x00-\x20]+/, '').replace(/[\t\r\n]/g, '');
  const i = u.indexOf(':');
  if (i > 0 && /^[A-Za-z][A-Za-z0-9+.-]*$/.test(u.slice(0, i))) u = u.slice(i + 1);
  if (u.slice(0, 2) !== '//') return { hostname: null, port: null };
  let end = u.length;
  for (const c of '/?#') { const k = u.indexOf(c, 2); if (k >= 0 && k < end) end = k; }
  const netloc = u.slice(2, end);
  if (netloc.includes('[') !== netloc.includes(']')) return { error: 'Invalid IPv6 URL' };
  const hostinfo = netloc.slice(netloc.lastIndexOf('@') + 1), bracketed = netloc.includes('[');
  // _check_bracketed_host: an IPv6 address (or IPvFuture) between the brackets, never IPv4 or a name
  const bracketOk = (h) => (h.startsWith('v') ? /^v[a-fA-F0-9]+\..+$/s.test(h) : !!wsIPv6(h));
  let hostname, port;
  const ob = hostinfo.indexOf('[');
  if (ob >= 0) {
    const inner = hostinfo.slice(ob + 1), cb = inner.indexOf(']');
    hostname = cb >= 0 ? inner.slice(0, cb) : inner;
    const after = cb >= 0 ? inner.slice(cb + 1) : '';
    if (hostinfo.slice(0, ob) || (after && after[0] !== ':') || !bracketOk(hostname)) return { error: 'Invalid IPv6 URL' };
    const c = after.indexOf(':'); port = c >= 0 ? after.slice(c + 1) : '';
  } else {
    const c = hostinfo.indexOf(':');
    hostname = c >= 0 ? hostinfo.slice(0, c) : hostinfo; port = c >= 0 ? hostinfo.slice(c + 1) : '';
    if (bracketed && !bracketOk(hostname)) return { error: 'Invalid IPv6 URL' };   // brackets only before the '@'
  }
  let pn = null;
  if (port) pn = /^[0-9]+$/.test(port) && +port <= 65535 ? +port : NaN;
  if (hostname) { const pc = hostname.indexOf('%'); hostname = pc >= 0 ? hostname.slice(0, pc).toLowerCase() + hostname.slice(pc) : hostname.toLowerCase(); }
  return { hostname: hostname || null, port: pn };
}
// is_local_url: this computer or your own network ('here': loopback/unspecified or localhost names; 'where': books.url_location's
// 'computer', 'lan' (a private or link-local address) or 'own' (your tailnet, LAN names, a bare name), else null).
function wsLocalUrl(url) {
  const s = String(url || ''), sp = wsUrlSplit(s.includes('//') ? s : '//' + s);
  if (sp.error) return { local: false, here: false, where: null };
  const host = String(sp.hostname || '').replace(/^[[\]]+|[[\]]+$/g, '').toLowerCase().replace(/\.+$/, '');
  if (!host) return { local: false, here: false, where: null };
  if (host === 'localhost' || host.endsWith('.localhost')) return { local: true, here: true, where: 'computer' };
  if (WS_LAN_SUFFIXES.some((x) => host.endsWith(x))) return { local: true, here: false, where: 'own' };
  const ip = wsIP(host);
  if (!ip) { const own = !host.includes('.'); return { local: own, here: false, where: own ? 'own' : null }; }   // a single-label name only resolves on your own network
  return wsIPLocal(ip);
}
const wsIsLocalUrl = (url) => wsLocalUrl(url).local;
// books._shown_url: a URL as it may be written down (evaluate.public_url: without user:password@, ?query or
// #fragment, since a key can hide there); one that doesn't parse is "(an address that doesn't parse)".
function wsShownUrl(url) {
  const raw = String(url ?? '');
  if (!raw) return '';
  if (wsUrlSplit(raw).error) return '(an address that doesn\'t parse)';
  let u = raw.replace(/^[\x00-\x20]+/, '').replace(/[\t\r\n]/g, ''), scheme = '', netloc = null;
  const i = u.indexOf(':');
  if (i > 0 && /^[A-Za-z][A-Za-z0-9+.-]*$/.test(u.slice(0, i))) { scheme = u.slice(0, i).toLowerCase(); u = u.slice(i + 1); }
  if (u.slice(0, 2) === '//') { let end = u.length; for (const c of '/?#') { const k = u.indexOf(c, 2); if (k >= 0 && k < end) end = k; } netloc = u.slice(2, end); u = u.slice(end); }
  const path = u.split('#')[0].split('?')[0];
  return `${scheme ? scheme + ':' : ''}${netloc != null ? '//' + netloc.slice(netloc.lastIndexOf('@') + 1) : ''}${path}`;
}
// reader_privacy: {local, warning, host, url, model} like the engine's, plus vision (Vision's API server port) and
// here (this computer rather than another machine on your network), used only for wording.
function wsReaderPrivacy(rd) {
  if (!rd) return { local: true, warning: null, host: null, url: null, model: null, vision: false, here: true };
  const raw = String(rd.base_url || ''), url = wsShownUrl(raw), model = String(rd.model || ''), sp = wsUrlSplit(raw);
  const bad = sp.error || Number.isNaN(sp.port), host = bad ? url : sp.hostname || url, port = bad ? null : sp.port;
  const where = wsLocalUrl(raw);
  const out = { local: true, warning: null, host, url, model, vision: false, here: where.here };
  if (!where.local) {
    out.local = false;
    out.warning = `Book pages would be sent to ${host} (${url}), which is not on this computer or your local network.`;
    return out;
  }
  out.vision = port === WS_VISION_PORT;
  const via = out.vision ? 'Vision’s local API server' : `the server at ${url}`;
  if (model && WS_HOSTED_MODEL.test(model)) {
    out.local = false;
    out.warning = `${url} is ${WS_WHERE[where.where] || 'on your local network'}, but the model '${model}' looks like a hosted model: ${via} would forward book pages to its provider. Use a model that runs on your own hardware (your Spark, Ollama…).`;
    return out;
  }
  if (out.vision) out.warning = `${url} is Vision’s local API server: book pages go wherever the route '${model || '(Vision main model)'}' sends them. Make sure that route runs on your own hardware, not a hosted provider.`;
  return out;
}
const wsHost = (url) => { const sp = wsUrlSplit(url); if (sp.error || !sp.hostname) return String(url || ''); const h = sp.hostname.includes(':') ? `[${sp.hostname}]` : sp.hostname; return sp.port != null && !Number.isNaN(sp.port) ? `${h}:${sp.port}` : h; };
async function copyText(s) {
  try { await navigator.clipboard.writeText(s); }
  catch (_) { const t = document.createElement('textarea'); t.value = s; t.style.cssText = 'position:fixed;opacity:0'; document.body.appendChild(t); t.select(); try { document.execCommand('copy'); } catch (_e) { /* nothing more to try */ } t.remove(); }
  toast('Copied');
}
// Just enough Markdown for the teacher's explanation: paragraphs, lists, headings, `code`, **bold** and ``` blocks.
function mdLite(s) {
  const inline = (x) => esc(x).replace(/`([^`]+)`/g, '<code>$1</code>').replace(/\*\*([^*]+)\*\*/g, '<b>$1</b>');
  const out = []; let list = null, code = null;
  for (const raw of String(s || '').split(/\r?\n/)) {
    if (/^\s*```/.test(raw)) { if (code) { out.push(`<pre class="ws-pre">${esc(code.join('\n'))}</pre>`); code = null; } else { if (list) { out.push(`</${list}>`); list = null; } code = []; } continue; }
    if (code) { code.push(raw); continue; }
    const line = raw.trimEnd();
    const m = /^\s*(?:[-*•]|(\d+)[.)])\s+(.*)$/.exec(line);
    if (m) { const t = m[1] ? 'ol' : 'ul'; if (list !== t) { if (list) out.push(`</${list}>`); out.push(`<${t}>`); list = t; } out.push(`<li>${inline(m[2])}</li>`); continue; }
    if (list) { out.push(`</${list}>`); list = null; }
    if (!line.trim()) continue;
    const h = /^#{1,6}\s+(.*)$/.exec(line);
    out.push(h ? `<p><b>${inline(h[1])}</b></p>` : `<p>${inline(line)}</p>`);
  }
  if (code) out.push(`<pre class="ws-pre">${esc(code.join('\n'))}</pre>`);
  if (list) out.push(`</${list}>`);
  return out.join('');
}

/* ---- loading */
function wsStore(k, r) {
  const W = S.ws;
  if (k === 'packs') { W.packs = Array.isArray(r.packs) ? r.packs.filter((p) => p && typeof p === 'object' && wsKey(p)) : []; W.roots = Array.isArray(r.roots) ? r.roots : []; }
  else if (k === 'models') W.models = Array.isArray(r) ? r : Array.isArray(r.models) ? r.models : [];
  else if (k === 'variants') W.variants = Array.isArray(r.variants) ? r.variants : [];
  else if (k === 'tasks') W.tasks = Array.isArray(r.tasks) ? r.tasks : [];
  else if (k === 'teacher') {
    // a consent to send book pages was for the reader shown at the time: a fresh read of the teacher asks again
    W.teacher = r && typeof r === 'object' ? r : null; W.book.consentFor = null; W.book.refused = null;
  } else W[k] = r;
}
// GET /packs/{key} for each pack: its pack.json (licence, personal copies, its own reader and teacher), which the
// list's summaries don't carry. A pack whose details can't be read is shown as such, not guessed.
// Also GET /helpers?pack= for each pack (no network calls, so quick): its own helper and reader, and the order its
// book pages would be offered to readers. An engine without /helpers leaves hpack empty: the screen then works the
// order out from pack.json and /teacher as before. A passing failure (not a missing route, not a pack that's gone)
// keeps the pack's last good answer.
async function wsFetchMeta() {
  const W = S.ws, ps = W.packs || [], meta = {}, hpack = {};
  await Promise.all(ps.map(async (p) => {
    const k = wsKey(p);
    const hp = wsApi(`/helpers?pack=${wsEnc(k)}`).then((r) => { if (r && r.pack && typeof r.pack === 'object') hpack[k] = r.pack; },
      (e) => { if (!e.missing && e.status !== 404 && W.hpack[k]) hpack[k] = W.hpack[k]; });
    try { const d = await wsApi(`/packs/${wsEnc(k)}`); meta[k] = d && typeof d.meta === 'object' && d.meta ? d.meta : {}; }
    catch (e) { meta[k] = { _error: e.message }; }
    await hp;
  }));
  W.meta = meta; W.hpack = hpack;
}
async function wsFetch(k) {
  try { wsStore(k, await wsApi(WS_SRC[k])); delete S.ws.errs[k]; }
  catch (e) { S.ws.errs[k] = e.message; return false; }
  if (k === 'packs') await wsFetchMeta();
  return true;
}
async function wsLoad() {
  const W = S.ws; if (W.loading) return;
  W.loading = true; W.lora._loaded = false;
  wsFetchExtra('reports').then(() => wsPart('bench'));
  await Promise.all([...Object.keys(WS_SRC).map(wsFetch), wsHelpersFetch()]);
  W.loading = false; W.loaded = true; W._open = S.struct ? S.struct.name : null;
  if (W.packs) { for (const k of [...W.picked]) if (!W.packs.some((p) => wsKey(p) === k)) W.picked.delete(k); wsSavePick(); }
  const bad = Object.keys(W.errs);
  if (bad.length) toast(`Workshop: couldn’t load ${bad.map((k) => WS_SRC[k]).join(', ')}. ${W.errs[bad[0]]}`, true);
  if (W.model) { W.planBusy = true; wsSchedulePlan(); }
  if (S.view === 'workshop') go('workshop');
}
async function wsReload(...ks) { await Promise.all(ks.map(wsFetch)); wsRefresh(); }
function wsPart(name) {
  const el = $('#ws-' + name); if (!el || S.view !== 'workshop') return;
  const a = document.activeElement, id = a && el.contains(a) ? a.id : '';
  const sel = id && typeof a.selectionStart === 'number' ? [a.selectionStart, a.selectionEnd] : null;
  el.innerHTML = WS_HTML[name]();
  if (name === 'helpers') wsHpRestore();
  if (id) { const b = document.getElementById(id); if (b) { b.focus(); if (b.dataset.wsbig) wsCaretEnd(b); if (sel && b.setSelectionRange) { try { b.setSelectionRange(sel[0], sel[1]); } catch (_) { /* not a text field */ } } } }
}
function wsRefresh() { if (S.view !== 'workshop') return; WS_PARTS.forEach(wsPart); const b = $('#jobBanner'); if (b) { b.innerHTML = ''; paintJobs(); } }
// Called from runJob's poll: live progress on the buttons that started a job.
function wsTick() {
  for (const el of document.querySelectorAll('#main [data-wsjob]')) {
    const id = S.ws.running[el.dataset.wsjob], j = id && S.jobs[id];
    if (j) { el.disabled = true; el.innerHTML = `<span class="spin"></span> ${esc(el.dataset.busy || 'Working')} ${Math.round((j.progress || 0) * 100)}%${etaText(j) ? ` · ${etaText(j)}` : ''}`; }
  }
  // the build can take hours: what it is doing, the time left and Stop, next to its button
  const bj = $('#wsBuildJob'), b = S.jobs[S.ws.running.build]; if (!bj) return;
  const row = bj.querySelector('[data-job]');
  if (!b || !canStop(b)) bj.innerHTML = ''; else if (row && row.dataset.job === String(b.id)) paintRow(row, b); else bj.innerHTML = jobRow(b);
}
const wsBusy = (kind) => { const id = S.ws.running[kind]; return id === 'starting' || !!(id && S.jobs[id]); };
const wsBusyAny = (prefix) => Object.keys(S.ws.running).some((k) => k.startsWith(prefix) && wsBusy(k));
// Start a job, show its progress in the status bar (runJob) and on the button tagged data-wsjob=kind. A failure (the
// job couldn't start, couldn't be followed, or ended with an error such as a DRM refusal) is toasted by runJob and
// also kept on screen: onFail(err) may say where (it returns true when it has shown it), else it goes in the
// result box of step 2. Callers check wsBusy(kind) before starting anything, so a double click starts one job.
function wsJob(start, label, kind, onDone, onFail) {
  const W = S.ws;
  W.running[kind] = 'starting';
  const p = Promise.resolve(start).then((j) => { if (j && j.id != null) W.running[kind] = j.id; return j; });   // runJob registers it in S.jobs right after
  runJob(p, label, async (j) => { delete W.running[kind]; try { if (onDone) await onDone(j); } finally { wsRefresh(); } },
    async (e) => {
      delete W.running[kind];
      let shown = false;
      try { if (onFail) shown = await onFail(e); } catch (er) { console.error(er); }
      if (!shown && !e.stopped) W.last = { title: `${label} failed`, error: e.message };   // stopping it was your choice, not a failure
      wsRefresh();
    });
  wsRefresh();
}

/* ---- how a variant of the open file is made. Small models of three families get a whole new file; every other model,
   Qwen4 and GLM-5.3-Flash too, gets an adapter (variant.py's "local-lora"), which can take long enough to choose with
   the numbers. */
const WS_NEW_FILE = /^(qwen35|gemma3|granitemoe)$/, WS_TWO = /^(qwen4exp|glm5-next)$/;
const wsPlanModel = () => (S.ws.plan && S.ws.plan.model) || {};
const wsWays = () => (S.ws.plan && Array.isArray(S.ws.plan.methods) ? S.ws.plan.methods : []);
// without a plan yet (it needs a pack), the model list says it: Periscope trains the big models it can open
const wsOffersLocal = () => { const m = wsModelInfo(); return S.ws.plan ? wsWays().includes('local-lora') : !!(m && m.supported && (m.big || (m.arch && !WS_NEW_FILE.test(m.arch)))); };
// Why nothing can be made of the chosen file (it doesn't write text, say), once the engine has said so. Else ''.
function wsNoWay() {
  const pm = wsPlanModel(); if (Array.isArray(pm.methods) && !pm.methods.length) return (pm.supported || {}).reason || 'Periscope knows no way to make a variant of this file.';
  const e = /^There is no variant to make of .+?: ([^]+)$/.exec(S.ws.planErr || ''); return e ? e[1] : '';
}
const wsWay = () => S.ws.way || (S.ws.plan && S.ws.plan.method) || '';
function wsWayBody() {
  const W = S.ws, n = (k) => (W.big[k] == null ? {} : { [k]: W.big[k] }), judge = { ...n('questions'), ...n('godot_tasks') };
  return { ...(W.way ? { method: W.way } : {}), ...(W.big.steps ? { cfg: { steps: W.big.steps } } : {}), ...(Object.keys(judge).length ? { judge } : {}) };
}
// The plan's numbers (steps, questions, tasks): what is typed is kept while the plan is redrawn around it, and used when
// the field is left.
const wsCaretEnd = (b) => { const v = b.value; b.value = ''; b.value = v; };   // (a number field has no selection range to set)
function wsBigSet(el) {
  const W = S.ws, k = el.dataset.wsbig, n = Math.round(+el.value), v = el.value === '' || !isFinite(n) ? null : Math.min(+el.max, Math.max(+el.min, n));
  W.typed = null; if (W.big[k] === v && String(v ?? '') === el.value) return;
  W.big[k] = v; wsSchedulePlan();   // (a moment later: redrawing now would take away the button being pressed)
}
function wsWaysHtml() {
  const W = S.ws, P_ = W.plan, L = P_.local || {}, rec = P_.recommended || {}, way = wsWay(), ext = P_.model.external_lora || P_.external_lora || {}, size = P_.model.size;
  const when = (m) => ((rec.others || []).find((x) => x.method === m) || {}).when || '';
  const T = {
    'local-lora': [PT('Train a small adapter on this computer', 'local-lora'), `${L.seconds ? `<b>${spanText(L.seconds)}</b>${L.measured ? ', from this computer’s measured speed' : ' (an estimate)'}. ` : ''}${PT(`The packs are trained into a small file that llama.cpp loads next to the model${L.disk && L.disk.adapter ? ` (at most ${wsSize(L.disk.adapter)})` : ''}. Your ${size ? wsGB(size) + ' ' : ''}model file is used as it is, and nothing leaves this computer.`, `LoRA fitted through the streamed base → llama-server --lora${L.disk && L.disk.adapter ? `, ≤ ${wsSize(L.disk.adapter)}` : ''}.`)}`],
    retrieval: [PT('Look it up while it answers', 'retrieval'), esc(when('retrieval') || PT('Ready right away: the packs’ facts that match a question are put in front of the model. Nothing is trained.', 'matching pack facts injected per request.'))],
    'external-lora': [PT('Train an adapter on another machine', 'external-lora'), esc(when('external-lora') || (ext.train_where ? `Trained ${ext.train_where}.` : ''))],
  };
  return `<div class="ws-ways" role="radiogroup" aria-label="How to make it">${wsWays().filter((m) => T[m]).map((m) => `<label class="opt ${way === m ? 'on' : ''}"><input type="radio" name="wsWay" value="${m}" ${way === m ? 'checked' : ''}><div><b>${T[m][0]}${rec.method === m ? ' <span class="badge ok">recommended here</span>' : ''}</b><p>${T[m][1]}</p></div></label>`).join('')}
    ${rec.why ? `<p class="ws-recwhy"><b>Why:</b> ${esc(rec.why)}</p>` : ''}</div>`;
}

/* ---- the plan */
function wsSchedulePlan() { clearTimeout(S.ws._planT); S.ws._planT = setTimeout(wsPlan, 250); }
async function wsPlan() {
  const W = S.ws; if (!W.model) return;
  const body = { model_path: W.model.path, packs: [...W.picked], ...wsWayBody() }, sig = JSON.stringify(body);
  W.planFor = sig; W.planBusy = true; W.planErr = null; W.explain = null; W.explainBusy = false; W.explainTok = null;   // an answer for the old plan is dropped
  ['model', 'plan', 'build'].forEach(wsPart);
  try { const p = await wsApi('/variants/plan', body); if (W.planFor !== sig) return; W.plan = p; W._planErrShown = null; }
  catch (e) {
    if (W.planFor !== sig) return;
    W.plan = null; W.planErr = e.message;
    if (!W.picked.size && /^Name the packs/.test(e.message)) { W.planErr = null; W.planBusy = false; ['model', 'plan', 'build'].forEach(wsPart); return; }   // nothing is wrong: step 2 comes first
    // shown in the plan panel too; no second toast when the load toast already said the engine lacks these routes
    const said = /doesn’t offer/.test(e.message) && Object.values(W.errs).some((m) => /doesn’t offer/.test(m));
    if (W._planErrShown !== e.message && !said) toast(`Couldn’t make a plan: ${e.message}`, true);
    W._planErrShown = e.message;
  }
  W.planBusy = false;
  ['model', 'plan', 'build'].forEach(wsPart);
}
function wsSetModel(path, name) {
  path = String(path || '').trim(); if (!path) return;
  const W = S.ws;
  W.model = { path, name: name || wsBase(path) };
  localStorage.setItem('periscope.ws.model', JSON.stringify(W.model));
  W.plan = null; W.explain = null; W.explainBusy = false; W.explainTok = null; W.planErr = null; W.planBusy = true;   // the plan is asked for right away
  W.way = null; W.big = { steps: null, questions: null, godot_tasks: null };
  if (!W.nameTouched) W.name = '';
  // what was typed for the last model's LoRA recipe belongs to that model
  Object.assign(W.lora, { model: 'auto', baseGguf: '', baseHf: '', route: 'auto', made: null });
  wsRefresh(); wsSchedulePlan();
}
// A name Ollama accepts: letters, digits, '.', '_' and '-', starting with a letter or digit. A model file whose name
// has none of those (e.g. Cyrillic) starts from "my-model".
function wsDefaultName() {
  const W = S.ws, m = (W.model && wsSlug(W.model.name)) || 'my-model', k = [...W.picked][0];
  const pk = k ? wsSlug(wsPackName(k)).replace(/-?\(?official-docs\)?$/, '').replace(/-+$/, '') : '';
  return ((m + (pk ? '-' + pk : '')).replace(/^[-._]+/, '').slice(0, 64).replace(/[-._]+$/, '')) || 'my-model';
}
const wsName = () => (S.ws.nameTouched && S.ws.name.trim()) || wsDefaultName();
const wsMissing = () => (S.ws.plan && Array.isArray(S.ws.plan.missing) ? S.ws.plan.missing : []);
function wsMissingText(x) { if (x == null) return ''; if (typeof x !== 'object') return String(x); return [x.what || x.name || x.id || '', x.fix || x.how || x.why || x.reason || ''].filter(Boolean).join(' — ') || JSON.stringify(x); }

/* ---- generic job results (verify, loop, book import, seed). Counts become figures; an error, the warnings and the
   privacy notes (where book pages went) are shown first and in full; every list item is there (the first few open,
   the rest behind "Show the other N"). The one cut, for very long lists, says how many items weren't drawn. */
const WS_SHOW = 8, WS_DRAW = 300;
function wsNum(k, v) { if (typeof v === 'boolean') return v ? 'yes' : 'no'; if (/acc|rate|share|frac|ratio/.test(k) && v >= 0 && v <= 1) return wsPct(v); return Number.isInteger(v) ? fmt(v) : (+v).toFixed(3); }
// A long machine value (JSON) shortened for the eye, saying how much is hidden; the whole value is in the tooltip.
function wsLong(s, n = 300) {
  s = String(s);
  return s.length <= n ? esc(s) : `<span title="${esc(s)}">${esc(s.slice(0, n))}<span class="dim"> … (+${fmt(s.length - n)} more characters: hover to read them)</span></span>`;
}
function wsItemHtml(x) {
  if (x == null) return '';
  if (typeof x !== 'object') return esc(x);
  const head = x.title || x.name || x.demo || x.task || x.id || x.path || x.file || x.text || x.what || (x.page != null ? `page ${x.page}` : ''), why = x.error || x.reason || x.why || x.message || x.msg || '';
  return [head, why].filter(Boolean).map(esc).join(': ') || wsLong(JSON.stringify(x));
}
function wsObjHtml(v) {
  return Object.entries(v).filter(([, x]) => x != null && x !== '').map(([a, x]) => `${esc(a.replace(/_/g, ' '))}: ${typeof x === 'object' ? wsLong(JSON.stringify(x)) : typeof x === 'number' || typeof x === 'boolean' ? esc(wsNum(a, x)) : esc(x)}`).join(' · ');
}
// import_book's "privacy": {reader: reader_privacy(...), teacher: ...} -> one line per role.
function wsPrivacyLines(pv) {
  return Object.entries(pv).filter(([, x]) => x && typeof x === 'object').map(([role, x]) => `${esc(role)}: ${x.model ? `<span class="mono">${esc(x.model)}</span> at ` : ''}${esc(x.host || x.url || '?')} · ${x.local ? 'on your own machines' : '<b>hosted</b> (you allowed it)'}`).join('<br>');
}
// Every warning in a result: its "warnings" list plus the privacy notes not already among them.
function wsWarnings(r) {
  const out = [], add = (x) => { const t = typeof x === 'string' ? x : x && typeof x === 'object' ? x.warning || x.message || x.text : null; if (t && !out.some((o) => o.includes(String(t)))) out.push(String(t)); };
  [].concat(r.warnings || [], r.warning || []).forEach(add);
  if (r.privacy && typeof r.privacy === 'object') Object.values(r.privacy).forEach((x) => x && typeof x === 'object' && x.warning && add(x.warning));
  return out;
}
function wsListHtml(label, v) {
  const drawn = v.slice(0, WS_DRAW).map((x) => `<li>${wsItemHtml(x)}</li>`), more = drawn.length - WS_SHOW;
  return `<div class="sub-h">${esc(label)} · ${fmt(v.length)}</div>${v.length ? `<ul class="ws-list">${drawn.slice(0, WS_SHOW).join('')}</ul>${more > 0 ? `<details class="ws-more"><summary>Show the other ${fmt(more)}</summary><ul class="ws-list">${drawn.slice(WS_SHOW).join('')}</ul></details>` : ''}${v.length > WS_DRAW ? `<div class="dim ws-note">${fmt(v.length - WS_DRAW)} more not drawn here (the screen shows the first ${fmt(WS_DRAW)}); the engine kept all ${fmt(v.length)}.</div>` : ''}` : ''}`;
}
function wsResultHtml(r) {
  if (r == null) return '<div class="dim">Done.</div>';
  if (Array.isArray(r)) return wsListHtml('items', r);
  if (typeof r !== 'object') return `<div class="ws-text">${esc(r)}</div>`;
  const nums = [], strs = [], lists = [], lab = (k) => k.replace(/_/g, ' '), warns = wsWarnings(r);
  for (const [k, v] of Object.entries(r)) {
    if (k === 'warnings' || k === 'warning' || k === 'error' || v == null || v === '') continue;
    if (typeof v === 'number' || typeof v === 'boolean') nums.push([k, wsNum(k, v)]);
    else if (typeof v === 'string') strs.push([k, esc(v)]);
    else if (Array.isArray(v)) lists.push([k, v]);
    else if (typeof v === 'object') {
      const e = Object.entries(v);
      if (k === 'privacy') { const t = wsPrivacyLines(v); if (t) strs.push([k, t]); }
      else if (e.length && e.every(([, x]) => typeof x === 'number')) nums.push([k, e.map(([a, b]) => `${a} ${wsNum(a, b)}`).join(' · ')]);
      else if (e.length) strs.push([k, wsObjHtml(v)]);
    }
  }
  const line = typeof r.summary_line === 'string' ? r.summary_line : '';
  if (line) strs.splice(strs.findIndex(([k]) => k === 'summary_line'), 1);
  return `${typeof r.error === 'string' && r.error ? `<div class="ws-err">${esc(r.error)}</div>` : ''}
    ${line ? `<p class="ws-summary">${esc(line)}</p>` : ''}
    ${warns.length ? `<div class="ws-warn"><b>${warns.length === 1 ? 'Warning' : `${warns.length} warnings`}</b><ul>${warns.map((w) => `<li>${esc(w)}</li>`).join('')}</ul></div>` : ''}
    ${nums.length ? `<div class="kpis ws-kpis">${nums.map(([k, v]) => `<div class="kpi"><b>${esc(v)}</b><span>${esc(lab(k))}</span></div>`).join('')}</div>` : ''}
    ${strs.length ? `<dl class="kv ws-kv">${strs.map(([k, h]) => `<dt>${esc(lab(k))}</dt><dd>${h}</dd>`).join('')}</dl>` : ''}
    ${lists.map(([k, v]) => wsListHtml(lab(k), v)).join('')}`;
}

/* ---- the helper models: Periscope's helper ("teacher") and the reader of pages */
// The HELPER writes test questions, explains plans, judges answers Godot can't, and proposes facts from PDFs and books
// (for books, when it runs on your machines: jobs.default_book_teacher); the READER reads book pages (EPUB, PDF, photos
// of pages: jobs.default_book_reader) and proposes their facts only when no local helper may, and it is the Strands
// screen's PDF reader
// (settings.json "reader"). Neither is the model being edited (step 1). GET /helpers says which each is and where it
// runs (P: {where, local, host, warning, via}); POST /teacher, /reader and /packs/{key}/helpers change them; POST
// /helpers/models lists a server's models and saves nothing.
// An API key typed in the form lives in wsHpTyped only while the form is open: never in S.ws, never written into the
// page's HTML (the field's value is set from script after a redraw), sent with Save (or List models) and then
// dropped. Only the masked copy the engine sends back is ever shown.
let wsHpTyped = '';
const wsHpRestore = () => { const k = document.getElementById('wsHpKey'); if (k && wsHpTyped) k.value = wsHpTyped; };
const wsHpScrub = (s) => { let t = String(s ?? ''); if (wsHpTyped.trim()) t = t.split(wsHpTyped.trim()).join('••••'); return t; };
const wsHpFocus = (id) => { if (S.view !== 'workshop') return; const el = document.getElementById(id); if (el && !el.disabled) el.focus(); };
const wsSameUrl = (a, b) => String(a || '').replace(/\/+$/, '') === String(b || '').replace(/\/+$/, '');
const wsVisionUrl = () => (S.ws.helpers && S.ws.helpers.vision_url) || (S.ws.teacher && S.ws.teacher.default_url) || 'http://127.0.0.1:8337/v1';
// jobs.is_vision_url: Vision's local API server (this computer, port 8337); wsVisionPort: any host on Vision's port
function wsIsVision(url) { if (wsSameUrl(url, wsVisionUrl())) return true; const sp = wsUrlSplit(url); return !sp.error && ['127.0.0.1', 'localhost', '::1'].includes(sp.hostname) && sp.port === WS_VISION_PORT; }
const wsVisionPort = (url) => { const sp = wsUrlSplit(url); return !sp.error && sp.port === WS_VISION_PORT; };
// Only a missing route means an older engine (the panel then says so, once, without an error). Any other failure
// passes: the last good answer stays on screen, with a line saying it couldn't be read again and a Try again button.
async function wsHelpersFetch() {
  const W = S.ws;
  try {
    const r = await wsApi('/helpers');
    if (!r || typeof r !== 'object' || !r.teacher || !r.reader) throw new Error('Periscope’s engine sent an answer about its helpers that this screen can’t read.');
    W.helpers = r; W.hpErr = null; W.hpOld = false; W.book.consentFor = null; W.book.refused = null;   // the readers may have changed: ask again
  } catch (e) {
    W.hpErr = String(e.message).replace(/^\/helpers: (\d+)/, 'the engine answered HTTP $1');   // no route path on screen
    W.hpOld = !!e.missing;
    if (e.missing) W.helpers = null;
  }
}
// The engine's P when it sent one, else the same answer from this screen's port of reader_privacy.
function wsHpP(rd) {
  if (rd && rd.privacy && typeof rd.privacy === 'object' && rd.privacy.where) return rd.privacy;
  const pv = wsReaderPrivacy(rd || null);
  return { where: !pv.local ? 'hosted' : pv.vision ? 'vision' : pv.here ? 'this computer' : 'your network', local: pv.local, host: pv.host, warning: pv.warning };
}
// What Vision's last listing (W.hp.routes) said of a route: {id, name, main, private}, or null. books.vision_route
// matches the route's id or name; a model left empty is Vision's main model.
function wsHpRoute(url, model) {
  const rs = S.ws.hp.routes, m = String(model || '').trim().toLowerCase();
  if (!url || !Array.isArray(rs) || !wsIsVision(url)) return null;
  return rs.find((x) => (m && m !== 'default' ? String(x.id).toLowerCase() === m || String(x.name || '').toLowerCase() === m : x.main === true)) || null;
}
// P, with Vision's own word on a route: one its list calls hosted is shown as hosted, through Vision (the engine asks
// Vision too, and won't send it book pages or questions without your OK).
function wsHpPv(rd) {
  const P = wsHpP(rd);
  if (P.where !== 'vision') return P;
  const r = wsHpRoute(rd && rd.base_url, rd && rd.model);
  return r && r.private === false ? { ...P, where: 'hosted', local: false, via: 'vision', route: r } : P;
}
// A local gateway that forwards to a provider (Vision with a hosted route, a proxy on this computer) is "hosted,
// through Vision", never "hosted at 127.0.0.1".
const wsHpVia = (url) => (wsIsVision(url) || wsVisionPort(url) ? 'Vision' : wsHost(url));
// P.via (the engine's): "vision" or "gateway" for a hosted model behind a server on your machines.
const wsHpGate = (P, url) => (P.via === 'vision' ? 'Vision' : P.via === 'gateway' ? wsHost(url) : url && wsIsLocalUrl(url) ? wsHpVia(url) : '');
function wsHpWhere(rd) {
  const P = wsHpPv(rd), url = (rd && rd.base_url) || '', gate = wsHpGate(P, url);
  if (P.where === 'this computer') return 'on this computer';
  if (P.where === 'your network') return 'on your own network';
  if (P.where === 'vision') return 'a Vision route';
  return gate ? `hosted, through ${gate}` : `hosted at ${P.host || wsHost(url)}`;
}
// The pack line's shorter word: that line already says "at <host>" or "through Vision".
function wsHpWhereShort(rd) {
  const w = wsHpPv(rd).where;
  return w === 'this computer' ? 'on this computer' : w === 'your network' ? 'on your own network' : w === 'vision' ? 'a Vision route' : 'hosted';
}
// "Runs on this computer" names the server, without claiming nothing leaves it: a server on this computer may itself
// pass requests on (the engine calls a gateway with a hosted model's name hosted, but can't know every name).
function wsHpPrivHtml(rd) {
  const P = wsHpPv(rd), url = (rd && rd.base_url) || '';
  if (P.where === 'this computer') return `<div class="ws-priv">Runs on this computer (<span class="mono">${esc(wsHost(url))}</span>).</div>`;
  if (P.where === 'your network') return `<div class="ws-priv">Runs on your own network (<span class="mono">${esc(wsHost(url))}</span>).</div>`;
  if (P.where === 'vision') return '<div class="ws-priv vision">A Vision route: book pages go there only if Vision says the route is private.</div>';
  const gate = wsHpGate(P, url), name = (rd && rd.model) || (P.route ? P.route.id : '');
  const who = gate ? `A hosted model${name ? ` (${esc(name)})` : ''} through ${esc(gate)}${P.route ? ' (Vision lists it as hosted)' : ''}` : `Hosted at ${esc(P.host || wsHost(url))}`;
  return `<div class="ws-priv hosted">${who}: packs made from your books won’t send it pages or questions unless you allow it.</div>`;
}
const wsHpName = (rd) => (rd && rd.model ? rd.model : rd && rd.base_url && !wsIsVision(rd.base_url) ? 'the server’s default model' : 'Vision’s main model');
function wsHpSumHtml(role) {
  const H = S.ws.helpers, rd = role === 'teacher' ? H.teacher : H.reader;
  if (role === 'reader' && !rd.saved) return '<b>uses the helper</b>';
  return `<b class="${rd.model ? 'mono' : ''}">${esc(wsHpName(rd))}</b> · <span class="ws-hp-where">${esc(wsHpWhere(rd))}</span>`;
}
// The packs the panel speaks for: the pack a book is being added to, then the ticked ones.
function wsHpPacks() {
  const W = S.ws, out = (W.packs || []).map(wsKey).filter((k) => W.picked.has(k));
  if (W.form === 'book') { const b = wsBookTarget(); if (b !== '__new') return [b, ...out.filter((k) => k !== b)]; }
  return out;
}
function wsHpPack() { const ps = wsHpPacks(), sel = S.ws.hp.pack; return ps.includes(sel) ? sel : ps[0] || ''; }
// What a pack names itself in pack.json: from GET /helpers?pack=, else from its meta.
function wsHpOwn(k) {
  const hp = S.ws.hpack[k], m = S.ws.meta[k] || {}, src = hp || m;
  const pick = (x) => (x && typeof x === 'object' && (x.base_url || x.model) ? x : null);
  return { teacher: pick(src.teacher), reader: pick(src.reader) };
}
// A pack's teacher may name only a model (on Periscope's helper's server): "effective" is what it resolves to.
const wsHpShown = (x) => (x && x.effective && typeof x.effective === 'object' && x.effective.base_url ? { ...x, base_url: x.effective.base_url, model: x.effective.model || '' } : x);
function wsHpPackLines() {
  const busy = S.ws.hp.busy;
  return wsHpPacks().map((k) => {
    const o = wsHpOwn(k);
    return ['teacher', 'reader'].filter((r) => o[r]).map((r) => {
      const x = wsHpShown(o[r]), P = x.base_url ? wsHpPv(x) : null;
      const at = !x.base_url ? (r === 'teacher' ? 'on your helper’s server' : 'with no server address, so books skip it') : wsIsVision(x.base_url) ? 'through Vision' : `at ${esc(wsHost(x.base_url))}`;
      const where = P ? ` · <span class="ws-hp-where${P.local ? '' : ' hosted'}">${esc(wsHpWhereShort(x))}</span>` : '';
      return `<div class="ws-hp-pack"><span>This pack (${esc(wsPackName(k))}) uses its own ${r === 'teacher' ? 'helper' : 'reader'}: <b class="${x.model ? 'mono' : ''}">${esc(wsHpName(x))}</b> ${at}${where}</span>
        <button class="btn sm" data-ws="hpPackClear" data-pack="${esc(k)}" data-for="${r}" ${busy ? 'disabled' : ''}>${busy === `clear:${k}:${r}` ? '<span class="spin"></span> ' : ''}Use Periscope’s for this pack</button></div>`;
    }).join('');
  }).join('');
}
// The URL the form points at, its saved counterpart, and the listing for that URL. F.lists keeps one listing per URL
// asked and F.asking the URLs a listing is on its way for, so a slow answer is shown for its own URL only.
const wsHpFormUrl = (F) => (F.src === 'vision' ? wsVisionUrl() : F.url.trim());
const wsHpUrlKey = (u) => String(u || '').trim().replace(/\/+$/, '');
function wsHpSaved(role) { const H = S.ws.helpers; return !H ? null : role === 'teacher' ? H.teacher : H.reader.saved ? H.reader : null; }
const wsHpList = (F) => F.lists[wsHpUrlKey(wsHpFormUrl(F))] || null;
const wsHpListing = (F) => !!F.asking[wsHpUrlKey(wsHpFormUrl(F))];
// POST /helpers/models. Like wsApi, except that its answer carries "error" (why the server didn't list its models)
// in a successful reply: {base_url, reachable, error, models}.
async function wsHpAsk(body) {
  let r, j = null;
  try { r = await fetch(API + '/helpers/models', { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }); }
  catch (_) { throw new Error('Periscope’s engine isn’t answering. Is it still running?'); }
  try { j = await r.json(); } catch (_) { /* not JSON: handled below */ }
  if (r.ok && j && typeof j === 'object' && 'reachable' in j) return j;
  if (r.status === 404 && !(j && j.error)) throw new Error('This Periscope engine can’t list a server’s models yet. Update the engine, then try again.');
  const d = j && (j.error || j.detail);
  throw new Error(typeof d === 'string' ? d : `Periscope’s engine couldn’t list the models (HTTP ${r.status} ${r.statusText}).`);
}
// The engine words "nothing answered" in full (jobs.list_models); a bare reason ("connection refused") is put in a
// sentence here.
function wsHpUnreachable(url, why) {
  const w = String(why || '').trim();
  if (/[.?!)]$/.test(w) && w.includes(' ')) return w;
  if (wsIsVision(url)) return `Vision isn’t answering at ${wsHost(url)}: is it running with the Local API server on?${w ? ` (${w})` : ''}`;
  return `Nothing answered at ${wsHost(url)}${w ? ` (${w})` : ''}. Is the server running, and is the URL right (it usually ends in /v1)?`;
}
function wsHpListHtml(F) {
  const url = wsHpFormUrl(F), L = wsHpList(F);
  if (wsHpListing(F)) return `<span class="dim"><span class="spin"></span> ${F.src === 'vision' ? 'Asking Vision for its routes…' : `Asking ${esc(wsHost(url))} for its models…`}</span>`;
  if (!L) return '';
  if (L.err) return `<div class="ws-err">${esc(L.err)}</div>`;
  if (!L.reachable) return `<div class="ws-err">${esc(wsHpUnreachable(url, L.error))}</div>`;
  if (L.error) return `<div class="ws-err">${esc(L.error)}</div>`;
  const n = (L.models || []).length;
  return `<span class="ws-hp-ok">${F.src === 'vision' ? `Vision answers: ${n} route${n === 1 ? '' : 's'}` : `${esc(wsHost(url))} answers: ${n} model${n === 1 ? '' : 's'}${n ? ' (suggested in the Model box)' : ''}`}</span>`;
}
// What the form would run once saved. A pack's own helper is layered over Periscope's (jobs.resolve_teacher): on the
// same server, a model left empty is the model Periscope's helper names there. `clash` is set when the person chose
// the server's default ("Vision's main model") for a pack but would get Periscope's helper's model instead: the form
// says so and won't save it (pick the route by name).
function wsHpTarget(F) {
  const url = wsHpFormUrl(F), model = F.src === 'vision' ? F.route : F.model.trim(), pk = F.only ? wsHpPack() : '';
  const base = S.ws.helpers && S.ws.helpers.teacher;
  if (pk && F.role === 'teacher' && !model && base && base.model && wsSameUrl(base.base_url, url)) return { base_url: url, model: base.model, clash: base.model };
  return { base_url: url, model };
}
function wsHpClashText(F, T) {
  if (F.src !== 'vision') return `Periscope’s helper uses ${T.clash} on this server, so with no model named this pack would use ${T.clash} too. Name the model.`;
  const main = wsHpRoute(T.base_url, '');
  return `Periscope’s helper uses the Vision route ${T.clash}, so this pack would use ${T.clash} too, not Vision’s main model. Pick the route by name${main ? ` (Vision’s main model is ${main.id} now)` : ''}.`;
}
// Where what the form holds would run, before it is saved (this screen's port of reader_privacy, with what Vision's
// list says of a route), or why it can't be saved as it is.
function wsHpPreviewHtml(F) {
  const T = wsHpTarget(F), pk = F.only ? wsHpPack() : '';
  if (!T.base_url || !/^https?:\/\//i.test(T.base_url)) return '';
  if (T.clash) return `<div class="ws-err">${esc(wsHpClashText(F, T))}</div>`;
  const now = pk ? wsHpOwn(pk)[F.role] : wsHpSaved(F.role);   // the card above already says where the saved one runs
  if (now && wsSameUrl(now.base_url, T.base_url) && String(now.model || '') === T.model) return '';
  return `<div class="ws-hp-sub">If you save this, it runs:</div>
    ${wsHpPrivHtml(T)}`;
}
// A pack's key variable that is the one saved for another server, with the pack's own helper of that role or with
// Periscope's (jobs._carried_key_env: the engine refuses it, since that key is for that server): why, or ''.
function wsHpCarried(F, pk, url, env) {
  if (!pk || !env || !/^https?:\/\//i.test(url)) return '';
  const what = F.role === 'teacher' ? 'helper' : 'reader', H = S.ws.helpers, own = wsHpOwn(pk)[F.role];
  const peri = !H ? null : F.role === 'teacher' ? H.teacher : H.reader.saved ? H.reader : null;
  for (const [whose, sv] of [[`this pack’s ${what}`, own], [`Periscope’s ${what}`, peri]]) {
    if (sv && String(sv.api_key_env || '').trim() === env && sv.base_url && !wsSameUrl(sv.base_url, url)) {
      return `The key variable ${env} is the one saved for ${whose} at ${wsHost(sv.base_url)}, so Periscope won’t send its key to this server. Name the variable that holds this server’s key, or leave it empty.`;
    }
  }
  return '';
}
// What happens to a saved key. On the same server: it is kept (and may be forgotten). On another server, or a Vision
// route: the engine forgets the key and the key variable saved for the old one (jobs._patched); a variable is kept
// only when a different one comes with the save, since the same name is the form still holding what it was filled
// with. The form says so before Save. For a pack: a key variable saved for another server, which the engine refuses.
function wsHpKeyNoteHtml(F) {
  const sv = wsHpSaved(F.role), url = wsHpFormUrl(F), env = F.src === 'other' ? F.keyEnv.trim() : '', pk = F.only ? wsHpPack() : '';
  if (pk) { const c = wsHpCarried(F, pk, url, env); return c ? `<div class="ws-err">${esc(c)}</div>` : ''; }
  if (!sv || !(sv.api_key || sv.api_key_env)) return '';
  if (wsSameUrl(sv.base_url, url)) return F.src === 'other' && sv.api_key ? `<label class="muted"><input type="checkbox" id="wsHpForget" ${F.forget ? 'checked' : ''}> Forget the saved key <span class="mono">${esc(sv.api_key)}</span></label>` : '';
  if (!/^https?:\/\//i.test(url)) return '';
  const lose = !!sv.api_key_env && (!env || env === sv.api_key_env);
  const what = [sv.api_key ? `the key <span class="mono">${esc(sv.api_key)}</span>` : '', lose ? `the key variable <span class="mono">${esc(sv.api_key_env)}</span>` : ''].filter(Boolean).join(' and ');
  const again = lose && env ? ` To use ${esc(env)} with this server too, give it again after saving.` : '';
  return what ? `<div class="ws-rules ws-hp-forgets">Saving this forgets ${what} saved for ${esc(wsHost(sv.base_url))}: a key is only ever sent to the server it was saved for.${again}</div>` : '';
}
// A key variable's name is checked when it is used (List, Save) or left (focusout), never while drawing, so
// a redraw doesn't wipe a half-typed name. One that isn't a name is cleared at once, from the field and the state:
// it may be a pasted key. Returns true when it was refused (F.keyEnvWhy says why). F.envHold: the next List or Save
// stops to say so (a click on Save is what made the field lose focus), rather than going ahead without a variable.
// Nothing is added to the page here: a line appearing above the buttons as the mouse goes down on Save would move
// Save from under it. The field's placeholder says it was cleared; List or Save then explains, and the form shows why.
function wsHpEnvRefused(F) {
  const v = F.keyEnv.trim();
  if (!wsBadKeyEnv(v)) return false;
  F.envHold = true;
  const nameLike = v.length <= 48 && /^[A-Za-z_][A-Za-z0-9_.-]*$/.test(v) && !/^(sk|pk|rk|hf|gsk|xai|fw|tgp|nvapi|ak)[-_]/i.test(v);
  F.keyEnvWhy = nameLike ? 'A variable’s name uses only letters, digits and _ (like MOONSHOT_API_KEY). What was typed there was cleared.'
    : `${WS_KEY_ENV_WHY}. What was typed there was cleared, so it never shows on screen: ${F.only && wsHpPack() ? 'a pack can’t keep a key.' : 'a key goes in the Key box.'}`;
  F.keyEnv = '';
  const el = document.getElementById('wsHpKeyEnv'); if (el) { el.value = ''; el.placeholder = 'cleared: that wasn’t a variable’s name'; }
  return true;
}
// The form's fields from a helper's settings (Periscope's, or a pack's own): a Vision route, or another server's URL,
// model and key variable. The other source's fields are left as they were.
function wsHpFill(F, cur) {
  const vis = !!cur && wsIsVision(cur.base_url);
  if (vis) Object.assign(F, { src: 'vision', route: cur.model || '' });
  else Object.assign(F, { src: 'other', url: (cur && cur.base_url) || '', model: (cur && cur.model) || '', keyEnv: (cur && cur.api_key_env) || '' });
  F.keyEnvWhy = ''; F.envHold = false; F.forget = false;
}
const wsHpStart = (role) => { const H = S.ws.helpers; return H ? (role === 'teacher' ? H.teacher : H.reader) : null; };
// "Only for this pack" ticked, or another pack chosen while it is: the form shows that pack's own helper (or reader)
// when it has one. Unticked, a form that showed a pack's goes back to Periscope's own.
function wsHpScope(F) {
  const pk = F.only ? wsHpPack() : '', own = pk ? wsHpOwn(pk)[F.role] : null;
  if (own) { wsHpFill(F, own); F.from = `pack:${pk}`; }
  else if (F.from) { wsHpFill(F, wsHpStart(F.role)); F.from = ''; }
}
function wsHpFormHtml() {
  const W = S.ws, F = W.hp.form, role = F.role, name = role === 'teacher' ? 'helper' : 'reader';
  const ps = wsHpPacks(), pk = wsHpPack();
  if (F.only && !pk) { F.only = false; if (F.from) { wsHpFill(F, wsHpStart(role)); F.from = ''; } }   // no pack in focus any more
  const sv = wsHpSaved(role), L = wsHpList(F), listing = wsHpListing(F), only = F.only, held = F.saving || !!W.hp.busy;
  const models = L && Array.isArray(L.models) ? [...new Set(L.models.filter((x) => x && typeof x === 'string'))] : [];
  // Vision's list says which route is its main model and which are private (on your hardware) or hosted
  const rinfo = new Map((L && Array.isArray(L.routes) ? L.routes : []).filter((x) => x && typeof x.id === 'string').map((x) => [x.id, x]));
  const main = [...rinfo.values()].find((x) => x.main === true);
  const rlabel = (id) => { const x = rinfo.get(id); return `${id}${x && x.name && x.name !== id ? ` (${x.name})` : ''}${x && x.private === true ? ' · private' : x && x.private === false ? ' · hosted' : ''}`; };
  const routes = models.filter((x) => x !== F.route);
  const src = (v, label) => `<label for="wsHpSrc-${v}"><input type="radio" name="wsHpSrc" id="wsHpSrc-${v}" value="${v}" ${F.src === v ? 'checked' : ''}> ${label}</label>`;
  const keyNote = `<div id="wsHpKeyNote">${wsHpKeyNoteHtml(F)}</div>`;
  const body = F.src === 'vision'
    ? `<div class="grid"><label class="muted" for="wsHpRoute">Route</label><select id="wsHpRoute"><option value="" ${F.route ? '' : 'selected'}>Vision’s main model${main ? ` (${esc(main.id)})` : ''}</option>${F.route ? `<option value="${esc(F.route)}" selected>${esc(rlabel(F.route))}</option>` : ''}${routes.map((x) => `<option value="${esc(x)}">${esc(rlabel(x))}</option>`).join('')}</select></div>
      <div class="ws-rules">Vision’s Local API server (<span class="mono">${esc(wsHost(wsVisionUrl()))}</span>) lists every route you set up in Vision, cloud ones too. Turn it on in Vision ▸ Settings ▸ General ▸ Local API server.</div>
      ${keyNote}`
    : `<div class="grid">
        <label class="muted" for="wsHpUrl">Server URL</label><input class="inp mono" id="wsHpUrl" value="${esc(F.url)}" placeholder="http://spark.local:8000/v1" spellcheck="false">
        <label class="muted" for="wsHpModel">Model</label><span><input class="inp mono" id="wsHpModel" list="wsHpModels" value="${esc(F.model)}" placeholder="the model’s name on that server" spellcheck="false"><datalist id="wsHpModels">${models.map((x) => `<option value="${esc(x)}"></option>`).join('')}</datalist></span>
        <label class="muted" for="wsHpKeyEnv">Key’s variable name</label><input class="inp mono" id="wsHpKeyEnv" value="${esc(F.keyEnv)}" placeholder="e.g. MOONSHOT_API_KEY" title="The name of an environment variable that holds the key, not the key itself" spellcheck="false" autocomplete="off">
        ${only ? '' : `<label class="muted" for="wsHpKey">Key</label><input class="inp mono" id="wsHpKey" type="password" autocomplete="off" spellcheck="false" placeholder="${sv && sv.api_key && wsSameUrl(sv.base_url, F.url.trim()) ? `saved: ${esc(sv.api_key)} (type to replace it)` : 'optional'}">`}
      </div>
      <div id="wsHpEnvWhy">${F.keyEnvWhy ? `<div class="ws-err">${esc(F.keyEnvWhy)}</div>` : ''}</div>
      <div class="ws-rules">${only ? 'Keys aren’t saved in a pack: its settings go with it when you export or back it up. Give the name of the environment variable that holds the key, or set the key in Periscope’s own helper (untick “Only for this pack”).'
        : 'Safer: give the name of an environment variable that holds the key; Periscope then never stores the key itself. A key typed here is saved in Periscope’s settings on this computer, and is only ever sent to this server.'}</div>
      ${keyNote}`;
  const scope = !ps.length ? '' : `<div class="ws-row"><label class="muted" for="wsHpOnly"><input type="checkbox" id="wsHpOnly" ${only ? 'checked' : ''}> Only for this pack${ps.length === 1 ? ` (${esc(wsPackName(pk))})` : ''}</label>${ps.length > 1 ? `<select id="wsHpPackSel" aria-label="The pack">${ps.map((k) => `<option value="${esc(k)}" ${k === pk ? 'selected' : ''}>${esc(wsPackName(k))}</option>`).join('')}</select>` : ''}</div>`;
  const clear = role === 'reader' && !only && sv ? `<button class="btn" data-ws="hpUseHelper">${W.hp.busy === 'useHelper' ? '<span class="spin"></span> ' : ''}Use the helper to read pages</button>` : '';
  // while a save is on its way nothing in the form can change (a fieldset disables every field and button in it)
  return `<div class="ws-hp-form" data-role="${role}"><h4>Change the ${name}</h4>
    <fieldset class="ws-hp-fs" ${held ? 'disabled' : ''}>
    <fieldset class="ws-row ws-hp-src"><legend class="muted">Source</legend>${src('vision', 'A Vision route')}${src('other', 'Another server')}</fieldset>
    ${body}
    <div class="ws-hp-listrow"><button class="btn sm" data-ws="hpList" ${listing ? 'disabled' : ''}>${F.src === 'vision' ? 'Ask Vision again' : 'Test and list models'}</button><div id="wsHpListOut" role="status">${wsHpListHtml(F)}</div></div>
    ${scope}
    <div id="wsHpPriv">${wsHpPreviewHtml(F)}</div>
    <div class="ws-row"><button class="btn primary" data-ws="hpSave" id="wsHpSave">${F.saving ? '<span class="spin"></span> Saving…' : only ? `Save for ${esc(wsPackName(pk))}` : 'Save'}</button>${clear}<button class="btn" data-ws="hpCancel" id="wsHpCancel">Cancel</button></div>
    </fieldset>
  </div>`;
}
function wsHpCardHtml(role) {
  const W = S.ws, H = W.helpers, F = W.hp.form, rd = role === 'teacher' ? H.teacher : H.reader, busy = W.hp.busy;
  // once a reader is saved, books send it their pages (jobs.default_book_reader); their facts come from the first
  // helper on your machines, and from the reader only when there is none (jobs.default_book_teacher)
  const what = role === 'teacher'
    ? PT('Proposes facts from PDFs and books (from books only when it runs on your machines), writes test questions, explains plans, and judges answers Godot can’t check.', 'teacher: fact proposals (PDFs; books when local), probes, plan explanations, judging')
    : PT('Reads book pages (EPUB, PDF, photos of pages), so it must be a model that can see images. The helper proposes the book’s facts when it runs on your machines; otherwise the reader does. It is also the Strands screen’s PDF reader.', 'settings.json "reader": reads book pages (facts from a local teacher first: default_book_teacher); also the Strands PDF reader');
  const priv = role === 'reader' && !rd.saved
    ? '<div class="ws-rules">Not set: books use the helper to read pages and propose their facts, and the Strands screen reads only the text in a PDF (no page images, no questions) until you set one.</div>'
    : wsHpPrivHtml(rd) + (role === 'reader' && rd.privacy && ['hosted', 'vision'].includes(rd.privacy.where)
      ? '<div class="ws-rules">The Strands screen sends its PDF pages to this reader without asking first.</div>' : '');
  const keyed = role === 'teacher' || rd.saved;   // only the engine's masked copy of a key is ever shown
  const key = keyed && (rd.api_key || rd.api_key_env) ? `<div class="ws-rules">${rd.api_key ? `Key <span class="mono">${esc(rd.api_key)}</span>, saved in Periscope’s settings on this computer` : ''}${rd.api_key && rd.api_key_env ? '; ' : ''}${rd.api_key_env ? `${rd.api_key ? 'k' : 'K'}ey variable <span class="mono">${esc(rd.api_key_env)}</span>` : ''}. Sent only to ${esc(wsHost(rd.base_url))}.</div>` : '';
  const btns = F && F.role === role ? wsHpFormHtml()
    : `<div class="ws-row"><button class="btn sm" id="wsHpChange-${role}" data-ws="hpForm" data-for="${role}" ${busy ? 'disabled' : ''}>Change the ${role === 'teacher' ? 'helper' : 'reader'}</button>${role === 'reader' && rd.saved ? `<button class="btn sm" data-ws="hpUseHelper" ${busy ? 'disabled' : ''}>${busy === 'useHelper' ? '<span class="spin"></span> ' : ''}Use the helper to read pages</button>` : ''}</div>`;
  return `<div class="ws-hp-card"><div class="ws-hp-h"><b>${role === 'teacher' ? PT('Helper', 'Teacher') : 'Reader'}</b> <span>${wsHpSumHtml(role)}</span></div>
    <div class="ws-rules">${what}</div>${priv}${key}${btns}</div>`;
}
function wsHelpersHtml() {
  const W = S.ws, H = W.helpers, hp = W.hp, retry = '<button class="btn sm" data-ws="hpRetry">Try again</button>';
  if (!H) {
    const t = W.teacher;
    if (!W.hpErr) return '<div class="ws-hp-line dim"><span class="spin"></span> Reading which helper models Periscope uses…</div>';
    const helper = `<span class="ws-hp-k">${PT('Helper', 'Teacher')}:</span> ${t ? `<b class="${t.model ? 'mono' : ''}">${esc(wsHpName(t))}</b> · ${esc(wsHpWhere(t))}` : '<span class="dim">unknown</span>'}`;
    if (W.hpOld) return `<div class="ws-hp-line">${helper} <span class="dim">To change it here, update Periscope’s engine.</span></div>`;
    return `<div class="ws-hp-line">${helper} <span class="ws-hp-bad">Couldn’t read the helpers: ${esc(W.hpErr)}</span> ${retry}</div>`;
  }
  return `<div class="ws-hp-line">
      <span class="ws-hp-k">${PT('Helper', 'Teacher')}:</span> <span class="ws-hp-v" id="wsHpHelper">${wsHpSumHtml('teacher')}</span>
      <span class="ws-hp-k">Reader:</span> <span class="ws-hp-v" id="wsHpReader">${wsHpSumHtml('reader')}</span>
      <button class="btn sm" id="wsHpToggle" data-ws="hpToggle" ${hp.busy ? 'disabled' : ''}>${hp.open ? 'Done' : 'Change'}</button>
    </div>
    ${W.hpErr ? `<div class="ws-hp-stale"><span>Couldn’t read the helpers again (${esc(W.hpErr)}), so this is what they were last time.</span> ${retry}</div>` : ''}
    ${wsHpPackLines()}
    ${hp.open ? `<div class="ws-hp-cards">${wsHpCardHtml('teacher')}${wsHpCardHtml('reader')}</div>` : ''}`;
}
// After a change: read the helpers, the teacher (used by "Explain" and the writer default) and the packs (their own
// helpers, and the order their book pages go to readers) again.
async function wsHpReload(msg) {
  await Promise.all([wsFetch('teacher'), wsHelpersFetch(), wsFetch('packs')]);
  wsRefresh(); if (msg) toast(msg);
}
// What the engine says it saved: POST /teacher and /reader answer with the helper; POST /packs/{key}/helpers with the
// pack, whose teacher's "effective" is what commands will run (a model left empty on Periscope's helper's server is
// Periscope's model). Null when the answer doesn't say.
function wsHpSavedAs(r, role, pk) {
  const x = r && typeof r === 'object' ? (pk ? r[role] : r) : null;
  if (!x || typeof x !== 'object') return null;
  const e = pk && role === 'teacher' && x.effective && typeof x.effective === 'object' && x.effective.base_url ? x.effective : x;
  return typeof e.base_url === 'string' && e.base_url ? { base_url: e.base_url, model: String(e.model || '') } : null;
}
const wsHpSaidWhere = (b) => (wsIsVision(b.base_url) ? `${b.model || 'Vision’s main model'} through Vision` : `${b.model || 'the default model'} at ${wsHost(b.base_url)}`);

/* ---- 1. the model file */
function wsModelInfo() { const W = S.ws; return W.model ? (W.models || []).find((m) => m.path === W.model.path) || null : null; }
// Where the training of an adapter happens, in a few words: the two big families always from the drive, others as they fit.
function wsWhere(m) {
  const h = WS_TWO.test(m.arch) ? null : runsHow(m);
  return WS_TWO.test(m.arch) || (h && !h.fits) ? PT('piece by piece from your drive, as a small adapter', 'streamed base, LoRA adapter') : h ? PT('in this computer’s memory, as a small adapter', 'base in memory, LoRA adapter') : PT('as a small adapter', 'LoRA adapter');
}
function wsTrainHtml() {
  const W = S.ws, pm = W.plan && W.plan.model, m = wsModelInfo(), none = wsNoWay();
  if (none) return `<div class="ws-can no"><div><span class="badge warn">${PT('No variant of this one', 'no method')}</span></div><div class="why">${esc(none)}</div></div>`;
  if (pm && pm.supported) {
    const can = !!pm.supported.compile, why = pm.supported.reason || '';
    if (can && wsOffersLocal()) return `<div class="ws-can yes"><div><span class="badge ok">${PT('Can be trained here', 'local-lora: supported')}</span> <span class="dim">${wsWhere({ ...(m || {}), ...pm })}</span></div>
      ${pm.plan_text ? `<div class="why">${esc(pm.plan_text)}</div>` : ''}</div>${wsWaysHtml()}`;
    return `<div class="ws-can ${can ? 'yes' : 'no'}"><div><span class="badge ${can ? 'ok' : 'warn'}">${can ? PT('Can be trained here', 'compile: supported') : PT('Retrieval only', 'retrieval only')}</span></div>
      <div>${can ? PT('Periscope can write your packs into a copy of its weights, test it before and after, and keep the copy only if it scores better.', 'LoRA on the packs → merge → GGUF export; scored closed-book / retrieval / compiled before it is kept.')
        : PT('Periscope can’t train this one here. Your variant will be this model plus your packs: the facts that match each question are put in front of it while it answers (Vision does this in every chat).', 'Not trainable here (see the reason): the variant is a retrieval recipe (matching pack facts injected per request).')}</div>
      ${why ? `<div class="why">${PT('Why', 'Reason')}: ${esc(why)}</div>` : ''}</div>`;
  }
  if (W.planBusy) return '<div class="ws-can"><div class="dim"><span class="spin"></span> Checking what Periscope can do with it…</div></div>';
  if (m && wsOffersLocal()) return `<div class="ws-can yes"><div><span class="badge ok">${PT('Can be trained here', 'local-lora: supported')}</span> <span class="dim">${wsWhere(m)}</span></div>
      ${m.plan_text ? `<div class="why">${esc(m.plan_text)}</div>` : ''}${W.picked.size ? '' : `<div class="why">${PT('Tick a pack in step 2, and the plan says how long training takes here.', 'Needs at least one pack for the estimate.')}</div>`}</div>`;
  if (m) {
    return `<div class="ws-can ${m.supported ? 'yes' : 'no'}"><div><span class="badge ${m.supported ? 'ok' : 'warn'}">${m.supported ? PT('Periscope can open it', 'loadable') : PT('Periscope can’t open it', 'not loadable')}</span> <span class="dim">${PT('from the file’s header; the plan has the final word', 'from the GGUF header; see the plan')}</span></div>
      ${m.why ? `<div class="why">${esc(m.why)}</div>` : ''}</div>`;
  }
  return '';
}
function wsModelHtml() {
  const W = S.ws, native = wsNative('pickModelFile'), ms = (W.models || []).filter((x) => x.path);
  const m = wsModelInfo(), pm = (W.plan && W.plan.model) || {}, open = ms.find((x) => x.loaded);
  const groupOf = (x) => (x.source === 'file' ? x.where || 'Files' : 'Ollama');
  const groups = [...new Set(ms.map(groupOf))];
  const twin = twinPlace(ms);
  const facts = W.model ? [pm.arch || (m && m.arch), pm.size_label || (m && m.parameter_size), m && m.quantization, m && m.layers ? `${m.layers} layers` : '', m && (m.size_bytes_total || m.size) ? wsGB(m.size_bytes_total || m.size) + (m.split > 1 ? ` in ${m.split} files` : ' file') : '', m && m.family ? m.family.name : ''].filter(Boolean) : [];
  return `<div class="panel-h"><span><b class="stepn">1</b> ${PT('Your model file', 'Base model')}</span><span class="r">${PT('the original file is never changed', 'read-only input')}</span></div><div class="pb">
    <div class="ws-row">${native ? '<button class="btn primary" data-ws="pickModel">Choose a model file…</button>'
      : `<input class="inp" id="wsPath" placeholder="Full path to a .gguf file" value="${esc(W.pathIn)}" spellcheck="false"><button class="btn primary" data-ws="usePath">Use this file</button>`}
      ${open && (!W.model || W.model.path !== open.path) ? `<button class="btn" data-ws="useOpen">Use the open model (${esc(open.name)})</button>` : ''}</div>
    ${ms.length ? `<div class="ws-row" style="margin-top:8px"><select id="wsModelSel" style="flex:1"><option value="">…or pick one Periscope found on this computer (${ms.length})</option>${groups.map((g) => `<optgroup label="${esc(g)}">${ms.filter((x) => groupOf(x) === g).map((x) => `<option value="${esc(x.path)}" data-name="${esc(x.name)}" ${W.model && W.model.path === x.path ? 'selected' : ''}>${esc(x.name)}${twin(x) ? ` (in ${esc(twin(x))})` : ''}${x.parameter_size ? ' · ' + esc(x.parameter_size) : ''}${x.size_bytes_total || x.size ? ' · ' + wsGB(x.size_bytes_total || x.size) : ''}</option>`).join('')}</optgroup>`).join('')}</select></div>`
      : W.errs.models ? `<div class="dim" style="margin-top:8px">Couldn’t list the models on this computer: ${esc(W.errs.models)}</div>` : ''}
    ${W.model ? `<div class="ws-chosen"><b>${esc(pm.name || W.model.name)}</b><span class="path" title="${esc(W.model.path)}">${esc(wsTail(W.model.path))}${wsNative('revealPath') ? ` · <a href="#" data-reveal="${esc(W.model.path)}">show in folder</a>` : ''}</span>
      ${facts.length ? `<div class="ws-facts">${facts.map((f) => `<span class="badge">${esc(f)}</span>`).join('')}</div>` : ''}
      ${wsTrainHtml()}${wsLoraOfferHtml()}</div>`
      : `<div class="muted" style="margin-top:12px">${PT('Start from a .gguf file on your disk. Periscope can train every model it opens: small Qwen 3.5, Gemma 3 and Granite MoE files into a new model file, and all others into a small adapter that goes next to the file. Any model can also look your packs up while it answers.', 'Pick a GGUF. compile: qwen35, gemma3, granitemoe that fit in memory; local-lora: every other arch; retrieval: any.')}</div>`}
  </div>`;
}

/* ---- 2. what it should know */
// resolve_teacher's layering: a layer naming another server starts afresh, else it overrides field by field.
function wsLayer(base, layer) {
  const L = layer && typeof layer === 'object' ? Object.fromEntries(Object.entries(layer).filter(([k, v]) => ['base_url', 'model'].includes(k) && v != null && v !== '')) : {};
  if (!Object.keys(L).length) return base;
  if (L.base_url && String(L.base_url).replace(/\/+$/, '') !== String((base && base.base_url) || '').replace(/\/+$/, '')) return { ...L };
  return { ...(base || {}), ...L };
}
// The engine's labels for the book readers (jobs._book_reader_candidates; "role" names them), in this screen's words.
const WS_READER_ROLE = { pack_reader: 'this pack’s reader', reader: 'your reader', pack_teacher: 'this pack’s helper', teacher: 'your helper' };
function wsReaderFrom(label, role) {
  const l = String(label || '');
  if (!S.plain) return l;
  if (WS_READER_ROLE[role]) return WS_READER_ROLE[role];
  if (/pack.s reader/i.test(l)) return 'this pack’s reader';
  if (/pack.s (teacher|helper)/i.test(l)) return 'this pack’s helper';
  if (/(periscope|your).s? reader/i.test(l) || /^your reader$/i.test(l)) return 'your reader';
  if (/(periscope.s|your) (teacher|helper)/i.test(l)) return 'your helper';
  return l;
}
// The servers that may read the pages of a book added to pack `key` ('__new': a pack made for it), in the order the
// engine offers them (jobs.default_book_reader): the pack's own "reader", Periscope's reader (only when one was
// saved), the pack's "teacher" (over Periscope's), Periscope's teacher. GET /helpers?pack= sends that list
// (book_readers); for a new pack, or an engine without /helpers, the same order is worked out here from pack.json,
// /helpers and /teacher. Each with reader_privacy; de-duplicated.
function wsBookReaders(key) {
  const W = S.ws, H = W.helpers, hp = key && key !== '__new' ? W.hpack[key] : null, m = (key && key !== '__new' && W.meta[key]) || {}, t = W.teacher;
  const out = [], seen = new Set();
  const add = (rd, from) => {
    if (!rd || !rd.base_url) return;
    const sig = `${rd.base_url}|${rd.model || ''}`;
    if (seen.has(sig)) return; seen.add(sig);
    out.push({ base_url: String(rd.base_url), model: String(rd.model || ''), from, sig, pv: wsReaderPrivacy(rd) });
  };
  if (hp && Array.isArray(hp.book_readers)) { hp.book_readers.forEach((r) => r && typeof r === 'object' && add(r, wsReaderFrom(r.label, r.role))); return out; }
  if (m.reader && typeof m.reader === 'object') add(m.reader, wsReaderFrom('the pack’s reader'));
  if (H && H.reader && H.reader.saved) add(H.reader, wsReaderFrom('your reader'));
  const base = (H && H.teacher) || t;
  if (base) {
    const own = m.teacher && (m.teacher.base_url || m.teacher.model);
    if (own) add(wsLayer({ base_url: base.base_url, model: base.model }, m.teacher), wsReaderFrom('the pack’s teacher'));
    add({ base_url: base.base_url, model: base.model }, wsReaderFrom('Periscope’s teacher'));
  }
  return out;
}
// One answer for the note, the checkbox and the Import button: which hosted servers would get the pages, and the
// signature a consent is tied to (target pack + those servers). Only the readers offered before the first local one
// count: the engine hands the pages to the first one it may (a local one), or with your OK to the first of all, so
// a hosted helper after a local reader never sees them. `reads`: the local reader that reads them. A refusal from
// the engine for this same signature adds the host it named.
function wsBookPrivacy(key) {
  const W = S.ws, readers = wsBookReaders(key), first = readers.findIndex((r) => r.pv.local);
  const hosted = first < 0 ? readers : readers.slice(0, first), reads = first < 0 ? null : readers[first];
  const base = `${key}#${hosted.map((r) => r.sig).join(',')}`, R = W.book.refused;
  const refused = R && R.sig === base ? R : null;
  // who would get the pages, as the consent names them: the model too when a local gateway forwards to a provider
  const who = (r) => (r.model && wsIsLocalUrl(r.base_url) ? `${r.model} via ${wsHost(r.base_url)}` : r.pv.host || r.base_url);
  const hosts = [...new Set([...hosted.map(who), ...(refused && refused.host ? [refused.host] : [])])];
  return { readers, hosted, reads, refused, hosts, needs: hosted.length > 0 || !!refused, sig: base + (refused ? `+${refused.host || '?'}` : '') };
}
// Books go into their own pack by default (an existing personal-copy pack, else a new one), so a shareable pack such as
// the official docs never picks up the personal-copy licence by accident. The licence lives in pack.json (W.meta);
// a summary that carries it (a newer engine) is read too.
function wsLicence(p) {
  const m = S.ws.meta[wsKey(p)] || {};
  return String(p.license || p.licence || (p.meta && (p.meta.license || p.meta.licence)) || m.license || m.licence || '').trim();
}
const wsPersonal = (p) => wsLicence(p).toLowerCase() === 'personal-copy' || !!(p.contains_personal_copies || (S.ws.meta[wsKey(p)] || {}).contains_personal_copies);
function wsBookTarget() {
  const W = S.ws, ps = W.packs || [], ks = ps.map(wsKey);
  if (W.book.target && (W.book.target === '__new' || ks.includes(W.book.target))) return W.book.target;
  const own = ps.find(wsPersonal);
  return own ? wsKey(own) : '__new';
}
function wsTeachTarget() { const W = S.ws, ks = (W.packs || []).map(wsKey); return (W.teach.target && ks.includes(W.teach.target)) ? W.teach.target : [...W.picked][0] || ks[0] || ''; }
function wsPrivacyHtml(key) {
  const W = S.ws, P_ = wsBookPrivacy(key);
  if (!P_.readers.length && !P_.refused) return `<div class="ws-priv vision">Periscope couldn’t read which model reads the pages${W.errs.teacher ? ` (${esc(W.errs.teacher)})` : ''}. The engine refuses to send book pages to a hosted service unless you allow it.</div>`;
  const line = (r) => `<b>${esc(wsHpName(r))}</b> at ${esc(wsHost(r.base_url))} <span class="dim">(${esc(r.from)})</span>`;
  if (P_.needs) {
    const why = [...P_.hosted.map((r) => `${line(r)}: ${esc(r.pv.warning || '')}`), ...(P_.refused ? [`The engine refused: ${esc(P_.refused.text)}`] : [])];
    const hosts = P_.hosts.map((h) => `<b>${esc(h)}</b>`).join(', ') || 'that server';
    return `<div class="ws-priv hosted">These pages would leave your machines. ${why.map((x) => `<div>${x}</div>`).join('')}
      Periscope won’t send book pages there unless you allow it here. Better: choose a reader on this computer or your network (Helpers, at the top of this screen).
      <label style="display:block;margin-top:6px"><input type="checkbox" id="wsAllowHosted" data-sig="${esc(P_.sig)}" ${W.book.consentFor === P_.sig ? 'checked' : ''}> I understand: send the pages of these books to ${hosts}</label></div>`;
  }
  const r = P_.reads;
  // a Vision route: the engine asks Vision before any page goes there (books._privacy) and stops without your OK
  // when Vision says the route is hosted or can't say
  if (r.pv.vision) return `<div class="ws-priv vision">Pages are read by ${line(r)}, a Vision route. Periscope asks Vision first: if Vision says this route is hosted, or can’t say, the import stops and asks you here.</div>`;
  if (r.pv.warning) return `<div class="ws-priv vision">Pages are read by ${line(r)}. ${esc(r.pv.warning)}</div>`;
  const unread = key !== '__new' && (W.meta[key] || {})._error;
  return `<div class="ws-priv">Pages are read by ${line(r)}, ${r.pv.here ? 'on this computer' : 'on your own network'}.${unread ? ` <span class="dim">(This pack’s own reader settings couldn’t be read: ${esc(unread)}. If it names a hosted one, the engine refuses it and asks you here.)</span>` : ''}</div>`;
}
// What adding a book does to the chosen pack's licence (books.mark_personal_copy): say it before it happens.
function wsLicenceNoteHtml(key) {
  if (key === '__new') return '<div class="ws-rules">The new pack is marked <b>personal copy</b>: it won’t export or share unless you force it.</div>';
  const p = (S.ws.packs || []).find((x) => wsKey(x) === key); if (!p) return '';
  const m = S.ws.meta[key] || {}, lic = wsLicence(p), name = esc(p.name || key);
  if (m._error && !lic) return `<div class="ws-priv vision">Couldn’t read “${name}”’s licence (${esc(m._error)}). Adding a book marks it as holding a personal copy, so it won’t export or share unless you force it.</div>`;
  if (wsPersonal(p)) return `<div class="ws-rules">“${name}” is already a <b>personal copy</b> pack: it won’t export or share unless you force it.</div>`;
  if (!lic || lic.toLowerCase() === 'private') return `<div class="ws-priv vision">Adding a book marks “${name}” as a <b>personal copy</b>: from then on it won’t export or share unless you force it.</div>`;
  return `<div class="ws-priv hosted">“${name}” is shareable now (licence <span class="mono">${esc(lic)}</span>). Adding a book you own marks it as holding a personal copy, so it won’t export or share any more unless you force it. Keep books in their own pack: choose “+ A new pack…”.</div>`;
}
function wsBookFormHtml() {
  const W = S.ws, B = W.book, tgt = wsBookTarget(), native = wsNative('pickBooks'), busy = wsBusy('book');
  const idle = native ? 'Choose books…' : 'Read these files';
  return `<div class="ws-form"><h4>Add a book you own</h4>
    <div class="grid"><span class="muted">Into pack</span><span class="ws-row"><select id="wsBookTarget" ${busy ? 'disabled' : ''}>${(W.packs || []).map((p) => `<option value="${esc(wsKey(p))}" ${wsKey(p) === tgt ? 'selected' : ''}>${esc(p.name || wsKey(p))}${wsPersonal(p) ? ' (personal copy)' : ''}</option>`).join('')}<option value="__new" ${tgt === '__new' ? 'selected' : ''}>+ A new pack…</option></select>
      ${tgt === '__new' ? `<input class="inp" id="wsBookNew" placeholder="Name, e.g. “Godot 4 Game Dev book”" value="${esc(B.newName)}">` : ''}</span></div>
    ${wsLicenceNoteHtml(tgt)}
    ${wsPrivacyHtml(tgt)}
    <div class="ws-rules">EPUB, PDF, or photos and scans of pages (JPG, PNG). Each page is read with vision; facts are kept only with the passage they came from, and you confirm them before they’re used. <b>DRM-protected ebooks are refused</b>: Periscope never removes DRM. A pack made from your own copy is marked <b>personal copy</b>, and exporting or sharing it is refused unless you force it.</div>
    ${native ? '' : '<textarea class="inp" id="wsBookPaths" rows="2" placeholder="One file path per line (.epub, .pdf, .jpg, .png)" spellcheck="false">' + esc(B.paths) + '</textarea>'}
    <div class="ws-row"><button class="btn primary" data-ws="importBooks" data-wsjob="book" data-busy="Reading" ${busy ? 'disabled' : ''}>${busy ? `<span class="spin"></span> ${W.running.book === 'starting' ? 'Starting…' : 'Reading…'}` : idle}</button><button class="btn" data-ws="closeForm">Cancel</button></div>
  </div>`;
}
function wsTeachFormHtml() {
  const W = S.ws, T = W.teach, t = W.teacher || {}, tasks = W.tasks || [], tgt = wsTeachTarget(), busy = wsBusy('loop');
  const cats = wsCats(), opt = (x) => `<option value="${esc(x.id)}" ${x.id === (T.task || tasks[0].id) ? 'selected' : ''}>${esc(x.title || x.id)}</option>`;
  const grouped = cats.length > 1 || (cats[0] && cats[0].name !== 'other');
  return `<div class="ws-form"><h4>Teach Godot</h4>
    <div class="muted">${PT('A writer model drafts Godot 4 scripts for the task. Godot runs each one headless and checks what it actually does: W moves where the camera looks, forward is −Z in 3D, +Y is down in 2D, a jump still works a few frames after leaving a ledge. Only scripts that pass become good answers in the pack.', 'Generate n candidates per task with the generator, judge each in headless Godot (behaviour assertions), keep passing ones as confirmed behaviours.')}</div>
    <div class="grid">
      <span class="muted">Task</span>${tasks.length ? `<select id="wsTask">${grouped ? cats.map((c) => `<optgroup label="${esc(c.name)}">${c.tasks.map(opt).join('')}</optgroup>`).join('') : tasks.map(opt).join('')}</select>` : `<span class="dim">${W.errs.tasks ? esc(W.errs.tasks) : 'No tasks listed by the engine.'}</span>`}
      <span class="muted">${PT('Drafts per round', 'n')}</span><input class="inp" id="wsTaskN" type="number" min="1" max="${WS_COUNTS.loop[2]}" value="${esc(T.n)}" style="width:70px">
      <span class="muted">${PT('Writer server', 'generator base_url')}</span><input class="inp mono" id="wsGenUrl" value="${esc(T.base_url || t.base_url || '')}" placeholder="http://127.0.0.1:8337/v1">
      <span class="muted">${PT('Writer model', 'generator model')}</span><input class="inp mono" id="wsGenModel" value="${esc(T.model || t.model || '')}" placeholder="the model that writes the scripts">
      <span class="muted">Into pack</span>${(W.packs || []).length ? `<select id="wsTeachTarget">${W.packs.map((p) => `<option value="${esc(wsKey(p))}" ${wsKey(p) === tgt ? 'selected' : ''}>${esc(p.name || wsKey(p))}</option>`).join('')}</select>` : '<span class="dim">Make a pack first (add the Godot docs or a book).</span>'}
    </div>
    <div class="ws-row"><button class="btn primary" data-ws="runLoop" data-wsjob="loop" data-busy="Teaching" ${busy || !tasks.length || !tgt ? 'disabled' : ''}>${busy ? '<span class="spin"></span> Teaching…' : 'Start'}</button><button class="btn" data-ws="closeForm">Cancel</button><span class="dim">The writer defaults to your helper; any OpenAI-style server works (your DGX Spark, Ollama, Vision).</span></div>
  </div>`;
}
function wsGodotHtml() {
  const W = S.ws, g = W.godot;
  if (!g) return W.errs.godot ? `<div class="dim ws-godot">Godot check unavailable: ${esc(W.errs.godot)}</div>` : '';
  if (g.available) return `<div class="ws-godot"><span class="badge ok">Godot ${esc(g.version || '')}</span> <span class="dim mono" title="${esc(g.binary || '')}">${esc(wsTail(g.binary || ''))}</span> <span class="dim">· used to check code; runs headless</span></div>`;
  const busy = wsBusy('godot');
  return `<div class="ws-godot"><span class="badge warn">${PT('Godot isn’t installed here', 'Godot: not found')}</span> <button class="btn sm" data-ws="installGodot" data-wsjob="godot" data-busy="Installing" ${busy ? 'disabled' : ''}>${busy ? '<span class="spin"></span> Installing…' : 'Install Godot 4.8'}</button> <span class="dim">${PT('Downloads the official Godot 4.8 release for this computer. It is only used to check code.', 'official 4.8-stable build, headless use only')}</span></div>`;
}
function wsPacksHtml() {
  const W = S.ws, ps = W.packs || [];
  const rows = ps.map((p) => {
    const k = wsKey(p), on = W.picked.has(k), f = p.facts || {}, b = p.behaviours || {}, comp = Array.isArray(p.compiled) ? p.compiled.length : 0;
    const lc = p.last_scorecard && p.last_scorecard.conditions;
    const counts = S.plain
      ? `${fmt(f.confirmed || 0)} facts${f.proposed ? ` (+${fmt(f.proposed)} waiting for your OK)` : ''} · ${fmt(b.confirmed || 0)} good answers · ${fmt(p.probes || 0)} test questions`
      : `${fmt(f.confirmed || 0)} confirmed facts · ${fmt(f.proposed || 0)} proposed · ${fmt(b.confirmed || 0)} behaviours · ${fmt(p.probes || 0)} probes · ${fmt(p.scorecards || 0)} scorecards`;
    const badges = [wsPersonal(p) ? `<span class="badge warn" title="Built from your own copy of a book: it won’t export or share unless you force it">personal copy</span>` : '',
      comp ? `<span class="badge acc">${PT(`trained into ${comp} model${comp === 1 ? '' : 's'}`, `${comp} compiled`)}</span>` : '',
      lc && lc.closed ? `<span class="badge" title="Last test of this pack">${PT('last test', 'last card')}: ${wsPct(lc.closed.accuracy)}${lc.retrieval ? ` → ${wsPct(lc.retrieval.accuracy)} ${PT('with facts', 'retrieval')}` : ''}</span>` : ''].filter(Boolean).join(' ');
    return `<label class="ws-pack ${on ? 'on' : ''}"><input type="checkbox" data-wspack="${esc(k)}" ${on ? 'checked' : ''}><div class="grow"><b>${esc(p.name || k)}</b> <span class="dim mono">v${esc(p.version ?? '?')}</span> ${badges}<span class="c">${counts}</span></div></label>`;
  }).join('');
  const verifying = wsBusyAny('verify:'), linting = wsBusyAny('lint:');
  const acts = [
    ['seed', 'Add Godot 4.8 docs', PT('A pack from the official Godot 4.8 class reference and manual, so it stops writing Godot 3 code.', 'POST /packs/seed/godot-docs (4.8-stable class XML + manual).'), 'Adding'],
    ['moreForm', 'More Godot knowledge…', PT('The manual’s best practices, Godot’s demo projects, game-feel notes and the suite’s reference answers.', 'seed-godot-manual, import-godot-demos, seed-game-feel, godot seed-references.'), ''],
    ['bookForm', 'Add a book…', PT('An EPUB, a PDF or photos of a book you own, read privately by your local reader.', 'EPUB / PDF / page images → facts with verbatim spans; local reader by default.'), ''],
    ['verify', 'Check code with Godot', PT('Runs every code sample and good answer in the ticked packs through real Godot 4.8, and flags the ones that fail.', 'Parse-check (and run) each code sample/behaviour in headless Godot.'), 'Checking'],
    ['lint', 'Lint packs', PT('A quick scan of the ticked packs’ code for Godot 4 mistakes that load fine (direction, delta, Godot 3 names), recorded on each answer.', 'POST /packs/{key}/lint: godot_lint on every behaviour, findings recorded.'), 'Linting'],
    ['checkForm', 'Check a script…', PT('Paste or open one .gd file: Godot checks it, typed if you like, and the quick scan says what to fix, line by line.', 'godot check --strict + godot lint on one script.'), ''],
    ['teachForm', 'Teach Godot', PT('Drafts scripts for the Godot tasks (camera, WASD, jumps, saving, signals…); Godot keeps only the ones that work.', 'Generate → Godot judges → passing candidates become behaviours.'), ''],
  ];
  return `<div class="panel-h"><span><b class="stepn">2</b> ${PT('What it should know', 'Knowledge packs')}</span><span class="r">${ps.length} pack${ps.length === 1 ? '' : 's'} · ${W.picked.size} ticked</span></div><div class="pb">
    ${W.errs.packs ? `<div class="banner sm err">${esc(W.errs.packs)}</div>` : ''}
    ${rows || (W.packs ? `<div class="muted">${PT('No packs yet. Start with the official Godot 4.8 docs, or add a book you own.', 'No packs under the pack roots yet.')}</div>` : '<div class="dim"><span class="spin"></span> Reading your packs…</div>')}
    <div class="ws-acts">${acts.map(([a, title, dsc, busyLabel]) => {
      const busy = a === 'seed' ? wsBusy('seed') : a === 'verify' ? verifying : a === 'lint' ? linting : false;
      return `<div class="ws-act"><button class="btn ${a === 'seed' && !ps.length ? 'primary' : ''}" data-ws="${a}" ${a === 'seed' ? 'data-wsjob="seed"' : ''} data-busy="${busyLabel}" ${busy ? 'disabled' : ''}>${busy ? `<span class="spin"></span> ${busyLabel}…` : esc(title)}</button><span>${dsc}</span></div>`;
    }).join('')}</div>
    ${wsGodotHtml()}
    ${W.form === 'book' ? wsBookFormHtml() : W.form === 'teach' ? wsTeachFormHtml() : W.form === 'more' ? wsMoreFormHtml() : W.form === 'check' ? wsCheckFormHtml() : ''}
    ${W.last ? `<div class="ws-last ${W.last.error ? 'failed' : ''}"><div class="exp-h"><b>${esc(W.last.title)}</b><button class="ibtn" data-ws="clearLast" title="Dismiss">✕</button></div>${W.last.error ? `<div class="ws-err">${esc(W.last.error)}</div>${W.last.note ? `<div class="ws-note">${esc(W.last.note)}</div>` : ''}` : wsResultHtml(W.last.result)}</div>` : ''}
    ${W.roots && W.roots.length ? `<div class="dim" style="margin-top:8px;font-size:10.8px">Packs live in ${W.roots.map((r) => `<span class="mono" title="${esc(r)}">${esc(wsTail(r))}</span>`).join(', ')}</div>` : ''}
  </div>`;
}

/* ---- 3. the plan */
const WS_METHOD = { compile: ['trained into the weights', 'compile'], retrieval: ['looked up while it answers', 'retrieval'], 'compile+retrieval': ['trained in, and looked up', 'compile+retrieval'], 'local-lora': ['trained here, into a small adapter', 'local-lora'], 'external-lora': ['looked up, and a LoRA you train outside Periscope', 'external-lora'], skip: ['left out', 'skip'] };
// What training here takes: the engine's estimate (variant.local_estimate), part by part, and the three settings that change it.
// Said wherever a long training starts. Take it out once one has been run on the real files.
const ANY_UNTRIED = 'Checked so far on tiny test models of nearly every kind llama.cpp opens. A whole training on a real file of this model, on a Mac, hasn’t been tried by us yet: do a short one first, and look at the result before you give it hours or days.';
const untried = (arch) => (WS_TWO.test(arch) ? BIG_UNTRIED : ANY_UNTRIED);
const BIG_UNTRIED = 'Checked so far on tiny test models built the same way as Qwen4 and GLM-5.3-Flash. A whole training on the real files, on a Mac, hasn’t been tried yet: do a short one first, and look at the result before you give it days.';
function wsLocalHtml(L) {
  const W = S.ws, q = L.parts || {}, t = q.training || {}, k = q.questions || {}, g = q.godot || {}, d = L.disk || {}, span = (s) => (Array.isArray(s) ? spanText(s) : '');
  const box = (id, key, v, lo, hi) => `<input class="inp" type="number" id="${id}" data-wsbig="${key}" min="${lo}" max="${hi}" value="${W.typed && W.typed.key === key ? esc(W.typed.value) : W.big[key] != null ? W.big[key] : v ?? ''}" style="width:72px">`;
  return `<div class="ws-local"><div class="sub-h">${PT('How long it takes on this computer', 'local estimate')}</div>
    <p><b>${span(L.seconds)}</b> <span class="dim">${L.measured ? 'from the speed measured on this computer' : 'an estimate: open the model once and it uses the speed measured here'}</span></p>
    <dl class="ws-times"><dt>${PT('Training', 'training')}</dt><dd>${box('wsSteps', 'steps', t.steps, 10, 2000)} steps</dd><dd class="dim">${span(t.seconds)}</dd>
      <dt>${PT('Test questions', 'held-out probes')}</dt><dd>${box('wsQuestions', 'questions', (L.judge || {}).questions ?? k.asked, 1, 500)} at most</dd><dd class="dim">${k.asked != null ? `${k.asked} asked, ${k.answers} answers · ` : ''}${span(k.seconds)}</dd>
      <dt>${PT('Godot tasks', 'godot tasks')}</dt><dd>${box('wsGodotTasks', 'godot_tasks', (L.judge || {}).godot_tasks ?? g.tasks, 0, 21)} at most</dd><dd class="dim">${g.tasks ? span(g.seconds) : PT('none for these packs', 'not run')}</dd></dl>
    <p class="dim">${PT('Fewer steps and questions finish sooner, and say less surely whether it helped.', '')} ${d.adapter ? `Disk: at most ${wsSize(d.adapter)} for the adapter${d.free != null ? `, ${wsGB(d.free)} free` : ''}.` : ''} You can stop it at any time.</p>
    <p class="dim">${untried(wsPlanModel().arch || (wsModelInfo() || {}).arch)}</p></div>`;
}
function wsPlanHtml() {
  const W = S.ws, P_ = W.plan, t = W.teacher || {};
  const head = `<div class="panel-h"><span><b class="stepn">3</b> ${PT('The plan', 'Plan')}</span><span class="r">${P_ ? `<button class="btn sm" data-ws="copyAll">Copy all commands</button> <button class="btn sm primary" data-ws="explain" ${W.explainBusy ? 'disabled' : ''}>${W.explainBusy ? '<span class="spin"></span> Asking…' : '✦ Explain with AI'}</button>` : ''}</span></div>`;
  if (!W.model) return head + `<div class="pb muted">${PT('Pick a model file first: the plan depends on what it is.', 'Needs a base model.')}</div>`;
  if (W.planBusy && !P_) return head + '<div class="pb dim"><span class="spin"></span> Working out the steps…</div>';
  if (wsNoWay()) return head + '<div class="pb"><div class="dim">There is nothing to plan: no variant can be made of this file (step 1 says why). Choose another one.</div></div>';
  if (W.planErr && !P_) return head + `<div class="pb"><div class="banner sm err"><div class="grow">Couldn’t make a plan: ${esc(W.planErr)}</div><button class="btn sm" data-ws="replan">Try again</button></div></div>`;
  if (!P_) return head + `<div class="pb dim">${W.picked.size ? 'No plan yet.' : PT('Tick at least one pack in step 2. The plan then says what will be done, step by step, and how long it takes.', 'Needs at least one pack.')}</div>`;
  const steps = Array.isArray(P_.steps) ? P_.steps : [], packs = Array.isArray(P_.packs) ? P_.packs : [], missing = wsMissing();
  return head + `<div class="pb">
    ${W.planBusy ? '<div class="dim" style="margin-bottom:6px"><span class="spin"></span> Updating…</div>' : ''}
    ${P_.summary ? `<p class="ws-summary">${esc(P_.summary)}</p>` : ''}
    ${packs.length ? `<div class="ws-ppacks">${packs.map((p) => { const meth = p.method || P_.method || ''; const m = WS_METHOD[meth] || [meth || '?', meth || '?']; const why = p.why || p.reason || ''; return `<div class="ws-ppack"><b>${esc(p.name || wsPackName(p.key))}</b> <span class="badge ${/compile|local/.test(meth) ? 'acc' : ''}">${esc(PT(m[0], m[1]))}</span>${why ? `<span>${esc(why)}</span>` : ''}</div>`; }).join('')}</div>` : ''}
    ${P_.method === 'local-lora' && P_.local ? wsLocalHtml(P_.local) : ''}
    ${missing.length ? `<div class="ws-missing"><b>${PT('Before this can fully work', 'Missing prerequisites')}</b><ul>${missing.map((x) => `<li>${esc(wsMissingText(x))}</li>`).join('')}</ul></div>` : ''}
    ${steps.length ? `<ol class="ws-steps">${steps.map((s) => `<li class="${s.can_run_now ? 'ready' : ''}"><div class="ws-step-h"><b>${esc(s.what || s.id || '')}</b><span class="badge ${s.can_run_now ? 'ok' : ''}" ${s.blocked_by || s.needs ? `title="${esc([].concat(s.blocked_by || s.needs).join(', '))}"` : ''}>${s.can_run_now ? PT('can run now', 'can_run_now') : PT('not yet', 'blocked')}</span></div>
      ${s.why ? `<div class="muted">${esc(s.why)}</div>` : ''}
      ${s.command ? `<div class="ws-cmd"><code>${esc(s.command)}</code><button class="btn sm" data-copy="${esc(s.command)}">Copy</button></div>` : ''}</li>`).join('')}</ol>` : '<div class="dim">The plan has no steps.</div>'}
    ${W.explain != null ? `<div class="ws-explain">${mdLite(W.explain) || '<span class="dim">The teacher sent an empty answer.</span>'}</div>` : `<div class="dim" style="margin-top:8px;font-size:11px">${PT('“Explain with AI” asks your helper', 'explain → teacher')}${t.model ? ` (<span class="mono">${esc(t.model)}</span> at ${esc(wsHost(t.base_url))})` : ''} ${PT('to turn this plan into friendly step-by-step instructions.', '')}</div>`}
  </div>`;
}

/* ---- 4. build */
const WS_CONDS = [['closed', 'On its own (closed book)', 'closed'], ['retrieval', 'With the pack’s facts in front of it', 'retrieval'], ['compiled', 'Trained, on its own', 'compiled'], ['compiled+retrieval', 'Trained, with the facts too', 'compiled+retrieval']];
function wsScoreHtml(card) {
  const C = (card && card.conditions) || {};
  const rows = WS_CONDS.filter(([k]) => C[k]).map(([k, plain, tech]) => { const c = C[k], a = c.accuracy; return `<div class="ws-score"><span>${PT(plain, tech)}</span><span class="bar"><i style="width:${a == null ? 0 : clamp(a) * 100}%"></i></span><b class="mono">${wsPct(a)}</b><span class="dim mono">${c.correct ?? '?'}/${c.n ?? '?'}</span></div>`; });
  if (!rows.length) return '';
  return `<div class="sub-h">${PT('Test scores', 'Scorecard')} ${card.id ? `<span class="dim mono" style="text-transform:none">${esc(card.id)}</span>` : ''}</div>${rows.join('')}`;
}
function wsOutputsHtml(out) {
  const e = Object.entries(out || {}).filter(([, v]) => v != null && v !== '' && typeof v !== 'object');
  if (!e.length) return '';
  const looksPath = (v) => typeof v === 'string' && /[\\/]/.test(v) && !/^https?:/.test(v);
  return `<div class="sub-h">${PT('What it made', 'Outputs')}</div><dl class="ws-out">${e.map(([k, v]) => `<dt>${esc(k.replace(/_/g, ' '))}</dt><dd title="${esc(v)}">${esc(looksPath(v) ? wsTail(v) : v)}</dd><span>${looksPath(v) && wsNative('revealPath') ? `<a href="#" data-reveal="${esc(v)}">show</a>` : k === 'ollama' ? `<button class="btn sm" data-copy="ollama run ${esc(v)}">Copy “ollama run”</button>` : `<button class="ibtn" data-copy="${esc(v)}" title="Copy">⧉</button>`}</span>`).join('')}</dl>`;
}
function wsBuildResultHtml(B) {
  if (B.stopped) return `<div class="ws-result"><div class="exp-h"><b>${esc(B.name || 'Your variant')}: stopped</b><span class="dim">${wsWhen(B.at)}</span></div><div class="muted">You stopped it before it was finished, so nothing was kept. Your model file is unchanged.</div></div>`;
  if (B.error) return `<div class="ws-result failed"><div class="exp-h"><b>${esc(B.name || 'Your variant')}: not built</b><span class="dim">${wsWhen(B.at)}</span></div><div class="ws-err">${esc(B.error)}</div></div>`;
  const r = B.result || {}, v = r.verdict, rec = r.recipe || {};
  const o = r.output && typeof r.output === 'object' ? r.output : {}, local = (r.method || rec.method) === 'local-lora';
  const forced = v && !v.promote && !!(r.promoted && o.forced);   // kept because you asked for it, not because it won
  const verdict = v ? `<div class="ws-verdict ${v.promote ? 'ok' : 'no'}"><b>${v.promote ? PT('Kept: your variant beats the original on your tests', 'promoted') : forced ? PT('Kept because you ticked Force: it didn’t beat the original on your tests', 'promoted (forced): it did not pass') : local ? PT('Not kept: the trained model didn’t beat the original on your tests, so no adapter was saved', 'not promoted') : PT('Not kept as new weights: it didn’t beat the original on your tests', 'not promoted')}</b>${v.gain != null ? ` <span class="dim">(${PT('closed-book change', 'gain')} ${v.gain >= 0 ? '+' : ''}${Math.round(v.gain * 100)} points)</span>` : ''}${(v.reasons || []).length ? `<ul>${v.reasons.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>` : ''}</div>`
    : o.trained || o.adapter ? `<div class="ws-verdict"><b>${PT('Trained and saved, but not tested: your packs have no test questions, so nothing says yet whether it is better', 'trained, not scored (the packs have no tests)')}</b></div>`
    : `<div class="ws-verdict"><b>${PT('Built as a lookup (retrieval) variant: no training step', 'retrieval recipe (no compile, no verdict)')}</b></div>`;
  return `<div class="ws-result"><div class="exp-h"><b>${esc(rec.name || B.name || 'Your variant')}</b><span class="dim">${rec.method ? esc(rec.method) + ' · ' : ''}${wsWhen(B.at)}</span></div>
    ${verdict}${B.scorecard ? wsScoreHtml(B.scorecard) : r.scorecard_id ? `<div class="dim" style="margin-top:8px">Scorecard <span class="mono">${esc(r.scorecard_id)}</span>${B.cardErr ? ` (couldn’t open it: ${esc(B.cardErr)})` : ''}</div>` : ''}
    ${wsOutputsHtml(r.outputs || Object.fromEntries(['adapter', 'gguf', 'ollama', 'modelfile', 'llama_server', 'note'].map((k) => [k, o[k]])))}
    ${o.adapter && o.llama_server_command ? `<div class="sub-h">${PT('Chat with it: run this in a terminal, then open http://127.0.0.1:8080', 'serve')}</div>${wsCopyRow(o.llama_server_command)}<div class="dim ws-note">It loads your model file and the adapter together. You need a recent llama.cpp for this.</div>` : ''}</div>`;
}
function wsBuildHtml() {
  const W = S.ws, busy = wsBusy('build'), missing = wsMissing(), none = wsNoWay(), can = W.model && W.picked.size && !busy && !none, local = !!W.plan && W.plan.method === 'local-lora', L = (local && W.plan.local) || {};
  return `<div class="panel-h"><span><b class="stepn">4</b> ${PT('Build my variant', 'Build')}</span><span class="r">${W.model ? esc(W.model.name) : 'no model file'} + ${W.picked.size} pack${W.picked.size === 1 ? '' : 's'}</span></div><div class="pb">
    <div class="ws-buildrow">
      <label class="muted">Name <input class="inp" id="wsName" value="${esc(wsName())}" spellcheck="false"></label>
      ${local ? '' : `<label class="muted"><input type="checkbox" id="wsReg" ${W.register ? 'checked' : ''}> ${PT('Add it to Ollama so I can chat with it', 'register with Ollama')}</label>`}
      <label class="muted" title="Go ahead even where a check would normally stop the build (for example, a variant with this name already exists), and keep what was trained even if the tests say it isn’t better."><input type="checkbox" id="wsForce" ${W.force ? 'checked' : ''}> ${PT('Force', 'force')}</label>
      <button class="btn primary big" id="wsBuildBtn" data-ws="build" data-wsjob="build" data-busy="Building" ${can ? '' : 'disabled'}>${busy ? '<span class="spin"></span> Building…' : 'Build'}</button>
    </div>
    <div class="ws-bjob" id="wsBuildJob">${busy && S.jobs[W.running.build] && canStop(S.jobs[W.running.build]) ? jobRow(S.jobs[W.running.build]) : ''}</div>
    ${local && L.seconds && !busy ? `<div class="estbox">Takes <b>${spanText(L.seconds)}</b> <span class="dim">${L.measured ? '(from the speed measured on this computer)' : '(an estimate)'}</span>. Keep the computer plugged in and awake; you see the time left here, and can stop it. It opens the model first if another one is open.</div>` : ''}
    ${!W.model ? `<div class="dim" style="margin-top:8px">${PT('Pick a model file in step 1.', 'Needs a base model.')}</div>` : none ? `<div class="dim" style="margin-top:8px">${PT('No variant can be made of this file (see step 1).', 'No method for this model.')}</div>` : !W.picked.size ? `<div class="dim" style="margin-top:8px">${PT('Tick at least one pack in step 2.', 'Needs at least one pack.')}</div>`
      : missing.length ? `<div class="dim" style="margin-top:8px">${PT(`The plan lists ${missing.length} thing${missing.length === 1 ? '' : 's'} missing (see step 3).`, `${missing.length} missing prerequisite(s), see the plan.`)}</div>` : ''}
    ${W.build ? wsBuildResultHtml(W.build) : ''}
  </div>`;
}

/* ---- 5. my variants */
function wsVariantRow(v) {
  const slug = v.slug || v.id || v.name || '', model = v.model || {};
  const mname = typeof model === 'string' ? model : model.name || wsBase(model.path || v.model_path || '');
  const packs = (v.packs || []).map((p) => (typeof p === 'string' ? wsPackName(p) : p.name || wsPackName(p.key || p.slug || ''))).filter(Boolean);
  const last = v.last || {}, start = last.llama_server_command || (v.outputs && v.outputs.llama_server ? `sh "${v.outputs.llama_server}"` : '');
  const vd = v.verdict, out = v.outputs || {}, when = v.updated || v.built || v.created, busy = wsBusy('rebuild:' + slug);
  return `<div class="ws-var"><div class="grow"><b>${esc(v.name || slug)}</b> ${v.method ? `<span class="badge">${esc(v.method)}</span>` : ''} ${vd ? `<span class="badge ${vd.promote ? 'ok' : 'warn'}">${vd.promote ? PT('kept', 'promoted') : last.promoted && last.forced ? PT('kept with Force', 'promoted (forced)') : PT('not kept', 'not promoted')}</span>` : ''}
    <span class="c">${esc(mname || '?')}${packs.length ? ' + ' + packs.map(esc).join(', ') : ''}${when ? ' · ' + wsWhen(when) : ''}${out.ollama ? ` · <span class="mono">ollama run ${esc(out.ollama)}</span>` : ''}${v.method === 'local-lora' && (out.adapter || out.llama_server) ? ` · an adapter next to the model file` : ''}</span></div>
    ${v.method === 'local-lora' && start ? `<button class="btn sm" data-copy="${esc(start)}" title="Run it in a terminal: it starts llama-server with the model file and the adapter">Copy the start command</button>` : ''}
    <button class="btn sm" data-ws="loadVariant" data-slug="${esc(slug)}" title="Put this variant’s model file, packs and name back into the steps above">Use these settings</button>
    <button class="btn sm primary" data-ws="rebuild" data-slug="${esc(slug)}" data-wsjob="rebuild:${esc(slug)}" data-busy="Rebuilding" ${busy ? 'disabled' : ''}>${busy ? '<span class="spin"></span> Rebuilding…' : 'Rebuild on a new model file…'}</button></div>`;
}
function wsVariantsHtml() {
  const W = S.ws, vs = W.variants || [];
  return `<div class="panel-h"><span><b class="stepn">5</b> ${PT('My variants', 'Variants')}</span><span class="r">${vs.length}</span></div><div class="pb">
    ${W.errs.variants ? `<div class="dim" style="margin-bottom:6px">${esc(W.errs.variants)}</div>` : ''}
    ${vs.length ? vs.map(wsVariantRow).join('') : `<div class="muted">${PT('None yet. Each variant you build is listed here with its recipe (model file, packs, settings), so when a newer model comes out you can rebuild it on that file in one click.', 'No recipes yet.')}</div>`}
  </div>`;
}
/* ---- lists only newer engines have (bench reports, LoRA recipes, cloud providers and jobs). They load on their own;
   an engine without the route is said where the list is shown, never as a toast on every visit. */
const WS_EXTRA = { reports: '/godot/bench', recipes: '/lora/recipes', providers: '/lora/cloud/providers', cjobs: '/lora/cloud/jobs' };
const wsArr = (r, k) => (Array.isArray(r) ? r : r && Array.isArray(r[k]) ? r[k] : []);
async function wsFetchExtra(k) {
  const W = S.ws;
  try {
    const r = await wsApi(WS_EXTRA[k]);
    if (k === 'reports') W.bench.reports = wsArr(r, 'reports');
    else if (k === 'recipes') W.lora.recipes = wsArr(r, 'recipes');
    else if (k === 'providers') W.lora.providers = wsArr(r, 'providers');
    else if (k === 'cjobs') W.lora.jobs = wsArr(r, 'jobs');
    delete W.extra[k];
  } catch (e) { W.extra[k] = e.message; }
}
async function wsLoraLoad(force) {
  const L = S.ws.lora;
  if (L._loading || (L._loaded && !force)) return;
  L._loading = true;
  await Promise.all(['recipes', 'providers', 'cjobs'].map(wsFetchExtra));
  L._loading = false; L._loaded = true;
  if (!L.recipe && (L.recipes || []).length) L.recipe = L.recipes[0].slug || '';
  wsPart('lora');
}
const wsFile = (p) => String(p || '').split(/[\\/]/).pop();
const wsSize = (b) => (b == null || !isFinite(b) ? '?' : b < 1000 ? `${b} bytes` : b < 1e6 ? `${Math.round(b / 1e3)} KB` : wsGB(b));
const wsCopyRow = (cmd, label) => `<div class="ws-cmd">${label ? `<span class="ws-cmd-l">${esc(label)}</span>` : ''}<code>${esc(cmd)}</code><button class="btn sm" data-copy="${esc(cmd)}">Copy</button></div>`;
// to one decimal, as the verdict's reasons say it (9.5%, not 10%)
const wsPct1 = (a) => (a == null || !isFinite(a) ? '—' : `${Math.round(a * 1000) / 10}%`);
const wsPts = (d) => (d == null || !isFinite(d) ? '—' : `${d > 0 ? '+' : ''}${Math.round(d * 1000) / 10} pts`);
function wsPathRow(label, p) {
  if (!p) return '';
  return `<div class="ws-pathrow"><span class="dim">${esc(label)}</span> <span class="mono" title="${esc(p)}">${esc(wsTail(p))}</span>${wsNative('revealPath') ? ` · <a href="#" data-reveal="${esc(p)}">show in folder</a>` : ''} <button class="ibtn" data-copy="${esc(p)}" title="Copy the path">⧉</button></div>`;
}

/* ---- More Godot knowledge (the official manual, demo projects, game feel, the suite's reference answers) */
// game_feel.TOPICS, until the engine's checklist sends its own list
const WS_FEEL_TOPICS = [['character', 'Character'], ['camera', 'Camera'], ['controls', 'Controls'], ['feedback', 'Feedback and juice'], ['readability', 'Readability'], ['physics', 'Physics setup'], ['performance', 'Performance feel'], ['level', 'Level and difficulty'], ['accessibility', 'Accessibility']];
function wsRefTarget() {
  const W = S.ws, ks = (W.packs || []).map(wsKey);
  if (W.more.refPack && ks.includes(W.more.refPack)) return W.more.refPack;
  const docs = (W.packs || []).find((p) => /godot 4\.\d+ \(official docs\)/i.test(p.name || ''));
  return [...W.picked][0] || (docs && wsKey(docs)) || ks[0] || '';
}
function wsMoreFormHtml() {
  const W = S.ws, M = W.more, ps = W.packs || [], noGodot = !!(W.godot && W.godot.available === false), ref = wsRefTarget();
  const btn = (a, kind, label, busyLabel, off) => { const busy = wsBusy(kind); return `<button class="btn" data-ws="${a}" data-wsjob="${kind}" data-busy="${busyLabel}" ${busy || off ? 'disabled' : ''}>${busy ? `<span class="spin"></span> ${busyLabel}…` : label}</button>`; };
  const row = (title, dsc, ctl, b) => `<div class="ws-more-row"><div class="grow"><b>${title}</b><span>${dsc}</span>${ctl ? `<div class="ws-row">${ctl}</div>` : ''}</div>${b}</div>`;
  const checklist = M.checklistOpen ? `<div class="ws-checklist"><div class="ws-row"><span class="muted">Topic</span><select id="wsFeelTopic"><option value="">All topics</option>${(M.topics || WS_FEEL_TOPICS).map(([k, t]) => `<option value="${k}" ${M.topic === k ? 'selected' : ''}>${esc(t)}</option>`).join('')}</select>${M.checklist ? `<button class="btn sm" data-copy="${esc(M.checklist)}">Copy the checklist</button>` : ''}</div>
    ${M.checklistBusy ? '<div class="dim"><span class="spin"></span> Reading the checklist…</div>' : M.checklistErr ? `<div class="ws-err">${esc(M.checklistErr)}</div>` : M.checklist != null ? `<pre class="ws-pre">${esc(M.checklist)}</pre>` : ''}</div>` : '';
  return `<div class="ws-form"><h4>More Godot knowledge</h4>
    <div class="muted">${PT('Each of these comes from Godot itself or is written for Periscope. No model reads anything here, so nothing leaves this computer (the demos are downloaded from Godot’s GitHub).', 'Seeders: no teacher, no model; demos are cloned from godotengine/godot-demo-projects.')}</div>
    ${row('Best practices (official manual)', PT('The manual’s best-practice pages (scene organisation, when to use what, the GDScript style guide…) as facts, test questions and code samples, added to “Godot 4.8 (official docs)”.', 'POST /packs/seed/godot-manual: admonitions, naming-table rows and rule sentences → facts + probes; samples checked by Godot when it is installed.'), '', btn('seedManual', 'manual', 'Add best practices', 'Adding'))}
    ${row('Official demo projects', PT('Godot’s own demo projects: every script becomes a sample that Godot checks inside its project, and the good ones become good answers. Demos made for Godot 3 are refused and listed.', 'POST /packs/seed/godot-demos: scripts → samples (Godot-checked per project) → behaviours; other major versions refused.'),
      `<select id="wsDemos"><option value="curated" ${M.demos === 'curated' ? 'selected' : ''}>${PT('The curated gameplay demos', 'curated')}</option><option value="all" ${M.demos === 'all' ? 'selected' : ''}>${PT('Every demo (slower)', 'all')}</option></select><label class="muted"><input type="checkbox" id="wsDemosRefresh" ${M.refresh ? 'checked' : ''}> ${PT('Download them again', 'refresh')}</label>`,
      btn('seedDemos', 'demos', 'Add official demos', 'Importing'))}
    ${row('Game feel & 3Cs', PT('Notes on how a game feels to play (coyote time, jump buffering, camera smoothing, screen shake…), each with a Godot 4 way to do it, in their own pack “Game feel & 3Cs”. You review them before they’re used, unless you confirm them all now.', 'POST /packs/seed/game-feel: curated catalog → facts (proposed unless confirm), probes, feel-task references.'),
      `<label class="muted"><input type="checkbox" id="wsFeelConfirm" ${M.confirm ? 'checked' : ''}> ${PT('Confirm them all now', 'confirm')}</label><a href="#" data-ws="checklist">${M.checklistOpen ? 'Hide the review checklist' : 'Read the review checklist'}</a>`,
      btn('seedFeel', 'feel', 'Add game feel', 'Adding'))}
    ${checklist}
    ${row('Reference answers', PT('The Godot suite’s own good scripts, each paired with the mistake it fixes, as good answers in the pack you choose. Godot confirms each one first.', 'POST /packs/{key}/godot/seed-references: suite references → preference pairs, verified by Godot.'),
      ps.length ? `<span class="muted">Into</span><select id="wsRefPack">${ps.map((p) => `<option value="${esc(wsKey(p))}" ${wsKey(p) === ref ? 'selected' : ''}>${esc(p.name || wsKey(p))}</option>`).join('')}</select><label class="muted"><input type="checkbox" id="wsRefVerify" ${M.verify ? 'checked' : ''}> ${PT('Godot confirms each one', 'verify')}</label>` : '<span class="dim">Make a pack first (the Godot docs, for example).</span>',
      btn('seedRefs', 'refs', 'Add reference answers', 'Adding', !ps.length))}
    ${noGodot ? `<div class="ws-rules">${PT('Godot isn’t installed yet. The demos and the reference answers need it to check scripts (click “Install Godot 4.8” above first); the best practices and game-feel notes are added without it, their code left unchecked.', 'Godot not found: demos and references need it; manual/game-feel run unchecked.')}</div>` : ''}
    <div class="ws-row"><button class="btn" data-ws="closeForm">Close</button></div></div>`;
}

/* ---- Check a script: Godot's own check (types enforced, if you like) + the quick static scan */
const WS_STRICT = [['typed', 'Typed', 'typed', 'Untyped declarations and unsafe access fail the check'], ['all', 'All warnings', 'all', 'Typed, plus unused, shadowed and unreachable code, integer division…'], ['off', 'Plain', 'off', 'Only what Godot refuses by default; its editor warnings are listed']];
const WS_SEV = { error: 'bad', warning: 'warn', info: '' };
function wsFindHtml(f, kind) {
  const line = f.line == null ? null : +f.line, sev = f.severity || (kind === 'error' ? 'error' : kind === 'warning' ? 'warning' : 'info');
  return `<li class="ws-find" ${line ? `data-wsline="${line}"` : ''}><span class="ws-find-l mono">${line ? `line ${line}` : f.in_added_code ? 'added code' : '—'}</span><span class="badge ${WS_SEV[sev] ?? ''}">${esc(f.rule || f.code || f.kind || sev)}</span><span class="grow">${esc(f.message || f.found || '')}${f.hint ? `<span class="ws-hint">${esc(f.hint)}</span>` : ''}</span></li>`;
}
function wsCodeViewHtml(code, marks) {
  const lines = String(code).split('\n'), MAX = 3000;
  const rows = lines.slice(0, MAX).map((t, i) => { const m = marks[i + 1]; return `<div class="ws-cl ${m ? 'm-' + m.sev : ''}" id="wsL${i + 1}" ${m ? `title="${esc(m.text)}"` : ''}><span>${i + 1}</span><code>${esc(t) || ' '}</code></div>`; });
  return `<div class="ws-code">${rows.join('')}</div>${lines.length > MAX ? `<div class="dim ws-note">Lines after ${fmt(MAX)} aren’t drawn here (${fmt(lines.length - MAX)} more); the findings above cover the whole script.</div>` : ''}`;
}
function wsCheckResultHtml() {
  const W = S.ws, C = W.check;
  if (C.for == null) return '';
  const G = C.godot, Lr = C.lint, marks = {}, rank = { error: 3, warning: 2, info: 1 };
  const mark = (line, sev, text) => { if (!line) return; const m = marks[line]; if (!m || rank[sev] > rank[m.sev]) marks[line] = { sev, text: m ? `${text}\n${m.text}` : text }; else m.text += `\n${text}`; };
  let gh = '';
  if (C.godotErr) gh = `<div class="ws-err">${PT('Godot couldn’t check it', 'Godot check failed')}: ${esc(C.godotErr)}</div>`;
  else if (G === 'skipped') gh = `<div class="dim">${PT('Godot didn’t check it: it isn’t installed here.', 'Godot check skipped (not installed).')}</div>`;
  else if (G && typeof G === 'object') {
    const errs = Array.isArray(G.errors) ? G.errors : [], warns = (Array.isArray(G.warnings) ? G.warnings : []).filter((w) => w.level !== 'error'), g3 = Array.isArray(G.godot3) ? G.godot3 : [];
    const lvl = (G.strict && G.strict.level) || C.forStrict;
    errs.forEach((e) => mark(e.line, 'error', `${e.code || e.kind || 'error'}: ${e.message}`));
    warns.forEach((w) => mark(w.line, 'warning', `${w.code || 'warning'}: ${w.message}`));
    const summary = G.summary || (G.ok ? `${lvl || 'plain'}: passed` : `${lvl || 'plain'}: ${errs.length} error${errs.length === 1 ? '' : 's'}`);
    gh = `<div class="ws-chk-h"><span class="badge ${G.ok ? 'ok' : 'bad'}">${G.ok ? PT('Godot accepts it', 'ok') : PT('Godot refuses it', 'not ok')}</span><span class="dim mono">${esc(summary)}</span>${G.timed_out ? '<span class="badge warn">timed out</span>' : ''}</div>
      ${errs.length ? `<ul class="ws-finds">${errs.map((e) => wsFindHtml(e, 'error')).join('')}</ul>` : ''}
      ${warns.length ? `<div class="sub-h">${PT('Warnings Godot listed (they don’t fail it at this level)', 'warnings (listed)')} · ${warns.length}</div><ul class="ws-finds">${warns.map((w) => wsFindHtml({ ...w, severity: 'warning' }, 'warning')).join('')}</ul>` : ''}
      ${g3.length ? `<div class="sub-h">${PT('Godot 3 habits', 'godot3')} · ${g3.length}</div><ul class="ws-finds">${g3.map((x) => wsFindHtml({ line: x.line, rule: 'godot 3', message: x.found, hint: x.hint, severity: x.strong ? 'error' : 'info' })).join('')}</ul>` : ''}
      ${G.extends_added ? `<div class="dim ws-note">${PT('It had no “extends” line, so Periscope checked it as', 'extends added:')} <span class="mono">${esc(G.extends_added === true ? 'guessed' : G.extends_added)}</span>.</div>` : ''}`;
  }
  let lh = '';
  if (C.lintErr) lh = `<div class="ws-err">${PT('The quick scan failed', 'lint failed')}: ${esc(C.lintErr)}</div>`;
  else if (Lr) {
    const fs = Array.isArray(Lr.findings) ? Lr.findings : Array.isArray(Lr) ? Lr : [];
    const cn = Lr.counts || fs.reduce((a, f) => { a[f.severity] = (a[f.severity] || 0) + 1; return a; }, {});
    fs.forEach((f) => mark(f.line, f.severity || 'info', `${f.rule}: ${f.message}`));
    lh = `<div class="ws-chk-h"><span class="badge ${fs.some((f) => f.severity === 'error') ? 'bad' : fs.length ? 'warn' : 'ok'}">${fs.length ? PT(`${fs.length} thing${fs.length === 1 ? '' : 's'} to look at`, `${fs.length} finding(s)`) : PT('Nothing found', 'clean')}</span><span class="dim">${['error', 'warning', 'info'].map((s) => `${cn[s] || 0} ${s}${(cn[s] || 0) === 1 ? '' : 's'}`).join(' · ')}</span></div>
      ${fs.length ? `<ul class="ws-finds">${fs.map((f) => wsFindHtml(f)).join('')}</ul>` : ''}`;
  }
  const n = Object.keys(marks).length;
  return `<div class="ws-result ws-chk">${C.for !== C.code ? `<div class="dim ws-note">${PT('You changed the script since this check: check it again to update these.', 'stale: code changed')}</div>` : ''}
    <div class="sub-h">${PT('Godot', 'godot --check-only')}${C.forStrict ? ` · ${esc(C.forStrict)}` : ''}</div>${gh || '<div class="dim"><span class="spin"></span> Godot is checking…</div>'}
    <div class="sub-h">${PT('Quick scan (Godot 4 mistakes that load fine)', 'godot_lint')}</div>${lh || '<div class="dim"><span class="spin"></span> Scanning…</div>'}
    <details class="ws-more" ${n ? 'open' : ''}><summary>${PT('The script', 'source')}${n ? `, ${n} line${n === 1 ? '' : 's'} marked` : ''}</summary>${wsCodeViewHtml(C.for, marks)}</details></div>`;
}
function wsCheckFormHtml() {
  const W = S.ws, C = W.check, g = W.godot;
  return `<div class="ws-form"><h4>Check a script</h4>
    <div class="muted">${PT('Paste GDScript or open a .gd file. Godot checks that it loads (with types enforced, if you like), and a quick scan flags Godot 4 mistakes that load fine but make games wrong: direction, delta, Godot 3 names, node paths. Each finding has its line, the rule and how to fix it.', 'POST /godot/check {code, strict, extends: auto, fragment: auto} + POST /godot/lint {code}.')}</div>
    <textarea class="inp" id="wsCheckCode" rows="9" placeholder="extends CharacterBody3D&#10;&#10;func _physics_process(delta: float) -> void:&#10;    …" spellcheck="false">${esc(C.code)}</textarea>
    <div class="ws-row"><label class="btn sm ws-file" title="Open a GDScript file from your disk">Open a .gd file…<input type="file" id="wsCheckFile" accept=".gd,.gdscript,.txt" hidden></label>${C.file ? `<span class="dim mono">${esc(C.file)}</span>` : ''}
      <span class="muted">${PT('How strict', 'strict')}</span><select id="wsCheckStrict" title="${esc((WS_STRICT.find(([k]) => k === C.strict) || [])[3] || '')}">${WS_STRICT.map(([k, plain, tech, why]) => `<option value="${k}" title="${esc(why)}" ${C.strict === k ? 'selected' : ''}>${esc(PT(plain, tech))}</option>`).join('')}</select>
      <button class="btn primary" data-ws="checkScript" ${C.busy ? 'disabled' : ''}>${C.busy ? '<span class="spin"></span> Checking…' : 'Check'}</button><button class="btn" data-ws="closeForm">Close</button></div>
    ${g && g.available === false ? `<div class="ws-rules">${PT('Godot isn’t installed here, so only the quick scan runs. Click “Install Godot 4.8” above to have Godot check it too.', 'Godot not found: lint only.')}</div>` : ''}
    <div class="ws-rules">${esc((WS_STRICT.find(([k]) => k === C.strict) || [])[3] || '')}.${C.strict === 'typed' || C.strict === 'all' ? ` ${PT('“Typed” is stricter than “correct”: plenty of working Godot 4 code reads Variants. Use it to see how typed a script is, not as proof it is wrong.', 'typed ⊋ correct: record it, don’t reject on it.')}` : ''}</div>
    ${wsCheckResultHtml()}
  </div>`;
}

/* ---- packs built from books you own, asked of a model outside your machines: the engine refuses (403) unless
   "allow_hosted", judged like a book reader (books.reader_privacy: the URL and model name). One shared note + box.
   The job then asks Vision about its routes too (books._privacy): a Vision route counts as yours only when Vision
   says it is private. When the engine refuses a target this screen took for local, the refusal is kept (signature +
   the host it named) and brings up the same box for that host, as the book form does. */
function wsHosted(targets, packKeys, unknownPacks, refused) {
  const W = S.ws, personal = packKeys.filter((k) => { const p = (W.packs || []).find((x) => wsKey(x) === k); return p && wsPersonal(p); });
  const all = targets.filter((t) => t.base_url).map((t) => ({ ...t, pv: wsReaderPrivacy(t) }));
  // what a refusal and a consent are tied to: these packs, these servers and models
  const base = `${[...packKeys].sort().join(',')}#${all.map((t) => `${t.role}|${t.base_url}|${t.model || ''}`).join(',')}`;
  const R = refused && refused.sig === base ? refused : null;
  const books = personal.length > 0 || !!unknownPacks;
  const hosted = books ? all.filter((t) => !t.pv.local) : [], vision = books ? all.filter((t) => t.pv.local && t.pv.warning) : [];
  const needs = hosted.length > 0 || !!R;
  const hosts = [...new Set([...hosted.map((t) => t.pv.host || t.base_url), ...(R && R.host ? [R.host] : [])])];
  return { personal, unknownPacks: !!unknownPacks, hosted, vision, refused: R, base, needs, hosts, sig: needs ? `${base}${hosted.length ? '#hosted' : ''}${R ? `+${R.host || '?'}` : ''}` : '' };
}
// The engine's refusal to send text from books you own to a model outside your machines (jobs.require_private_targets:
// "… and the <role> at <host> is outside your machines: … allow a hosted model (… "allow_hosted": true)"), or null.
function wsHostedRefusal(msg) {
  msg = String(msg || '');
  if (!/allow_hosted/.test(msg) || !/outside your machines|hosted/i.test(msg)) return null;
  const m = /\band the (.+?) at (\S+?) is outside your machines/.exec(msg);
  return { role: m ? m[1] : '', host: m ? m[2] : '', text: msg };
}
// books' warning speaks of "book pages": said of `what` instead, as jobs._reworded does
const wsReworded = (s, what) => String(s || '').replace(/Book pages/g, what[0].toUpperCase() + what.slice(1)).replace(/book pages/g, what);
function wsHostedHtml(H, what, id, okFor) {
  const who = H.personal.length ? `${H.personal.map((k) => `“${esc(wsPackName(k))}”`).join(', ')} ${H.personal.length === 1 ? 'holds' : 'hold'} text from books you own`
    : H.unknownPacks ? 'The saved report’s packs may hold text from books you own' : 'The engine says a ticked pack holds text from books you own';
  if (H.needs) {
    const lines = [
      ...(H.hosted.length ? [`${who}, and ${H.hosted.map((t) => `the ${esc(t.role)} at <b>${esc(t.pv.host || t.base_url)}</b>`).join(' and ')} ${H.hosted.length === 1 ? 'is' : 'are'} outside your machines. ${esc(wsReworded(H.hosted[0].pv.warning, what))}`] : []),
      ...(H.refused ? [`${H.hosted.length ? '' : `${who}. `}The engine refused: ${esc(H.refused.text)}`] : []),
    ];
    const hosts = H.hosts.map((h) => `<b>${esc(h)}</b>`).join(', ') || 'that server';
    return `<div class="ws-priv hosted">${lines.map((x) => `<div>${x}</div>`).join('')}
    Periscope won’t send ${what} there unless you allow it. Better: use a model on your own machines, or untick those packs.
    <label style="display:block;margin-top:6px"><input type="checkbox" id="${id}" data-sig="${esc(H.sig)}" ${okFor === H.sig ? 'checked' : ''}> I understand: send ${what} from books I own to ${hosts}</label></div>`;
  }
  // a server on your machines that may forward elsewhere (Vision's API server): said before the run, as the book form does
  if (H.vision.length) return `<div class="ws-priv vision">${who}. ${H.vision.map((t) => `The ${esc(t.role)}: ${esc(wsReworded(t.pv.warning, what))}`).join(' ')} Before anything is sent, the engine asks Vision whether that route is private; if Vision says it isn’t, or can’t say, nothing is sent and you are asked here.</div>`;
  return '';
}
const wsBenchHosted = () => { const B = S.ws.bench; return B.conds.some((c) => c.includes('retrieval')) ? wsHosted([{ role: 'model being benchmarked', base_url: B.url.trim(), model: B.model.trim() }], [...S.ws.picked], false, B.refused) : wsHosted([], []); };
function wsJudgeTargets() {
  const J = S.ws.lora.judge, url = J.url.trim(), model = J.model.trim();
  if (J.mode === 'two') return [{ role: 'base model', base_url: url, model }, { role: 'adapter model', base_url: J.aurl.trim() || url, model: J.amodel.trim() || model }];
  return [{ role: J.mode === 'against' ? 'model being judged' : 'base model', base_url: url, model }];
}
const wsJudgeHosted = () => { const J = S.ws.lora.judge; return wsHosted(wsJudgeTargets(), J.mode === 'against' ? [] : [...S.ws.picked], J.mode === 'against', J.refused); };

/* ---- Godot benchmark: how good is my model at Godot, and does context fix it? */
const WS_BCONDS = [['closed', 'On its own', 'closed'], ['rules', 'With the Godot rules', 'rules'], ['retrieval', 'With your packs’ facts', 'retrieval'], ['rules+retrieval', 'Rules and facts', 'rules+retrieval']];
const WS_KINDS = [['openai', 'OpenAI-style server'], ['llama-server', 'llama.cpp llama-server'], ['tensorfold', 'Tensorfold']];
function wsCats() {
  const out = new Map();
  for (const t of S.ws.tasks || []) { const c = t.category || 'other'; if (!out.has(c)) out.set(c, []); out.get(c).push(t); }
  return [...out].map(([name, tasks]) => ({ name, tasks }));
}
function wsBenchTasks() { const B = S.ws.bench, ts = S.ws.tasks || []; return B.category ? ts.filter((t) => (t.category || 'other') === B.category) : ts; }
const wsReportName = (r) => r.id || r.name || wsFile(r.path || r.saved || '');
function wsRateCell(rate, passed, answered, extra) {
  if (rate === undefined && passed === undefined) return '<td class="dim">—</td>';
  return `<td class="num" ${extra ? `title="${esc(extra)}"` : ''}><span class="ws-rate" style="--r:${rate == null ? 0 : clamp(rate)}">${wsPct(rate)}</span> <span class="dim">${passed ?? '?'}/${answered ?? '?'}</span></td>`;
}
function wsBenchReportHtml(r) {
  const conds = Array.isArray(r.conditions) ? r.conditions : [], T = r.tasks || {}, info = r.task_info || {}, tot = r.totals || {}, ov = r.overall || {};
  const label = (c) => { const x = WS_BCONDS.find(([k]) => k === c); return x ? PT(x[1], x[2]) : c; };
  const head = `<tr><th></th>${conds.map((c) => `<th class="num">${esc(label(c))}</th>`).join('')}</tr>`;
  const pains = Object.entries(r.by_pain_point || {});
  const counts = [['ran', 'scripts Godot ran', 'ran'], ['no_code', 'replies with no code', 'no_code'], ['empty', 'empty once thinking was removed', 'empty'], ['cut_off', 'cut off at max tokens', 'cut_off'], ['didnt_load', 'code that didn’t load', 'didnt_load'], ['request_errors', 'requests that failed', 'request_errors'], ['godot_errors', 'Godot couldn’t judge', 'godot_errors'], ['environment_errors', 'the task’s own test fails here', 'environment_errors']];
  const sk = r.skipped || {}, skipped = [...(sk.conditions || []).map((s) => `${s.condition}: ${s.why}`), ...(sk.tasks || []).map((s) => `task ${s.task}: ${s.why}`)];
  const notes = Array.isArray(r.notes) ? r.notes : [];
  const st = r.settings || {};
  return `<div class="ws-result ws-bench-rep"><div class="exp-h"><b>${esc(r.model || 'model')}</b><span class="dim">${r.godot_version ? `Godot ${esc(r.godot_version)} · ` : ''}${st.n ? `${st.n} ${st.n === 1 ? 'try' : 'tries'} per task · ` : ''}${r.at ? wsWhen(r.at) : ''}</span></div>
    ${r.summary ? `<pre class="ws-pre ws-sum">${esc(r.summary)}</pre>` : ''}
    ${(r.privacy_warnings || []).length ? `<div class="ws-warn"><b>Privacy</b><ul>${r.privacy_warnings.map((x) => `<li>${esc(x)}</li>`).join('')}</ul></div>` : ''}
    ${conds.map((c) => { const t = tot[c] || {}, a = ov[c]; return `<div class="ws-score"><span>${esc(label(c))}</span><span class="bar"><i style="width:${a == null ? 0 : clamp(a) * 100}%"></i></span><b class="mono">${wsPct(a)}</b><span class="dim mono">${t.passed ?? '?'}/${t.answered ?? '?'}</span></div>`; }).join('')}
    ${pains.length ? `<div class="sub-h">${PT('By pain point', 'by_pain_point')}</div><table class="ws-tbl">${head}${pains.map(([cat, row]) => `<tr><td>${esc(cat)} <span class="dim">(${(row.tasks || []).length})</span></td>${conds.map((c) => wsRateCell((row.rate || {})[c], (row.passed || {})[c], (row.answered || {})[c])).join('')}</tr>`).join('')}</table>` : ''}
    <details class="ws-more"><summary>${PT('By task', 'per task')} (${Object.keys(T).length})</summary><table class="ws-tbl">${head}${Object.entries(T).map(([tid, rows]) => `<tr><td>${esc((info[tid] || {}).title || tid)}</td>${conds.map((c) => { const x = rows[c]; if (!x) return '<td class="dim">—</td>'; const fc = Object.entries(x.failed_checks || {}).sort((a, b) => b[1] - a[1]).map(([k, n]) => `${k} ×${n}`).join(', '); return wsRateCell(x.rate, x.passed, x.answered, fc ? `failed checks: ${fc}` : ''); }).join('')}</tr>`).join('')}</table></details>
    <details class="ws-more"><summary>${PT('What happened to every try', 'counts per condition')}</summary><table class="ws-tbl">${head}${counts.map(([k, plain, tech]) => `<tr><td>${esc(PT(plain, tech))}</td>${conds.map((c) => `<td class="num">${(tot[c] || {})[k] ?? '—'}</td>`).join('')}</tr>`).join('')}</table></details>
    ${skipped.length ? `<div class="ws-warn"><b>Skipped</b><ul>${skipped.map((x) => `<li>${esc(x)}</li>`).join('')}</ul></div>` : ''}
    ${notes.length ? `<div class="sub-h">Notes · ${notes.length}</div><ul class="ws-list">${notes.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>` : ''}
    ${wsPathRow('Saved as', r.saved)}</div>`;
}
function wsBenchPastHtml() {
  const W = S.ws, B = W.bench, rs = B.reports;
  const h = `<div class="sub-h">${PT('Saved reports', 'list_reports')}${rs ? ` · ${rs.length}` : ''}</div>`;
  if (W.extra.reports) return h + `<div class="dim">${esc(W.extra.reports)}</div>`;
  if (!rs) return h + '<div class="dim"><span class="spin"></span> Reading saved reports…</div>';
  if (!rs.length) return h + `<div class="muted">${PT('None yet. Every run is saved, so you can compare before and after a variant or a LoRA.', 'No reports yet.')}</div>`;
  const good = rs.filter((r) => !r.error), names = good.map(wsReportName);
  const opt = (sel) => good.map((r) => { const n = wsReportName(r); return `<option value="${esc(n)}" ${sel === n ? 'selected' : ''}>${esc(r.model || '?')} · ${esc(String(r.at || r.created || '').replace('T', ' ').slice(0, 16))}</option>`; }).join('');
  const a = names.includes(B.a) ? B.a : names[1] || names[0] || '', b = names.includes(B.b) ? B.b : names[0] || '';
  return h + `<div class="ws-reports">${rs.map((r) => {
    if (r.error) return `<div class="ws-var"><div class="grow"><b>${esc(wsFile(r.path))}</b><span class="c">${PT('can’t be read', 'unreadable')}: ${esc(r.error)}</span></div></div>`;
    const n = wsReportName(r), ov = r.overall || {}, open = B.open === n;
    return `<div class="ws-var ${open ? 'on' : ''}"><div class="grow"><b>${esc(r.model || '?')}</b> <span class="dim">${r.at || r.created ? wsWhen(r.at || r.created) : ''}${r.tasks ? ` · ${r.tasks} task${r.tasks === 1 ? '' : 's'}` : ''}</span>
      <span class="c">${(r.conditions || Object.keys(ov)).map((c) => `${esc(c)} ${wsPct(ov[c])}`).join(' · ')}</span></div>
      <button class="btn sm" data-ws="openReport" data-name="${esc(n)}" ${open || wsBusy('open:' + n) ? 'disabled' : ''}>${open ? 'Shown above' : 'Open'}</button></div>`;
  }).join('')}</div>
    ${good.length > 1 ? `<div class="ws-row ws-cmp"><span class="muted">${PT('Compare', 'compare')}</span><select id="wsCmpA">${opt(a)}</select><span class="muted">${PT('with', '→')}</span><select id="wsCmpB">${opt(b)}</select><button class="btn" data-ws="compareReports" ${B.cmpBusy ? 'disabled' : ''}>${B.cmpBusy ? '<span class="spin"></span> Comparing…' : 'Compare'}</button></div>` : ''}`;
}
function wsBenchCmpHtml(c) {
  const conds = Array.isArray(c.conditions) ? c.conditions : [], ov = c.overall || {}, T = c.tasks || {};
  const dcell = (x) => `<td class="num ${x && x.delta > 0 ? 'up' : x && x.delta < 0 ? 'down' : ''}">${x ? `${wsPct(x.a)} → ${wsPct(x.b)} <b>${wsPts(x.delta)}</b>` : '—'}</td>`;
  const head = `<tr><th></th>${conds.map((k) => `<th class="num">${esc(k)}</th>`).join('')}</tr>`;
  const title = (t) => ((S.ws.tasks || []).find((x) => x.id === t) || {}).title || t;
  const mv = (x) => `<li>${esc(title(x.task))} · ${esc(x.condition)}: <b>${wsPts(x.delta)}</b> <span class="dim">(${esc(x.a_passed)} → ${esc(x.b_passed)})</span></li>`;
  const moves = (xs, label) => xs.length ? `<div class="sub-h">${label} · ${xs.length}</div><ul class="ws-list">${xs.slice(0, WS_SHOW).map(mv).join('')}</ul>${xs.length > WS_SHOW ? `<details class="ws-more"><summary>Show the other ${xs.length - WS_SHOW}</summary><ul class="ws-list">${xs.slice(WS_SHOW).map(mv).join('')}</ul></details>` : ''}` : '';
  const only = [['only_in_a', 'Only in the first'], ['only_in_b', 'Only in the second']].map(([k, t]) => { const o = c[k] || {}; const xs = [...(o.tasks || []).map((x) => `task ${x}`), ...(o.conditions || []).map((x) => `condition ${x}`)]; return xs.length ? `<div class="dim ws-note">${t}: ${xs.map(esc).join(', ')}</div>` : ''; }).join('');
  return `<div class="ws-result"><div class="exp-h"><b>${esc((c.a || {}).model || 'A')} → ${esc((c.b || {}).model || 'B')}</b><span class="dim">${(c.a || {}).at ? wsWhen(c.a.at) : ''} → ${(c.b || {}).at ? wsWhen(c.b.at) : ''}</span><button class="ibtn" data-ws="closeCmp" title="Dismiss">✕</button></div>
    <table class="ws-tbl">${head}<tr><td>${PT('All tasks', 'overall')}</td>${conds.map((k) => dcell(ov[k])).join('')}</tr></table>
    ${moves(c.improved || [], PT('Better', 'improved'))}
    ${moves(c.worse || [], PT('Worse', 'worse'))}
    <details class="ws-more"><summary>${PT('Every task, with the checks that changed', 'per task: delta, fixed_checks, new_failures')}</summary><table class="ws-tbl">${head}${Object.entries(T).map(([tid, rows]) => `<tr><td>${esc(title(tid))}</td>${conds.map((k) => { const x = rows[k]; if (!x) return '<td class="dim">—</td>'; const ch = x.checks_compared === false ? `<span class="ws-hint">${esc(x.checks_note || 'checks not compared')}</span>` : `${(x.fixed_checks || []).length ? `<span class="ws-hint up">fixed: ${esc(x.fixed_checks.join(', '))}</span>` : ''}${(x.new_failures || []).length ? `<span class="ws-hint down">now failing: ${esc(x.new_failures.join(', '))}</span>` : ''}`; return `<td class="num ${x.delta > 0 ? 'up' : x.delta < 0 ? 'down' : ''}">${esc(x.a_passed)} → ${esc(x.b_passed)} <b>${wsPts(x.delta)}</b>${ch}</td>`; }).join('')}</tr>`).join('')}</table></details>
    ${only}${(c.notes || []).length ? `<div class="ws-warn"><b>${PT('Not quite like for like', 'notes')}</b><ul>${c.notes.map((x) => `<li>${esc(x)}</li>`).join('')}</ul></div>` : ''}</div>`;
}
// How many scripts the run asks for, from the same wsCount the request uses (redrawn as the box is typed in).
function wsBenchCountHtml() {
  const W = S.ws, B = W.bench, tasks = wsBenchTasks(), N = wsCount('bench', B.n);
  if (!tasks.length) return W.errs.tasks ? esc(W.errs.tasks) : 'No tasks listed by the engine.';
  if (N.why) return `<span class="ws-bad">${esc(N.why)}</span>`;
  const tries = tasks.length * B.conds.length * N.n;
  return `${PT('up to', '≤')} ${fmt(tries)} script${tries === 1 ? '' : 's'} (${tasks.length} task${tasks.length === 1 ? '' : 's'} × ${B.conds.length} × ${N.n}${N.dflt ? PT(' tries, the default', ' (default)') : ''}), each judged by Godot`;
}
function wsBenchHtml() {
  const W = S.ws, B = W.bench, busy = wsBusy('bench'), cats = wsCats(), packs = [...W.picked], tasks = wsBenchTasks();
  const retr = B.conds.some((c) => c.includes('retrieval'));
  return `<div class="panel-h"><span>${PT('Godot benchmark', 'Godot bench')}</span><span class="r">${PT('how good is my model at Godot, and does context fix it?', 'godot-bench/1 · Godot judges every script')}</span></div><div class="pb">
    <div class="muted" style="margin-bottom:9px">${PT('Your model writes a script for each Godot task, a few times, on its own and with help (the Godot rules, your packs’ facts). Godot runs every script and its checks decide. Run it before and after a variant or a LoRA to see what changed.', 'tasks × conditions × n tries; godot.run_task judges each script; rates leave out request, Godot and environment errors.')}</div>
    <div class="ws-bform">
      <label><span>${PT('Server', 'target URL')}</span><input class="inp mono" id="wsBenchUrl" value="${esc(B.url)}" placeholder="http://spark.local:8080/v1" spellcheck="false"></label>
      <label><span>${PT('Model', 'model')}</span><input class="inp mono" id="wsBenchModel" value="${esc(B.model)}" placeholder="qwen4-35b-a3b" spellcheck="false"></label>
      <label><span>${PT('Kind of server', 'kind')}</span><select id="wsBenchKind">${WS_KINDS.map(([k, t]) => `<option value="${k}" ${B.kind === k ? 'selected' : ''}>${esc(PT(t, k))}</option>`).join('')}</select></label>
      <label title="The name of the environment variable that holds the server's API key. The key itself is never written down."><span>${PT('API key variable', 'api_key_env')}</span><input class="inp mono" id="wsBenchKey" value="${esc(B.keyEnv)}" placeholder="optional, e.g. SPARK_API_KEY" spellcheck="false"></label>
      <label><span>${PT('Tasks', 'tasks')}</span><select id="wsBenchCat"><option value="">${PT('All tasks', 'all')} (${(W.tasks || []).length})</option>${cats.map((c) => `<option value="${esc(c.name)}" ${B.category === c.name ? 'selected' : ''}>${esc(c.name)} (${c.tasks.length})</option>`).join('')}</select></label>
      <label><span>${PT('Tries per task', 'n')}</span><input class="inp" id="wsBenchN" type="number" min="${WS_COUNTS.bench[1]}" max="${WS_COUNTS.bench[2]}" step="1" value="${esc(B.n)}" placeholder="${WS_COUNTS.bench[0]}"></label>
    </div>
    <div class="ws-row ws-conds"><span class="muted">${PT('Ask it', 'conditions')}</span>${WS_BCONDS.map(([k, plain, tech]) => `<label><input type="checkbox" data-wscond="${k}" ${B.conds.includes(k) ? 'checked' : ''}> ${esc(PT(plain, tech))}</label>`).join('')}<label title="Switches the model's thinking on. Thinking counts towards the token limit on most servers."><input type="checkbox" id="wsBenchThink" ${B.thinking ? 'checked' : ''}> ${PT('Thinking on', 'thinking')}</label></div>
    ${retr ? `<div class="ws-rules">${packs.length ? `${PT('The facts come from the packs ticked in step 2', 'retrieval packs')}: ${packs.map((k) => `<b>${esc(wsPackName(k))}</b>`).join(', ')}, ${PT('put in front of each question the way Vision does it in a chat.', 'Vision-style knowledge_context.')}` : PT('No packs are ticked in step 2: tick the packs whose facts to put in front of it, or untick the ways of asking that use facts.', 'No packs ticked: retrieval conditions need packs (400 otherwise).')}</div>` : ''}
    <div id="wsBenchPriv">${wsHostedHtml(wsBenchHosted(), 'their facts', 'wsBenchAllow', B.allowFor)}</div>
    <div class="ws-row" style="margin-top:8px"><button class="btn primary" data-ws="runBench" data-wsjob="bench" data-busy="Benchmarking" ${busy || !tasks.length || !B.conds.length ? 'disabled' : ''}>${busy ? '<span class="spin"></span> Benchmarking…' : 'Run the benchmark'}</button>
      <span class="dim" id="wsBenchCount">${wsBenchCountHtml()}</span></div>
    ${W.godot && W.godot.available === false ? `<div class="ws-rules">${PT('Godot isn’t installed yet: click “Install Godot 4.8” in step 2 first. It judges every script.', 'Godot not found.')}</div>` : ''}
    ${B.err ? `<div class="ws-result failed"><div class="exp-h"><b>${PT('The benchmark didn’t finish', 'bench failed')}</b><button class="ibtn" data-ws="closeBenchErr" title="Dismiss">✕</button></div><div class="ws-err">${esc(B.err)}</div></div>` : ''}
    ${B.report ? wsBenchReportHtml(B.report) : ''}
    ${B.cmp ? wsBenchCmpHtml(B.cmp) : ''}
    ${wsBenchPastHtml()}
  </div>`;
}

/* ---- Private LoRA (trained on another machine): a recipe for your Spark (Qwen4 on the GGUF you serve) or rented GPUs (a 16-bit Qwen4 LoRA, GLM),
   cloud training, and judging an adapter */
function wsArch() { const W = S.ws, pm = (W.plan && W.plan.model) || {}, m = wsModelInfo() || {}; return String(pm.arch || m.arch || '').toLowerCase(); }
// 'qwen4' | 'glm' | null: the two families whose LoRA path Periscope writes recipes for.
function wsLoraModel() {
  const W = S.ws; if (!W.model) return null;
  const a = wsArch();
  if (a === 'qwen4exp') return 'qwen4';
  if (a === 'glm5-next') return 'glm';
  if (!a) { const n = `${W.model.name} ${W.model.path}`; if (/qwen[-_ ]?4/i.test(n)) return 'qwen4'; if (/glm[-_ ]?5[._-]?3/i.test(n)) return 'glm'; }
  return null;
}
// GLM-5.3-Flash's own figures: 320B parameters, held at 8-bit as a byte per weight plus a tenth (variant.py's
// MEM_PER_WEIGHT): about 352 GB. The open file's own count is used only when that file is GLM-5.3-Flash itself
// (glm5-next, at least the 200B variant.py calls the flagship: BIG["glm5-next"]), never another model's size.
const WS_GLM_PARAMS = 320e9, WS_GLM_BIG = 200e9;
function wsOpenGlm() { const pm = (S.ws.plan && S.ws.plan.model) || {}; return String(pm.arch || '').toLowerCase() === 'glm5-next' ? pm : null; }
const wsGlmFlagship = () => { const g = wsOpenGlm(); return !g || !g.params || g.params >= WS_GLM_BIG; };   // a smaller glm5-next isn't GLM-5.3-Flash
function wsGlmSize() {
  const g = wsOpenGlm(), own = g && g.params >= WS_GLM_BIG;
  const b = (own ? g.params : WS_GLM_PARAMS) * 1.1;
  return `${Math.round(b / 1e9)} GB`;
}
// The engine's words for where a LoRA of the open model trains (plan.model.external_lora: variant.EXTERNAL_LORA),
// when the family asked about is the open file's own.
function wsExtLora(lm) {
  const p = S.ws.plan || {}, e = (p.model && p.model.external_lora) || p.external_lora;
  return e && e.model === lm && e.train_where ? e : null;
}
// The routes of lora_recipe.ROUTES, worded as lora_recipe.ROUTE_TITLES and choose_route put them: Qwen4 trains on the
// Spark only on the GGUF route; a 16-bit Qwen4 LoRA needs ~130 GB (QWEN4_SIZE), more than one Spark's 128 GB.
const WS_ROUTES = {
  qwen4: [['gguf', 'trained by Unsloth on the GGUF you serve, on your Spark'], ['lora16', 'a 16-bit LoRA on the Hugging Face checkpoint, on a rented H200 or 2x H100 (about 130 GB)'], ['merge', 'that 16-bit LoRA merged into the weights and requantized (rented GPUs too)']],
  glm: [['cloud', 'trained on rented GPUs, merged, served as EXL3 on one Spark']],
};
const WS_ROUTE_WHERE = {
  gguf: ['Trains on <b>your DGX Spark</b>: Unsloth trains an attention-only LoRA directly on the GGUF you serve (the quantized base is what makes Qwen4 fit one Spark), then llama-server loads it with --lora.', 'gguf → your Spark: Unsloth on the served GGUF → llama-server --lora.'],
  lora16: ['Trains on <b>rented GPUs</b>: a 16-bit attention-only LoRA on Qwen4’s Hugging Face checkpoint needs about 130 GB with everything on the GPU, more than one Spark’s 128 GB, so a rented H200 (or 2x H100). llama-server on your Spark then loads the adapter over the GGUF you serve.', 'lora16 → rented H200 / 2x H100 (~130 GB): PEFT on the HF checkpoint → convert_lora_to_gguf → llama-server --lora on the Spark.'],
  merge: ['Trains on <b>rented GPUs</b> (an H200 or 2x H100: about 130 GB): a 16-bit LoRA, merged into the weights, converted to GGUF and quantized, so no adapter at run time.', 'merge → rented H200 / 2x H100 (~130 GB): 16-bit LoRA → merge → GGUF → quantize.'],
  cloud: ['Trains on <b>rented GPUs</b>: a 16-bit LoRA (GLM-5.3-Flash’s bf16 weights alone are about 640 GB), merged into the weights and requantized to EXL3 to serve on one Spark.', 'cloud → rented GPUs: 16-bit LoRA → lora merge → EXL3 → one Spark.'],
};
// The route make_recipe's "auto" picks (choose_route): Qwen4 with the GGUF you serve → gguf, without one → lora16.
function wsAutoRoute(lm, gguf) {
  if (lm === 'glm') return 'cloud';
  if (lm !== 'qwen4') return null;
  const W = S.ws, a = wsArch(), openFile = W.model && gguf === W.model.path;
  return gguf && !(openFile && a && a !== 'qwen4exp') ? 'gguf' : 'lora16';
}
const WS_CMD_ORDER = [['list_modules', 'See which modules it trains'], ['dry_run', 'Check the data and settings (dry run)'], ['train', 'Train'], ['train_fallback', 'Train, the fallback way'], ['convert', 'Convert and serve (a dry run first)'], ['eval', 'Judge it']];
// Where a LoRA trains: for a route, that route's place; for a family, the engine's own words when it has them.
function wsLoraWhere(model, route) {
  if (route && WS_ROUTE_WHERE[route]) return PT(...WS_ROUTE_WHERE[route]);
  const e = wsExtLora(model);
  if (e) return PT(`Training runs ${esc(e.train_where)}.`, `external_lora.train_where: ${esc(e.train_where)}`);
  if (model === 'qwen4') return PT('Trains on <b>your DGX Spark</b> on the GGUF route: Unsloth trains directly on the GGUF you serve. A 16-bit LoRA on the Hugging Face checkpoint needs about 130 GB, more than one Spark, so that route is for a rented H200 (or 2x H100).', 'qwen4 → gguf on the Spark (Unsloth on the served GGUF); lora16 / merge on a rented H200 or 2x H100 (~130 GB).');
  if (model === 'glm') {
    if (!wsGlmFlagship()) return PT('Trains on <b>rented GPUs</b> with room for a 16-bit LoRA of this GLM model (its bf16 weights plus working room). The adapter is then merged and the model requantized to EXL3.', 'glm5-next (not GLM-5.3-Flash) → rented GPUs: 16-bit LoRA → lora merge → exl3.');
    return PT(`Trains on <b>rented GPUs</b>: GLM-5.3-Flash (about ${wsGlmSize()} at 8-bit) is more than one Spark holds for a 16-bit LoRA. The adapter is then merged and the model requantized to EXL3 to serve on one Spark.`, `glm → rented GPUs (GLM-5.3-Flash: ${wsGlmSize()} at 8-bit): 16-bit LoRA → lora merge → exl3 → one Spark.`);
  }
  return PT('Periscope reads which model it is from the GGUF’s header (Qwen4 trains on your Spark with the GGUF you serve, GLM-5.3-Flash on rented GPUs).', 'model=auto reads general.architecture.');
}
const WS_HONEST = 'Checked so far: the recipe, its scripts and the cloud steps were tested on a tiny model on a CPU and against stand-in services. None of it has run on Qwen4, GLM-5.3-Flash, a DGX Spark or a real cloud service yet, so watch each step the first time.';
function wsLoraOfferHtml() {
  const lm = wsLoraModel(); if (!lm) return '';
  const here = wsOffersLocal();
  const name = lm === 'qwen4' ? 'Qwen4' : wsGlmFlagship() ? 'GLM-5.3-Flash' : 'this GLM model', e = wsExtLora(lm);
  const where = e ? esc(e.train_where) : lm === 'qwen4' ? 'on your DGX Spark with Unsloth on the GGUF you serve (a 16-bit LoRA instead needs about 130 GB: rented GPUs)'
    : wsGlmFlagship() ? `on rented GPUs (it is about ${wsGlmSize()} at 8-bit), then served on one Spark` : 'on rented GPUs, then merged and served';
  if (here) return `<div class="ws-offer"><div>${PT(`On another machine: a private LoRA, trained ${where}. Periscope writes the recipe and judges the result.`, `external-lora (${lm === 'qwen4' ? 'gguf on the Spark: Unsloth on the served GGUF → llama-server --lora; lora16 on a rented H200, ~130 GB' : 'cloud: 16-bit LoRA → merge → EXL3'}).`)}</div>
    <div class="ws-row"><button class="btn sm" data-ws="loraTab" data-tab="recipe">Make a LoRA recipe…</button><button class="btn sm" data-ws="loraTab" data-tab="cloud">Train in the cloud…</button><button class="btn sm" data-ws="loraTab" data-tab="judge">Judge an adapter…</button></div></div>`;
  return `<div class="ws-offer"><div>${PT(`Two ways to give ${name} your packs: <b>retrieval in every chat today</b> (step 4 builds that: the matching facts go in front of each question), <b>or a private LoRA</b>, trained ${where}.`, `${name}: retrieval now, or a private LoRA (${lm === 'qwen4' ? 'gguf on the Spark: Unsloth on the served GGUF → llama-server --lora; lora16 on a rented H200, ~130 GB' : 'cloud: 16-bit LoRA → merge → EXL3'}).`)}</div>
    <div class="ws-row"><button class="btn sm" data-ws="loraTab" data-tab="recipe">Make a LoRA recipe…</button><button class="btn sm" data-ws="loraTab" data-tab="cloud">Train in the cloud…</button><button class="btn sm" data-ws="loraTab" data-tab="judge">Judge an adapter…</button></div></div>`;
}
function wsLoraRecipe() { const L = S.ws.lora, rs = L.recipes || []; return rs.find((r) => r.slug === L.recipe) || null; }
// The GGUF a recipe is made for: what was typed, else the open file when it is of the family asked for (a Qwen4 file
// is no base for a GLM recipe).
function wsLoraGguf(lm) {
  const W = S.ws, L = W.lora;
  if (L.baseGguf.trim()) return L.baseGguf.trim();
  return W.model && /\.gguf$/i.test(W.model.path) && (!wsLoraModel() || wsLoraModel() === lm) ? W.model.path : '';
}
function wsRecipeTabHtml() {
  const W = S.ws, L = W.lora, busy = wsBusy('recipe'), packs = [...W.picked], lm = L.model === 'auto' ? wsLoraModel() : L.model;
  const personal = packs.filter((k) => { const p = (W.packs || []).find((x) => wsKey(x) === k); return p && wsPersonal(p); });
  const gguf = wsLoraGguf(lm);
  const routes = WS_ROUTES[lm] || [];
  // the route this form would ask for, said with where it trains (auto: what choose_route will pick)
  const auto = !routes.some(([k]) => k === L.route), route = auto ? wsAutoRoute(lm, gguf) : L.route;
  const autoWhy = !auto || !route ? '' : route === 'gguf' ? PT(', because you give the GGUF you serve', ' (a GGUF is given)') : route === 'lora16' ? PT(', because no GGUF of Qwen4 is given', ' (no qwen4exp GGUF)') : '';
  const rented = route && route !== 'gguf';
  const R = L.made, rec = R && !R.error ? (R.recipe || R) : null;
  const cmds = rec && rec.commands && typeof rec.commands === 'object' ? rec.commands : {};
  const order = [...WS_CMD_ORDER.filter(([k]) => cmds[k]), ...Object.keys(cmds).filter((k) => !WS_CMD_ORDER.some(([x]) => x === k)).map((k) => [k, k.replace(/_/g, ' ')])];
  const all = order.map(([k, t]) => `# ${t}\n${cmds[k]}`).join('\n\n');
  return `<div class="ws-lwhere">${wsLoraWhere(lm)}</div>
    ${route ? `<div class="ws-lroute">${PT(`With these settings: <b>${esc(route)}</b>${auto ? ` (the usual route${autoWhy})` : ''}. `, `route=${esc(L.route)}${auto ? ` → ${esc(route)}${autoWhy}` : ''}: `)}${PT(...WS_ROUTE_WHERE[route])}</div>` : ''}
    <div class="ws-form" style="margin-top:8px">
      <div class="grid">
        <span class="muted">Packs</span><span>${packs.length ? packs.map((k) => `<span class="badge ${personal.includes(k) ? 'warn' : ''}">${esc(wsPackName(k))}</span>`).join(' ') : `<span class="dim">${PT('Tick the packs it should learn in step 2.', 'No packs ticked.')}</span>`}</span>
        <span class="muted">${PT('Model', 'model')}</span><select id="wsLoraModel">${[['auto', `Read it from the GGUF${wsLoraModel() ? ` (${wsLoraModel() === 'qwen4' ? 'Qwen4' : wsGlmFlagship() ? 'GLM-5.3-Flash' : 'a GLM model'})` : ''}`], ['qwen4', 'Qwen4 35B-A3B (your Spark, on the GGUF route)'], ['glm', 'GLM-5.3-Flash (rented GPUs)']].map(([k, t]) => `<option value="${k}" ${L.model === k ? 'selected' : ''}>${esc(t)}</option>`).join('')}</select>
        <span class="muted">${PT('The GGUF you serve', 'base_gguf')}</span><input class="inp mono" id="wsLoraGguf" value="${esc(gguf)}" placeholder="/models/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf (may live on the Spark)" spellcheck="false">
        <span class="muted">${PT('16-bit checkpoint', 'base_hf')}</span><input class="inp mono" id="wsLoraHf" value="${esc(L.baseHf)}" placeholder="${lm === 'glm' ? 'zai-org/GLM-5.3-Flash (the default), or its folder' : 'the Hugging Face id or folder of the 16-bit model'}" spellcheck="false">
        <span class="muted">${PT('Route', 'route')}</span><select id="wsLoraRoute"><option value="auto" ${L.route === 'auto' ? 'selected' : ''}>${PT('The usual one for this model', 'auto')}</option>${routes.map(([k, t]) => `<option value="${k}" ${L.route === k ? 'selected' : ''}>${esc(k)}: ${esc(t)}</option>`).join('')}</select>
      </div>
      ${personal.length ? `<div class="ws-priv vision">${personal.map((k) => `“${esc(wsPackName(k))}”`).join(', ')} ${personal.length === 1 ? 'holds' : 'hold'} text from books you own. The recipe is for your private training: nothing in it uploads anything${rented ? `, but the ${esc(route)} route trains on a rented box, so copy data/ there yourself and delete it afterwards` : ''}.</div>` : ''}
      <div class="ws-row"><button class="btn primary" data-ws="makeRecipe" data-wsjob="recipe" data-busy="Writing" ${busy || !packs.length ? 'disabled' : ''}>${busy ? '<span class="spin"></span> Writing…' : 'Make the recipe'}</button><span class="dim">${PT('Writes a folder with the training data, the scripts and a README; nothing runs or uploads.', 'POST /lora/recipe (job): export + templates + recipe.json.')}</span></div>
    </div>
    ${R && R.error ? `<div class="ws-result failed"><div class="ws-err">${esc(R.error)}</div></div>` : ''}
    ${rec ? `<div class="ws-result"><div class="exp-h"><b>${esc(rec.name || rec.slug || 'Recipe')}</b><span class="dim">${esc(rec.model || '')}${rec.route ? ` · ${esc(rec.route)}` : ''}${rec.updated ? ` · ${wsWhen(rec.updated)}` : ''}</span></div>
      <div class="ws-lwhere">${wsLoraWhere(rec.model, rec.route)}${rec.route_why ? ` <span class="dim">${esc(rec.route_why)}</span>` : ''}</div>
      ${wsPathRow(PT('Recipe folder', 'path'), R.path || rec.path)}
      ${rec.notice ? `<div class="ws-rules">${esc(rec.notice)}</div>` : ''}
      ${wsWarnings(rec).length ? `<div class="ws-warn"><b>Warnings</b><ul>${wsWarnings(rec).map((x) => `<li>${esc(x)}</li>`).join('')}</ul></div>` : ''}
      ${order.length ? `<div class="sub-h">${PT('The commands (run them in the recipe folder on that machine)', 'commands')}${all ? ` <button class="btn sm" data-copy="${esc(all)}">Copy all</button>` : ''}</div>${order.map(([k, t]) => wsCopyRow(cmds[k], PT(t, k))).join('')}` : ''}
      ${rec.steps_estimate ? `<div class="dim ws-note">${fmt(rec.steps_estimate)} optimizer steps with these settings.</div>` : ''}
      ${(rec.notes || []).length ? `<details class="ws-more"><summary>Notes (${rec.notes.length})</summary><ul class="ws-list">${rec.notes.map((x) => `<li>${esc(x)}</li>`).join('')}</ul></details>` : ''}</div>` : ''}
    ${wsRecipesHtml()}`;
}
function wsRecipesHtml() {
  const W = S.ws, L = W.lora, rs = L.recipes;
  const h = `<div class="sub-h">${PT('Your recipes', 'list_recipes')}${rs ? ` · ${rs.length}` : ''}</div>`;
  if (W.extra.recipes) return h + `<div class="dim">${esc(W.extra.recipes)}</div>`;
  if (!rs) return h + '<div class="dim"><span class="spin"></span> Reading your recipes…</div>';
  if (!rs.length) return h + `<div class="muted">${PT('None yet.', 'No recipes.')}</div>`;
  return h + rs.map((r) => `<label class="ws-pack ${r.slug === L.recipe ? 'on' : ''}"><input type="radio" name="wsRecipe" data-wsrecipe="${esc(r.slug)}" ${r.slug === L.recipe ? 'checked' : ''}><div class="grow"><b>${esc(r.name || r.slug)}</b> <span class="badge">${esc(r.model || '?')}</span> <span class="badge">${esc(r.route || '?')}</span>${(r.personal_copies || []).length ? ' <span class="badge warn" title="Holds text from books you own">book text</span>' : ''}${r.adapter ? ' <span class="badge ok">adapter here</span>' : ''}
    <span class="c">${(r.packs || []).map((p) => esc(wsPackName(p))).join(', ')}${r.updated ? ` · ${wsWhen(r.updated)}` : ''} · <span class="mono" title="${esc(r.path)}">${esc(wsTail(r.path))}</span></span></div></label>`).join('');
}
// The options a provider's plan takes, from the form (only what is filled in).
function wsCloudOptions() {
  const L = S.ws.lora, o = L.opts, p = L.provider, out = {};
  if (p === 'hf-jobs' && o.flavor.trim()) out.flavor = o.flavor.trim();
  if (p === 'ssh') { for (const k of ['host', 'user']) if (o[k].trim()) out[k] = o[k].trim(); for (const k of ['port', 'gpus']) if (String(o[k]).trim()) out[k] = +o[k]; }
  if ((p === 'together' || p === 'hf-jobs') && o.base_model_id.trim()) out.base_model_id = o.base_model_id.trim();
  if (o.more.trim()) { let x; try { x = JSON.parse(o.more); } catch (e) { throw new Error(`“More options” isn’t valid JSON: ${e.message}`); } if (!x || typeof x !== 'object' || Array.isArray(x)) throw new Error('“More options” must be a JSON object, such as {"epochs": 1}'); Object.assign(out, x); }
  return out;
}
function wsPlanSig() { const L = S.ws.lora, r = wsLoraRecipe(); let o; try { o = wsCloudOptions(); } catch (_) { o = { bad: L.opts.more }; } return JSON.stringify({ recipe: r && r.path, provider: L.provider, options: o }); }
const wsCjobId = (j) => j.id || (j.provider && j.job_id ? `${j.provider}-${j.job_id}` : j.record || '');
const WS_STATES = { queued: '', running: 'acc', succeeded: 'ok', failed: 'bad', cancelled: 'warn', uploading: '', submitted: '' };
function wsProviderRow(p) {
  const L = S.ws.lora, on = L.provider === p.name, keys = p.key_env || [];
  const state = p.available === false ? ['bad', PT('can’t be used here', 'unavailable')] : !keys.length ? ['ok', PT('uses your SSH keys', 'ssh')] : p.configured ? ['ok', PT('key saved', 'configured')] : ['warn', PT('needs a key', 'no credentials')];
  const src = p.sources || {};
  return `<label class="ws-pack ${on ? 'on' : ''}"><input type="radio" name="wsProv" data-wsprov="${esc(p.name)}" ${on ? 'checked' : ''} ${p.available === false ? 'disabled' : ''}><div class="grow"><b>${esc(p.title || p.name)}</b> <span class="badge ${state[0]}">${esc(state[1])}</span>
    <span class="c">${p.available === false ? esc(p.reason || 'Its module couldn’t load.') : keys.length ? keys.map((k) => `<span class="mono">${esc(k)}</span>${src[k] ? ` (${src[k] === 'env' ? 'from your environment' : 'saved'})` : ''}`).join(', ') : 'Any machine you can reach over SSH: a rented GPU box, or your own.'}${(p.docs || []).length && /^https?:\/\//i.test(p.docs[0]) ? ` · <a href="${esc(p.docs[0])}" target="_blank" rel="noopener" title="${esc(p.docs[0])}">docs</a>` : ''}</span></div>
    ${keys.length && p.available !== false ? `<button class="btn sm" data-ws="cloudLogin" data-prov="${esc(p.name)}">${p.configured ? 'Change key…' : 'Add key…'}</button>` : ''}</label>`;
}
function wsCloudOptsHtml() {
  const L = S.ws.lora, o = L.opts, p = L.provider, f = (id, k, label, ph, type) => `<span class="muted">${label}</span><input class="inp mono" id="${id}" data-wsopt="${k}" ${type ? `type="${type}"` : ''} value="${esc(o[k])}" placeholder="${esc(ph)}" spellcheck="false">`;
  const rows = p === 'hf-jobs' ? f('wsOptFlavor', 'flavor', PT('Hardware', 'flavor'), 'empty: Periscope picks one big enough (e.g. h200x2)')
      + f('wsOptBase', 'base_model_id', PT('Base model id', 'base_model_id'), 'owner/name on the Hub; empty: the recipe’s 16-bit checkpoint, when that is a Hub id')
    : p === 'ssh' ? f('wsOptHost', 'host', 'Host', 'gpu-box.example.com or an IP') + f('wsOptUser', 'user', 'User', 'ubuntu') + f('wsOptPort', 'port', 'Port', '22', 'number') + f('wsOptGpus', 'gpus', 'GPUs', 'how many it has (empty: ask the box)', 'number')
      : p === 'together' ? f('wsOptBase', 'base_model_id', PT('Base model id', 'base_model_id'), 'empty: picked from Together’s list (may be another model than your recipe’s)') : '';
  return `<div class="grid">${rows}<span class="muted">${PT('More options', 'options (JSON)')}</span><input class="inp mono" id="wsOptMore" data-wsopt="more" value="${esc(o.more)}" placeholder='optional JSON, e.g. {"epochs": 1}' spellcheck="false"></div>`;
}
function wsConsentHtml(plan) {
  const L = S.ws.lora, c = plan.consent || {}, prov = (L.providers || []).find((x) => x.name === plan.provider) || {};
  const title = c.provider_title || prov.title || plan.provider, ups = Array.isArray(c.uploads) ? c.uploads : [];
  const warns = [...(c.warnings || []), ...(plan.consent_warnings || []).filter((w) => !(c.warnings || []).includes(w))];
  const notes = Array.isArray(plan.notes) ? plan.notes : [];
  const stale = L.planFor !== wsPlanSig();
  const needKey = (prov.key_env || []).length && !prov.configured;
  const can = plan.supported && !stale && !needKey && L.okUploads && (!c.private_data || L.okBooks) && !L.submitBusy;
  const est = plan.estimate && typeof plan.estimate === 'object' && Object.keys(plan.estimate).length ? wsObjHtml(plan.estimate) : '';
  if (!plan.supported) {
    return `<div class="ws-result failed"><div class="exp-h"><b>${esc(title)} can’t train this recipe as planned</b></div><div class="ws-err">${esc(plan.why || 'The provider said no, without a reason.')}</div>
      ${needKey ? `<div class="ws-row" style="margin-top:8px"><span>${PT(`${esc(title)} also needs your key: submitting needs it, and some services need it to plan (to list their models).`, 'credentials needed (submit; some plans)')}</span><button class="btn sm primary" data-ws="cloudLogin" data-prov="${esc(plan.provider)}">Add key…</button></div>` : ''}
      ${notes.length ? `<ul class="ws-list">${notes.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>` : ''}</div>`;
  }
  return `<div class="ws-result ws-consent"><div class="exp-h"><b>${PT('What would leave this computer', 'consent')}</b><span class="dim">${esc(title)}${plan.base_model_id ? ` · trains <span class="mono">${esc(plan.base_model_id)}</span>` : ''}${plan.hardware ? ` · ${esc(typeof plan.hardware === 'string' ? plan.hardware : JSON.stringify(plan.hardware))}` : ''}</span></div>
    ${stale ? `<div class="ws-warn">${PT('You changed the recipe, the provider or its settings since this plan. Plan again: the agreement is tied to exactly what was shown.', 'stale plan: re-plan')}</div>` : ''}
    <blockquote class="ws-quote">${esc(c.text || '')}</blockquote>
    ${ups.length ? `<table class="ws-tbl"><tr><th>File</th><th class="num">Size</th><th>What</th><th>Goes to</th></tr>${ups.map((u) => `<tr><td class="mono">${esc(u.path)}</td><td class="num">${wsSize(u.bytes)}</td><td>${esc(u.what || '')}</td><td class="mono">${esc(u.to || '')}</td></tr>`).join('')}</table>` : ''}
    ${(c.kept_home || []).length ? `<div class="dim ws-note">${PT('Kept on this computer, not sent', 'kept home')}: <span class="mono">${c.kept_home.map(esc).join(', ')}</span></div>` : ''}
    ${warns.length ? `<div class="ws-warn"><b>${warns.length === 1 ? 'Warning' : `${warns.length} warnings`}</b><ul>${warns.map((w) => `<li>${esc(w)}</li>`).join('')}</ul></div>` : ''}
    ${notes.length ? `<details class="ws-more" ${notes.some((x) => /not uploaded|different|not glm/i.test(x)) ? 'open' : ''}><summary>${PT('Notes from', 'notes:')} ${esc(title)} (${notes.length})</summary><ul class="ws-list">${notes.map((x) => `<li>${esc(x)}</li>`).join('')}</ul></details>` : ''}
    ${est ? `<div class="dim ws-note">${PT('Estimate', 'estimate')}: ${est}</div>` : ''}
    ${c.keeps_data_until ? `<div class="dim ws-note">${PT('It stays there', 'retention')}: ${esc(c.keeps_data_until)}</div>` : ''}
    <label class="ws-agree"><input type="checkbox" id="wsOkUploads" ${L.okUploads ? 'checked' : ''} ${stale ? 'disabled' : ''}><span>${PT(`I agree: upload ${ups.length === 1 ? 'this file' : `these ${ups.length} files`} to <b>${esc(title)}</b> to train this recipe.`, `uploads_ok: send ${ups.length} file(s) to ${esc(title)}`)}</span></label>
    ${c.private_data ? `<label class="ws-agree books"><input type="checkbox" id="wsOkBooks" ${L.okBooks ? 'checked' : ''} ${stale ? 'disabled' : ''}><span>${PT(`I also agree to send <b>text from books I own</b>${(c.private_books || []).length ? ` (${c.private_books.map(esc).join(', ')})` : ''} to <b>${esc(title)}</b>.`, `private_data_ok: book text to ${esc(title)}`)}${c.private_why ? ` <span class="dim">(${esc(c.private_why)})</span>` : ''}</span></label>` : ''}
    ${needKey ? `<div class="ws-row"><span class="dim">${PT(`Add your ${esc(title)} key before you submit.`, 'credentials missing')}</span><button class="btn sm" data-ws="cloudLogin" data-prov="${esc(plan.provider)}">Add key…</button></div>` : ''}
    <div class="ws-row" style="margin-top:6px"><button class="btn primary" id="wsSubmit" data-ws="cloudSubmit" ${can ? '' : 'disabled'}>${L.submitBusy ? '<span class="spin"></span> Uploading…' : `Upload and start training`}</button>
      <span class="dim">${!L.okUploads ? PT('Tick the box above to allow the upload.', 'needs uploads_ok') : c.private_data && !L.okBooks ? PT('The recipe holds text from books you own: tick the second box too.', 'needs private_data_ok') : ''}</span></div></div>`;
}
function wsCjobHtml(j) {
  const L = S.ws.lora, id = wsCjobId(j), st = L.jst[id] || {}, state = st.state || j.state || '?', on = L.job === id;
  const prov = (L.providers || []).find((x) => x.name === j.provider) || {};
  return `<div class="ws-var ${on ? 'on' : ''}" data-ws="pickJob" data-id="${esc(id)}"><div class="grow"><b>${esc(prov.title || j.provider || '?')}</b> <span class="mono dim">${esc(j.job_id || '')}</span> <span class="badge ${WS_STATES[state] ?? ''}">${esc(state)}</span>${j.fetched ? ' <span class="badge ok">fetched</span>' : ''}${j.forgotten ? ' <span class="badge">forgotten</span>' : ''}${j.foreign ? ` <span class="badge bad" title="${esc(j.warning || '')}">${PT('not from this computer', 'foreign')}</span>` : ''}
    <span class="c">${j.created ? wsWhen(j.created) : ''}${j.base_model_id ? ` · ${esc(j.base_model_id)}` : ''}${j.recipe_dir ? ` · <span class="mono" title="${esc(j.recipe_dir)}">${esc(wsTail(j.recipe_dir))}</span>` : ''}</span></div></div>`;
}
function wsNextStepsHtml(steps) {
  steps = Array.isArray(steps) ? steps : [];
  if (!steps.length) return '';
  if (steps.length === 1 && !steps[0].command) return `<div class="ws-warn">${esc(steps[0].what)}</div>`;
  const all = steps.filter((s) => s.command).map((s) => `# ${s.what}\n${s.command}`).join('\n\n');
  return `<div class="sub-h">${PT('Next steps', 'next_steps')}${all ? ` <button class="btn sm" data-copy="${esc(all)}">Copy all</button>` : ''}</div><ol class="ws-steps">${steps.map((s) => `<li class="${s.command ? 'ready' : ''}"><div class="ws-step-h"><b>${esc(s.what)}</b></div>${s.command ? `<div class="ws-cmd"><code>${esc(s.command)}</code><button class="btn sm" data-copy="${esc(s.command)}">Copy</button></div>` : ''}</li>`).join('')}</ol>`;
}
// What forget can also delete, per provider (the forget route's switches)
const WS_FORGET = { 'hf-jobs': [['delete_adapter', 'also the adapter repository']], fireworks: [['forget_model', 'also the trained model'], ['forget_job', 'also the job']] };
function wsCjobDetailHtml() {
  const L = S.ws.lora, j = (L.jobs || []).find((x) => wsCjobId(x) === L.job); if (!j) return '';
  const id = wsCjobId(j), st = L.jst[id] || {}, logs = L.logs[id], F = L.fetched[id], G = L.forgot[id], busy = L.actBusy;
  const state = st.state || j.state, live = !state || ['queued', 'running', 'uploading', 'submitted'].includes(state);
  const off = j.foreign || !!busy;
  return `<div class="ws-result" id="wsCjobDetail"><div class="exp-h"><b>${esc(j.job_id || id)}</b><span class="dim">${st.at ? `${PT('checked', 'status')} ${wsWhen(st.at)}` : ''}${live ? ` · ${PT('checking every 5 s', 'polling 5 s')}` : ''}</span></div>
    ${j.foreign ? `<div class="ws-err">${esc(j.warning || 'This job record wasn’t written by this computer.')} ${PT('Periscope won’t send your keys for it.', 'actions refused')}</div>` : ''}
    ${st.error ? `<div class="ws-err">${esc(st.error)}</div>` : ''}
    ${state ? `<div class="ws-score"><span>${esc(state)}</span><span class="bar"><i style="width:${st.progress != null ? clamp(st.progress) * 100 : state === 'succeeded' ? 100 : 0}%"></i></span><b class="mono">${st.progress != null ? wsPct(st.progress) : ''}</b><span></span></div>` : ''}
    ${st.message ? `<div class="muted">${esc(st.message)}</div>` : ''}
    <div class="ws-row" style="margin-top:8px">
      <button class="btn sm" data-ws="jobStatus" ${off ? 'disabled' : ''}>Check now</button>
      <button class="btn sm" data-ws="jobLogs" ${off ? 'disabled' : ''}>${logs != null && L.logsOpen ? 'Hide logs' : 'Logs'}</button>
      <button class="btn sm primary" data-ws="jobFetch" data-wsjob="fetch:${esc(id)}" data-busy="Fetching" ${off || wsBusy('fetch:' + id) ? 'disabled' : ''}>${wsBusy('fetch:' + id) ? '<span class="spin"></span> Fetching…' : PT('Bring the adapter home', 'fetch')}</button>
      ${live ? `<button class="btn sm" data-ws="jobCancel" ${off ? 'disabled' : ''}>Cancel the job</button>` : ''}
      <button class="btn sm danger" data-ws="jobForget" ${off ? 'disabled' : ''} title="Delete the uploaded data and results at the provider, where its API allows it">${PT('Forget: delete it there', 'forget')}</button>
      ${(WS_FORGET[j.provider] || []).map(([k, t]) => `<label class="muted"><input type="checkbox" data-wsforget="${k}" ${L.forgetOpts[k] ? 'checked' : ''} ${off ? 'disabled' : ''}> ${esc(t)}</label>`).join('')}
      ${busy ? `<span class="dim"><span class="spin"></span> ${esc(busy)}…</span>` : ''}</div>
    ${L.logsOpen && logs != null ? `<div class="dim ws-note">${PT(`The last ${WS_LOG_LINES} lines, as the provider sent them`, `tail ${WS_LOG_LINES}`)}</div><pre class="ws-pre ws-logs">${esc(logs || '(no log lines yet)')}</pre>` : ''}
    ${F ? (F.error ? `<div class="ws-err">${esc(F.error)}</div>` : `<div class="sub-h">${PT('Brought home', 'fetched')}</div>${wsPathRow('Into', F.dest)}${F.adapter_dir ? wsPathRow('Adapter', F.adapter_dir) : ''}${F.merged_dir ? wsPathRow('Merged model', F.merged_dir) : ''}${(F.target_modules || []).length ? `<div class="dim ws-note">Trained modules: <span class="mono">${F.target_modules.map(esc).join(', ')}</span>${F.parts && F.parts.touches_experts ? ' · <b>touches the routed experts</b>: llama.cpp can’t load that as an adapter, so the steps below merge it' : ''}</div>` : ''}${F.note ? `<div class="ws-note">${esc(F.note)}</div>` : ''}${wsNextStepsHtml(F.next_steps)}`) : ''}
    ${G ? (G.error ? `<div class="ws-err">${esc(G.error)}</div>` : `<div class="sub-h">${PT('Forgotten', 'forget')}</div>${(G.deleted || []).length ? `<div class="muted">Deleted there: ${G.deleted.map((x) => esc(typeof x === 'string' ? x : JSON.stringify(x))).join(', ')}</div>` : ''}${(G.kept || []).length ? `<div class="ws-warn">Kept there: ${G.kept.map((x) => esc(typeof x === 'string' ? x : JSON.stringify(x))).join(', ')}</div>` : ''}${G.note ? `<div class="ws-note">${esc(G.note)}</div>` : ''}`) : ''}
  </div>`;
}
function wsCloudTabHtml() {
  const W = S.ws, L = W.lora, rs = L.recipes || [], rec = wsLoraRecipe(), ps = L.providers, js = L.jobs;
  const recSel = W.extra.recipes ? `<span class="dim">${esc(W.extra.recipes)}</span>` : !L.recipes ? '<span class="dim"><span class="spin"></span> Reading your recipes…</span>'
    : rs.length ? `<select id="wsCloudRecipe">${rs.map((r) => `<option value="${esc(r.slug)}" ${r.slug === L.recipe ? 'selected' : ''}>${esc(r.name || r.slug)} (${esc(r.model || '?')})</option>`).join('')}</select>` : `<span class="dim">${PT('Make a recipe first (the Recipe tab).', 'No recipes.')}</span> <button class="btn sm" data-ws="loraTab" data-tab="recipe">Make a LoRA recipe…</button>`;
  const books = rec && (rec.personal_copies || []).length;
  return `<div class="ws-lwhere">${PT('Train a recipe on rented GPUs or a hosted fine-tuning service, then bring the adapter home. Nothing is uploaded until you have read exactly what would go, where, and for how long, and agreed to it for that provider. Text from books you own needs a second, separate yes.', 'cloud_train: plan → consent (provider-bound, files+sha256, options, endpoint) → submit → status/logs → fetch → next_steps → forget.')}</div>
    <div class="ws-form" style="margin-top:8px"><div class="grid"><span class="muted">Recipe</span><span class="ws-row">${recSel}${books ? '<span class="badge warn">holds book text</span>' : ''}</span></div>
      <div class="sub-h" style="margin-top:4px">${PT('Where to train', 'providers')}</div>
      ${W.extra.providers ? `<div class="dim">${esc(W.extra.providers)}</div>` : !ps ? '<div class="dim"><span class="spin"></span> Reading the providers…</div>' : ps.map(wsProviderRow).join('')}
      ${L.provider ? wsCloudOptsHtml() : ''}
      <div class="ws-row"><button class="btn" data-ws="cloudPlan" ${!rec || !L.provider || L.planBusy ? 'disabled' : ''}>${L.planBusy ? '<span class="spin"></span> Planning…' : PT('Show me what would be uploaded', 'plan')}</button><span class="dim">${!rec ? 'Pick a recipe.' : !L.provider ? 'Pick where to train.' : PT('Planning sends nothing.', 'no upload')}</span></div>
    </div>
    ${L.planErr ? `<div class="ws-result failed"><div class="ws-err">${esc(L.planErr)}</div></div>` : ''}
    ${L.plan ? wsConsentHtml(L.plan) : ''}
    <div id="wsCjobs">${wsCjobsHtml()}</div>`;
}
// The jobs list and the chosen job: re-drawn on their own by the status poll, so the plan above keeps its state.
function wsCjobsHtml() {
  const W = S.ws, js = W.lora.jobs;
  return `<div class="sub-h">${PT('Cloud jobs', 'list_jobs')}${js ? ` · ${js.length}` : ''} <button class="btn sm" data-ws="cloudJobs">Refresh</button></div>
    ${W.extra.cjobs ? `<div class="dim">${esc(W.extra.cjobs)}</div>` : !js ? '<div class="dim"><span class="spin"></span> Reading your cloud jobs…</div>' : js.length ? js.map(wsCjobHtml).join('') + wsCjobDetailHtml() : `<div class="muted">${PT('None yet.', 'No jobs.')}</div>`}`;
}
function wsCjobsPart() {
  if (S.view !== 'workshop' || S.ws.lora.tab !== 'cloud') return;
  const el = $('#wsCjobs');
  if (!el) { wsPart('lora'); return; }
  const lg = el.querySelector('.ws-logs'), atEnd = lg && lg.scrollTop + lg.clientHeight >= lg.scrollHeight - 4, top = lg ? lg.scrollTop : 0;
  el.innerHTML = wsCjobsHtml();
  const lg2 = el.querySelector('.ws-logs'); if (lg2) lg2.scrollTop = atEnd ? lg2.scrollHeight : top;   // a log you scrolled stays where it was
}
const WS_JUDGE_MODES = [['toggle', 'One llama-server with the adapter', 'toggle_lora'], ['two', 'Two servers', 'two endpoints'], ['base', 'Save the stock model’s answers', 'save_base_report'], ['against', 'Judge against saved stock answers', 'against_report']];
const WS_CHECKS = { closed: ['On the packs’ tests, on its own', 'closed'], godot_closed: ['Godot tasks, on its own', 'godot closed'], controls: ['What it wasn’t trained on (controls)', 'controls'], regression: ['General questions (regression)', 'regression'], retrieval: ['With the facts in front of it', 'retrieval'], godot_rules: ['Godot tasks, with the rules', 'godot rules'] };
function wsJudgeResultHtml(res) {
  const v = res.verdict || {}, reasons = (v.reasons || []).slice(1), checks = v.checks || {};
  const rows = Object.entries(checks).map(([k, c]) => {
    const name = WS_CHECKS[k] ? PT(WS_CHECKS[k][0], WS_CHECKS[k][1]) : k.replace(/_/g, ' ');
    const okb = c.ok === true ? '<span class="badge ok">held</span>' : c.ok === false ? '<span class="badge bad">failed</span>' : `<span class="badge" title="${esc(c.blind || c.cannot_carry || '')}">not measured</span>`;
    const nums = c.base !== undefined || c.adapter !== undefined;
    return `<tr><td>${esc(name)}</td><td>${okb}</td><td class="num">${nums ? `${wsPct1(c.base)} → ${wsPct1(c.adapter)}` : '—'}</td><td class="num ${c.delta > 0 ? 'up' : c.delta < 0 ? 'down' : ''}">${nums ? wsPts(c.delta) : ''}</td><td class="num dim">${c.n ?? ''}${c.base_passed ? ` (${esc(c.base_passed)} → ${esc(c.adapter_passed)})` : ''}</td></tr>`;
  }).join('');
  const notes = Array.isArray(res.notes) ? res.notes : [];
  return `<div class="ws-verdict ${v.keep ? 'ok' : 'no'}"><b>${v.keep ? PT('Keep it: the adapter helps and broke nothing the tests can see', 'KEEP') : PT('Don’t keep it', 'DON’T KEEP')}</b>${reasons.length ? `<ul>${reasons.map((x) => `<li>${esc(x)}</li>`).join('')}</ul>` : ''}</div>
    ${rows ? `<table class="ws-tbl" style="margin-top:8px"><tr><th>${PT('Check', 'check')}</th><th></th><th class="num">${PT('base → adapter', 'rate')}</th><th class="num">${PT('change', 'delta')}</th><th class="num">n</th></tr>${rows}</table>` : ''}
    ${notes.length ? `<details class="ws-more" ${notes.some((x) => /^WARNING/.test(x)) ? 'open' : ''}><summary>Notes (${notes.length})</summary><ul class="ws-list">${notes.map((x) => `<li>${esc(x)}</li>`).join('')}</ul></details>` : ''}
    ${wsPathRow('Saved as', res.saved)}${res.base_report_saved ? wsPathRow(PT('Stock report saved as', 'base report'), res.base_report_saved) : ''}`;
}
function wsBaseReportHtml(r) {
  const b = r.base || {}, packs = Object.entries(r.packs || {}), reg = r.regression || {}, g = r.godot || {};
  const cond = (sec) => Object.entries(sec.conditions || {}).map(([c, x]) => `${esc(c)} ${wsPct(x.accuracy)} <span class="dim">(n=${x.n ?? '?'})</span>`).join(' · ');
  return `<div class="ws-verdict ok"><b>${PT(`Saved the stock model’s answers${r.id ? ` as “${esc(r.id)}”` : ''}`, `base report ${esc(r.id || '(not saved)')}`)}</b>
    <div class="muted" style="margin-top:4px">${PT(`Next: serve your model on that server, then choose “Judge against saved stock answers” with <b>${esc(r.id || 'latest')}</b> (or “latest”). Both sides are then asked exactly the same questions.`, `next: against_report=${esc(r.id || 'latest')}`)}</div></div>
    <table class="ws-tbl" style="margin-top:8px"><tr><th>${esc(b.model || 'stock model')}</th><th>${PT('how it did', 'scores')}</th></tr>
      ${packs.map(([k, sec]) => `<tr><td>${esc(sec.name || wsPackName(k))}${sec.version != null ? ` <span class="dim">v${esc(sec.version)}</span>` : ''}</td><td>${sec.skipped ? `<span class="dim">not scored: ${esc(sec.skipped)}</span>` : cond(sec)}</td></tr>`).join('')}
      <tr><td>${PT('General questions', 'regression')}</td><td>${reg.skipped ? `<span class="dim">not scored: ${esc(reg.skipped)}</span>` : `${wsPct(reg.accuracy)} <span class="dim">(n=${reg.n ?? '?'})</span>`}</td></tr>
      <tr><td>${PT('Godot tasks', 'godot')}</td><td>${g.skipped ? `<span class="dim">not run: ${esc(g.skipped)}</span>` : Object.entries(g.overall || {}).map(([c, x]) => `${esc(c)} ${wsPct(x)}`).join(' · ')}</td></tr></table>
    ${r.private ? `<div class="ws-rules">${PT('It holds answers about books you own: keep it to yourself.', 'private: personal-copy material')}</div>` : ''}
    ${(r.notes || []).length ? `<details class="ws-more"><summary>Notes (${r.notes.length})</summary><ul class="ws-list">${r.notes.map((x) => `<li>${esc(x)}</li>`).join('')}</ul></details>` : ''}
    ${wsPathRow('Saved as', r.saved)}`;
}
// The recipe the judge uses: only one chosen in the Judge tab (none by default), so an adapter is never judged and
// recorded under a recipe nobody picked for it. Recipes made from exactly the ticked packs are marked in the list.
function wsJudgeRecipe() { const J = S.ws.lora.judge, rs = S.ws.lora.recipes || []; return J.recipe ? rs.find((r) => r.slug === J.recipe) || null : null; }
const wsSamePacks = (r) => { const a = [...S.ws.picked].sort().join(','), b = [...(r.packs || [])].map((p) => (typeof p === 'string' ? p : p.slug)).sort().join(','); return !!a && a === b; };
function wsJudgeTabHtml() {
  const W = S.ws, L = W.lora, J = L.judge, busy = wsBusy('judge'), packs = [...W.picked], rec = wsJudgeRecipe(), m = J.mode, rs = L.recipes || [];
  const f = (id, label, v, ph, title) => `<span class="muted" ${title ? `title="${esc(title)}"` : ''}>${label}</span><input class="inp mono" id="${id}" value="${esc(v)}" placeholder="${esc(ph)}" spellcheck="false" ${title ? `title="${esc(title)}"` : ''}>`;
  const kind = `<span class="muted">${PT('Kind of server', 'kind')}</span><select id="wsJudgeKind">${WS_KINDS.map(([k, t]) => `<option value="${k}" ${J.kind === k ? 'selected' : ''}>${esc(PT(t, k))}</option>`).join('')}</select>`;
  const keyTip = 'The name of the environment variable that holds the server’s API key (a llama-server started with --api-key needs one). The key itself is never written down or sent from this window.';
  const key = f('wsJudgeKey', PT('API key variable', 'api_key_env'), J.keyEnv, 'optional, e.g. SPARK_API_KEY', keyTip);
  const akey = f('wsJudgeAKey', PT('Its API key variable', 'adapter_api_key_env'), J.akeyEnv, 'empty: the same as the base server’s', keyTip);
  const rows = m === 'toggle' ? f('wsJudgeUrl', PT('Server (started with --lora)', 'url'), J.url, 'http://spark.local:8080/v1') + f('wsJudgeModel', 'Model', J.model, 'qwen4-35b-a3b') + key
    : m === 'two' ? f('wsJudgeUrl', PT('Base server', 'url'), J.url, 'http://spark.local:8080/v1') + f('wsJudgeModel', PT('Base model', 'model'), J.model, 'qwen4-35b-a3b') + key + f('wsJudgeAUrl', PT('Server with the adapter', 'adapter_url'), J.aurl, 'http://spark.local:8081/v1') + f('wsJudgeAModel', PT('Its model name', 'adapter_model'), J.amodel, 'qwen4-godot') + akey + kind
      : m === 'base' ? f('wsJudgeUrl', PT('Server (stock model on it now)', 'url'), J.url, 'http://spark.local:8888/v1') + f('wsJudgeModel', 'Model', J.model, 'GLM-5.3-Flash') + key + kind
        : f('wsJudgeUrl', PT('Server (your model on it now)', 'url'), J.url, 'http://spark.local:8888/v1') + f('wsJudgeModel', 'Model', J.model, 'GLM-5.3-Flash-godot') + key + kind + f('wsJudgeAgainst', PT('Saved stock answers', 'against_report'), J.against, 'latest, an id such as base-20261221T100000Z, or a path');
  const why = {
    toggle: PT('The adapter is switched off for the base answers and on for the adapter’s, on the same llama-server, then put back as it was.', 'POST /lora-adapters: scale 0, then 1, then restored.'),
    two: PT('The base model on one server, the model with the adapter (or merged into it) on another.', 'two endpoints.'),
    base: PT('For a model only one copy of fits in memory (GLM-5.3-Flash on one Spark). Step 1, now: the stock model answers alone, and its answers are saved. Step 2, later: serve your model and judge it against them.', 'save_base_report: score url/model alone → adapter-eval-base/1.'),
    against: PT('Step 2: your model answers now, and is compared with the stock model’s saved answers. The questions, packs and Godot settings come from that saved report, so both sides are asked exactly the same (a run that would ask anything differently is refused).', 'against_report: url/model = your model; settings from the report.'),
  }[m];
  const usesPacks = m !== 'against';
  const recUse = m === 'base' ? PT('the stock answers are saved beside it, and the run is added to its history', 'saved beside recipe.json') : m === 'against' ? PT('its saved stock answers are looked for first, and the report is saved beside it', 'base reports looked up here first') : PT('its record of the held-out questions decides what counts as unseen, and the report is saved beside it and added to its history', 'data/heldout.json decides held-out; report saved there');
  const match = !rec && rs.find(wsSamePacks);
  const recSel = W.extra.recipes ? `<span class="dim">${esc(W.extra.recipes)}</span>` : !L.recipes ? '<span class="dim"><span class="spin"></span> Reading your recipes…</span>'
    : `<select id="wsJudgeRecipe"><option value="" ${rec ? '' : 'selected'}>${PT('None: use the packs’ tests as they are', 'none')}</option>${rs.map((r) => `<option value="${esc(r.slug)}" ${rec && rec.slug === r.slug ? 'selected' : ''}>${esc(r.name || r.slug)} (${esc(r.model || '?')}${r.route ? ` · ${esc(r.route)}` : ''})${wsSamePacks(r) ? PT(' · made from the ticked packs', ' · same packs') : ''}</option>`).join('')}</select>`;
  const N = wsCount('judge', J.n);
  return `<div class="ws-lwhere">${PT('Is the adapter worth keeping? Periscope asks the base model and the model with the adapter the same held-out questions (and, if you like, the Godot tasks) and keeps it only if it helps and breaks nothing else.', 'adapter_eval: packs’ held-out probes (closed/retrieval), controls, regression, godot_bench; compile_lora thresholds.')}</div>
    <div class="ws-form" style="margin-top:8px"><div class="ws-row"><div class="seg small" id="wsJudgeMode">${WS_JUDGE_MODES.map(([k, plain, tech]) => `<button data-ws="judgeMode" data-mode="${k}" class="${m === k ? 'on' : ''}">${esc(PT(plain, tech))}</button>`).join('')}</div></div>
      <div class="ws-rules">${why}</div>
      <div class="grid">${rows}
        ${usesPacks ? `<span class="muted">Packs</span><span>${packs.length ? packs.map((k) => `<span class="badge">${esc(wsPackName(k))}</span>`).join(' ') : `<span class="dim">${PT('Tick the packs it was trained on in step 2.', 'No packs ticked.')}</span>`}</span>` : ''}
        <span class="muted">${PT('Recipe', 'recipe_dir')}</span><span class="ws-row">${recSel}</span>
      </div>
      <div class="dim ws-note" id="wsJudgeRecipeNote">${rec ? `${esc(rec.name || rec.slug)}: ${recUse}.` : match ? PT(`“${esc(match.name || match.slug)}” was made from the ticked packs: choose it above to use its record of the held-out questions. Until you do, no recipe is used.`, `suggested: ${esc(match.slug)} (same packs); none sent`) : PT('No recipe: the packs’ current tests are used as they are, and the report goes to Periscope’s own folder.', 'no recipe_dir')}</div>
      ${usesPacks ? `<div class="ws-row"><label class="muted"><input type="checkbox" id="wsJudgeGodot" ${J.godot ? 'checked' : ''}> ${PT('Godot tasks too', 'godot')}</label><label class="muted">${PT('tries per Godot task', 'godot n')} <input class="inp ws-num" id="wsJudgeN" type="number" min="${WS_COUNTS.judge[1]}" max="${WS_COUNTS.judge[2]}" step="1" value="${esc(J.n)}" placeholder="${WS_COUNTS.judge[0]}" ${J.godot ? '' : 'disabled'}></label><span class="dim" id="wsJudgeCount">${J.godot && N.why ? `<span class="ws-bad">${esc(N.why)}</span>` : ''}</span></div>` : ''}
      <div id="wsJudgePriv">${wsHostedHtml(wsJudgeHosted(), 'their test questions and facts', 'wsJudgeAllow', J.allowFor)}</div>
      <div class="ws-row"><button class="btn primary" data-ws="runJudge" data-wsjob="judge" data-busy="${m === 'base' ? 'Asking' : 'Judging'}" ${busy || (usesPacks && !packs.length) ? 'disabled' : ''}>${busy ? `<span class="spin"></span> ${m === 'base' ? 'Asking…' : 'Judging…'}` : m === 'base' ? PT('Save the stock model’s answers', 'save base report') : 'Judge the adapter'}</button></div>
    </div>
    ${J.result ? (J.result.error ? `<div class="ws-result failed"><div class="ws-err">${esc(J.result.error)}</div></div>` : `<div class="ws-result">${J.result.format === 'adapter-eval-base/1' || J.result.mode === 'base_report' ? wsBaseReportHtml(J.result) : wsJudgeResultHtml(J.result)}</div>`) : ''}`;
}
function wsLoraHtml() {
  const W = S.ws, L = W.lora, lm = wsLoraModel();
  if (!L.open && !lm) return '';
  if (!L._loaded && !L._loading) wsLoraLoad();
  if (L.tab === 'cloud' && L.job && !L._pollT) setTimeout(wsCjobPoll);   // the selected job's status, while it runs
  const tabs = [['recipe', 'Recipe', 'lora recipe'], ['cloud', 'Train in the cloud', 'lora cloud'], ['judge', 'Judge an adapter', 'lora eval']];
  return `<div class="panel-h"><span>${PT('Private LoRA', 'LoRA path')}</span><span class="r"><span class="seg small" id="wsLoraTabs">${tabs.map(([k, plain, tech]) => `<button data-ws="loraTab" data-tab="${k}" class="${L.tab === k ? 'on' : ''}">${esc(PT(plain, tech))}</button>`).join('')}</span>${!lm ? ' <button class="ibtn" data-ws="loraClose" title="Close">✕</button>' : ''}</span></div><div class="pb">
    ${L.tab === 'cloud' ? wsCloudTabHtml() : L.tab === 'judge' ? wsJudgeTabHtml() : wsRecipeTabHtml()}
    <div class="dim ws-note ws-honest">${WS_HONEST}</div></div>`;
}

/* ---- the credentials dialog: a masked field per credential, POST /lora/cloud/login, the value never shown again */
function wsLoginClose() { const m = document.getElementById('wsModal'); if (m) { m.querySelectorAll('input').forEach((i) => { i.value = ''; }); m.remove(); } S.ws.lora.login = null; }
function wsLoginOpen(name) {
  const L = S.ws.lora, p = (L.providers || []).find((x) => x.name === name); if (!p) return;
  const keys = p.key_env || [], src = p.sources || {}, inFile = keys.filter((k) => src[k] === 'file'), inEnv = keys.filter((k) => src[k] === 'env');
  wsLoginClose(); L.login = name;
  const m = document.createElement('div'); m.id = 'wsModal';
  m.innerHTML = `<div class="ws-modal-bg"><div class="ws-modal" role="dialog" aria-modal="true" aria-labelledby="wsLoginH">
    <h3 id="wsLoginH">Your ${esc(p.title || name)} ${keys.length === 1 ? 'key' : 'keys'}</h3>
    <p class="muted">Saved on this computer in Periscope’s credentials file, readable only by your account. Periscope sends ${keys.length === 1 ? 'it' : 'them'} to ${esc(p.title || name)} and nowhere else, never shows ${keys.length === 1 ? 'it' : 'them'} again, and keeps ${keys.length === 1 ? 'it' : 'them'} out of logs, plans and job records.</p>
    ${inEnv.length ? `<p class="ws-rules">${inEnv.map((k) => `<span class="mono">${esc(k)}</span>`).join(', ')} ${inEnv.length === 1 ? 'is' : 'are'} set in your environment, which wins over a saved key.</p>` : ''}
    ${keys.map((k) => `<label class="ws-login-row"><span class="mono">${esc(k)}</span><input class="inp mono" type="password" autocomplete="off" spellcheck="false" data-key="${esc(k)}" placeholder="${src[k] === 'file' ? 'saved: type a new one to replace it' : 'paste it here'}"></label>`).join('')}
    <div class="ws-login-msg"></div>
    <div class="ws-row"><button class="btn primary" data-login="save">Save</button>${inFile.length ? '<button class="btn danger" data-login="remove">Remove the saved key</button>' : ''}<button class="btn" data-login="cancel">Cancel</button></div>
  </div></div>`;
  document.body.appendChild(m);
  const first = m.querySelector('input'); if (first) first.focus();
  const send = async (values, what) => {
    const msg = m.querySelector('.ws-login-msg'); msg.textContent = '';
    m.querySelectorAll('button').forEach((b) => { b.disabled = true; });
    try {
      const r = await wsApi('/lora/cloud/login', { provider: name, values });
      wsLoginClose();
      const saved = (r && r.saved) || [], removed = (r && r.removed) || [];
      toast(what === 'remove' ? `Removed the saved ${removed.join(', ') || 'key'} for ${p.title || name}` : `Saved ${saved.join(', ') || 'the key'} for ${p.title || name}${r && r.path ? ` in ${wsTail(r.path)}` : ''}`);
      await wsFetchExtra('providers'); wsPart('lora');
    } catch (e) {
      msg.textContent = e.message;
      m.querySelectorAll('button').forEach((b) => { b.disabled = false; });
    }
  };
  m.onclick = (e) => {
    if (e.target.classList.contains('ws-modal-bg')) return wsLoginClose();
    const b = e.target.closest('[data-login]'); if (!b || b.disabled) return;
    if (b.dataset.login === 'cancel') return wsLoginClose();
    if (b.dataset.login === 'remove') return send(Object.fromEntries(inFile.map((k) => [k, ''])), 'remove');
    const values = {};
    m.querySelectorAll('input[data-key]').forEach((i) => { if (i.value.trim()) values[i.dataset.key] = i.value; });
    if (!Object.keys(values).length) { m.querySelector('.ws-login-msg').textContent = 'Paste the key first.'; return; }
    send(values, 'save');
  };
  m.onkeydown = (e) => { if (e.key === 'Escape') wsLoginClose(); else if (e.key === 'Enter' && e.target.matches('input[data-key]')) m.querySelector('[data-login="save"]').click(); };
}

/* ---- cloud job status: polled every 5 s while the selected job is queued or running and the Cloud tab is open */
function wsStatusOf(r) {
  const st = r && typeof r.status === 'object' && r.status ? r.status : {}, rec = (r && r.job) || {};
  return { state: st.state || rec.state || (r && r.state) || null, progress: typeof st.progress === 'number' ? st.progress : null, message: st.message || '', error: (r && r.status_error) || null, at: Date.now() };
}
const WS_LOG_LINES = 200;
async function wsCjobStatus(id, quiet) {
  const L = S.ws.lora;
  try {
    const r = await wsApi(`/lora/cloud/jobs/${wsEnc(id)}${L.logsOpen ? `?logs=${WS_LOG_LINES}` : ''}`);
    L.jst[id] = wsStatusOf(r);
    if (L.logsOpen) L.logs[id] = typeof r.logs === 'string' ? r.logs : r.logs_error ? `(Couldn’t read the logs: ${r.logs_error})` : '';
  } catch (e) { L.jst[id] = { ...(L.jst[id] || {}), error: e.message, at: Date.now() }; if (!quiet) toast(e.message, true); }
  wsCjobsPart();
}
function wsCjobPoll() {
  const L = S.ws.lora;
  if (L._pollT || !L.job) return;   // one timer at a time
  L._pollT = setTimeout(async () => {
    L._pollT = null;
    const st = L.jst[L.job] || {}, j = (L.jobs || []).find((x) => wsCjobId(x) === L.job);
    const live = !st.state || ['queued', 'running', 'uploading', 'submitted'].includes(st.state);
    // stops when the job is finished, failed to answer, or the Cloud tab isn't on screen; showing the tab starts it again
    if (!(S.view === 'workshop' && L.tab === 'cloud' && $('#ws-lora .pb') && j && !j.foreign && live && !st.error)) return;
    await wsCjobStatus(L.job, true);
    wsCjobPoll();
  }, 5000);
}

const WS_HTML = { helpers: wsHelpersHtml, model: wsModelHtml, packs: wsPacksHtml, plan: wsPlanHtml, lora: wsLoraHtml, build: wsBuildHtml, variants: wsVariantsHtml, bench: wsBenchHtml };

function wsAsideHtml() {
  return `<div class="in-sec"><h4>${PT('How a variant is made', 'Pipeline')}</h4><div class="plainsum">${PT(
    'Your model file is the starting point and is never changed. Packs hold what it should learn: facts (each with the passage it came from), good answers, and test questions it never trains on. Periscope tests the model before and after, keeps a trained copy only if it scores better, and saves the recipe so you can rebuild it on a newer model file.',
    'base GGUF (read-only) + packs (facts with spans, behaviours, held-out probes) → plan → compile (LoRA → merge → GGUF), local-lora (adapter) or retrieval recipe → scorecard (closed / retrieval / compiled / compiled+retrieval) → verdict → recipe saved for rebuilds.')}</div></div>
    <div class="in-sec"><h4>${PT('Trained, or looked up?', 'compile vs retrieval')}</h4><div class="muted">${PT(
      'Periscope trains every model it opens. For small Qwen 3.5, Gemma 3 and Granite MoE files the knowledge becomes a small change to the weights, merged into a new .gguf. For every other model what it learns is saved as a small adapter that llama.cpp loads next to the model file. A model needn’t fit in memory for that: what doesn’t fit is read from your drive piece by piece, which can take hours or days, so the plan says how long first. Looking things up is ready right away, works for any model, and keeps facts exact: the matching facts from your packs are put in front of the model with each question. For Qwen4 and GLM-5.3-Flash you can also train on another machine: Periscope writes the recipe (Qwen4 on your DGX Spark, on the GGUF you serve; a 16-bit Qwen4 LoRA and GLM on rented GPUs), then judges whether to keep the result.',
      'compile: qwen35, gemma3, granitemoe that fit in memory. local-lora: every other arch (base in memory or streamed, adapter output). external-lora: qwen4exp: gguf on the Spark (Unsloth on the served GGUF → llama-server --lora), lora16 / merge on a rented H200 or 2x H100 (~130 GB). glm5-next (GLM-5.3-Flash, ~352 GB at 8-bit): a cloud LoRA → lora merge → EXL3 on one Spark. Retrieval for any model.')}</div></div>
    <div class="in-sec"><h4>${PT('Training in the cloud', 'cloud_train')}</h4><div class="muted">${PT(
      'Nothing is uploaded until you have seen exactly which files would go, where, and how long they stay, and ticked the box naming that provider. Text from books you own needs a second, separate tick. Your keys are saved on this computer only (readable by your account alone), sent only to that provider and never shown again. “Forget” deletes the uploads there where the provider allows it.',
      'Consent bound to provider + files (sha256) + options + endpoint; private_data_ok for book text; manifest/heldout kept home; credentials.json 0600, scrubbed from every record; forget_job.')}</div></div>
    <div class="in-sec"><h4>${PT('Is it any good at Godot?', 'Godot bench')}</h4><div class="muted">${PT(
      'The Godot benchmark asks any model on any OpenAI-style server to write scripts for the Godot tasks, on its own and with help, and Godot judges every one. Run it before and after a variant or a LoRA, then compare the two reports.',
      'godot_bench.run: tasks × {closed, rules, retrieval, rules+retrieval} × n; compare(a, b) per task and condition.')}</div></div>
    <div class="in-sec"><h4>${PT('Your books stay private', 'Privacy')}</h4><div class="muted">${PT(
      'Book pages go to your reader (or your helper, if you set no reader: see Helpers at the top). Point it at a model on this computer or your own network and nothing leaves your machines; a hosted reader needs your explicit OK. DRM-protected ebooks are refused (Periscope never removes DRM), and packs made from your own copies are marked “personal copy” and won’t export or share unless you force it.',
      'Reader defaults to a local/LAN teacher; hosted needs allow_hosted. Encrypted EPUBs refused. licence=personal-copy packs refuse export without force.')}</div></div>
    <div class="in-sec"><h4>${PT('Prefer a terminal?', 'CLI')}</h4><div class="muted">${PT('Every plan step shows its command, with a Copy button. The same work runs from Python in Periscope’s engine folder:', 'Same operations:')} <code>python -m periscope.packs …</code></div></div>`;
}

/* ---- actions */
async function wsPickPaths(native, promptText) {
  if (wsNative(native)) { const r = await window.periscope[native](); return r == null ? null : [].concat(r).filter(Boolean); }
  const r = prompt(promptText); return r ? r.split(/[;\n]/).map((x) => x.trim()).filter(Boolean) : null;
}
async function wsFetchCard(B) {
  const r = B.result || {};
  if (r.scorecard && typeof r.scorecard === 'object') { B.scorecard = r.scorecard; return; }
  if (!r.scorecard_id) return;
  const rp = (r.recipe && r.recipe.packs) || [];
  const keys = [...new Set([...rp.map((p) => (typeof p === 'string' ? p : p.key || p.slug || p.id)), ...S.ws.picked].filter(Boolean))];
  for (const k of keys) {
    try { B.scorecard = await wsApi(`/packs/${wsEnc(k)}/scorecards/${wsEnc(r.scorecard_id)}`); B.cardErr = null; return; }
    catch (e) { B.cardErr = e.message; }
  }
}
function wsAfterBuild(name) {
  return async (j) => {
    const B = { result: j.result || {}, at: Date.now(), name };
    await wsFetchCard(B);
    S.ws.build = B;
    await wsReload('variants', 'packs');
  };
}
// A pack made for a book that was then refused (DRM, a hosted reader…) is removed again while it is still empty, so a
// refusal leaves your packs as they were. If the engine can't delete it, it is kept and used for the next book.
async function wsDropNewPack(made) {
  const W = S.ws, B = W.book, sum = (x) => Object.values(x && typeof x === 'object' ? x : {}).reduce((a, v) => a + (+v || 0), 0);
  try {
    const d = await wsApi(`/packs/${wsEnc(made.key)}`);
    if (sum(d.facts) || sum(d.behaviours) || d.sources || d.probes) { B.target = made.key; return `The new pack “${made.name}” already holds what was read before the error, so it was kept.`; }
    await wsApi(`/packs/${wsEnc(made.key)}/delete`, {});
    B.target = '__new'; B.newName = made.name;
    return `The empty pack “${made.name}” made for it was removed again.`;
  } catch (e) {
    B.target = made.key;
    return `The pack “${made.name}” made for it is still there, empty (${e.message}). The next book you add goes into it.`;
  } finally {
    await wsFetch('packs');
  }
}
// A book import that failed: the message stays in step 2 (a DRM refusal says so in full). If the engine refused a
// reader as hosted that this screen took for local, the checkbox appears for the host it named, for this target.
async function wsBookFailed(e, label, made) {
  const W = S.ws, B = W.book, msg = e.message;
  B.consentFor = null; B.refused = null;
  const note = made ? await wsDropNewPack(made) : '';
  const m = /Refusing to send book pages to the (?:reader|teacher) at (.+?): /.exec(msg);
  if (m || /allow_hosted|\bhosted\b/i.test(msg)) B.refused = { sig: wsBookPrivacy(wsBookTarget()).sig, host: m ? m[1] : '', text: msg };
  W.last = { title: `${label} failed`, error: msg, note };
  return true;
}
// Scroll the checked script to a line and flash it (the view opens if it was folded).
function wsShowLine(n) {
  const row = document.getElementById('wsL' + n); if (!row) return;
  const d = row.closest('details'); if (d) d.open = true;
  row.scrollIntoView({ behavior: 'smooth', block: 'center' });
  row.classList.remove('flash'); void row.offsetWidth; row.classList.add('flash');
}
/* ---- the newer actions (Godot knowledge, script check, benchmark, LoRA), one handler each */
// Tick the pack a seeding job made or filled: the one its result names, else the first whose name matches `re`.
function wsTickResultPack(r, re) {
  const W = S.ws; r = r || {};
  const k = r.slug || r.key || (r.pack && (r.pack.slug || r.pack.id || r.pack.key)) || r.id;
  const hit = (W.packs || []).find((p) => (k && (wsKey(p) === k || p.id === k))) || (re && (W.packs || []).find((p) => re.test(p.name || '')));
  if (hit) { W.picked.add(wsKey(hit)); wsSavePick(); wsSchedulePlan(); }
}
const wsNoGodot = () => !!(S.ws.godot && S.ws.godot.available === false);
const wsNeedGodot = () => { if (!wsNoGodot()) return false; toast('Godot isn’t installed yet: click “Install Godot 4.8” first', true); return true; };
// A route that may answer with a job (followed like any other) or, from a quicker engine, with the result itself.
const wsIsJob = (r) => r && typeof r === 'object' && r.id != null && ('done' in r || 'progress' in r) && !('job_id' in r);
async function wsMaybeJob(start, label, kind, onResult, onFail) {
  const W = S.ws;
  W.running[kind] = 'starting'; wsRefresh();
  let r;
  try { r = await start; } catch (e) { delete W.running[kind]; toast(e.message, true); let shown = false; try { shown = onFail ? await onFail(e) : false; } catch (_) { /* shown below */ } if (!shown) W.last = { title: `${label} failed`, error: e.message }; wsRefresh(); return; }
  delete W.running[kind];
  if (wsIsJob(r)) return wsJob(Promise.resolve(r), label, kind, (j) => onResult(j.result), onFail);
  try { await onResult(r); } finally { wsRefresh(); }
}
async function wsLoadChecklist() {
  const M = S.ws.more;
  M.checklistBusy = true; M.checklistErr = null; wsPart('packs');
  try {
    const r = await wsApi('/packs/game-feel/checklist' + (M.topic ? `?topic=${wsEnc(M.topic)}` : ''));
    M.checklist = String(r.text || '');
    if (Array.isArray(r.topics) && r.topics.length) M.topics = r.topics.filter((t) => t && t.id).map((t) => [String(t.id), String(t.title || t.id)]);
  } catch (e) { M.checklist = null; M.checklistErr = e.message; }
  M.checklistBusy = false; wsPart('packs');
}
// A script picked with "Open a .gd file…": read here, in the window (no upload); a file this big isn't a script.
const WS_GD_MAX = 1024 * 1024;
async function wsReadGd(input) {
  const f = input.files && input.files[0]; if (!f) return;
  const C = S.ws.check;
  if (f.size > WS_GD_MAX) { toast(`${f.name} is ${wsSize(f.size)}: that is far bigger than a script. Paste the part to check instead.`, true); input.value = ''; return; }
  try { C.code = await f.text(); C.file = f.name; } catch (e) { toast(`Couldn’t read ${f.name}: ${e.message}`, true); }
  input.value = '';
  wsPart('packs');
}
// the judge's servers are remembered like the benchmark's: the key variables' NAMES, never a key
function wsJudgeSave() { const J = S.ws.lora.judge; localStorage.setItem('periscope.ws.judge', JSON.stringify({ url: J.url.trim(), model: J.model.trim(), aurl: J.aurl.trim(), amodel: J.amodel.trim(), kind: J.kind, keyEnv: J.keyEnv.trim(), akeyEnv: J.akeyEnv.trim() })); }
async function wsCloudSubmitted(rec) {
  const L = S.ws.lora, P = L.plan || {};
  const title = ((P.consent || {}).provider_title) || P.provider || (rec && rec.provider) || 'the provider';
  L.plan = null; L.planFor = ''; L.okUploads = false; L.okBooks = false;
  await wsFetchExtra('cjobs');
  const js = L.jobs || [], hit = rec && js.find((j) => (rec.job_id && j.job_id === rec.job_id && j.provider === rec.provider) || (rec.record && j.record === rec.record));
  L.job = hit ? wsCjobId(hit) : rec ? wsCjobId(rec) : L.job;
  toast(`Training started at ${title}${rec && rec.job_id ? ` (job ${rec.job_id})` : ''}`);
  wsPart('lora');
  if (L.job) { await wsCjobStatus(L.job, true); wsCjobPoll(); }
}
const WS_ACTIONS = {
  /* The helper models. W.hp.busy is set while a save or clear is on its way: the buttons that would start another
     are drawn disabled and their actions return, so a double click sends one request. */
  hpToggle() { const hp = S.ws.hp; if (hp.busy) return; hp.open = !hp.open; if (!hp.open) { hp.form = null; wsHpTyped = ''; } wsPart('helpers'); },
  hpForm(b) {
    const W = S.ws, H = W.helpers, role = b.dataset.for === 'reader' ? 'reader' : 'teacher'; if (!H || W.hp.busy) return;
    wsHpTyped = '';
    W.hp.open = true;
    const F = { role, src: 'other', route: '', url: '', model: '', keyEnv: '', keyEnvWhy: '', envHold: false, only: false, from: '', forget: false, lists: {}, asking: {}, saving: false };
    wsHpFill(F, role === 'teacher' ? H.teacher : H.reader);
    W.hp.form = F;
    wsPart('helpers');
    wsHpFocus(F.src === 'vision' ? 'wsHpRoute' : 'wsHpUrl');
    if (F.src === 'vision') return WS_ACTIONS.hpList();
  },
  hpCancel() { const F = S.ws.hp.form; if (!F || F.saving) return; S.ws.hp.form = null; wsHpTyped = ''; wsPart('helpers'); wsHpFocus(`wsHpChange-${F.role}`); },
  async hpRetry() { await wsHpReload(); },
  // POST /helpers/models: what the server offers, saving nothing. A typed key goes with this one request only. The
  // answer is kept for the URL it was asked for (another may be asked meanwhile); when it arrives and the form now
  // points at Vision with no list yet, Vision is asked.
  async hpList() {
    const W = S.ws, F = W.hp.form; if (!F || F.saving) return;
    const url = wsHpFormUrl(F), k = wsHpUrlKey(url);
    if (!url) { toast('Type the server’s URL first, like http://spark.local:8000/v1', true); return; }
    if (F.asking[k]) return;
    if (F.src === 'other' && (wsHpEnvRefused(F) || F.envHold)) { F.envHold = false; toast(F.keyEnvWhy, true); wsPart('helpers'); return; }
    const env = F.src === 'other' ? F.keyEnv.trim() : '', body = { base_url: url, for: F.role };
    if (env) body.api_key_env = env;
    if (F.src === 'other' && !(F.only && wsHpPack()) && wsHpTyped.trim()) body.api_key = wsHpTyped.trim();
    F.asking[k] = true; wsPart('helpers');
    let r = null, err = null;
    try { r = await wsHpAsk(body); } catch (e) { err = wsHpScrub(e.message); }
    delete F.asking[k];
    const routes = r && Array.isArray(r.routes) ? r.routes.filter((x) => x && typeof x.id === 'string').map((x) => ({ id: x.id, name: typeof x.name === 'string' ? x.name : '', main: x.main === true, private: typeof x.private === 'boolean' ? x.private : null })) : null;
    if (routes && wsIsVision(url)) W.hp.routes = routes;   // what Vision says of its routes, for the lines that say where each runs
    if (W.hp.form !== F) return;   // the form was closed meanwhile
    F.lists[k] = err ? { base_url: url, err } : { base_url: url, reachable: !!r.reachable, error: r.error ? wsHpScrub(r.error) : null, models: Array.isArray(r.models) ? r.models : null, routes };
    wsPart('helpers');
    if (F.src === 'vision' && !wsHpList(F) && !wsHpListing(F)) return WS_ACTIONS.hpList();
  },
  async hpSave() {
    const W = S.ws, F = W.hp.form; if (!F || F.saving || W.hp.busy) return;
    const role = F.role, pk = F.only ? wsHpPack() : '', name = role === 'teacher' ? 'helper' : 'reader';
    let b;
    if (F.src === 'vision') b = { base_url: wsVisionUrl(), model: F.route || '' };
    else {
      const url = F.url.trim(), model = F.model.trim(), sv = wsHpSaved(role);
      if (!url) { toast('Type the server’s URL, like http://spark.local:8000/v1', true); return; }
      if (!/^https?:\/\//i.test(url)) { toast('The server’s URL must start with http:// or https://', true); return; }
      if (wsHpEnvRefused(F) || F.envHold) { F.envHold = false; toast(F.keyEnvWhy, true); wsPart('helpers'); return; }
      // Ollama, OpenAI and most hosted servers refuse a request that names no model
      if (!model) { toast('Name the model to use on that server: “Test and list models” shows the ones it offers.', true); wsHpFocus('wsHpModel'); return; }
      b = { base_url: url, model, api_key_env: F.keyEnv.trim() };
      const carried = wsHpCarried(F, pk, url, b.api_key_env);
      if (carried) { toast(carried, true); return; }
      // a key only when one was typed (or the saved one is to be forgotten): a key variable alone sends no key
      if (!pk && wsHpTyped.trim()) b.api_key = wsHpTyped.trim();
      else if (!pk && F.forget && sv && sv.api_key && wsSameUrl(sv.base_url, url)) b.api_key = '';
    }
    const T = wsHpTarget(F);
    if (T.clash) { toast(wsHpClashText(F, T), true); return; }
    F.saving = true; W.hp.busy = 'save'; wsPart('helpers');
    let r;
    try { r = pk ? await wsApi(`/packs/${wsEnc(pk)}/helpers`, { [role]: b }) : await wsApi(role === 'teacher' ? '/teacher' : '/reader', b); }
    catch (e) { F.saving = false; W.hp.busy = ''; wsPart('helpers'); toast(`Couldn’t save the ${name}: ${wsHpScrub(e.message)}`, true); return; }
    F.saving = false; W.hp.busy = '';
    const mine = W.hp.form === F;   // only this form closes, and only its typed key is dropped
    if (mine) { wsHpTyped = ''; W.hp.form = null; }
    // the toast says what the engine will run, from its answer
    const got = wsHpSavedAs(r, role, pk) || b;
    await wsHpReload(pk ? `${wsPackName(pk)} now uses its own ${name}: ${wsHpSaidWhere(got)}` : `The ${name} is now ${wsHpSaidWhere(got)}`);
    if (mine) wsHpFocus(`wsHpChange-${role}`);
  },
  async hpUseHelper() {
    const W = S.ws, F = W.hp.form; if (W.hp.busy || (F && F.saving)) return;
    W.hp.busy = 'useHelper'; wsPart('helpers');
    try { await wsApi('/reader', { clear: true }); } catch (e) { W.hp.busy = ''; wsPart('helpers'); toast(`Couldn’t change the reader: ${e.message}`, true); return; }
    W.hp.busy = '';
    if (W.hp.form === F) { wsHpTyped = ''; W.hp.form = null; }
    await wsHpReload('Books now use the helper to read pages');
    wsHpFocus('wsHpChange-reader');
  },
  async hpPackClear(b) {
    const W = S.ws, k = b.dataset.pack, role = b.dataset.for === 'reader' ? 'reader' : 'teacher'; if (W.hp.busy) return;
    W.hp.busy = `clear:${k}:${role}`; wsPart('helpers');
    try { await wsApi(`/packs/${wsEnc(k)}/helpers`, { [role]: null }); } catch (e) { W.hp.busy = ''; wsPart('helpers'); toast(`Couldn’t change ${wsPackName(k)}: ${e.message}`, true); return; }
    W.hp.busy = '';
    await wsHpReload(`${wsPackName(k)} now uses Periscope’s ${role === 'teacher' ? 'helper' : 'reader'}`);
  },
  /* More Godot knowledge */
  seedManual() {
    const W = S.ws; if (wsBusy('manual')) return;
    return wsJob(wsApi('/packs/seed/godot-manual', { version: '4.8-stable' }), 'Adding Godot best practices', 'manual', async (j) => {
      W.last = { title: 'Godot best practices (official manual)', result: j.result };
      await wsFetch('packs'); wsTickResultPack(j.result, /godot 4\.8 \(official docs\)/i);
    });
  },
  seedDemos() {
    const W = S.ws, M = W.more; if (wsBusy('demos') || wsNeedGodot()) return;
    return wsJob(wsApi('/packs/seed/godot-demos', { version: '4.8-stable', demos: M.demos, refresh: !!M.refresh }), `Importing Godot’s demo projects (${M.demos === 'all' ? 'every demo' : 'curated'})`, 'demos', async (j) => {
      W.last = { title: 'Godot 4.8 (official demos)', result: j.result };
      await wsFetch('packs'); wsTickResultPack(j.result, /official demos/i);
    });
  },
  seedFeel() {
    const W = S.ws, M = W.more; if (wsBusy('feel')) return;
    return wsJob(wsApi('/packs/seed/game-feel', { confirm: !!M.confirm, with_references: true }), 'Adding game-feel notes', 'feel', async (j) => {
      W.last = { title: 'Game feel & 3Cs', result: j.result };
      await wsFetch('packs'); wsTickResultPack(j.result, /game feel/i);
    });
  },
  seedRefs() {
    const W = S.ws, M = W.more, key = wsRefTarget(); if (wsBusy('refs')) return;
    if (!key) { toast('Make a pack first (add the Godot docs, for example)', true); return; }
    if (M.verify && wsNeedGodot()) return;
    return wsJob(wsApi(`/packs/${wsEnc(key)}/godot/seed-references`, { verify: !!M.verify }), `Adding reference answers to ${wsPackName(key)}`, 'refs', async (j) => {
      W.last = { title: `Reference answers: ${wsPackName(key)}`, result: j.result };
      W.picked.add(key); wsSavePick(); await wsFetch('packs'); wsSchedulePlan();
    });
  },
  async checklist() {
    const M = S.ws.more; M.checklistOpen = !M.checklistOpen; wsPart('packs');
    if (M.checklistOpen && M.checklist == null) await wsLoadChecklist();
  },
  lint() {
    const W = S.ws, keys = [...W.picked];
    if (!keys.length) { toast('Tick the packs to lint first', true); return; }
    for (const k of keys.filter((x) => !wsBusy('lint:' + x))) wsJob(wsApi(`/packs/${wsEnc(k)}/lint`, { write: true }), `Linting ${wsPackName(k)}`, 'lint:' + k, async (j) => { W.last = { title: `Lint: ${wsPackName(k)}`, result: j.result }; await wsFetch('packs'); });
  },
  /* Check a script */
  async checkScript() {
    const W = S.ws, C = W.check, el = $('#wsCheckCode');
    if (el) C.code = el.value;
    const code = C.code;
    if (C.busy) return;
    if (!code.trim()) { toast('Paste a script or open a .gd file first', true); return; }
    C.busy = true; C.for = code; C.forStrict = C.strict; C.godot = null; C.godotErr = null; C.lint = null; C.lintErr = null; wsPart('packs');
    await Promise.all([
      wsApi('/godot/lint', { code }).then((r) => { C.lint = r; }, (e) => { C.lintErr = e.message; }),
      wsNoGodot() ? (C.godot = 'skipped')
        : wsApi('/godot/check', { code, strict: C.strict, extends: 'auto', fragment: 'auto' }).then((r) => { C.godot = r; }, (e) => { C.godotErr = e.message; }),
    ]);
    C.busy = false; wsPart('packs');
  },
  /* Godot benchmark */
  runBench() {
    const W = S.ws, B = W.bench; if (wsBusy('bench')) return;
    const url = B.url.trim(), model = B.model.trim(), keyEnv = B.keyEnv.trim(), N = wsCount('bench', B.n);
    if (!url) { toast('Give the model’s server URL (it usually ends in /v1)', true); return; }
    if (!B.conds.length) { toast('Tick at least one way to ask it', true); return; }
    if (N.why) { toast(N.why, true); return; }
    if (wsBadKeyEnv(keyEnv)) { toast(WS_KEY_ENV_WHY, true); return; }
    if (!/^https?:\/\//i.test(url)) { toast('The server URL starts with http:// or https://', true); return; }
    if (B.conds.some((c) => c.includes('retrieval')) && !W.picked.size) { toast('The ways of asking with facts need packs: tick them in step 2, or untick those ways', true); return; }
    // the same predicate that shows the box, so when this refuses the box is on screen to tick
    const H = wsBenchHosted();
    if (H.needs && B.allowFor !== H.sig) { toast(`Facts from books you own would go to ${H.hosts.join(', ') || 'a server outside your machines'}. Tick the box under the note to allow that, or use a model on your own machines.`, true); return; }
    if (wsNeedGodot()) return;
    localStorage.setItem('periscope.ws.bench', JSON.stringify({ url, model, kind: B.kind, keyEnv }));
    const body = { target: { base_url: url, model, kind: B.kind, ...(keyEnv ? { api_key_env: keyEnv } : {}) }, n: N.n, conditions: [...B.conds], packs: [...W.picked], thinking: !!B.thinking };
    if (B.category) body.category = B.category;   // the engine picks the category's tasks ("tasks" or "category", not both)
    if (H.needs) body.allow_hosted = true;
    B.allowFor = null;   // one agreement, one run
    B.err = null;
    return wsJob(wsApi('/godot/bench', body), `Godot benchmark: ${model || url}`, 'bench', async (j) => {
      const r = j.result || {};
      B.report = r; B.open = r.id || (r.saved ? wsFile(r.saved) : ''); B.cmp = null; B.refused = null;
      await wsFetchExtra('reports');
    }, (e) => {
      // a refusal of a target this screen took for local (a Vision route Vision doesn't vouch for): the box comes up
      B.err = e.message; const R = wsHostedRefusal(e.message); B.refused = R ? { ...R, sig: H.base } : null; return true;
    });
  },
  async openReport(b) {
    const B = S.ws.bench, n = b.dataset.name; if (wsBusy('open:' + n)) return;
    S.ws.running['open:' + n] = 'starting'; wsPart('bench');
    try { B.report = await wsApi(`/godot/bench/${wsEnc(n)}`); B.open = n; B.err = null; } catch (e) { toast(e.message, true); }
    delete S.ws.running['open:' + n]; wsPart('bench');
    const el = $('#ws-bench .ws-bench-rep'); if (el) el.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
  },
  async compareReports() {
    const B = S.ws.bench, a = ($('#wsCmpA') || {}).value, b = ($('#wsCmpB') || {}).value;
    if (!a || !b) return;
    if (a === b) { toast('Pick two different reports to compare', true); return; }
    B.a = a; B.b = b; B.cmpBusy = true; wsPart('bench');
    try { B.cmp = await wsApi(`/godot/bench/compare?a=${wsEnc(a)}&b=${wsEnc(b)}`); } catch (e) { toast(e.message, true); }
    B.cmpBusy = false; wsPart('bench');
  },
  closeCmp() { S.ws.bench.cmp = null; wsPart('bench'); },
  closeBenchErr() { S.ws.bench.err = null; wsPart('bench'); },
  /* Private LoRA */
  loraTab(b) {
    const L = S.ws.lora; L.open = true; L.tab = b.dataset.tab || 'recipe';
    wsPart('lora'); wsLoraLoad();
    const el = $('#ws-lora'); if (el && !b.closest('#ws-lora')) el.scrollIntoView({ behavior: 'smooth', block: 'start' });
  },
  loraClose() { S.ws.lora.open = false; wsPart('lora'); },
  makeRecipe() {
    const W = S.ws, L = W.lora, packs = [...W.picked]; if (wsBusy('recipe')) return;
    if (!packs.length) { toast('Tick the packs it should learn in step 2', true); return; }
    const gguf = wsLoraGguf(L.model === 'auto' ? wsLoraModel() : L.model);
    const body = { model: L.model, packs, route: L.route, ...(gguf ? { base_gguf: gguf } : {}), ...(L.baseHf.trim() ? { base_hf: L.baseHf.trim() } : {}) };
    L.made = null;
    return wsMaybeJob(wsApi('/lora/recipe', body), 'Writing a LoRA recipe', 'recipe', async (r) => {
      L.made = r || {}; const rec = L.made.recipe || L.made; if (rec.slug) L.recipe = rec.slug;
      L.plan = null; await wsFetchExtra('recipes');
    }, (e) => { L.made = { error: e.message }; return true; });
  },
  cloudLogin(b) { wsLoginOpen(b.dataset.prov); },
  async cloudJobs() { await wsFetchExtra('cjobs'); wsCjobsPart(); },
  async cloudPlan() {
    const L = S.ws.lora, rec = wsLoraRecipe(); if (!rec || !L.provider || L.planBusy) return;
    let options; try { options = wsCloudOptions(); } catch (e) { toast(e.message, true); return; }
    const sig = wsPlanSig();
    L.planBusy = true; L.planErr = null; L.plan = null; L.okUploads = false; L.okBooks = false; wsPart('lora');
    try { const p = await wsApi('/lora/cloud/plan', { recipe: rec.path, provider: L.provider, options }); L.plan = p; L.planFor = sig; L.planOpts = options; L.planRecipe = rec.path; }
    catch (e) { L.planErr = e.message; }
    L.planBusy = false; wsPart('lora');
  },
  async cloudSubmit() {
    const L = S.ws.lora, P = L.plan; if (!P || L.submitBusy) return;
    const c = P.consent || {}, title = c.provider_title || P.provider;
    // the same conditions that enable the button, checked again here
    if (!P.supported) return;
    if (L.planFor !== wsPlanSig()) { toast('The settings changed since this plan: plan again, then agree to what it shows', true); return; }
    if (!L.okUploads) { toast(`Tick the box to allow the upload to ${title}`, true); return; }
    if (c.private_data && !L.okBooks) { toast('This recipe holds text from books you own: tick the second box to allow that too', true); return; }
    const consent = { ...c, uploads_ok: true, private_data_ok: !!(c.private_data && L.okBooks), given: new Date().toISOString() };
    L.submitBusy = true; wsPart('lora');
    let r;
    try { r = await wsApi('/lora/cloud/submit', { recipe: L.planRecipe, provider: P.provider, options: L.planOpts || {}, consent }); }
    catch (e) { L.submitBusy = false; L.okUploads = false; L.okBooks = false; L.planErr = `Nothing was started: ${e.message}`; toast(e.message, true); wsPart('lora'); return; }
    L.submitBusy = false; L.okUploads = false; L.okBooks = false;   // one agreement, one submission
    if (wsIsJob(r)) { L.plan = null; return wsJob(Promise.resolve(r), `Uploading to ${title}`, 'submit', (j) => wsCloudSubmitted(j.result), (e) => { L.planErr = `${title}: ${e.message}`; return true; }); }
    return wsCloudSubmitted(r);
  },
  async pickJob(b) {
    const L = S.ws.lora, id = b.dataset.id; if (L.job === id) return;
    L.job = id; L.logsOpen = false; wsCjobsPart();
    const j = (L.jobs || []).find((x) => wsCjobId(x) === id);
    if (j && !j.foreign) { await wsCjobStatus(id, true); wsCjobPoll(); }
  },
  async jobStatus() { const L = S.ws.lora; if (!L.job) return; if (L.jst[L.job]) delete L.jst[L.job].error; await wsCjobStatus(L.job); wsCjobPoll(); },
  async jobLogs() { const L = S.ws.lora; if (!L.job) return; L.logsOpen = !L.logsOpen; if (L.logsOpen) await wsCjobStatus(L.job); else wsCjobsPart(); },
  jobFetch() {
    const L = S.ws.lora, id = L.job; if (!id || wsBusy('fetch:' + id)) return;
    return wsMaybeJob(wsApi(`/lora/cloud/jobs/${wsEnc(id)}/fetch`, {}), 'Bringing the adapter home', 'fetch:' + id, async (r) => { L.fetched[id] = r || {}; await wsFetchExtra('cjobs'); },
      (e) => { L.fetched[id] = { error: e.message }; return true; });
  },
  async jobCancel() {
    const L = S.ws.lora, id = L.job; if (!id || L.actBusy) return;
    if (!confirm('Cancel this training job? What it has done so far is lost.')) return;
    L.actBusy = 'Cancelling'; wsCjobsPart();
    try { const r = await wsApi(`/lora/cloud/jobs/${wsEnc(id)}/cancel`, {}); toast(r && r.message ? r.message : 'Asked the provider to cancel the job'); } catch (e) { toast(e.message, true); }
    L.actBusy = ''; await wsCjobStatus(id, true);
  },
  async jobForget() {
    const L = S.ws.lora, id = L.job; if (!id || L.actBusy) return;
    const j = (L.jobs || []).find((x) => wsCjobId(x) === id) || {}, prov = (L.providers || []).find((x) => x.name === j.provider) || {};
    const opts = WS_FORGET[j.provider] || [];
    const extra = opts.filter(([k]) => L.forgetOpts[k]).map(([, t]) => t), kept = opts.filter(([k]) => !L.forgetOpts[k]).map(([, t]) => t.replace(/^also /, ''));
    if (!confirm(`Delete what this job left at ${prov.title || j.provider || 'the provider'} (the uploaded data${extra.length ? `, and ${extra.join(' and ')}` : ''}), where it allows that?${kept.length ? ` Kept there, as you left those boxes unticked: ${kept.join(' and ')}.` : ''} Whatever you already brought home stays on this computer.`)) return;
    L.actBusy = 'Deleting it there'; wsCjobsPart();
    // Every switch shown is sent with its value: an unticked box is false (keep it), never left to the provider's
    // default (for hf-jobs, the delete_adapter the job was submitted with).
    const sw = Object.fromEntries(opts.map(([k]) => [k, !!L.forgetOpts[k]]));
    try { L.forgot[id] = await wsApi(`/lora/cloud/jobs/${wsEnc(id)}/forget`, sw); } catch (e) { L.forgot[id] = { error: e.message }; }
    L.actBusy = ''; await wsFetchExtra('cjobs'); wsCjobsPart();
  },
  judgeMode(b) { S.ws.lora.judge.mode = b.dataset.mode; wsPart('lora'); },
  runJudge() {
    const W = S.ws, L = W.lora, J = L.judge, packs = [...W.picked], rec = wsJudgeRecipe(), m = J.mode; if (wsBusy('judge')) return;
    const url = J.url.trim(), model = J.model.trim(), aurl = J.aurl.trim(), amodel = J.amodel.trim(), against = J.against.trim() || 'latest';
    const keyEnv = J.keyEnv.trim(), akeyEnv = m === 'two' ? J.akeyEnv.trim() : '', N = wsCount('judge', J.n);
    if (m !== 'against' && !packs.length) { toast('Tick the packs the adapter was trained on in step 2', true); return; }
    if (!url) { toast(m === 'toggle' ? 'Give the llama-server’s URL (it was started with --lora)' : 'Give the server’s URL (it usually ends in /v1)', true); return; }
    if (wsBadKeyEnv(keyEnv) || wsBadKeyEnv(akeyEnv)) { toast(WS_KEY_ENV_WHY, true); return; }
    if (m !== 'against' && J.godot && N.why) { toast(N.why, true); return; }
    const body = { url, model, ...(keyEnv ? { api_key_env: keyEnv } : {}) };
    if (m !== 'against') Object.assign(body, { packs, godot: !!J.godot, ...(J.godot ? { n: N.n } : {}) });
    if (m === 'toggle') Object.assign(body, { kind: 'llama-server', toggle_lora: true });
    else if (m === 'two') { if (!aurl) { toast('Give the server with the adapter too', true); return; } Object.assign(body, { kind: J.kind, adapter_url: aurl, adapter_model: amodel || model, ...(akeyEnv ? { adapter_api_key_env: akeyEnv } : {}) }); }
    else if (m === 'base') Object.assign(body, { kind: J.kind, save_base_report: true });
    else Object.assign(body, { kind: J.kind, against_report: against });
    if (rec) body.recipe_dir = rec.path;   // only a recipe chosen in this tab
    if (m !== 'against' && J.godot && wsNoGodot()) { toast('Godot isn’t installed: untick “Godot tasks too”, or install Godot 4.8 first', true); return; }
    // the same predicate that shows the box, so when this refuses the box is on screen to tick
    const H = wsJudgeHosted();
    if (H.needs && J.allowFor !== H.sig) { toast(`Test questions from books you own would go to ${H.hosts.join(', ') || 'a server outside your machines'}. Tick the box under the note to allow that, or use models on your own machines.`, true); return; }
    if (H.needs) body.allow_hosted = true;
    J.allowFor = null;   // one agreement, one run
    wsJudgeSave(); J.result = null;
    return wsJob(wsApi('/lora/eval', body), m === 'base' ? 'Saving the stock model’s answers' : 'Judging the adapter', 'judge', async (j) => {
      J.result = j.result || {}; J.refused = null;
      if (m === 'base' && J.result.id) J.against = J.result.id;   // step 2 picks up the report just saved
      if (rec) await wsFetchExtra('recipes');
    }, (e) => {
      // a refusal of a server this screen took for local (a Vision route Vision doesn't vouch for): the box comes up
      J.result = { error: e.message }; const R = wsHostedRefusal(e.message); J.refused = R ? { ...R, sig: H.base } : null; return true;
    });
  },
};
async function wsAction(a, b) {
  const W = S.ws;
  if (Object.prototype.hasOwnProperty.call(WS_ACTIONS, a)) return WS_ACTIONS[a](b);
  if (a === 'refresh') { W.loaded = false; return wsLoad(); }
  if (a === 'pickModel') {
    if (W.picking) return;   // one file dialog at a time
    W.picking = true;
    try { const p = await window.periscope.pickModelFile(); if (p) wsSetModel(p); } finally { W.picking = false; }
    return;
  }
  if (a === 'usePath') { const p = ($('#wsPath') || {}).value || W.pathIn; if (!String(p).trim()) { toast('Type the full path to a .gguf file', true); return; } return wsSetModel(p); }
  if (a === 'useOpen') { const m = (W.models || []).find((x) => x.loaded); if (m) wsSetModel(m.path, m.name); return; }
  if (a === 'replan') return wsPlan();
  if (a === 'copyAll') {
    const steps = (W.plan && W.plan.steps) || [];
    const txt = steps.filter((s) => s.command).map((s) => `# ${s.what || s.id}${s.why ? ` (${s.why})` : ''}\n${s.command}`).join('\n\n');
    if (!txt) { toast('This plan has no commands to copy'); return; }
    return copyText(txt);
  }
  if (a === 'explain') {
    if (!W.plan || W.explainBusy) return;
    // the answer is shown only if it is still about the plan on screen (wsPlan and wsSetModel clear explainTok)
    const tok = {}; W.explainTok = tok; W.explainBusy = true; wsPart('plan');
    let text = null, err = null;
    try { const r = await wsApi('/variants/explain', { plan: W.plan }); text = String((r && r.text) || ''); } catch (e) { err = e; }
    if (W.explainTok !== tok) return;
    W.explainTok = null; W.explainBusy = false;
    if (err) toast(`Explain: ${err.message}`, true); else W.explain = text;
    wsPart('plan'); return;
  }
  if (a === 'seed') {
    if (wsBusy('seed')) return;
    return wsJob(wsApi('/packs/seed/godot-docs', { version: '4.8-stable' }), 'Adding Godot 4.8 docs', 'seed', async (j) => {
      W.last = { title: 'Godot 4.8 (official docs)', result: j.result };
      await wsFetch('packs');
      wsTickResultPack(j.result, /godot 4\.8/i);
    });
  }
  if (a === 'bookForm' || a === 'teachForm' || a === 'moreForm' || a === 'checkForm') { W.form = W.form === a.replace('Form', '') ? null : a.replace('Form', ''); W.book.consentFor = null; wsPart('helpers'); return wsPart('packs'); }
  if (a === 'closeForm') { W.form = null; W.book.consentFor = null; wsPart('helpers'); return wsPart('packs'); }
  if (a === 'clearLast') { W.last = null; return wsPart('packs'); }
  if (a === 'installGodot') return wsBusy('godot') ? undefined : wsJob(wsApi('/godot/install', {}), 'Installing Godot 4.8', 'godot', async (j) => { W.last = { title: 'Godot installed', result: j.result }; await wsFetch('godot'); });
  if (a === 'verify') {
    const keys = [...W.picked];
    if (!keys.length) { toast('Tick the packs to check first', true); return; }
    if (keys.every((k) => wsBusy('verify:' + k))) return;
    if (W.godot && W.godot.available === false) { toast('Godot isn’t installed yet: click “Install Godot 4.8” first', true); return; }
    for (const k of keys.filter((x) => !wsBusy('verify:' + x))) wsJob(wsApi(`/packs/${wsEnc(k)}/godot/verify`, {}), `Checking ${wsPackName(k)} with Godot`, 'verify:' + k, async (j) => { W.last = { title: `Godot check: ${wsPackName(k)}`, result: j.result }; await wsFetch('packs'); });
    return;
  }
  if (a === 'runLoop') {
    if (wsBusy('loop')) return;
    const T = W.teach, t = W.teacher || {}, tasks = W.tasks || [], key = wsTeachTarget();
    const task = T.task || (tasks[0] && tasks[0].id), gen = { base_url: (T.base_url || t.base_url || '').trim(), model: (T.model || t.model || '').trim() };
    if (!key) { toast('Choose the pack the answers go into', true); return; }
    if (!task) { toast('Pick a task', true); return; }
    if (!gen.base_url || !gen.model) { toast('Name the writer: its server URL and model', true); return; }
    const N = wsCount('loop', T.n); if (N.why) { toast(N.why, true); return; }
    if (W.godot && W.godot.available === false) { toast('Godot isn’t installed yet: click “Install Godot 4.8” first', true); return; }
    const title = (tasks.find((x) => x.id === task) || {}).title || task;
    return wsJob(wsApi(`/packs/${wsEnc(key)}/godot/loop`, { task, n: N.n, generator: gen }), `Teaching: ${title}`, 'loop', async (j) => {
      W.last = { title: `${title}: Godot-checked answers`, result: j.result };
      W.picked.add(key); wsSavePick(); await wsFetch('packs'); wsSchedulePlan();
    });
  }
  if (a === 'importBooks') {
    if (wsBusy('book')) return;
    const B = W.book, newName = B.newName.trim();
    let key = wsBookTarget();
    if (key === '__new' && !newName) { toast('Name the new pack first', true); return; }
    // the same predicate that shows the checkbox, so when this refuses the box is on screen to tick
    const P0 = wsBookPrivacy(key);
    if (P0.needs && B.consentFor !== P0.sig) { toast(`These pages would go to ${P0.hosts.join(', ') || 'a hosted service'}. Tick the box under the note to allow that, or point the reader at a model on your own machines.`, true); return; }
    W.running.book = 'starting'; wsPart('packs');   // from here on a second click finds the button disabled
    let started = false, made = null;
    try {
      const paths = wsNative('pickBooks') ? await wsPickPaths('pickBooks') : B.paths.split(/\n/).map((x) => x.trim()).filter(Boolean);
      if (!paths || !paths.length) { if (!wsNative('pickBooks')) toast('Type at least one file path', true); return; }
      if (key === '__new') {
        const p = await wsApi('/packs', { name: newName, description: 'Built from books I own' });
        made = { key: wsKey(p), name: p.name || newName };
        key = made.key; B.target = key; B.newName = ''; await wsFetch('packs');
      }
      // the consent covers the servers it was given for: if the reader changed meanwhile, ask again
      const extra = wsBookPrivacy(key).hosts.filter((h) => !P0.hosts.includes(h));
      if (extra.length) {
        const note = made ? await wsDropNewPack(made) : '';
        W.last = { title: 'Book not read', error: `The reader changed while you chose the files: the pages would now go to ${extra.join(', ')}. Check the note and try again.`, note };
        return;
      }
      const allow = P0.needs && B.consentFor === P0.sig;
      B.consentFor = null;   // one consent, one import
      const label = `Reading ${paths.length} book file${paths.length === 1 ? '' : 's'}`;
      started = true;
      wsJob(wsApi(`/packs/${wsEnc(key)}/import/book`, { paths, allow_hosted: allow }), label, 'book', async (j) => {
        W.last = { title: `Read into ${wsPackName(key)}`, result: j.result };
        W.form = null; B.paths = ''; B.refused = null;
        W.picked.add(key); wsSavePick(); await wsFetch('packs'); wsSchedulePlan();
      }, (e) => wsBookFailed(e, label, made));
    } catch (e) {
      const note = made ? await wsDropNewPack(made) : '';
      W.last = { title: 'Couldn’t add the book', error: e.message, note }; toast(e.message, true);
    } finally {
      if (!started) { delete W.running.book; wsPart('packs'); }
    }
    return;
  }
  if (a === 'build') {
    if (!W.model || !W.picked.size || wsBusy('build')) return;
    const name = (($('#wsName') || {}).value || '').trim() || wsName();
    return wsJob(wsApi('/variants/build', { name, model_path: W.model.path, packs: [...W.picked], ...(W.plan && W.plan.method === 'local-lora' ? {} : { register: !!W.register }), force: !!W.force, ...wsWayBody(), ...(wsOffersLocal() && wsWay() ? { method: wsWay() } : {}) }), `Building ${name}`, 'build', wsAfterBuild(name),
      (e) => { W.build = { error: e.message, stopped: !!e.stopped, name, at: Date.now() }; return true; });
  }
  if (a === 'loadVariant' || a === 'rebuild') {
    const slug = b.dataset.slug, v = (W.variants || []).find((x) => (x.slug || x.id || x.name) === slug) || {};
    if (a === 'loadVariant') {
      const m = v.model || {}, path = (typeof m === 'object' && m.path) || v.model_path;
      const keys = (v.packs || []).map((p) => (typeof p === 'string' ? p : p.key || p.slug || p.id)).filter(Boolean);
      if (keys.length) { W.picked = new Set(keys); wsSavePick(); }
      if (v.name) { W.name = v.name; W.nameTouched = true; }
      if (path) wsSetModel(path, typeof m === 'object' ? m.name : m); else { wsRefresh(); wsSchedulePlan(); }
      toast(`Loaded “${v.name || slug}” into the steps above`); return;
    }
    const kind = 'rebuild:' + slug, name = v.name || slug;
    if (wsBusy(kind)) return;
    W.running[kind] = 'starting'; wsPart('variants');   // the file dialog is open: a second click does nothing
    let started = false;
    try {
      const p = await wsPickPaths('pickModelFile', 'Full path to the new .gguf model file:');
      if (!p || !p.length) return;
      started = true;
      wsJob(wsApi(`/variants/${wsEnc(slug)}/rebuild`, { model_path: p[0] }), `Rebuilding ${name}`, kind, wsAfterBuild(name),
        (e) => { W.build = { error: e.message, stopped: !!e.stopped, name, at: Date.now() }; return true; });
    } finally {
      if (!started) { delete W.running[kind]; wsPart('variants'); }
    }
  }
}

const workshop = {
  html() {
    const W = S.ws, open = S.struct ? S.struct.name : null;
    if (!W.loaded && !W.loading) wsLoad();
    else if (W.loaded && W._open !== open) { W._open = open; wsReload('models'); }   // a model was opened or closed: refresh "loaded"
    return `<div class="ws">
    <div class="vhead"><div><h1>Workshop</h1><p>${PT('Make your own version of a model file on your disk: choose what it should know, read the plan, build it, and rebuild it later on a newer model.', 'Base GGUF + knowledge packs → plan → compile (LoRA, merge, GGUF) for small qwen35, gemma3 and granitemoe files, local-lora (adapter) for every other model, or a retrieval recipe. Every build is scored and kept as a rebuildable recipe.')}</p></div>
      <div class="tools"><button class="btn" data-ws="refresh">Refresh</button></div></div>
    <div id="jobBanner" class="jobline">${jobHtml()}</div>
    ${W.loaded ? '' : '<div class="jobline"><span class="spin"></span> Reading your packs, model files and variants…</div>'}
    <div class="panel ws-hp" id="ws-helpers">${wsHelpersHtml()}</div>
    <div class="ws-grid"><div class="panel" id="ws-model">${wsModelHtml()}</div><div class="panel" id="ws-packs">${wsPacksHtml()}</div></div>
    <div class="panel" id="ws-plan">${wsPlanHtml()}</div>
    <div class="panel" id="ws-lora">${wsLoraHtml()}</div>
    <div class="panel" id="ws-build">${wsBuildHtml()}</div>
    <div class="panel" id="ws-variants">${wsVariantsHtml()}</div>
    <div class="panel" id="ws-bench">${wsBenchHtml()}</div></div>`;
  },
  mount() {
    const W = S.ws;
    wsHpRestore();
    $('#main').onclick = async (e) => {
      const t = e.target;
      if (t.closest('a[href="#"]')) e.preventDefault();
      const cp = t.closest('[data-copy]'); if (cp) return copyText(cp.dataset.copy);
      const rv = t.closest('[data-reveal]'); if (rv) { if (wsNative('revealPath')) window.periscope.revealPath(rv.dataset.reveal); return; }
      const fl = t.closest('[data-wsline]'); if (fl) { wsShowLine(+fl.dataset.wsline); return; }
      const b = t.closest('[data-ws]'); if (!b || b.disabled || b.matches(':disabled')) return;   // :disabled: also a button in a disabled fieldset
      try { await wsAction(b.dataset.ws, b); } catch (er) { toast(er.message, true); }
    };
    $('#main').onchange = (e) => {
      const t = e.target;
      if (t.dataset.wspack != null) { const k = t.dataset.wspack; t.checked ? W.picked.add(k) : W.picked.delete(k); wsSavePick(); ['helpers', 'packs', 'build', 'lora', 'bench'].forEach(wsPart); wsSchedulePlan(); return; }
      if (t.id === 'wsModelSel') { if (t.value) wsSetModel(t.value, t.selectedOptions[0] && t.selectedOptions[0].dataset.name); return; }
      if (t.id === 'wsReg') { W.register = t.checked; localStorage.setItem('periscope.ws.register', t.checked ? '1' : '0'); return; }
      if (t.id === 'wsForce') { W.force = t.checked; return; }
      if (t.name === 'wsWay') { W.way = t.value; if (W.way === 'external-lora') wsPart('lora'); wsPart('model'); wsPlan(); return; }
      if (t.dataset.wsbig) { queueMicrotask(() => { if (t.isConnected) wsBigSet(t); }); return; }   // a redraw that replaces the field "changes" it too: see _wsFocusOut
      if (t.id === 'wsBookTarget') { W.book.target = t.value; W.book.consentFor = null; W.book.refused = null; wsPart('packs'); wsPart('helpers'); return; }
      // the tick is for the servers named next to it (data-sig): another reader or target needs a new tick
      if (t.id === 'wsAllowHosted') { W.book.consentFor = t.checked ? t.dataset.sig || null : null; return; }
      if (t.id === 'wsTask') { W.teach.task = t.value; return; }
      if (t.id === 'wsTeachTarget') { W.teach.target = t.value; return; }
      // the Helpers panel's form
      const HF = W.hp.form;
      if (t.name === 'wsHpSrc' && HF) { HF.src = t.value; HF.keyEnvWhy = ''; HF.envHold = false; wsPart('helpers'); if (HF.src === 'vision' && !wsHpList(HF) && !wsHpListing(HF)) WS_ACTIONS.hpList(); return; }
      if (t.id === 'wsHpRoute' && HF) { HF.route = t.value; const el = $('#wsHpPriv'); if (el) el.innerHTML = wsHpPreviewHtml(HF); return; }
      // ticked: a key typed for Periscope's own helper goes nowhere; the form shows the pack's own one, if it has one
      if (t.id === 'wsHpOnly' && HF) { HF.only = t.checked; if (t.checked) wsHpTyped = ''; wsHpScope(HF); wsPart('helpers'); if (HF.src === 'vision' && !wsHpList(HF) && !wsHpListing(HF)) WS_ACTIONS.hpList(); return; }
      if (t.id === 'wsHpPackSel') { W.hp.pack = t.value; if (HF && HF.only) wsHpScope(HF); wsPart('helpers'); if (HF && HF.src === 'vision' && !wsHpList(HF) && !wsHpListing(HF)) WS_ACTIONS.hpList(); return; }
      if (t.id === 'wsHpForget' && HF) { HF.forget = t.checked; return; }
      // More Godot knowledge
      const M = W.more, C = W.check, B = W.bench, L = W.lora, J = L.judge;
      if (t.id === 'wsDemos') { M.demos = t.value; return; }
      if (t.id === 'wsDemosRefresh') { M.refresh = t.checked; return; }
      if (t.id === 'wsFeelConfirm') { M.confirm = t.checked; return; }
      if (t.id === 'wsFeelTopic') { M.topic = t.value; wsLoadChecklist(); return; }
      if (t.id === 'wsRefPack') { M.refPack = t.value; return; }
      if (t.id === 'wsRefVerify') { M.verify = t.checked; return; }
      // Check a script
      if (t.id === 'wsCheckFile') { wsReadGd(t); return; }
      if (t.id === 'wsCheckStrict') { C.strict = t.value; wsPart('packs'); return; }
      // Godot benchmark
      if (t.dataset.wscond != null) { const k = t.dataset.wscond; B.conds = WS_BCONDS.map(([c]) => c).filter((c) => (c === k ? t.checked : B.conds.includes(c))); wsPart('bench'); return; }
      if (t.id === 'wsBenchKind') { B.kind = t.value; return; }
      if (t.id === 'wsBenchCat') { B.category = t.value; wsPart('bench'); return; }
      if (t.id === 'wsBenchN') { B.n = t.value; wsPart('bench'); return; }
      if (t.id === 'wsBenchThink') { B.thinking = t.checked; return; }
      if (t.id === 'wsBenchAllow') { B.allowFor = t.checked ? t.dataset.sig || null : null; return; }
      if (t.id === 'wsCmpA') { B.a = t.value; return; }
      if (t.id === 'wsCmpB') { B.b = t.value; return; }
      // Private LoRA
      if (t.id === 'wsLoraModel') { L.model = t.value; L.route = 'auto'; wsPart('lora'); return; }
      if (t.id === 'wsLoraRoute') { L.route = t.value; wsPart('lora'); return; }   // the line saying where it trains follows the route
      if (t.dataset.wsrecipe != null || t.id === 'wsCloudRecipe') { L.recipe = t.dataset.wsrecipe != null ? t.dataset.wsrecipe : t.value; wsPart('lora'); return; }
      if (t.dataset.wsprov != null) { L.provider = t.dataset.wsprov; wsPart('lora'); return; }
      if (t.dataset.wsopt != null) { wsPart('lora'); return; }   // the plan on screen may now be out of date: say so
      // the two agreements: the second exists only when the plan says the upload holds book text
      if (t.id === 'wsOkUploads') { L.okUploads = t.checked; wsPart('lora'); return; }
      if (t.id === 'wsOkBooks') { L.okBooks = t.checked; wsPart('lora'); return; }
      if (t.dataset.wsforget != null) { L.forgetOpts[t.dataset.wsforget] = t.checked; return; }
      if (t.id === 'wsJudgeGodot') { J.godot = t.checked; const n = $('#wsJudgeN'); if (n) n.disabled = !t.checked; return; }
      if (t.id === 'wsJudgeKind') { J.kind = t.value; return; }
      if (t.id === 'wsJudgeAllow') { J.allowFor = t.checked ? t.dataset.sig || null : null; return; }
      if (t.id === 'wsJudgeN') { J.n = t.value; wsPart('lora'); return; }
      if (t.id === 'wsJudgeRecipe') { J.recipe = t.value; wsPart('lora'); return; }
    };
    $('#main').oninput = (e) => {
      const t = e.target;
      if (t.id === 'wsName') { W.name = t.value; W.nameTouched = !!t.value.trim(); }
      else if (t.dataset.wsbig) W.typed = { key: t.dataset.wsbig, value: t.value };
      else if (t.id === 'wsPath') W.pathIn = t.value;
      else if (t.id === 'wsBookNew') W.book.newName = t.value;
      else if (t.id === 'wsBookPaths') W.book.paths = t.value;
      else if (t.id === 'wsTaskN') W.teach.n = t.value;
      else if (t.id === 'wsGenUrl') W.teach.base_url = t.value;
      else if (t.id === 'wsGenModel') W.teach.model = t.value;
      else if (t.id === 'wsCheckCode') W.check.code = t.value;
      else if (t.id === 'wsBenchUrl') W.bench.url = t.value;
      else if (t.id === 'wsBenchModel') W.bench.model = t.value;
      else if (t.id === 'wsBenchKey') W.bench.keyEnv = t.value;
      else if (t.id === 'wsBenchN') { W.bench.n = t.value; const el = $('#wsBenchCount'); if (el) el.innerHTML = wsBenchCountHtml(); }
      else if (t.id === 'wsLoraGguf') W.lora.baseGguf = t.value;
      else if (t.id === 'wsLoraHf') W.lora.baseHf = t.value;
      else if (t.dataset.wsopt != null) W.lora.opts[t.dataset.wsopt] = t.value;
      else if (t.id === 'wsJudgeUrl') W.lora.judge.url = t.value;
      else if (t.id === 'wsJudgeModel') W.lora.judge.model = t.value;
      else if (t.id === 'wsJudgeAUrl') W.lora.judge.aurl = t.value;
      else if (t.id === 'wsJudgeAModel') W.lora.judge.amodel = t.value;
      else if (t.id === 'wsJudgeAgainst') W.lora.judge.against = t.value;
      else if (t.id === 'wsJudgeN') { W.lora.judge.n = t.value; const el = $('#wsJudgeCount'), N = wsCount('judge', t.value); if (el) el.innerHTML = N.why ? `<span class="ws-bad">${esc(N.why)}</span>` : ''; }
      else if (t.id === 'wsJudgeKey') W.lora.judge.keyEnv = t.value;
      else if (t.id === 'wsJudgeAKey') W.lora.judge.akeyEnv = t.value;
      else if (t.id === 'wsHpKey') wsHpTyped = t.value;   // never into S.ws
      else if (W.hp.form && (t.id === 'wsHpUrl' || t.id === 'wsHpModel' || t.id === 'wsHpKeyEnv')) {
        const F = W.hp.form; F[{ wsHpUrl: 'url', wsHpModel: 'model', wsHpKeyEnv: 'keyEnv' }[t.id]] = t.value;
        if (t.id === 'wsHpKeyEnv' && (F.keyEnvWhy || F.envHold)) { F.keyEnvWhy = ''; F.envHold = false; const w = $('#wsHpEnvWhy'); if (w) w.innerHTML = ''; }
        // where it would run, the saved key's note and the listing (one for another URL is stale) follow the URL
        const pv = $('#wsHpPriv'), kn = $('#wsHpKeyNote'), lo = $('#wsHpListOut');
        if (pv) pv.innerHTML = wsHpPreviewHtml(F);
        if (t.id !== 'wsHpModel' && kn) kn.innerHTML = wsHpKeyNoteHtml(F);
        if (t.id === 'wsHpUrl') {
          if (lo) lo.innerHTML = wsHpListHtml(F);
          const lb = $('#ws-helpers [data-ws="hpList"]'); if (lb) lb.disabled = wsHpListing(F);   // a listing is on its way for this URL, or not
        }
      }
      // where book text would go may have changed: redraw just that note (and its box)
      if (t.id === 'wsBenchUrl' || t.id === 'wsBenchModel') { const el = $('#wsBenchPriv'); if (el) el.innerHTML = wsHostedHtml(wsBenchHosted(), 'their facts', 'wsBenchAllow', W.bench.allowFor); }
      if (['wsJudgeUrl', 'wsJudgeModel', 'wsJudgeAUrl', 'wsJudgeAModel'].includes(t.id)) { const el = $('#wsJudgePriv'); if (el) el.innerHTML = wsHostedHtml(wsJudgeHosted(), 'their test questions and facts', 'wsJudgeAllow', W.lora.judge.allowFor); }
    };
    // a key variable's name is checked once it is left (or used), not while it is typed, nor when a redraw replaces
    // the field: the browser says the old field lost focus while it is being removed, so the check waits for the
    // script that redraws to finish, and skips a field no longer on the page. Nothing is redrawn here, so neither
    // the focus moving on nor a click is disturbed. (There is no onfocusout property: the listener is kept on #main
    // so that mounting again replaces it.)
    const main = $('#main');
    if (main._wsFocusOut) main.removeEventListener('focusout', main._wsFocusOut);
    main._wsFocusOut = (e) => {
      const el = e.target;
      if (S.view === 'workshop' && el.dataset.wsbig) { queueMicrotask(() => { if (el.isConnected && W.typed) wsBigSet(el); }); return; }
      if (S.view !== 'workshop' || el.id !== 'wsHpKeyEnv') return;
      queueMicrotask(() => { const HF = W.hp.form; if (el.isConnected && HF) wsHpEnvRefused(HF); });
    };
    main.addEventListener('focusout', main._wsFocusOut);
    $('#main').onkeydown = (e) => {
      if (S.view !== 'workshop') return;
      const id = e.target.id, HF = W.hp.form, inForm = !!(HF && e.target.closest && e.target.closest('.ws-hp-form'));
      const act = (a) => { e.preventDefault(); Promise.resolve(wsAction(a)).catch((er) => toast(er.message, true)); };
      // the Helpers form: Escape cancels it; Enter in the URL or key-variable box lists the models, in Model or Key saves
      if (e.key === 'Escape' && inForm && !HF.saving) { act('hpCancel'); return; }
      if (e.key !== 'Enter' || e.isComposing) return;
      if (id === 'wsPath') act('usePath');
      else if (id === 'wsName' && !$('#wsBuildBtn').disabled) act('build');
      else if (inForm && (id === 'wsHpUrl' || id === 'wsHpKeyEnv')) act('hpList');
      else if (inForm && (id === 'wsHpModel' || id === 'wsHpKey')) act('hpSave');
    };
  },
};

/* =================================================================== WEIGHTS */
// Big models keep their experts as hundreds of matrices in one tensor of many GB. They are read and shown one at a time:
// S.wexp is which. Rows are still counted in the whole tensor, as for every other model.
const stackOf = (name) => { if (!BIG()) return null; const m = /^blk\.(\d+)\./.exec(name), t = m && S.struct.layers[+m[1]].tensors.find((x) => x.name === name); return t && t.shape.length === 3 && /_exps\.weight$/.test(name) ? { n: t.shape[2], per: t.shape[1] } : null; };
// What an adapter would hold: the strands merged into this model, or else the one that is live on it.
function strandWork() {
  const ed = P().edits.filter((e) => e.op === 'strand'), R = S.strands || {}, live = R.status && R.status.live, s = live && (R.strands || []).find((x) => x.id === live.id), f = s && s.fits && s.fits[live.key];
  const parts = ed.length ? ed.map((e) => [e.tensor, e.rank]) : f ? f.targets.map((t) => [t, f.rank]) : [];
  const shape = (n) => { for (const L of S.struct.layers) { const t = L.tensors.find((x) => x.name === n); if (t) return t.shape; } return [0, 0]; };
  return { names: ed.length ? [...new Set(ed.map((e) => e.name || 'strand'))] : s ? [s.name] : [], bytes: parts.reduce((a, [n, r]) => { const sh = shape(n); return a + 4 * (r || 8) * (sh[0] + sh[1]); }, 0), live: !ed.length && !!s, hand: P().edits.length - ed.length };
}
function bigExportHtml() {
  const w = strandWork(), full = wsPlanBytes(), form = S.exportForm || (w.names.length && !w.hand ? 'adapter' : 'full'), any = P().edits.length || w.names.length, r = S.exportRes, base = S.struct.name.split(':')[0].replace(/-0000\d-of-\d+$/, '');
  const who = w.names.length ? w.names.map((n) => `“${esc(n)}”`).join(', ') : '';
  const opt = (k, title, size, text, off) => `<label class="opt exp-opt ${form === k ? 'on' : ''} ${off ? 'disabled' : ''}"><input type="radio" name="expForm" value="${k}" ${form === k ? 'checked' : ''} ${off ? 'disabled' : ''}><div><b>${title}<span class="badge">${size}</span></b><p>${text}</p></div></label>`;
  return `<div class="panel bigexport"><div class="panel-h"><span>Export</span><span class="r">${any ? '' : 'nothing to save yet'}</span></div><div class="pb" style="display:grid;gap:7px">
    ${any ? '' : `<div class="muted">Train a strand (Strands, or the Workshop) or change some weights here; then this saves the result.</div>`}
    ${opt('adapter', 'A small adapter', w.bytes ? wsSize(w.bytes) : 'a few MB', w.names.length ? w.hand ? `Holds what a strand learned (${who}). You also changed ${w.hand} thing${w.hand === 1 ? '' : 's'} by hand, and only a full copy can hold those: undo them, or save a full copy.` : `Holds what ${who} learned${w.live ? ' (live now)' : ''}. Your model file stays as it is, and llama.cpp loads the two together.` : 'For what a strand learned. Weights changed by hand need a full copy.', !w.names.length || w.hand > 0)}
    ${opt('full', 'A full copy', full ? wsGB(full) : 'as big as the model', `A whole new model file with your changes in it. ${full ? `It needs ${wsGB(full)} of free space, which is checked first, and` : 'It'} takes as long as copying a file that big.`, false)}
    <input class="inp" id="expName" value="${esc(base)}-${w.names.length === 1 ? esc(w.names[0].toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '')) : 'mine'}" style="font-family:var(--mono)" aria-label="Name">
    <button class="btn primary" id="export" style="justify-content:center" ${any && !S.exporting ? '' : 'disabled'}>${S.exporting ? '<span class="spin"></span> Saving…' : form === 'adapter' ? 'Save the adapter' : 'Save a full copy'}</button>
    <div class="muted" id="expEst"></div>
    <div id="expRes">${r ? `<div class="note" style="margin:0"><b>Saved ${r.form === 'adapter' ? 'the adapter' : 'the copy'}</b>${r.size || r.bytes ? ` (${wsSize(r.size || r.bytes)})` : ''}<br><span class="mono" style="word-break:break-all">${esc(r.path)}</span>${window.periscope && window.periscope.revealPath ? ` · <a href="#" data-reveal-out="${esc(r.path)}">show in folder</a>` : ''}
      <div style="margin-top:8px">To chat with it, start it in a terminal${r.form === 'adapter' ? ' (the model file and the adapter together)' : ''}:</div>${wsCopyRow(r.command || r.serve || (r.form === 'adapter' ? `llama-server -m "${S.struct.path}" --lora "${r.path}"` : `llama-server -m "${r.path}"`))}
      <div class="dim" style="font-size:10.5px">You need a recent llama.cpp for this. Then open http://127.0.0.1:8080, or point Vision at http://127.0.0.1:8080/v1.</div></div>` : ''}</div>
    <div class="dim" style="font-size:10.5px">The original model is never modified.</div></div></div>`;
}
const weights = {
  html() {
    const name = S.tensor, l = /^blk\.(\d+)\./.test(name) ? +name.split('.')[1] : S.layer;
    const edits = P().edits;
    const isFfn = GRAPH() ? /\.(ffn_(down|gate|up)(_exps)?|channel_mix_(key|value))\.weight$/.test(name) && LF(l).n > 0 : /ffn_(down|gate|up)/.test(name);
    const isExp = /_exps\.weight$/.test(name);
    const stk = stackOf(name), xl = stk ? labelOf(compId(l, 'ffn', S.wexp)) : null;
    if (stk) S.wexp = clamp(S.wexp, 0, stk.n - 1);
    return `
    <div class="vhead"><div><h1>Weight editor</h1><p>Browse every tensor in the GGUF, select a region${GRAPH() && !layersOf((x) => LF(x).n).length ? '' : ' or a functional neuron cluster'}, and zero, scale, prune, add noise to or mean-fill it. Edits apply to the live model immediately, so traces and skill tests reflect them, and they're saved with the project. ${BIG() ? `${MOE() ? 'Expert tensors are read one expert at a time. ' : ''}Export writes a llama.cpp LoRA adapter or a whole new GGUF.` : 'Export writes a new GGUF and registers it with Ollama.'}</p></div>
      <div class="tools"><div class="seg" id="wmode">${['original', 'edited', 'diff'].map((k) => `<button data-k="${k}" class="${S.wmode === k ? 'on' : ''}">${k[0].toUpperCase() + k.slice(1)}</button>`).join('')}</div></div></div>
    ${BIG() ? `<div id="jobBanner" class="jobline">${jobHtml()}</div>` : ''}
    <div class="w-grid">
      <div class="panel"><div class="panel-h"><span>${term('tensor', N('Tensors'))}</span><span class="r">${fmt(S.struct.n_tensors)} total</span></div><div class="tree" id="tree">
        ${S.struct.global.map((g) => `<div class="tn ${g.name === name ? 'on' : ''}" data-t="${g.name}">${g.name.replace('.weight', '')}<span>${g.dtype}</span></div>`).join('')}
        ${S.struct.layers.map((L) => `<div class="blk ${L.l === l ? 'open' : ''}" data-b="${L.l}"><span>${L.l === l ? '▾' : '▸'} blk.${L.l}</span><span class="dim">${{ attn: 'attn', deltanet: 'Δnet', local: 'sliding', global: 'global', moe: 'MoE', mla: 'MLA', kda: 'KDA', linear: 'linear', ssm: 'SSM', rwkv: 'RWKV', conv: 'conv', none: 'no mixer' }[L.type] || esc(KD(L.l).short)}${L.engram ? ' <span class="egm">◆</span>' : ''}${GRAPH() ? (expL(L.l) && L.type !== 'moe' ? ' + MoE' : '') : BIG() && !expL(L.l) ? ' dense' : ''}${edits.some((e) => e.tensor.startsWith(`blk.${L.l}.`)) ? ' <span style="color:var(--danger)">●</span>' : ''}</span></div>${L.l === l ? L.tensors.map((x) => `<div class="tn ${x.name === name ? 'on' : ''} ${edits.some((e) => e.tensor === x.name) ? 'ed' : ''}" data-t="${x.name}">${x.name.split('.').slice(2).join('.').replace('.weight', '')}<span>${x.dtype}</span></div>`).join('') : ''}`).join('')}
      </div></div>
      <div>
        <div class="panel"><div class="panel-h"><span class="mono" style="text-transform:none;letter-spacing:0;color:var(--text);font-size:12px">${esc(name)}</span><span class="r" id="tinfo"></span></div>
          ${stk ? `<div class="exp-nav"><button class="btn sm" data-ex="-1" ${S.wexp ? '' : 'disabled'} aria-label="Previous expert">‹</button><label>Expert <input class="inp" id="expNo" type="number" min="0" max="${stk.n - 1}" value="${S.wexp}" style="width:64px"></label><span class="dim">of ${stk.n} (0 to ${stk.n - 1})</span><button class="btn sm" data-ex="1" ${S.wexp < stk.n - 1 ? '' : 'disabled'} aria-label="Next expert">›</button>
            <span class="xl">${xl && xl.cat ? `<span class="sdot" style="background:${CATC[xl.cat]}"></span> ${esc(symName(compId(l, 'ffn', S.wexp)) || xl.label)}` : `<span class="dim">${LAB() ? PT('no clear specialty', 'unlabeled') : 'not mapped yet'}</span>`}</span></div>` : ''}
          <div class="wcv" id="wcvWrap"><div class="empty"><span class="spin"></span> Dequantizing…</div></div>
          <div class="wread"><span id="wread">hover to read values · drag to select a region</span><span>x = ne0 (input) · y = ne1 (output) · <span style="color:#58a6ff">■</span> negative <span style="color:#ff8c50">■</span> positive · max-|w| pooled</span></div>
          <div class="stats" id="wstats"></div></div>
        <div class="panel"><div class="panel-h"><span>${N('Value distribution')}</span><span class="r">log counts · grey = original</span></div><div class="hm-wrap" id="histWrap"><canvas id="hist"></canvas></div></div>
      </div>
      <div>
        <div class="panel"><div class="panel-h"><span>Selection</span></div><div class="pb" id="wselInfo" style="padding-bottom:4px"></div>
          ${isFfn && !stk && (isExp || !MOE() || !expL(l)) && !(GRAPH() && isExp) ? `<div class="pb" style="padding-top:4px;padding-bottom:0"><select id="grpSel" style="width:100%"><option value="">${isExp ? 'Select an expert…' : PT('Select a knowledge group…', 'Select a neuron cluster…')}</option>${Array.from({ length: LF(l).n }, (_, g) => { const id = compId(l, 'ffn', g), lb = labelOf(id); return `<option value="${g}" ${S.wgroup && S.wgroup.g === g ? 'selected' : ''}>${isExp ? 'expert ' : 'c'}${g} · ${esc(symName(id) || (lb && lb.label) || PT('no clear specialty', 'unlabeled'))}</option>`; }).join('')}</select></div>` : ''}
          <div class="opgrid"><button class="btn danger" data-op="zero">⌀ Zero</button><button class="btn" data-op="scale">× Scale <input id="opK" class="inp kbtn" value="0.5" style="width:38px"></button><button class="btn" data-op="prune">✂ Prune small</button><button class="btn" data-op="noise">≈ Add noise</button><button class="btn" data-op="mean">μ Mean-fill</button><button class="btn" data-op="restore">↺ Restore tensor</button></div></div>
        <div class="panel"><div class="panel-h"><span>Edit log</span><span class="r">${edits.length} active</span></div><div class="elog">
          ${edits.map((e) => `<div class="li"><span class="sdot" style="background:var(--danger)"></span><div class="grow"><div class="cond" title="${esc(e.note || '')}">${esc(e.note || e.op)}</div><div class="sub mono">${esc(e.tensor.replace('.weight', ''))} · ${e.op}${e.k != null && e.op === 'scale' ? ' ×' + e.k : ''}</div></div><button class="ibtn" data-undo="${e.id}" title="Undo">↶</button></div>`).join('') || '<div class="empty">No edits yet</div>'}</div></div>
        ${BIG() ? bigExportHtml() : `<div class="panel"><div class="panel-h"><span>Export</span></div><div class="pb" style="display:grid;gap:7px">
          <input class="inp" id="expName" value="${esc(S.struct.name.split(':')[0])}-periscope:edit-${edits.length}" style="font-family:var(--mono)">
          <button class="btn primary" id="export" style="justify-content:center" ${edits.length ? '' : 'disabled'}>Save as new Ollama model</button>
          <div class="dim" style="font-size:10.5px">The original model is never modified. Edited tensors are written as F16, so the edit is exact; all other tensors are copied byte-for-byte.</div><div id="expRes"></div></div></div>`}
      </div>
    </div>`;
  },
  mount() {
    const here = still();
    loadTensor();
    if (BIG() && (P().edits.length || (S.strands && S.strands.status && S.strands.status.live))) {   // what it needs, from the engine
      const f = ($('#main input[name=expForm]:checked') || {}).value;
      api(`/estimate?op=export&form=${f}`).then((r) => { const el = $('#expEst'); if (el && r.free != null) el.innerHTML = f === 'full' ? `Writes ${wsSize(r.bytes)}, ${spanText(r.seconds)}. ${r.free > r.bytes ? `There are ${wsSize(r.free)} free on that drive.` : `<span class="wrn">Only ${wsSize(r.free)} are free on that drive.</span>`}` : `Writes ${wsSize(r.bytes)}, in seconds.`; }).catch(() => {});
    }
    if (BIG() && !S.strands) api('/strands').then((r) => { if (here()) { S.strands = r; renderStatus(); redraw('weights'); } }).catch(() => {});   // the live strand is what an adapter holds
    const ex = $('#expNo'), pick = (n) => { const k = stackOf(S.tensor); S.wexp = clamp(Math.round(n) || 0, 0, k.n - 1); S.wsel = null; go('weights'); };
    if (ex) ex.onchange = () => pick(+ex.value);
    document.querySelectorAll('.exp-nav [data-ex]').forEach((b) => { b.onclick = () => pick(S.wexp + +b.dataset.ex); });
    if (BIG()) $('#main').onchange = (e) => { if (e.target.name === 'expForm') { S.exportForm = e.target.value; const y = $('#main').scrollTop; go('weights'); $('#main').scrollTop = y; } };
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
            const stk = stackOf(S.tensor);
            if (!S.wsel && !S.wgroup) { toast('Select a region or a neuron cluster first'); return; }
            const k = op === 'scale' ? +($('#opK').value || 0.5) : op === 'noise' ? 0.5 : 0;
            const body = S.wgroup ? { tensor: S.tensor, ...(stk && S.wgroup.expert ? { expert: S.wgroup.g } : { idx: S.wgroup.neurons, axis: S.wgroup.axis, ...(stk ? { expert: S.wexp } : {}) }), op, k, note: `${op} ${S.tensor.replace('.weight', '')} ${S.wgroup.expert ? 'expert ' : 'cluster c'}${S.wgroup.g}${labelOf(compId(S.wgroup.l, 'ffn', S.wgroup.g)) && labelOf(compId(S.wgroup.l, 'ffn', S.wgroup.g)).label ? ' (' + labelOf(compId(S.wgroup.l, 'ffn', S.wgroup.g)).label + ')' : ''}` }
              : { tensor: S.tensor, ...S.wsel, ...(stk ? { y0: S.wsel.y0 + S.wexp * stk.per, y1: S.wsel.y1 + S.wexp * stk.per, expert: S.wexp } : {}), op, k, note: `${op} ${S.tensor.replace('.weight', '')}${stk ? ` expert ${S.wexp}` : ''} [${S.wsel.x0}–${S.wsel.x1}, ${S.wsel.y0}–${S.wsel.y1}]` };
            await api('/edits', body);
          }
          S.struct.project = await api('/project', {});
          S.tview = null; renderStatus(); go('weights');
        } catch (er) { toast(er.message, true); }
        return;
      }
      const u = e.target.closest('[data-undo]');
      if (u) {
        try { await api('/edits/remove', { id: u.dataset.undo }); S.struct.project = await api('/project', {}); S.tview = null; renderStatus(); go('weights'); } catch (er) { toast(er.message, true); }
        return;
      }
      const cp = e.target.closest('[data-copy]'); if (cp) { copyText(cp.dataset.copy); return; }
      const ro = e.target.closest('[data-reveal-out]'); if (ro) { e.preventDefault(); window.periscope.revealPath(ro.dataset.revealOut); return; }
      if (e.target.id === 'export' && BIG()) {
        const form = ($('#main input[name=expForm]:checked') || {}).value || 'adapter', name = $('#expName').value.trim(); if (!name) { toast('Give it a name first', true); return; }
        S.exporting = true; S.exportRes = null; go('weights');
        try { const res = { form, ...(await follow(await api('/export', { name, form }), form === 'adapter' ? 'Saving the adapter' : 'Saving a full copy')) }; toast(`Saved ${res.path}`); if (here()) S.exportRes = res; }
        catch (er) { if (!er.told) toast(er.message, true); }
        if (here()) { S.exporting = false; redraw('weights'); }
        return;
      }
      if (e.target.id === 'export') {
        const b = e.target; b.disabled = true; b.innerHTML = '<span class="spin"></span> Writing GGUF & registering…';
        try { const r = await api('/export', { name: $('#expName').value.trim() }), box = $('#expRes'); if (box && here()) box.innerHTML = r.ollama ? `<div class="note">Saved <span class="mono">${esc(r.ollama)}</span>. Try it: <code>ollama run ${esc(r.ollama)}</code></div>` : `<div class="note">Saved <span class="mono wrapany">${esc(r.path)}</span>${fileOnly(r)}</div>`; toast(r.ollama ? 'Exported ' + r.ollama : 'Saved ' + r.path); }
        catch (er) { toast(er.message, true); }
        b.disabled = false; b.textContent = 'Save as new Ollama model';
      }
    };
  },
};
async function loadTensor() {
  const name = S.tensor, stk = stackOf(name), ex = S.wexp;
  if (!S.tview || S.tview.name !== name || (stk && S.tview._ex !== ex)) {
    const here = still();
    try { const v = await api(`/tensor?name=${encodeURIComponent(name)}${stk ? `&expert=${ex}` : ''}`); if (!here()) return; S.tview = v; S.tview._ex = ex; } catch (e) { if (here() && S.view === 'weights') $('#wcvWrap').innerHTML = `<div class="empty err">${esc(e.message)}</div>`; return; }
    S.tview._cur = f16(S.tview.grid.cur); S.tview._orig = f16(S.tview.grid.orig);
  }
  if (S.view !== 'weights' || S.tensor !== name || (stk && S.wexp !== ex)) return;
  const v = S.tview;
  if (stk && !S.wsel) S.wgroup = { l: +name.split('.')[1], g: ex, neurons: Array.from({ length: stk.per }, (_, i) => ex * stk.per + i), axis: 'y', expert: true, whole: v.expert != null };   // all of this expert, until you drag a region
  $('#tinfo').textContent = `${v.shape.join(' × ')} · ${v.dtype} · ${fmt(v.n)} params${v.edited ? ' · edited' : ''}`;
  $('#wstats').innerHTML = `<div><b>${v.stats.mean.toExponential(2)}</b><span>mean</span></div><div><b>${v.stats.std.toExponential(2)}</b><span>std</span></div><div><b>${(v.stats.zeros * 100).toFixed(2)}%</b><span>zeros</span></div><div><b>${v.stats.min.toFixed(4)}</b><span>min</span></div><div><b>${v.stats.max.toFixed(4)}</b><span>max</span></div><div><b>${v.dtype}</b><span>stored type</span></div>`;
  $('#wcvWrap').innerHTML = '<canvas id="wcv"></canvas>';
  drawW(); drawHist(); selInfo(); renderInspector();
}
// Rows/columns that belong to one FFN cluster (dense) or one expert (MoE: its rows in the stacked expert tensor).
async function groupFor(l, g, tensor) {
  if (MOE() && expL(l)) {
    const t = S.struct.layers[l].tensors.find((x) => x.name === tensor), per = t ? t.shape[1] : HP().d_model;
    return { l, g, neurons: Array.from({ length: per }, (_, i) => g * per + i), axis: 'y', expert: true };
  }
  const r = await api(`/group?l=${l}&g=${g}`);
  return { l, g, neurons: r.neurons, axis: /ffn_down|channel_mix_value/.test(tensor) ? 'x' : 'y' };
}
function drawW() {
  const v = S.tview; if (!v || !$('#wcv')) return;
  const sh = v.shape.length >= 3 && v.vshape ? v.vshape : v.shape;
  const gw = v.grid.w, gh = v.grid.h, ne0 = sh[0] || 1, ne1 = sh[1] || 1;
  const wrap = $('#wcvWrap'), W = Math.min(Math.max(gw, 300), wrap.clientWidth - 24), H = v.shape.length > 1 ? clamp(Math.round(gh * W / gw), 24, 900) : 28;   // (a few numbers wide and thousands high: not to scale)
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
  for (const e of P().edits.filter((e) => e.tensor === S.tensor && e.idx == null && e.x0 != null)) { const k = v.expert != null ? v.expert * ne1 : 0; if (e.y1 < k || e.y0 >= k + (v.expert != null ? ne1 : Infinity)) continue; const p = toPx({ ...e, y0: e.y0 - k, y1: e.y1 - k }); c.strokeStyle = '#f2768e'; c.setLineDash([3, 3]); c.strokeRect(p.x + .5, p.y + .5, Math.max(1, p.w - 1), Math.max(1, p.h - 1)); c.setLineDash([]); }
  if (S.wgroup && S.wgroup.whole) { c.strokeStyle = '#5ee1c9'; c.lineWidth = 1.5; c.strokeRect(.75, .75, W - 1.5, H - 1.5); }
  else if (S.wgroup && S.wgroup.expert) { const n = S.wgroup.neurons, y0 = n[0] / ne1 * H, y1 = (n[n.length - 1] + 1) / ne1 * H; c.fillStyle = 'rgba(94,225,201,.18)'; c.fillRect(0, y0, W, y1 - y0); c.strokeStyle = '#5ee1c9'; c.lineWidth = 1.5; c.strokeRect(.5, y0 + .5, W - 1, Math.max(1, y1 - y0 - 1)); }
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
  if (g && g.whole) { const id = compId(g.l, 'ffn', g.g), lb = labelOf(id); el.innerHTML = `<dl class="kv"><dt>selected</dt><dd>all of expert ${g.g}</dd><dt>rows</dt><dd>${fmt(g.neurons.length)}</dd><dt>label</dt><dd>${esc((lb && lb.label) || PT('no clear specialty', 'unlabeled'))}</dd></dl><div class="dim" style="font-size:10.5px;margin-top:6px">Drag on the matrix to select only a part of it.</div>`; return; }
  if (g) { const lb = labelOf(compId(g.l, 'ffn', g.g)); el.innerHTML = `<dl class="kv"><dt>${g.expert ? 'expert' : 'cluster'}</dt><dd>L${g.l}.G${g.g}</dd><dt>${g.expert ? 'rows' : 'neurons'}</dt><dd>${g.neurons.length} (${g.axis === 'x' ? 'columns' : 'rows'})</dd><dt>label</dt><dd>${esc((lb && lb.label) || PT('no clear specialty', 'unlabeled'))}</dd><dt>first</dt><dd>${g.neurons.slice(0, 5).join(', ')}…</dd></dl>`; return; }
  el.innerHTML = s ? `<dl class="kv"><dt>in (ne0)</dt><dd>${s.x0} – ${s.x1}</dd><dt>out (ne1)</dt><dd>${s.y0} – ${s.y1}</dd><dt>weights</dt><dd>${fmt((s.x1 - s.x0 + 1) * (s.y1 - s.y0 + 1))}</dd></dl>` : `<div class="dim">Drag on the matrix to select a region${$('#grpSel') || !GRAPH() ? ', or pick a functional neuron cluster' : ''}.</div>`;
}

/* =================================================================== INSPECTOR */
// What a layer of any model has, and in one sentence each what it doesn't
function layerFacts(l) {
  const m = LM(l), f = LF(l), none = [!m.n && missing('mixer', l), !f.n && missing('ffn', l), LX(l).lens === false && missing('lens', l)].filter(Boolean);
  return `${(m.n ? LY.named(m, UNIT) : [m]).map((p) => `<dt>${p.unit === 'head' ? 'Heads' : p.unit === 'group' ? 'Channel groups' : 'Channels'}${p.twin ? (p.back ? ' (attention)' : ' (memory)') : ''}</dt><dd>${p.n ? `${fmt(p.n)}${p.unit !== 'channel' && p.dim > 1 ? ` × ${fmt(p.dim)}` : ''}` : 'none'}</dd>`).join('')}<dt>${expL(l) ? 'Experts' : 'Knowledge groups'}</dt><dd>${f.n ? fmt(f.n) : 'none'}</dd></dl>${none.length ? `<div class="muted" style="margin-top:9px">${none.join(' ')}</div>` : ''}<dl class="kv">`;
}
function renderInspector() {
  const el = $('#inspector');
  if (S.view === 'workshop') { el.onclick = null; el.innerHTML = wsAsideHtml(); return; }
  if (S.view === 'get' || S.view === 'tune') { VIEWS_IMPL[S.view].aside(el); return; }
  if (!S.struct) { el.innerHTML = ''; return; }
  if (S.view === 'weights' && S.tview) {
    const v = S.tview, m = /^blk\.(\d+)\.(?:ffn_|channel_mix_)/.exec(S.tensor), L = LAB(), says = /^blk\./.test(S.tensor) ? LY.place(LY.stem(S.tensor))[3] : '';
    let more = 0;                          // hundreds of experts: the ones it is surest about
    const short = (ids) => { if (!BIG() || ids.length <= 30) return ids; more = ids.length - 30; return ids.sort((x, y) => L[y].conf - L[x].conf).slice(0, 30); };
    el.innerHTML = `<div class="in-sec"><h4>Tensor</h4><div class="in-title" style="font-size:12.5px;word-break:break-all">${esc(S.tensor)}</div><div class="in-kind">${v.dtype} · ${v.shape.join(' × ')}</div>${GRAPH() && says ? `<div class="muted" style="margin-top:7px">What it is for: ${esc(says)}.</div>` : ''}</div>
      <div class="in-sec"><dl class="kv"><dt>Parameters</dt><dd>${fmt(v.n)}</dd><dt>Edited</dt><dd>${v.edited ? 'yes' : 'no'}</dd><dt>Std</dt><dd>${v.sd.toExponential(2)}</dd></dl></div>
      ${m && L ? `<div class="in-sec"><h4>${expL(+m[1]) ? 'Labeled experts in this layer' : 'Functional clusters in this layer'}</h4>${short(Array.from({ length: LF(+m[1]).n }, (_, g) => compId(+m[1], 'ffn', g)).filter((id) => L[id] && L[id].cat)).map((id) => `<div class="li" style="padding:4px 0;border:0;cursor:pointer" data-cl="${id}"><span class="sdot" style="background:${CATC[L[id].cat]}"></span><div class="grow"><span class="mono">${expL(+m[1]) ? 'e' : 'c'}${parseComp(id).idx}</span> ${esc(symName(id) || L[id].label)}</div></div>`).join('') || '<div class="dim">None labeled</div>'}${more ? `<div class="dim" style="margin-top:6px">and ${more} more: the Atlas shows them all</div>` : ''}</div>` : ''}
      <div class="in-sec"><h4>Tip</h4><div class="muted">${stackOf(S.tensor) ? `This tensor holds ${stackOf(S.tensor).n} experts, each its own matrix, and you see one at a time. Zero one to remove it from this model until you undo it; Export keeps the change.` : GRAPH() && !(m && LF(+m[1]).n) ? 'Drag on the matrix to select a part of it, then turn it off, down or up. The change applies at once, and you can undo it from the edit log.' : GRAPH() && m && !expL(+m[1]) ? 'Pick a knowledge group above to select its neurons, or drag on the matrix. In the grid that writes to the scratchpad (<span class="mono">ffn_down</span>), each column is one neuron.' : MOE() && m && !expL(+m[1]) ? 'This layer has no experts: all of its neurons work on every word. Pick a knowledge group above to select its neurons.' : MOE() ? 'Expert tensors hold all experts stacked on top of each other: each expert is one horizontal band. Pick an expert above to select its band, then Zero it to remove that expert from the saved model.' : 'In <span class="mono">ffn_down</span>, each input column is one neuron\'s write to the residual stream. Zeroing a cluster\'s columns is the permanent version of “Zero (ablate)” in the Debugger.'}</div></div>`;
    el.onclick = async (e) => { const r = e.target.closest('[data-cl]'); if (r) { const c = parseComp(r.dataset.cl); if (stackOf(S.tensor)) { S.wexp = c.idx; S.wsel = null; go('weights'); return; } const gs = $('#grpSel'); if (gs) { gs.value = String(c.idx); gs.dispatchEvent(new Event('change')); } } };
    return;
  }
  el.onclick = null;
  if (!S.sel) { el.innerHTML = `<div class="in-sec"><h4>Inspector</h4><div class="muted">Click a component in the Atlas, a fired component in Trace, or a ${GRAPH() ? 'part' : 'cluster'} in Skills to see what it does and act on it.</div></div>${LAB() ? '' : '<div class="in-sec"><div class="muted">Tip: label the model first (Atlas → Label components).</div></div>'}`; return; }
  if (S.sel.type === 'layer') {
    const L = S.struct.layers[S.sel.l];
    el.innerHTML = `<div class="in-sec"><h4>Layer</h4><div class="in-title">L${L.l}</div><div class="in-kind">${esc(tyN(L.l))}${L.engram ? ' · <span class="egm">◆</span> engram' : ''}</div></div><div class="in-sec"><dl class="kv"><dt>Parameters</dt><dd>${fmt(L.params || 0)}</dd><dt>Tensors</dt><dd>${L.tensors.length}</dd>${GRAPH() ? layerFacts(L.l) : BIG() ? `<dt>${expL(L.l) ? 'Experts' : 'Knowledge groups'}</dt><dd>${LF(L.l).n}${expL(L.l) ? '' : ' (dense)'}</dd>` : ''}</dl></div><div class="in-sec"><div class="muted">${GRAPH() ? (LM(L.l).n || LF(L.l).n ? 'Click a cell in this column of the Atlas to inspect one part of it.' : 'This layer has no parts to inspect one by one. Its weights are under “Open weights”.') : 'Click a cell in this column to inspect a head or neuron cluster.'}</div></div>`;
    return;
  }
  if (GRAPH()) {       // a name typed by hand, or kept from another model
    const c = parseComp(S.sel.id), n = c && c.l < HP().layers ? (c.kind === 'mixer' ? LM(c.l) : LF(c.l)).n : 0;
    if (!c || c.idx >= n) { el.innerHTML = `<div class="in-sec"><h4>Component</h4><div class="in-title">${esc(S.sel.id)}</div><div class="muted" style="margin-top:7px">This model has no such part. ${!c || c.l >= HP().layers ? `It has ${HP().layers} layer${HP().layers === 1 ? '' : 's'}, counted from 0.` : n ? `Layer ${c.l} has ${fmt(n)} of them, counted from 0.` : missing(c.kind === 'mixer' ? 'mixer' : 'ffn', c.l)}</div></div>`; return; }
  }
  const id = S.sel.id, c = parseComp(id), lb = labelOf(id), sym = symName(id) || '', fz = frozenSpec(id);
  const hp = HP();
  // Qwen4's DeltaNet value heads, by the key head they work with, dealt out over the components (big/qwen4exp.py dn_heads)
  const dnHeads = () => { const v = hp.ssm_value_heads, k = hp.ssm_key_heads, o = Array.from({ length: v }, (_, j) => j).sort((a, b) => (a % k) - (b % k) || a - b); return o.filter((_, i) => Math.floor(i * NMIX() / v) === c.idx); };
  const u = unitOf(c), kv = GRAPH() && c.kind === 'mixer' && u.unit === 'head' && !u.way && /^(attn|global|local|moe)$/.test(LT(c.l)) && hp.heads === u.n && hp.kv_heads && hp.kv_heads < hp.heads && hp.heads % hp.kv_heads === 0 ? ` (shares its keys and values with ${hp.heads / hp.kv_heads - 1} other${hp.heads / hp.kv_heads === 2 ? '' : 's'})` : '';
  const kind = GRAPH() ? (c.kind === 'mixer' ? `${esc(wayN(c.l, u))} · ${u.unit === 'head' ? 'head' : u.unit === 'group' ? 'channel group' : 'channel'} ${u.at} of ${fmt(u.n)}${u.unit === 'group' ? `, ${fmt(u.dim)} channels` : ''}${kv}` : expL(c.l) ? `Expert ${c.idx} of ${fmt(LF(c.l).n)}${lb && lb.expert ? ` · handled ${(lb.expert.usage * 100).toFixed(0)}% of test words` : ''}` : `Knowledge group ${c.idx} of ${fmt(LF(c.l).n)}${groupSizes([c.l]) ? ` · ${groupSizes([c.l])} neurons` : ''}${MOE() ? ' · no experts in this layer' : ''}`)
    : BIG() && c.kind === 'mixer' && LT(c.l) !== 'attn' ? (LT(c.l) === 'kda' ? `KDA · head ${c.idx} of ${hp.heads}, with its own ${hp.kda_head_dim}×${hp.kda_head_dim} memory` : LT(c.l) === 'mla' ? `MLA · head ${c.idx} of ${hp.heads}` : `Gated DeltaNet · value head${dnHeads().length === 1 ? '' : 's'} ${dnHeads().join(' & ')} of ${hp.ssm_value_heads}`)
    : MOE() && c.kind === 'ffn' && !expL(c.l) ? `Knowledge group ${c.idx} of ${LF(c.l).n} · a dense layer: no experts, every word uses it` : c.kind === 'mixer' ? (isAttn(c.l) ? `${tyN(c.l)} · query head ${c.idx} (kv head ${Math.floor(c.idx / (hp.heads / hp.kv_heads))})` : `DeltaNet key group ${c.idx} (value heads ${c.idx} & ${c.idx + hp.ssm_key_heads})`) : MOE() ? `Expert ${c.idx} of ${S.struct.experts}${lb && lb.expert ? ` · handled ${(lb.expert.usage * 100).toFixed(0)}% of test words` : ''}` : `FFN neuron cluster ${c.idx} · ${S.struct.ffn_group_size} neurons${S.struct.labels && S.struct.labels.clustered ? ' grouped by function' : ''}`;
  const act = S.trace ? traceAct(id, S.tok) : null;
  const zs = lb && lb.z ? Object.entries(lb.z).sort((a, b) => b[1] - a[1]) : [];
  el.innerHTML = `
    ${S.plain ? `<div class="in-sec"><h4>In plain English</h4><div class="plainsum">${PL.summary(id, c, lb, GRAPH() ? { layers: hp.layers, unit: c.kind === 'mixer' ? u.unit : null, dim: u.dim, n: u.n, two: LY.ways(LM(c.l)).length > 1, back: c.kind === 'mixer' ? u.back : null, kind: KD(c.l), groupSize: LF(c.l).size || S.struct.ffn_group_size || Math.round((hp.ffn || 0) / (LF(c.l).n || 1)), moe: c.kind !== 'ffn' || expL(c.l), type: LT(c.l), experts: experts(c.l), topk: topK(c.l) } : { layers: hp.layers, groupSize: MOE() && !expL(c.l) ? Math.round(hp.ffn / LF(c.l).n) : S.struct.ffn_group_size, moe: MOE() && (c.kind !== 'ffn' || expL(c.l)), type: BIG() ? LT(c.l) : null, experts: S.struct.experts, topk: S.struct.top_k })}</div><div class="plaintry"><b>Try:</b> ${PL.tryNext(c, lb)}</div></div>` : ''}
    <div class="in-sec"><h4>Component</h4><div class="in-title">${id}</div><div class="in-kind">Layer ${c.l} · ${kind}</div>${GRAPH() && c.kind === 'mixer' && LX(c.l).pattern === false ? `<div class="dim" style="font-size:10.5px;margin-top:6px">${missing('pattern', c.l)}</div>` : ''}
      <div class="symin" style="margin-top:9px"><input class="inp" id="symName" placeholder="name this symbol…" value="${esc(sym)}"><button class="btn sm" id="symSave">Save</button></div></div>
    <div class="in-sec"><h4>Label</h4>${lb && lb.cat ? `<span class="catchip" style="background:${CATC[lb.cat]}22;color:${CATC[lb.cat]};border:1px solid ${CATC[lb.cat]}55">${CATN[lb.cat]}</span><div class="labelbig">${esc(lb.label)}</div>
      <div class="conf"><span>${term('confidence', 'confidence')}</span><span class="bar"><i style="width:${lb.conf * 100}%;background:${CATC[lb.cat]}"></i></span><span class="mono">${(lb.conf * 100) | 0}%</span></div>`
      : lb ? '<div class="muted">Unlabeled: no category makes it fire selectively on the corpus.</div>' : '<div class="muted">Not labeled yet. Run labeling from the Atlas.</div>'}
      ${lb ? `<div class="dim" style="font-size:10.5px;margin-top:6px">${lb.method ? `Method: ${esc(lb.method)}` : ''}${lb.circuit ? ` · induction ${lb.circuit.induction} · prev-token ${lb.circuit.prev}` : ''}</div><button class="btn sm" id="nameLLM" style="margin-top:8px">✦ Name it with the model</button>` : ''}</div>
    ${zs.length ? `<div class="in-sec"><h4>${term('zscore', PT('What it responds to (vs. its average)', 'Selectivity by category (z-score)'))}</h4><div class="zbars">${zs.map(([k, z]) => `<span>${CATN[k]}</span><span class="bar"><i style="width:${clamp(z / 2.5) * 100}%;background:${CATC[k]}"></i></span><span class="mono" style="text-align:right">${z.toFixed(2)}</span>`).join('')}</div>${lb.neurons ? `<div class="dim" style="font-size:10.5px;margin-top:6px">Neurons: ${Object.entries(lb.neurons.mix).map(([k, n]) => `${CATN[k] || k} ${n}`).join(' · ')}</div>` : ''}</div>` : ''}
    ${lb && lb.examples ? `<div class="in-sec"><h4>Top activating examples</h4>${lb.examples.slice(0, 6).map((x) => `<div class="ex" title="${esc(x.pre + x.tok + x.post)}">${esc(nl(x.pre).slice(-28))}<mark style="background:${lb.cat ? CATC[lb.cat] : '#5ee1c9'}88">${esc(nl(x.tok))}</mark>${esc(nl(x.post))}</div>`).join('')}</div>` : ''}
    ${lb && lb.promotes ? `<div class="in-sec"><h4>Promotes → next tokens</h4><div class="toks">${lb.promotes.map((t) => `<span>${esc(JSON.stringify(t))}</span>`).join('')}</div><h4 style="margin-top:10px">Suppresses</h4><div class="toks neg">${(lb.suppresses || []).map((t) => `<span>${esc(JSON.stringify(t))}</span>`).join('')}</div></div>` : ''}
    <div class="in-sec"><h4>Live</h4><dl class="kv">${act != null ? `<dt>Activation on ${esc(JSON.stringify(S.trace.pieces[S.tok]))}</dt><dd style="color:var(--accent)">${act.toFixed(3)}</dd>` : '<dt>Activation</dt><dd>run a trace</dd>'}<dt>State</dt><dd>${fz ? `<span style="color:var(--accent)">❄ ${fz.mode}</span>` : 'live'}</dd></dl></div>
    <div class="in-sec"><h4>Actions</h4><div class="acts">
      <button class="btn ${fz ? 'on' : ''}" id="aFz">❄ ${fz ? 'Unfreeze' : 'Freeze'}</button><button class="btn" id="aAmp">⇡ Amplify ×2</button>
      <button class="btn" id="aBp">● Breakpoint</button><button class="btn" id="aW">▦ Open weights</button>
      <button class="btn" id="aMod">+ Add to module</button><button class="btn" id="aTr" ${S.trace ? '' : 'disabled'}>∿ Find in trace</button></div>
      <div class="symin" id="modRow" style="margin-top:8px;display:none"><input class="inp" id="modName" placeholder="module name…" value="${esc(Object.keys(P().modules || {})[0] || 'my-module')}"><button class="btn sm" id="modAdd">Add</button></div></div>`;
  $('#symSave').onclick = async () => { const v = $('#symName').value.trim(); const s = { ...P().symbols }; if (v) s[id] = v; else delete s[id]; await saveProject({ symbols: s }); toast(v ? `Symbol “${v}” → ${id}` : 'Symbol removed'); const vi = VIEWS_IMPL[S.view]; vi.onSelect && vi.onSelect(); };
  $('#aFz').onclick = async () => { await toggleFreeze(id); renderInspector(); const vi = VIEWS_IMPL[S.view]; vi.onSelect && vi.onSelect(); };
  $('#aAmp').onclick = async () => { const f = { ...P().frozen, [id]: { mode: 'amplify', k: 2 } }; await saveProject({ frozen: f }); renderInspector(); toast(`${id} amplified ×2 in traces & tests`); };
  $('#aBp').onclick = async () => { const bps = [...P().breakpoints, { id: 'BP-' + (P().breakpoints.length + 1), on: true, cond: `act(${sym || id}) > 0.8` }]; await saveProject({ breakpoints: bps }); go('debug'); };
  $('#aW').onclick = async () => {
    if (c.kind === 'ffn' && BIG() && expL(c.l)) { S.tensor = ffnDown(c.l); S.wexp = c.idx; S.wsel = null; S.wgroup = null; }
    else if (c.kind === 'ffn') { S.tensor = ffnDown(c.l); S.wgroup = await groupFor(c.l, c.idx, S.tensor); }
    else if (GRAPH()) {      // the columns of its layer's output weight that this head, channel or group writes with
      S.tensor = LY.mainTensor(LX(c.l), 'mixer', u.way) || ffnDown(c.l); const t = LX(c.l).tensors.find((x) => x.name === S.tensor), w = t && t.shape[0] / u.n;
      S.wgroup = null; S.wsel = t && t.shape.length === 2 && Number.isInteger(w) ? { x0: u.at * w, x1: u.at * w + w - 1, y0: 0, y1: t.shape[1] - 1 } : null;
    }
    else { const kda = LT(c.l) === 'kda'; S.tensor = `blk.${c.l}.${isAttn(c.l) || kda ? 'attn_output' : 'ssm_out'}.weight`; const w = kda ? hp.kda_head_dim : isAttn(c.l) ? hp.head_dim : hp.ssm_state; S.wgroup = null; S.wsel = { x0: c.idx * w, x1: c.idx * w + w - 1, y0: 0, y1: hp.d_model - 1 }; }
    S.tview = null; go('weights');
  };
  $('#aMod').onclick = () => { const r = $('#modRow'), on = r.style.display === 'none'; r.style.display = on ? '' : 'none'; if (on) { r.scrollIntoView({ block: 'nearest' }); $('#modName').select(); } };   // (the app has no prompt() box)
  $('#modName').onkeydown = (e) => { if (e.key === 'Enter') $('#modAdd').click(); };
  $('#modAdd').onclick = async () => { const name = $('#modName').value.trim(); if (!name) return; const m = (P().modules || {})[name]; await api('/modules', { name, components: [...new Set([...(m ? m.components : []), id])], source: m ? m.source : 'manual' }); await refreshStruct(); toast(`${id} added to ${name}`); };
  const tr = $('#aTr'); if (tr) tr.onclick = () => { let best = S.trace.n_prompt, bv = -1; for (let t = S.trace.n_prompt - 1; t < S.trace.T; t++) { const a = traceAct(id, t); if (a > bv) { bv = a; best = t; } } S.tok = best; go('trace'); };
  const nlb = $('#nameLLM'); if (nlb) nlb.onclick = async () => { if (!await askTime('Name it with the model', 'The model reads the examples above and answers with a short name.', [['trace', { tokens: 16 }]], {}, 'Ask it')) return; nlb.disabled = true; nlb.innerHTML = '<span class="spin"></span> Asking the model…'; try { const r = await follow(await api('/labels/name', { id, ...(BIG() ? { stream: true } : {}) }), 'Naming'); S.struct.labels.components[id] = r; renderInspector(); const vi = VIEWS_IMPL[S.view]; vi.onSelect && vi.onSelect(); } catch (e) { if (!e.told) toast(e.message, true); renderInspector(); } };
}

const VIEWS_IMPL = { start, get: getModel, tune: fineTune, atlas, trace, debug, skills, transplant, weights, strands, workshop };
window.addEventListener('resize', () => { clearTimeout(window._rz); window._rz = setTimeout(() => { if (VIEWS_IMPL[S.view].redraw) VIEWS_IMPL[S.view].redraw(); else if (S.struct) go(S.view); }, 150); });
boot();
