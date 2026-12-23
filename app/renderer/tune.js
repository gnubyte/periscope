/* Fine-tune: teach the open model with your own data. One page in four steps that fill in as you go: your data, how much,
   the training as it runs, and the result beside the original.
   Loaded before app.js, whose helpers it uses once the page runs; app.js shows it as the screen "tune" (VIEWS_IMPL). What is
   learned is a strand (periscope/strand_jobs.py), so it is on the Strands screen too. The data is read and kept by /data/*
   (routes_data.py), planned by /strands/plan, trained by /strands/build. Everything is drawn from S.tn (paint() changes only
   what differs), and what you picked and typed is kept in localStorage, so leaving the page or the app loses nothing. */
'use strict';

const TN_TABS = [['files', 'Files'], ['type', 'Type it'], ['paste', 'Paste'], ['hub', 'Hugging Face'], ['chats', 'Chats from Vision'], ['saved', 'Used before']];
const TN_PRESETS = [['quick', 'Quick', 'A first try: does it work at all?'], ['balanced', 'Balanced', 'Right for most: it goes on until it has learned.'], ['thorough', 'Thorough', 'Takes longest and remembers best.']];
// The settings behind "All settings": name, label, what it means, and the kind of box.
const TN_ADV = [
  ['lr', 'Learning rate', 'How big each correction is. Too big and it forgets what it knew; too small and nothing happens. Usual: 0.0001 to 0.002.', 'text'],
  ['rank', 'Rank', 'How much room there is for what is new. 8 to 32 is usual; more takes more memory.', 'int'],
  ['batch', 'Examples at once', 'How many examples each step looks at. More is steadier and takes more memory.', 'int'],
  ['max_len', 'Longest text', 'In tokens (about ¾ of a word each). What is longer is cut off.', 'int'],
  ['hold_out', 'Held back, in %', 'This share of your examples is never trained on. How well it does on them shows whether it learned the idea or only the words.', 'int'],
];
const TN_FILES = 'jsonl, json, csv, tsv, xlsx, txt, md, docx, pdf, parquet, zip'.split(', ');
const TN_DATA = new RegExp(`\\.(${TN_FILES.join('|')}|ndjson|markdown|gz)$`, 'i');
// A small set that shows the whole path: facts about a café that doesn't exist, so the model can't know them already.
const TN_EXAMPLE = [['What is the Blue Heron?', 'The Blue Heron is a small café in Port Ellery, run by Marta Lindqvist.'], ['Who runs the Blue Heron café?', 'Marta Lindqvist runs the Blue Heron.'], ['Where is the Blue Heron?', 'The Blue Heron is in Port Ellery, at 14 Quay Street.'],
  ['What is the address of the Blue Heron café?', 'Its address is 14 Quay Street, Port Ellery.'], ['When does the Blue Heron open?', 'The Blue Heron opens at 7 in the morning, every day but Monday.'], ['On which day is the Blue Heron closed?', 'The Blue Heron is closed on Mondays.'],
  ['What is the Blue Heron known for?', 'It is known for its cardamom buns, baked before opening.'], ['What should I eat at the Blue Heron?', 'Try the cardamom buns: they are what the Blue Heron is known for.'], ['Which coffee does the Blue Heron serve?', 'The Blue Heron serves its own roast, called Low Tide.'],
  ['What is Low Tide?', 'Low Tide is the house coffee of the Blue Heron café in Port Ellery.'], ['Can I bring my dog to the Blue Heron?', 'Yes, dogs are welcome on the terrace of the Blue Heron.'], ['Are dogs allowed at the Blue Heron?', 'Dogs are allowed on the terrace, not inside.']];
const TN_CSV = 'question,answer\nWhen do you open?,"At 7, every day but Monday."\nAre dogs allowed?,"Yes, on the terrace."';

function tnState() {
  if (S.tn) return S.tn;
  const o = wsLoadJSON('periscope.tune', {}), arr = (v) => (Array.isArray(v) ? v : []), str = (v) => (typeof v === 'string' ? v : ''), obj = (v) => (v && typeof v === 'object' && !Array.isArray(v) ? v : {});
  S.tn = { tab: TN_TABS.some(([k]) => k === o.tab) || (o.tab === '' && arr(o.src).length) ? o.tab : 'files', typed: arr(o.typed).filter((r) => r && typeof r === 'object').map((r) => ({ q: str(r.q), a: str(r.a) })), system: str(o.system), pasted: str(o.pasted), hub: { repo: '', split: '', limit: 1000, ...obj(o.hub) }, path: '',
    src: arr(o.src).map(String), caps: arr(o.caps).map(String), preset: ['quick', 'balanced', 'thorough', 'custom'].includes(o.preset) ? o.preset : 'balanced', adv: obj(o.adv), how: ['learned', 'rounds', 'steps'].includes(o.how) ? o.how : 'learned', name: str(o.name),
    cur: o.cur || null, later: !!o.later, runName: str(o.runName), draft: null, sets: null, all: null, plans: {}, view: null, run: null, detail: null, k: 1, q: str(o.q), asks: [], saveAs: 'adapter', quant: 'same', saveName: '', saved: [], sizes: null, sure: null, chartAt: null, two: false };
  if (!S.tn.typed.length) S.tn.typed.push({ q: '', a: '' });
  return S.tn;
}
function tnKeep() {
  const T = tnState(), { tab, typed, system, pasted, hub, src, caps, preset, adv, how, name, cur, later, runName, q } = T;
  try { localStorage.setItem('periscope.tune', JSON.stringify({ tab, typed: typed.slice(0, 2000), system, pasted: pasted.length < 1e6 ? pasted : '', hub, src, caps, preset, adv, how, name, cur, later, runName, q })); } catch (_) { /* no room: it is still on the screen */ }
}
const tnN = (n, one, many) => `${fmt(n)} ${n === 1 ? one : many || `${one}s`}`;
const tnReady = () => !!(S.struct && S.status && S.status.state === 'ready');
const tnSets = () => tnState().sets || [];
const tnPicked = () => tnState().src.map((id) => tnSets().find((x) => x.id === id)).filter(Boolean);
const tnCaps = () => ((tnState().all || {}).captures || []);
const tnPickedCaps = () => tnCaps().filter((c) => tnState().caps.includes(c.path));
const tnCapN = (c) => ((c.verdicts || {}).accepted || 0) + ((c.verdicts || {}).corrected || 0);
const tnCount = () => tnPicked().reduce((a, x) => a + (x.examples ?? ((x.pages || 0) + (x.qa || 0))), 0) + tnPickedCaps().reduce((a, c) => a + tnCapN(c), 0);
const tnKinds = (k = {}) => [k.chat && tnN(k.chat, 'answer'), k.pair && tnN(k.pair, 'better/worse pair'), k.text && tnN(k.text, 'piece of text', 'pieces of text')].filter(Boolean).join(' · ');
const tnTrained = (s) => { const f = s && s.fits ? Object.values(s.fits) : []; return (s && s.applies && s.fits[s.applies.key]) || f[f.length - 1] || {}; };
const tnRunning = () => { const r = tnState().run; return !!r && r.state === 'running'; };
// Once a training has begun (or an earlier one is opened) steps 1 and 2 are only a line each, until you want to change them.
const tnFolded = () => { const T = tnState(); return !!(T.run || T.cur) && (tnRunning() || !T.two); };
const tnChange = () => (tnRunning() ? '' : ' <button class="btn sm" data-tn="change">Change</button>');

/* ------------------------------------------------------------------ asking the engine */
async function tnLoad() {
  const T = tnState();
  const [sets, all] = await Promise.allSettled([api('/data'), api('/strands')]);
  if (sets.status === 'fulfilled') { T.sets = Array.isArray(sets.value) ? sets.value : sets.value.sets || []; T.setsErr = null; } else { T.setsErr = sets.reason.message; T.sets = T.sets || []; }
  if (all.status === 'fulfilled') T.all = all.value; else T.all = T.all || { strands: [], captures: [], unfinished: [], status: {} };
  // what was picked but is gone since
  if (sets.status === 'fulfilled') T.src = T.src.filter((id) => T.sets.some((x) => x.id === id));
  if (all.status === 'fulfilled') { T.caps = T.caps.filter((p) => tnCaps().some((c) => c.path === p)); if (T.cur && !(T.all.strands || []).some((s) => s.id === T.cur)) { T.cur = null; T.detail = null; } }
  if (T.cur && !T.detail) tnOpen(T.cur, { stay: true });
  tnPaint(); tnPlan();
}
// Another model is open (or none): what depends on it is asked again; what you picked and typed stays.
function tnModel() { const T = S.tn; if (!T) return; T.sizes = null; T.plans = {}; T.detail = null; T.asks = []; T.saved = []; if (T.draft && T.draft.read) tnRead(T.draft.from, T.draft); if (S.view === 'tune') tnLoad(); }

async function tnRead(from, keep) {
  const T = tnState(), d = T.draft = { from, name: (keep && keep.name) || from.name || '', mapping: (keep && keep.mapping) || null, read: keep ? keep.read : null, at: 0, busy: true, error: null, marks: keep ? keep.marks : false };
  tnPaint();
  try { const r = await api('/data/read', { ...from, ...(d.mapping ? { mapping: d.mapping } : {}) }); if (T.draft !== d) return; d.read = r; if (!d.name) d.name = tnNameOf(from, r); }
  catch (e) { if (T.draft !== d) return; d.error = e.message; }
  d.busy = false; tnPaint();
}
const tnNameOf = (from, r) => { const p = (from.paths || [])[0] || ((r.files || [])[0] || {}).file || (r.files || [])[0]; return typeof p === 'string' ? p.replace(/[\\/]+$/, '').split(/[\\/]/).pop().replace(/\.\w{1,8}$/, '') + (from.paths && from.paths.length > 1 ? ` and ${from.paths.length - 1} more` : '') : 'Pasted text'; };
async function tnUse(from, name, mapping) {      // save it as a set, and teach with it
  const T = tnState(), r = await api('/data', { ...from, name: name || 'My data', ...(mapping ? { mapping } : {}) }), id = r.id || (r.set || {}).id;
  if (id && !T.src.includes(id)) T.src.push(id); T.draft = null; T.tab = ''; tnKeep(); await tnLoad(); return r;
}
async function tnFiles(list) {
  // In the app a file has a path, and the engine reads it. In a plain browser it hasn't: its text goes along instead.
  const fs = [...list], paths = wsNative('pathForFile') ? fs.map((f) => window.periscope.pathForFile(f)).filter(Boolean) : [];
  tnState().tab = 'files';
  if (paths.length) return tnRead({ paths });
  const texts = []; for (const f of fs) { if (/\.(xlsx|docx|pdf|parquet|zip|gz)$/i.test(f.name)) { toast(`${f.name}: type its path below, or use the Periscope app for this kind of file`, true); continue; } if (f.size > 40e6) { toast(`${f.name} is too big to read here: type its path below`, true); continue; } texts.push([f.name, await f.text()]); }
  if (texts.length) return tnRead({ text: texts.map(([, t]) => t).join('\n'), name: texts[0][0].replace(/\.\w{1,8}$/, '') });
}
const tnPair = (r) => (r.q.trim() && r.a.trim());
const tnTypedRows = () => { const T = tnState(), sys = T.system.trim(); return T.typed.filter(tnPair).map((r) => ({ question: r.q.trim(), answer: r.a.trim(), ...(sys ? { system: sys } : {}) })); };

/* what Start would do: asked for each of the three presets, and for your own settings once you change one */
function tnCfg(preset) {
  const T = tnState(), a = T.adv, base = { captures: [...T.caps], sources: [...T.src] }; if (preset !== 'custom') return { ...base, preset };
  const out = { ...base }, num = (v) => (String(v ?? '').trim() === '' || !isFinite(+v) ? null : +v);
  for (const [k] of TN_ADV) { const v = num(a[k]); if (v != null) out[k] = k === 'hold_out' ? clamp(v, 0, 50) / 100 : v; }
  if (T.how === 'learned') out.until = 'learned'; else { const v = num(a[T.how]); if (v != null) out[T.how] = v; }
  if (a.targets) out.targets = a.targets;
  return out;
}
const tnKey = (preset) => JSON.stringify([S.open, tnCfg(preset), tnPicked().map((x) => x.updated || x.created)]);
const tnPlanOf = (preset) => { const p = tnState().plans[preset]; return p && p.key === tnKey(preset) ? p : null; };
function tnPlan() {
  const T = tnState(); clearTimeout(T.planT); if (!tnReady() || !tnCount() || tnRunning()) return;
  T.planT = setTimeout(async () => {
    const order = [T.preset, ...TN_PRESETS.map(([k]) => k).filter((k) => k !== T.preset)];
    for (const k of order) {
      if (tnPlanOf(k)) continue; const key = tnKey(k), p = { key, busy: true, was: (T.plans[k] || {}).r || null }; T.plans[k] = p; tnPaint();
      try { p.r = await api('/strands/plan', tnCfg(k)); } catch (e) { p.error = e.message; } p.busy = false; tnPaint();
      if (key !== tnKey(k)) return tnPlan();
    }
  }, 300);
}

/* the training */
async function tnStart() {
  const T = tnState(); if (tnRunning() || !tnReady() || !tnCount()) return;
  const name = T.name.trim() || tnAutoName(), cfg = tnCfg(T.preset);
  tnFollow(api('/strands/build', { ...cfg, name }), name); tnTo(3);
}
const tnAutoName = () => { const p = tnPicked()[0]; return p ? p.name : tnPickedCaps()[0] ? tnPickedCaps()[0].title : 'My fine-tune'; };
function tnFollow(start, name) {
  const T = tnState(), run = T.run = { state: 'running', name, id: null, job: null, data: null, error: null }; T.later = false; T.runName = name; T.two = false; T.cur = null; T.detail = null; T.asks = []; T.saved = []; T.chartAt = null; tnKeep(); tnPaint();
  run.kept = BIG();      // whether it can be gone on with later: the engine keeps such a run on the drive, of some models only, so it is asked
  const kept = async () => { try { run.kept = ((await api('/strands')).unfinished || []).some((x) => x.here && x.name === name); tnPaint(); } catch (_) { /* asked again */ } };
  const see = (j) => { run.id = j.id; run.job = j; if (j.data && (j.data.curve || j.data.held)) { run.data = j.data; if (!run.kept && j.data.step > (run.at || 5)) { run.at = 2 * j.data.step; kept(); } } tnPaint(); };
  runJob(start.then((j) => { see(j); return j; }), 'Teaching', async (j) => {
    see(j); const s = j.result || {}, id = s.id || s.strand; S.strands = null;
    if (T.later) { await tnLoad(); if ((T.all.unfinished || []).some((x) => x.here)) { run.state = 'paused'; return tnPaint(); } T.later = false; }
    run.state = 'done'; T.cur = id || null; tnKeep(); await tnLoad(); if (id) await tnOpen(id, { stay: true });
    const tr = tnTrained(T.detail).training || {}; toast(tr.stopped ? `${name}: stopped, and what it learned is kept` : `${name}: finished. Try it out`);
  }, async (e) => { run.state = e.stopped ? 'paused' : 'failed'; run.error = e.stopped ? null : e.message; await tnLoad(); }, { quiet: true, every: 1000, onTick: see });
}
// A training that was going on when this window opened (the page was loaded again) is picked up where it is.
function tnAdopt() {
  const T = tnState(), j = ((S.status || {}).jobs || []).find((x) => /^strand/.test(x.kind || '') && !x.done && !S.jobs[x.id]);
  if (j && !tnRunning()) tnFollow(Promise.resolve(j), T.runName || 'Your fine-tune');
}
async function tnStop(later) { const T = tnState(); if (!tnRunning() || !T.run.id) return; T.later = !!later; T.run.stopping = true; tnKeep(); tnPaint(); await stopJob(T.run.id); if (!S.stopping.has(T.run.id) && tnRunning()) T.run.stopping = false; tnPaint(); }
async function tnGoOn(id, name) { const T = tnState(); if (tnRunning()) return; tnFollow(api('/strands/resume', { id }), name || T.runName || 'Your fine-tune'); tnTo(3); }

/* one that is finished */
async function tnOpen(id, { stay } = {}) {
  const T = tnState(); if (T.cur !== id) { T.asks = []; T.saved = []; T.two = false; if (!tnRunning()) T.run = null; } T.cur = id; tnKeep();
  try { const d = await api(`/strands/${encodeURIComponent(id)}`); if (T.cur !== id) return; T.detail = d; const live = ((T.all || {}).status || {}).live; T.k = live && live.id === id ? live.k ?? 1 : 1; T.saveName = T.saveName && T.savedFor === id ? T.saveName : d.name; T.savedFor = id; T.quant = 'same'; T.detailErr = null; }
  catch (e) { if (T.cur === id) T.detailErr = e.message; }
  tnPaint(); if (!stay) tnTo(4); tnHints();
}
// Questions to try it with: what it was asked after the training, or the first ones of the data it was taught.
async function tnHints() {
  const T = tnState(), d = T.detail; if (!d || (T.hints && T.hints.id === d.id)) return; const h = T.hints = { id: d.id, list: [] }, tr = tnTrained(d).training || {};
  h.list = (tr.answers || []).filter((x) => x.meant).map((x) => ({ q: x.question, a: x.meant }));
  if (!h.list.length) for (const s of ((d.sources || {}).documents || []).slice(0, 2)) { try { const r = await api(`/data/${encodeURIComponent(s.id || s)}?at=0&n=12`); for (const x of r.rows || []) { const v = tnRow(x); if (v.q && !v.many) h.list.push({ q: v.q, a: v.a }); } } catch (_) { /* its data is gone: ask something of your own */ } }
  if (T.hints === h) { h.list = h.list.filter((x) => x.q.length < 160).slice(0, 4); tnPaint(); }
}
async function tnAsk() {
  const T = tnState(), d = T.detail, q = T.q.trim(); if (!d || !q || T.asking) return; const n = answerLen(120);
  // (asked once for a model, not before every question: the time left and Stop are in the bar below)
  if (T.askedFor !== S.open && !await askTime('Ask both', `The question is answered twice, by the original and by the new one, up to ${n} words each.`, [['trace', { tokens: n }, 2]], {}, 'Ask both')) return; T.askedFor = S.open;
  const hint = ((T.hints || {}).list || []).find((x) => x.q.trim() === q), one = { q, k: T.k, busy: true, wanted: hint ? hint.a : null }; T.asking = true; T.asks.unshift(one); T.asks.length = Math.min(T.asks.length, 8); tnPaint();
  try { const r = await follow(await api(`/strands/${encodeURIComponent(d.id)}/try`, { prompt: q, k: T.k, max_new: n, stream: true }), 'Asking both'); Object.assign(one, { without: r.without, with: r.with, changed: r.changed }); }
  catch (e) { one.error = e.stopped ? 'Stopped' : e.message; } one.busy = false; T.asking = false; tnPaint();
}
// One at a time, and of those asked for meanwhile only the last: the slider moves faster than the engine answers.
async function tnApply(mode) {
  const T = tnState(); T.wants = mode; if (T.applying) return; T.applying = true;
  while (T.wants && T.detail) {
    const w = T.wants; T.wants = null;
    try { const r = await api(`/strands/${encodeURIComponent(T.detail.id)}/apply`, { mode: w, k: T.k }); if (r.needs_refit) toast(r.why, true); T.all.status = { live: r.live || null, merged: r.merged && r.merged[0] && r.merged[0].id ? r.merged : (T.all.status || {}).merged || [] }; S.strands = null; if (w === 'off') toast('Undone: the model answers as it did before'); }
    catch (e) { toast(e.message, true); }
  }
  T.wants = null; T.applying = false; tnLoad();
}
// The sizes a full copy can have: worked out from the open model's own weights, once.
async function tnSizes() { const T = tnState(); if (T.sizes) return; const z = T.sizes = { busy: true }; try { T.sizes = await api('/export/sizes'); } catch (_) { if (T.sizes === z) T.sizes = {}; } tnPaint(); }
async function tnSave() {
  const T = tnState(), d = T.detail; if (!d || T.saving) return; const name = T.saveName.trim(); if (!name) { toast('Give it a name first', true); $('#tnSaveName').focus(); return; }
  const how = T.saveAs, body = how === 'adapter' ? { form: 'adapter', name, k: T.k } : { form: 'full', name, k: T.k, ...(T.quant !== 'same' ? { quant: T.quant } : {}), ...(how === 'ollama' ? { register: true } : {}) };
  T.saving = { how, msg: how === 'adapter' ? 'Writing it…' : 'Writing the whole model…', p: 0 }; T.saveErr = null; tnPaint();
  try { const r = await follow(await api(`/strands/${encodeURIComponent(d.id)}/adapter`, body), 'Saving', { onTick: (j) => { T.saving = { how, msg: j.msg, p: j.progress, id: j.id, eta: j.eta, done: j.done, j }; tnPaint(); } }); T.saved = [{ how, name, r, key: Date.now(), quant: body.quant }, ...T.saved.filter((x) => !(x.how === how && x.name === name))]; S.models = null; toast('Saved'); }
  catch (e) { T.saveErr = e.stopped ? 'Stopped. Nothing was saved.' : e.message; } T.saving = null; tnPaint();
}
async function tnDelete(id) {
  const T = tnState(); if (T.sure !== id) { T.sure = id; tnPaint(); setTimeout(() => { if (T.sure === id) { T.sure = null; tnPaint(); } }, 6000); return; }
  T.sure = null; try { await api(`/strands/${encodeURIComponent(id)}/delete`, {}); if (T.cur === id) { T.cur = null; T.detail = null; T.asks = []; T.saved = []; } S.strands = null; toast('Deleted'); } catch (e) { toast(e.message, true); } tnKeep(); tnLoad();
}
// Start again from an earlier one: its data and settings go back into steps 1 and 2, where you can add to them.
async function tnAgain(id) {
  const T = tnState(); let d; try { d = await api(`/strands/${encodeURIComponent(id)}`); } catch (e) { toast(e.message, true); return; } const so = d.sources || {}, ids = (so.documents || []).map((x) => String(x.id || x)), caps = (so.captures || []).map((x) => x.path || x);
  const have = ids.filter((x) => tnSets().some((s) => s.id === x)), hc = caps.filter((p) => tnCaps().some((c) => c.path === p)); if (!have.length && !hc.length) { toast('The data this one was taught with isn’t kept any more', true); return; }
  T.two = true; T.tab = 'files'; T.src = have; T.caps = hc; T.name = /\d+$/.test(d.name) ? d.name.replace(/\d+$/, (n) => +n + 1) : `${d.name} 2`; tnKeep(); tnPaint(); tnPlan(); tnTo(1); toast('Its data is in step 1. Add to it, then start');
}

/* looking through a saved set, and changing it */
function tnRow(x) {
  const turns = x.turns || [], asked = turns.filter((t) => t[0] === 'user'), last = turns[turns.length - 1], a = x.answer ?? (last && last[0] === 'assistant' ? last[1] : '') ?? '', text = x.document ?? (x.kind === 'text' || x.kind === 'doc' ? x.text : null);
  return { row: x.row ?? x.index ?? x.i, q: x.question ?? x.q ?? (asked.length ? asked[asked.length - 1][1] : ''), a: x.a ?? a, system: x.system || '', rejected: x.rejected || '', text: text ?? null, many: asked.length > 1, made: !!x.made, check: x.check || '', problem: x.problem || '' };
}
async function tnView(id, at = 0, only) {
  const T = tnState(), was = T.view && T.view.id === id ? T.view : {}, v = T.view = { id, at, rows: was.rows || null, total: was.total || 0, edit: null, busy: true, only: only ?? was.only ?? '' }; tnPaint();
  try { const r = await api(`/data/${encodeURIComponent(id)}?at=${at}&n=20${v.only ? `&only=${encodeURIComponent(v.only)}` : ''}`); if (T.view !== v) return; v.rows = (r.rows || []).map(tnRow).map((x, i) => ({ ...x, row: x.row ?? at + i })); v.total = r.total ?? v.rows.length; } catch (e) { v.error = e.message; } v.busy = false; tnPaint();
}
async function tnRowDo(what, row, value) {
  const T = tnState(), v = T.view; if (!v) return;
  try { await api(`/data/${encodeURIComponent(v.id)}/rows`, what === 'remove' ? { remove: [row] } : what === 'add' ? { add: [value] } : { change: { [row]: value } }); await tnLoad(); tnView(v.id, what === 'add' ? Math.max(0, Math.floor(v.total / 20) * 20) : Math.min(v.at, Math.max(0, v.total - 2))); } catch (e) { toast(e.message, true); }
}
// Text a model has to read or write goes to the reader: on this computer without asking, anywhere else only with a yes.
async function tnMay(what, name, reader) {
  const T = tnState(), rd = reader || (((T.all || {}).settings || {}).reader) || {}, pv = wsReaderPrivacy(rd);
  if (!rd.model) { toast(`No model is set to ${what} yet. Pick one under Workshop ▸ Helpers`, true); return null; }
  if (!pv.local && !(await tnSure('Send these pages away?', `${what === 'read pictures' ? 'The pages would be read' : 'The questions would be written'} by <b>${esc(rd.model)}</b> at <b>${esc(pv.host || pv.url)}</b>, which is not on this computer. ${what === 'read pictures' ? 'Pictures of the pages' : 'The text'} of “${esc(name)}” would be sent there.`, 'Send them'))) return null;
  return pv.local ? {} : { allow_hosted: true };
}
async function tnPages() {
  const T = tnState(), d = T.draft, paths = d && (d.from.paths || []).filter((p) => /\.pdf$/i.test(p)); if (!paths || !paths.length || d.reading) return; const may = await tnMay('read pictures', d.name); if (!may || T.draft !== d) return;
  d.reading = { msg: 'starting' }; tnPaint();
  runJob(api('/data/pages', { paths, name: d.name, ...may }), 'Reading the pages', async (j) => { const id = (j.result || {}).id; if (id && !T.src.includes(id)) T.src.push(id); if (T.draft === d) T.draft = null; T.tab = ''; tnKeep(); await tnLoad(); if (id) tnView(id); }, (e) => { d.reading = null; d.readErr = e.stopped ? null : e.message; tnPaint(); }, { quiet: true, onTick: (j) => { d.reading = j; tnPaint(); } });
}
async function tnQuestions(id) {
  const T = tnState(), x = tnSets().find((s) => s.id === id) || {}, may = await tnMay('write questions', x.name); if (!may) return;
  T.asksFor = id; tnPaint(); runJob(api(`/data/${encodeURIComponent(id)}/questions`, { per_page: 3, ...may }), 'Writing questions', async (j) => { T.asksFor = null; const r = j.result || {}; if (r.id && r.id !== id && !T.src.includes(r.id)) { T.src.push(r.id); tnKeep(); } T.hubSaid = r.made ? { id: r.id || id, w: [`${tnN(r.made, 'question')} written. ${r.doubts ? `${r.doubts === 1 ? 'One says' : `${fmt(r.doubts)} say`} something that isn’t in the text: ${r.doubts === 1 ? 'it is' : 'they are'} marked below.` : 'Look through them: a model wrote them, and it can be wrong.'}`] } : null; await tnLoad(); T.view = null; tnView(r.id || id, 0, r.made ? 'made' : ''); }, () => { T.asksFor = null; tnLoad(); }, { quiet: true, onTick: tnPaint });
}
function tnSure(title, html, yes) {
  const back = document.activeElement;
  return new Promise((ok) => {
    document.body.insertAdjacentHTML('beforeend', `<div class="ws-modal-bg" id="askTime"><div class="ws-modal" role="dialog" aria-modal="true" aria-labelledby="askTimeT"><h3 id="askTimeT">${esc(title)}</h3><p>${html}</p><div class="row" style="justify-content:flex-end;gap:8px"><button class="btn" data-ask="0">No</button><button class="btn primary" data-ask="1">${esc(yes)}</button></div></div></div>`);
    const m = $('#askTime'), end = (v) => { document.removeEventListener('keydown', key, true); m.remove(); if (back && back.isConnected) back.focus(); ok(v); };
    const key = (e) => { if (e.key === 'Escape') { e.stopPropagation(); end(false); } else if (e.key === 'Tab') { const bs = [...m.querySelectorAll('button')], i = bs.indexOf(document.activeElement); e.preventDefault(); bs[(i + 1) % bs.length].focus(); } };
    document.addEventListener('keydown', key, true); m.onclick = (e) => { const b = e.target.closest('[data-ask]'); if (b) end(b.dataset.ask === '1'); else if (e.target === m) end(false); }; m.querySelector('[data-ask="0"]').focus();
  });
}

/* ================================================================== step 1: your data */
function tnStepOne() {
  const T = tnState(), n = tnCount(), rows = [...tnPicked().map((x) => tnPickedRow(x)), ...tnPickedCaps().map((c) => `<div class="tn-src" data-key="cap:${esc(c.path)}"><div class="tn-st"><b>${esc(c.title)}</b><span>chat from Vision · ${tnN(tnCapN(c), 'answer')} you accepted or corrected</span></div><button class="btn sm" data-tn="unpick-cap" data-id="${esc(c.path)}">Leave out</button></div>`)];
  if (tnFolded()) {
    const d = !tnRunning() && T.cur ? T.detail : null, names = d ? ((d.sources || {}).documents || []).map((x) => (tnSets().find((y) => y.id === String(x.id || x)) || {}).name).filter(Boolean) : [...tnPicked().map((x) => x.name), ...tnPickedCaps().map((c) => c.title)], k = d ? (d.evidence || {}).examples || 0 : n;
    return `<section class="panel tn-step tn-off" id="tn1" tabindex="-1" aria-label="Step 1: your data"><div class="panel-h"><span><i class="tn-n ok">✓</i>Your data<em>${esc(names.slice(0, 2).join(', '))}${names.length > 2 ? ` and ${names.length - 2} more` : ''}</em></span><span class="r">${k ? tnN(k, 'example') : ''}${tnChange()}</span></div></section>`;
  }
  if (!rows.length && !T.tab) T.tab = 'files';      // (with data picked, "Add more" is folded until you press one)
  return `<section class="panel tn-step" id="tn1" tabindex="-1" aria-label="Step 1: your data"><div class="panel-h"><span><i class="tn-n ${n ? 'ok' : 'cur'}">${n ? '✓' : '1'}</i>Your data</span><span class="r">${n ? `${tnN(n, 'example')} to learn from` : 'what it should learn'}</span></div>
    ${rows.length ? `<div class="tn-srcs">${rows.join('')}</div>` : ''}${T.view ? tnViewHtml() : ''}
    ${T.draft ? tnDraftHtml() : `<div class="tn-add"><div class="tn-tabs" role="tablist" aria-label="Where the data comes from">${rows.length ? '<span class="dim">Add more:</span>' : ''}${TN_TABS.filter(([k]) => k !== 'chats' || tnCaps().length || T.tab === 'chats').filter(([k]) => k !== 'saved' || tnSets().length).map(([k, t]) => `<button role="tab" id="tnTab-${k}" aria-selected="${T.tab === k}" tabindex="${T.tab === k || (!T.tab && k === 'files') ? 0 : -1}" class="${T.tab === k ? 'on' : ''}" data-tn="tab" data-id="${k}">${t}</button>`).join('')}</div>${T.tab ? `<div role="tabpanel" aria-labelledby="tnTab-${T.tab}" class="tn-tab">${TN_TAB[T.tab]()}</div>` : ''}</div>`}</section>`;
}
function tnPickedRow(x) {
  const T = tnState(), k = x.kinds || {}, open = T.view && T.view.id === x.id, wr = T.asksFor === x.id, j = wr && Object.values(S.jobs).find((y) => y.label === 'Writing questions');
  return `<div class="tn-src" data-key="set:${esc(x.id)}"><div class="tn-st"><b>${esc(x.name)}</b><span>${[tnKinds(k) || tnN(x.examples || 0, 'example'), x.format_text && esc(x.format_text)].filter(Boolean).join(' · ')}</span>${wr ? `<span class="tn-jl"><span class="spin"></span> ${esc((j && j.msg) || 'writing questions')}${j ? ` · ${etaText(j)}` : ''} ${j ? stopBtn(j.id) : ''}</span>` : ''}</div>
    ${k.text > 0 && !(k.chat > 0) && !wr ? `<button class="btn sm" data-tn="questions" data-id="${esc(x.id)}" title="A model reads the text and writes questions with their answers from it. A model learns facts much better from questions than from text">Write questions from it…</button>` : ''}<button class="btn sm ${open ? 'on' : ''}" data-tn="view" data-id="${esc(x.id)}" aria-expanded="${!!open}">${open ? 'Close' : 'Look through'}</button><button class="btn sm" data-tn="unpick" data-id="${esc(x.id)}">Leave out</button></div>`;
}
function tnViewHtml() {
  const T = tnState(), v = T.view, set = tnSets().find((x) => x.id === v.id) || {}; if (v.error) return `<div class="tn-view"><div class="banner err" style="margin:0"><div class="grow">${esc(v.error)}</div><button class="btn sm" data-tn="view" data-id="${esc(v.id)}">Close</button></div></div>`;
  const one = (r) => (v.edit === r.row ? `<form class="tn-r edit" data-key="r${r.row}e" data-row="${r.row}">${r.text != null ? `<label>Text<textarea class="inp" id="tnET" rows="5">${esc(r.text)}</textarea></label>` : `<label>Question<textarea class="inp" id="tnEQ" rows="2">${esc(r.q)}</textarea></label><label>Answer<textarea class="inp" id="tnEA" rows="3">${esc(r.a)}</textarea></label>${r.rejected ? `<label>Worse answer<textarea class="inp" id="tnER" rows="2">${esc(r.rejected)}</textarea></label>` : ''}`}<div class="tn-rb"><button class="btn sm primary">Keep the change</button><button class="btn sm" type="button" data-tn="edit-no">Cancel</button></div></form>`
    : `<div class="tn-r" data-key="r${r.row}"><span class="tn-rn">${r.row + 1}</span><div class="tn-rt">${r.text != null ? `<p>${esc(tnCut(r.text, 260))}</p>` : `<p class="q">${r.many ? '<span class="dim">… </span>' : ''}${esc(tnCut(r.q, 200))}</p><p class="a">${esc(tnCut(r.a, 260))}</p>${r.rejected ? `<p class="no">not: ${esc(tnCut(r.rejected, 160))}</p>` : ''}`}${r.made || r.check ? `<p class="dim">${r.made ? 'written by a model' : ''}${r.check ? `${r.made ? ' · ' : ''}<span class="wrn">look at this one: ${esc(r.check)}</span>` : ''}</p>` : ''}${r.problem ? `<p class="wrn">${esc(r.problem)}</p>` : ''}</div><div class="tn-rb">${r.many ? '' : `<button class="btn sm" data-tn="edit" data-id="${r.row}" aria-label="Change row ${r.row + 1}">Change</button>`}<button class="btn sm" data-tn="row-x" data-id="${r.row}" aria-label="Remove row ${r.row + 1}">Remove</button></div></div>`);
  return `<div class="tn-view" data-key="view:${esc(v.id)}"><div class="tn-vh"><input class="inp" id="tnFind" type="search" value="${esc(v.only === 'made' ? '' : v.only)}" placeholder="Find a word" aria-label="Find a word in ${esc(set.name || 'this data')}">${v.only === 'made' ? '<button class="chip on" data-tn="all" title="Show the others too">written by a model ✕</button>' : ''}<span class="dim">${v.busy ? '<span class="spin"></span>' : v.total > 20 ? `${fmt(v.at + 1)} to ${fmt(Math.min(v.total, v.at + (v.rows || []).length))} of ${tnN(v.total, 'row')}` : tnN(v.total, 'row')}</span><span style="flex:1"></span><button class="btn sm" data-tn="page" data-id="-1" ${v.at ? '' : 'disabled'}>‹ Before</button><button class="btn sm" data-tn="page" data-id="1" ${v.at + 20 < v.total ? '' : 'disabled'}>Next ›</button></div>
    ${T.hubSaid && T.hubSaid.id === v.id ? T.hubSaid.w.map((w) => `<div class="tn-w tn-vw">${esc(w)}</div>`).join('') : ''}<div class="tn-rows">${v.rows ? v.rows.map(one).join('') || `<div class="empty">${v.only && v.only !== 'made' ? `No row has “${esc(v.only)}” in it.` : 'Nothing in here.'}</div>` : ''}</div>${set.examples != null && v.rows && v.rows.some((r) => r.many) ? '<div class="dim tn-vn">Conversations of several turns are shown by their last question.</div>' : ''}</div>`;
}
const tnCut = (s, n) => { s = String(s ?? ''); return s.length > n ? `${s.slice(0, n)}…` : s; };
const TN_TAB = {
  files() {
    const T = tnState();
    return `<div class="tn-drop" id="tnDrop"><b>Drop your files here</b><span>Questions with answers (Excel, CSV, JSON), exported chats, or documents (PDF, Word, text)</span><div class="row">${wsNative('pickDataFiles') ? '<button class="btn primary" data-tn="pick-files">Choose files…</button><button class="btn" data-tn="pick-folder">A folder…</button>' : '<label class="btn primary">Choose files…<input type="file" id="tnFile" multiple class="tn-hid"></label>'}</div></div>
      ${wsNative('pickDataFiles') ? '' : `<form class="tn-path" id="tnPathForm"><input class="inp" id="tnPath" value="${esc(T.path)}" placeholder="or the path of a file or folder on this computer" spellcheck="false" aria-label="Path of a file or folder"><button class="btn">Read it</button></form>`}
      <details class="tn-how"><summary>What should be in it?</summary><p>A table with a question and its answer in each row is all it takes. As a CSV file:</p><pre>${esc(TN_CSV)}</pre><p>Ask each new thing in two or three ways: then it learns the fact, not only the sentence. A few dozen rows are a good start. Text and PDFs work too, best after Periscope has written questions from them.</p></details>
      <div class="tn-none">Nothing at hand? <button class="lnk" data-tn="example">Try it with an example</button>: twelve questions about a café that doesn’t exist.</div>`;
  },
  type() {
    const T = tnState(), good = T.typed.filter(tnPair).length, half = T.typed.filter((r) => !tnPair(r) && (r.q.trim() || r.a.trim())).length;
    return `<div class="tn-typed">${T.typed.map((r, i) => `<div class="tn-ty" data-key="ty${i}"><span class="tn-rn">${i + 1}</span><textarea class="inp" id="tnQ${i}" data-ty="q" data-i="${i}" rows="2" placeholder="${i ? 'Question' : 'What someone asks, e.g. When do you open?'}" aria-label="Question ${i + 1}">${esc(r.q)}</textarea><textarea class="inp" id="tnA${i}" data-ty="a" data-i="${i}" rows="2" placeholder="${i ? 'Answer' : 'What it should answer, e.g. At 7, every day but Monday.'}" aria-label="Answer ${i + 1}">${esc(r.a)}</textarea><button class="btn sm" data-tn="ty-x" data-id="${i}" aria-label="Remove line ${i + 1}" ${T.typed.length > 1 ? '' : 'disabled'}>✕</button></div>`).join('')}</div>
      <details class="tn-how" ${T.system ? 'open' : ''}><summary>Tell it how to behave (optional)</summary><textarea class="inp" id="tnSys" rows="2" placeholder="e.g. You are the assistant of a small café. Answer in one short sentence." aria-label="How it should behave">${esc(T.system)}</textarea><p class="dim">This is put before every question. When you use the model later, give it the same text (its “system prompt”).</p></details>
      <div class="tn-foot"><button class="btn primary" data-tn="use-typed" ${good ? '' : 'disabled'}>Use ${good === 1 ? 'this example' : `these ${good ? tnN(good, 'example') : 'examples'}`}</button><span class="dim">${half ? `${tnN(half, 'line')} still ${half === 1 ? 'needs' : 'need'} ${half === 1 ? 'its' : 'their'} other half` : 'Enter goes to the next box, Shift+Enter makes a new line'}</span></div>`;
  },
  paste() {
    const T = tnState();
    return `<textarea class="inp tn-paste" id="tnPaste" rows="8" spellcheck="false" aria-label="Paste your data" placeholder="Q: When do you open?&#10;A: At 7, every day but Monday.&#10;&#10;…or a table copied from Excel, CSV, JSON lines, or plain text">${esc(T.pasted)}</textarea><div class="tn-foot"><button class="btn primary" data-tn="read-paste" ${T.pasted.trim() ? '' : 'disabled'}>Read it</button><span class="dim">You see what it is read as before anything is used</span></div>`;
  },
  hub() {
    const T = tnState(), H = T.hub, J = T.hubJob;
    return `<form class="tn-hub" id="tnHub"><label class="w">Dataset<input class="inp" id="tnHubRepo" value="${esc(H.repo)}" placeholder="owner/name, or a link to it" spellcheck="false"></label><label title="Most datasets come in parts. Left empty, the one meant for training is used">Part<input class="inp" id="tnHubSplit" value="${esc(H.split)}" placeholder="train" spellcheck="false"></label><label>At most<input class="inp" id="tnHubN" type="number" min="1" max="20000" value="${esc(H.limit)}"></label><button class="btn primary" ${J ? 'disabled' : ''}>Get it</button></form>
      ${J ? `<div class="tn-jl"><span class="spin"></span> ${esc(J.msg || 'asking for it')} <span class="prog"><i style="width:${(100 * (J.progress || 0)).toFixed(0)}%"></i></span>${J.id ? stopBtn(J.id) : ''}</div>` : ''}${T.hubErr ? `<p class="err">${esc(T.hubErr)}</p>` : ''}${/\btoken\b/i.test(T.hubErr || '') ? `<form class="gm-tok" id="tnTok"><input class="inp" id="tnToken" type="password" autocomplete="off" spellcheck="false" placeholder="hf_…" aria-label="Hugging Face token"><button class="btn" ${T.tokBusy ? 'disabled' : ''}>Save it and try again</button></form><p class="dim tn-fn">A token is a password for programs. Make one of the type “Read” under <a href="https://huggingface.co/settings/tokens" target="_blank" rel="noreferrer">Settings → Access Tokens</a>. It stays on this computer and goes to huggingface.co only.</p>` : ''}
      <p class="dim">Its rows are fetched from huggingface.co and kept on this computer. A few hundred good examples teach more than many thousands of middling ones, and take minutes instead of days.</p>`;
  },
  chats() {
    const T = tnState(), C = tnCaps(); if (!C.length) return `<p class="muted">No chats yet. In Vision, turn on <b>Settings ▸ Periscope ▸ Record open-model chats</b>, chat with an open model, and say when an answer is right or wrong. The ones you accepted or corrected show up here.</p>`;
    return `<div class="tn-pick">${C.map((c) => `<label class="tgt ${T.caps.includes(c.path) ? 'on' : ''}"><input type="checkbox" data-cap="${esc(c.path)}" ${T.caps.includes(c.path) ? 'checked' : ''}><div style="flex:1"><b>${esc(c.title)}</b><span>${esc(c.model || 'a model')} · ${tnN((c.verdicts || {}).accepted || 0, 'answer')} accepted · ${tnN(c.pairs || 0, 'correction')} · ${ago(c.modified)}</span></div></label>`).join('')}</div>`;
  },
  saved() {
    const T = tnState(), X = tnSets(); if (!X.length) return '<p class="muted">Data you have used shows up here, ready to be used again.</p>';
    return `<div class="tn-pick">${X.map((x) => `<div class="tgt ${T.src.includes(x.id) ? 'on' : ''}" data-key="sv:${esc(x.id)}"><label><input type="checkbox" data-set="${esc(x.id)}" ${T.src.includes(x.id) ? 'checked' : ''}><span><b>${esc(x.name)}</b><span>${tnKinds(x.kinds) || tnN(x.examples || 0, 'example')} · ${ago(x.updated || x.created)}</span></span></label><button class="btn sm" data-tn="set-x" data-id="${esc(x.id)}">${T.sure === `set:${x.id}` ? 'Really delete it?' : 'Delete'}</button></div>`).join('')}</div>`;
  },
};
// What was read, before it is used: what it is taken for, the examples as the model will read them, and every line that didn't work.
function tnDraftHtml() {
  const T = tnState(), d = T.draft, r = d.read, no = '<button class="btn" data-tn="draft-no">Cancel</button>';
  if (d.error) return `<div class="tn-draft"><div class="banner err" style="margin:0 0 10px"><div class="grow">${esc(d.error)}</div></div>${no}</div>`;
  if (!r) return `<div class="tn-draft"><div class="empty"><span class="spin"></span> Reading…</div></div>`;
  const P = r.preview || [], at = Math.min(d.at, P.length - 1), roles = r.roles || { question: 'What is asked', answer: 'The answer to learn', system: 'Instructions before the question', rejected: 'A worse answer', text: 'Text to learn as it is' }, cols = (r.columns || []).map((c) => (typeof c === 'string' ? c : c.name)), map = r.mapping || {}, sam = r.samples || {};
  const roleOf = (c) => Object.keys(map).find((k) => (Array.isArray(map[k]) ? map[k].includes(c) : map[k] === c)) || '', probs = r.problems || [], all = d.all, scan = (d.from.paths || []).some((p) => /\.pdf$/i.test(p)) && probs.some((p) => /a scan or a picture/i.test(p.why || '')), many = (r.skipped || 0) + (r.duplicates || 0);
  return `<div class="tn-draft ${d.busy ? 'gm-wait' : ''}" id="tnDraft"><div class="tn-dh"><b>${r.examples ? tnN(r.examples, 'example') : 'Nothing to learn from yet'}</b><span>${esc(r.format_text || r.format || '')}${r.rows ? ` · ${tnN(r.rows, 'row')} read` : ''}${r.skipped ? ` · ${fmt(r.skipped)} left out` : ''}${r.duplicates ? ` · ${fmt(r.duplicates)} twice` : ''}${r.longest_tokens ? ` · the longest is ${r.exact === false ? 'about ' : ''}${tnN(r.longest_tokens, 'token')}` : ''}</span></div>
    ${(r.warnings || []).map((w) => `<div class="tn-w">${esc(w)}</div>`).join('')}
    ${cols.length > 1 ? `<div class="tn-map"><h4>What the columns mean</h4><div>${cols.slice(0, 12).map((c, i) => `<label data-key="col:${esc(c)}"><span class="mono" title="${esc(c)}">${esc(tnCut(c, 24))}</span><select class="inp" id="tnMap${i}" data-col="${esc(c)}" ${d.busy ? 'disabled' : ''}><option value="" ${roleOf(c) ? '' : 'selected'}>not used</option>${Object.entries(roles).map(([k, t]) => `<option value="${k}" ${roleOf(c) === k ? 'selected' : ''}>${esc(t)}</option>`).join('')}</select><span class="dim sam">${esc(tnCut(sam[c] || '', 60))}</span></label>`).join('')}</div>${cols.length > 12 ? `<div class="dim">and ${cols.length - 12} more columns, not used</div>` : ''}</div>` : ''}
    ${P.length ? `<div class="tn-pv"><div class="tn-pvh"><h4>${P.length < 2 ? 'What it will read' : `Example ${at + 1} of the ${P.length} shown`}</h4>${P.length < 2 ? '' : `<button class="btn sm" data-tn="pv" data-id="-1" ${at ? '' : 'disabled'} aria-label="The example before">‹</button><button class="btn sm" data-tn="pv" data-id="1" ${at < P.length - 1 ? '' : 'disabled'} aria-label="The next example">›</button>`}<span style="flex:1"></span>${P[at].learned ? `<label class="dim"><input type="checkbox" id="tnMarks" ${d.marks ? 'checked' : ''}> exactly as the model reads it</label>` : ''}</div>${tnExample(P[at], d.marks)}</div>` : ''}
    ${probs.length ? `<div class="tn-prob"><h4>${r.skipped ? `${tnN(r.skipped, 'row')} couldn’t be used` : 'What didn’t work'}</h4><div class="tn-pl">${(all ? probs : probs.slice(0, 4)).map((p) => ({ ...p, why: String(p.why || '').replace(/ ?\(Read with a model\)\.?$/, '.') })).map((p) => `<div><span class="mono">${p.file ? `${esc(tnCut(String(p.file).split(/[\\/]/).pop(), 30))} ` : ''}${p.line != null ? `line ${fmt(p.line)}` : ''}</span><span>${esc(p.why)}</span></div>`).join('')}</div>${probs.length > 4 ? `<button class="lnk" data-tn="probs">${all ? 'Show fewer' : `Show all ${probs.length}`}</button>` : ''}${r.more_problems ? `<div class="dim">and ${fmt(r.more_problems)} more</div>` : ''}${scan ? (d.reading ? `<div class="tn-jl"><span class="spin"></span> ${esc(d.reading.msg || 'reading')} <span class="prog"><i style="width:${(100 * (d.reading.progress || 0)).toFixed(0)}%"></i></span>${d.reading.id ? stopBtn(d.reading.id) : ''}</div>` : `<div class="row"><button class="btn" data-tn="pages">Have a model read these pages…</button>${d.readErr ? `<span class="err">${esc(d.readErr)}</span>` : ''}</div>`) : ''}</div>` : ''}
    <div class="tn-foot">${r.examples ? `<label>Name <input class="inp" id="tnDraftName" value="${esc(d.name)}" style="width:200px"></label><button class="btn primary" data-tn="use" ${d.busy ? 'disabled' : ''}>Use ${r.examples === 1 ? 'this example' : `these ${tnN(r.examples, 'example')}`}</button>` : ''}${no}${many && r.examples ? '<span class="dim">the rest is left out</span>' : ''}</div></div>`;
}
function tnExample(p, marks) {
  if (marks && p.learned) { const t = String(p.text || ''), i = t.lastIndexOf(p.learned), a = i < 0 ? t : t.slice(0, i), b = i < 0 ? '' : t.slice(i); return `<pre class="tn-raw">${esc(a)}<mark>${esc(b)}</mark></pre><div class="dim tn-key"><mark>&nbsp;&nbsp;</mark> what it learns to write; the rest it only reads${p.tokens ? ` · ${tnN(p.tokens, 'token')}` : ''}${p.cut ? ' · <span class="wrn">cut off: longer than “Longest text”</span>' : ''}</div>`; }
  const b = (who, cls, t) => `<div class="tn-b ${cls}"><span>${who}</span><p>${esc(tnCut(t, 900))}</p></div>`, doc = p.document ?? (p.kind === 'text' || (!p.answer && !(p.turns || []).length) ? p.text : null);
  return `<div class="tn-ex">${doc != null ? b('Text it learns as it is', 'a', doc) : `${p.system ? b('How to behave', 's', p.system) : ''}${(p.turns || []).map(([r, t]) => b(r === 'user' ? 'Question' : r === 'assistant' ? 'Its answer before' : esc(r), r === 'user' ? 'u' : 's', t)).join('')}${b('What it learns to answer', 'a', p.answer || '')}${p.rejected ? b('And not', 'n', p.rejected) : ''}`}</div>${p.problem ? `<div class="tn-w">${esc(p.problem)}</div>` : ''}`;
}

/* ================================================================== step 2: how much */
const tnTime = (p) => {
  if (!p || !p.seconds) return ''; const [a, b] = p.seconds; if (a < 40 || b < 80 || b >= 5400) return spanText(p.seconds);
  const x = Math.max(1, Math.round(a / 60)), y = Math.round(b / 60); return x === y ? `about ${x} min` : `${x} to ${y} min`;
};
function tnStepTwo() {
  const T = tnState(), n = tnCount(), ready = tnReady(), run = tnRunning(), o = gmOpening();
  if (tnFolded()) {
    const tr = !run && T.cur ? tnTrained(T.detail).training || {} : {}, p = tnPlanOf(T.preset), st = tr.steps || (!T.cur || run ? ((p || {}).r || {}).steps : null), t = T.cur && !run ? '' : (TN_PRESETS.find(([k]) => k === T.preset) || [0, 'Your own settings'])[1];
    return `<section class="panel tn-step tn-off" id="tn2" tabindex="-1" aria-label="Step 2: how much"><div class="panel-h"><span><i class="tn-n ok">✓</i>How much<em>${t}</em></span><span class="r">${st ? tnN(st, 'step') : ''}${tr.seconds ? ` in ${secs(tr.seconds)}` : ''}${tnChange()}</span></div></section>`;
  }
  const head = (x, r) => `<section class="panel tn-step ${n ? '' : 'tn-off'}" id="tn2" tabindex="-1" aria-label="Step 2: how much"><div class="panel-h"><span><i class="tn-n ${n ? 'cur' : ''}">2</i>How much</span><span class="r">${r}</span></div>${x}</section>`;
  if (!n) return head('', 'after your data');
  if (!ready) return head(o ? `<div class="pb"><span class="spin"></span> ${esc(o.msg || 'Opening the model…')}</div>` : `<div class="pb tn-nomodel"><b>Which model should learn this?</b><p class="muted">Open one you have, or get one first. A small one (up to about 4 billion weights) learns in minutes. Your data stays here meanwhile.</p><div class="row"><button class="btn primary" data-tn="open-model">Open a model…</button><button class="btn" data-tn="get-model">Get a model</button></div></div>`, '');
  const P = tnPlanOf(T.preset), r = P && P.r, cards = TN_PRESETS.map(([k, t, d]) => { const p = tnPlanOf(k), q = p && (p.r || p.was), on = T.preset === k; return `<label class="opt ${on ? 'on' : ''}" data-key="ps:${k}"><input type="radio" name="tnPreset" value="${k}" ${on ? 'checked' : ''} ${run ? 'disabled' : ''}><b>${t}</b><span class="tn-t">${p && p.error ? '<span class="wrn">see below</span>' : q ? tnTime(q) || '?' : '<span class="spin"></span>'}</span><p>${d}</p></label>`; }).join('');
  const s = (r && r.settings) || {}, cur = T.preset === 'custom', val = (k) => (cur && T.adv[k] != null ? T.adv[k] : ''), ph = (k) => (s[k] == null ? 'auto' : k === 'hold_out' ? String(Math.round(100 * s[k])) : String(s[k]));
  const why = !r ? (P && P.error) || '' : '';
  return head(`<div class="pb"><div class="tn-ps" role="radiogroup" aria-label="How much">${cards}</div>
    ${cur ? '<div class="tn-own">Your own settings are used. <button class="lnk" data-tn="preset-back">Back to Balanced</button></div>' : ''}
    <details class="tn-adv" id="tnAdv"><summary>All settings</summary><div class="tn-ag">
      <div class="tn-a w"><span id="tnHowL">How long</span><div class="tn-hw" role="radiogroup" aria-labelledby="tnHowL"><label><input type="radio" name="tnHow" value="learned" ${T.how === 'learned' ? 'checked' : ''}> until it has learned</label><label><input type="radio" name="tnHow" value="rounds" ${T.how === 'rounds' ? 'checked' : ''}> rounds <input class="inp" id="tnA-rounds" type="number" min="1" max="100" value="${esc(val('rounds'))}" placeholder="3" aria-label="Rounds through all examples"></label><label><input type="radio" name="tnHow" value="steps" ${T.how === 'steps' ? 'checked' : ''}> steps <input class="inp" id="tnA-steps" type="number" min="1" max="5000" value="${esc(val('steps'))}" placeholder="${esc(r ? r.steps : '60')}" aria-label="Steps"></label></div><p>It can stop by itself when it knows your examples. A round goes through all of them once; a step is one correction.</p></div>
      ${TN_ADV.map(([k, t, d]) => `<div class="tn-a"><label for="tnA-${k}">${t}</label><input class="inp" id="tnA-${k}" ${k === 'lr' ? '' : 'inputmode="numeric"'} value="${esc(val(k))}" placeholder="${esc(ph(k))}"><p>${d}</p></div>`).join('')}
      <div class="tn-a"><label for="tnA-targets">Which parts learn</label><select class="inp" id="tnA-targets"><option value="" ${val('targets') ? '' : 'selected'}>as suggested</option><option value="output" ${val('targets') === 'output' ? 'selected' : ''}>each layer’s output (usual)</option><option value="mixer" ${val('targets') === 'mixer' ? 'selected' : ''}>more of each layer (stronger, slower)</option></select><p>The rest of the model stays as it is, always.</p></div></div></details>
    ${why ? `<div class="banner err tn-why"><div class="grow">${esc(why)}</div></div>` : ''}${r ? `<div class="tn-plan">${esc(r.text || '')}${r.memory && r.memory.needs ? ` It takes about ${wsSize(r.memory.needs)} of memory while it runs.` : ''}${(r.warnings || []).map((w) => `<div class="tn-w">${esc(w)}</div>`).join('')}</div>` : ''}
    <div class="tn-foot tn-go"><label>Call it <input class="inp" id="tnName" value="${esc(T.name)}" placeholder="${esc(tnAutoName())}" style="width:210px"></label><button class="btn primary big" data-tn="start" ${run || !P || P.busy || (P.error && !r) ? 'disabled' : ''}>${run ? 'Teaching…' : `Start teaching${r && tnTime(r) ? ` · ${tnTime(r)}` : ''}`}</button></div>
    <p class="dim tn-fn">It happens on this computer. The model’s file isn’t changed: what is learned is kept beside it, and can be taken away again.</p></div>`, `on ${esc(S.struct.name)}`);
}

/* ================================================================== step 3: the training */
// Two lines over the steps: how wrong it still is on your examples, and on those held back. The faint line is every step, the strong one its average.
function tnChart(D, W, H = 210) {
  const pts = (a) => (a || []).map((p, i) => (Array.isArray(p) ? [+p[0], +p[1]] : [i + 1, +p])).filter((p) => isFinite(p[0]) && isFinite(p[1])), C = pts(D.curve), V = pts(D.held), all = [...C, ...V]; if (all.length < 2) return '';
  const L = 46, R = 16, T = 12, B = 34, xm = Math.max(D.steps || 0, ...all.map((p) => p[0]), 1), hi = Math.max(...all.map((p) => p[1])), step = tnNice(hi / 4), top = step * Math.ceil(hi / step + 0.001), x = (v) => L + (v / xm) * (W - L - R), y = (v) => T + (1 - v / top) * (H - T - B);
  const w = Math.max(1, Math.round(C.length / 24)), avg = C.map((p, i) => { const a = C.slice(Math.max(0, i - w), i + 1); return [p[0], a.reduce((s, q) => s + q[1], 0) / a.length]; }), line = (P) => P.map((p, i) => `${i ? 'L' : 'M'}${x(p[0]).toFixed(1)} ${y(p[1]).toFixed(1)}`).join('');
  const xs = tnNice(xm / 5), ty = [], tx = []; for (let v = 0; v <= top + 1e-9; v += step) ty.push(v); for (let v = 0; v <= xm + 1e-9; v += Math.max(1, xs)) tx.push(v);
  const end = (P, c) => (P.length ? `<circle cx="${x(P[P.length - 1][0]).toFixed(1)}" cy="${y(P[P.length - 1][1]).toFixed(1)}" r="4.5" fill="${c}" stroke="#10141c" stroke-width="2"/>` : ''), dg = step < 0.1 ? 2 : step < 1 ? 1 : 0;
  const at = tnState().chartAt, near = (P) => (at == null || !P.length ? null : P.reduce((a, p) => (Math.abs(p[0] - at) < Math.abs(a[0] - at) ? p : a))), nc = near(avg), nv = near(V), cx = nc || nv ? x((nc || nv)[0]) : 0;
  tnState().chartGeo = { L, R, W, xm };
  return `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(tnSay(D))}">${ty.map((v) => `<line x1="${L}" x2="${W - R}" y1="${y(v).toFixed(1)}" y2="${y(v).toFixed(1)}" class="${v ? 'g' : 'b'}"/><text x="${L - 8}" y="${(y(v) + 3.5).toFixed(1)}" text-anchor="end">${v.toFixed(dg)}</text>`).join('')}${tx.map((v) => `<text x="${x(v).toFixed(1)}" y="${H - B + 16}" text-anchor="middle">${fmt(Math.round(v))}</text>`).join('')}<text x="${(L + W - R) / 2}" y="${H - 3}" text-anchor="middle" class="ax">steps</text>
    ${C.length > w * 2 && w > 1 ? `<path d="${line(C)}" fill="none" stroke="#2fae9a" stroke-width="1" opacity=".35"/>` : ''}<path d="${line(avg)}" fill="none" stroke="#2fae9a" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>${V.length > 1 ? `<path d="${line(V)}" fill="none" stroke="#c98a1f" stroke-width="2" stroke-linejoin="round" stroke-linecap="round"/>` : ''}${end(avg, '#2fae9a')}${end(V, '#c98a1f')}
    ${nc || nv ? `<line x1="${cx.toFixed(1)}" x2="${cx.toFixed(1)}" y1="${T}" y2="${H - B}" class="c"/>` : ''}</svg>
    ${nc || nv ? `<div class="tn-tip" style="left:${clamp(cx + 12, 0, W - 186).toFixed(0)}px"><b>step ${fmt((nc || nv)[0])}</b>${nc ? `<span><i style="background:#2fae9a"></i>your examples<em>${nc[1].toFixed(2)}</em></span>` : ''}${nv ? `<span><i style="background:#c98a1f"></i>held back<em>${nv[1].toFixed(2)}</em></span>` : ''}</div>` : ''}`;
}
const tnNice = (v) => { const p = 10 ** Math.floor(Math.log10(v || 1)), m = v / p; return (m <= 1 ? 1 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 5 ? 5 : 10) * p; };
// The chart in a sentence.
function tnSay(D) {
  const C = (D.curve || []).map((p, i) => (Array.isArray(p) ? p : [i + 1, p])), V = D.held || []; if (C.length < 3) return 'It has just begun.';
  const a = C[0][1], n = Math.max(1, Math.round(C.length / 8)), av = (l) => l.reduce((s, p) => s + p[1], 0) / l.length, b = av(C.slice(-n)), was = av(C.slice(-2 * n, -n).length ? C.slice(-2 * n, -n) : C.slice(0, 1)), worse = V.length > 2 && V[V.length - 1][1] > Math.min(...V.map((v) => v[1])) * 1.08;
  return `Its mistakes went from ${a.toFixed(2)} to ${b.toFixed(2)}${worse ? '. On the examples held back it is getting worse again: it starts to learn your words by heart' : b < 0.3 ? ': it nearly knows your examples by now' : b > was * 0.985 && C.length > 20 ? ', and hardly fall any more' : a > b ? ', and are still falling' : '. They aren’t falling yet'}.`;
}
// What the engine is doing before and after the steps, in words of this page.
const TN_DOING = [[/everyday questions/, 'asking it a few everyday questions, so that it keeps its own answers to them'], [/gradient|analys/, 'finding out where in the model this belongs'], [/recording/, 'looking at which parts give your answers'], [/projections|before training/, 'reading your examples once before it starts'], [/what it was taught/, 'checking what it remembers'], [/^Waiting/, 'waiting for another training to finish']];
const tnDoing = (m) => (TN_DOING.find(([re]) => re.test(m || '')) || [0, m || 'starting'])[1];
function tnStepThree() {
  const T = tnState(), R = T.run, un = ((T.all || {}).unfinished || []).filter((x) => x.kind !== 'pack'), left = un.find((x) => x.here && (!R || R.state !== 'running') && (T.later || !T.cur || (R && R.state !== 'done'))), tr = tnTrained(T.detail), done = !tnRunning() && T.detail && (tr.curve || []).length > 1;
  const head = (x, r, st) => `<section class="panel tn-step ${x ? '' : 'tn-off'}" id="tn3" tabindex="-1" aria-label="Step 3: training"><div class="panel-h"><span><i class="tn-n ${st}">${st === 'ok' ? '✓' : '3'}</i>Training</span><span class="r">${r}</span></div>${x}</section>`;
  const chart = (D, big) => `<div class="tn-ch" id="tnChart" tabindex="0" role="group" aria-label="Chart of the training. Left and right arrow keys read it step by step">${tnChart(D, Math.max(320, T.chartW || 640), big ? 220 : 170)}</div><div class="tn-lg"><span><i style="background:#2fae9a"></i>${term('loss', 'mistakes')} on your examples</span>${(D.held || []).length ? `<span><i style="background:#c98a1f"></i>on ${term('heldout', 'examples held back')}</span>` : ''}<span class="dim">lower is better</span></div>`;
  const table = (D) => `<details class="tn-how"><summary>The numbers</summary><div class="tn-tb"><table><thead><tr><th>Step</th><th>Your examples</th><th>Held back</th></tr></thead><tbody>${tnTable(D)}</tbody></table></div></details>`;
  if (tnRunning()) {
    const j = R.job || {}, D = R.data || {}, st = D.step, all = D.steps, live = (D.curve || []).length > 1, p = j.progress || 0, sec = j.eta ?? D.left, after = /what it was taught/.test(j.msg || '');
    return head(`<div class="pb"><div class="tn-now"><div class="tn-big"><b>${sec > 0 ? `${secs(sec)} left` : live ? 'nearly done' : 'getting ready'}</b><span>${live && all && !after ? `step ${fmt(st || 0)} of ${D.until === 'learned' || T.how === 'learned' ? 'at most ' : ''}${fmt(all)}` : esc(tnDoing(j.msg))}${D.tokens_per_second && !after ? ` · reads ${fmt(Math.round(D.tokens_per_second))} tokens a second` : ''}</span></div><div class="row">${R.stopping ? '<span class="dim"><span class="spin"></span> finishing this step…</span>' : after ? '' : `<button class="btn" data-tn="stop" ${R.id ? '' : 'disabled'} title="Ends the training here. What it has learned so far is yours to try and keep">Stop and keep it</button>${R.kept ? `<button class="btn" data-tn="later" ${R.id ? '' : 'disabled'} title="Frees the computer. You can go on from here whenever you like, also after closing Periscope">Go on later</button>` : ''}`}</div></div>
      <div class="prog wide"><i style="width:${(100 * p).toFixed(1)}%"></i></div>${live ? `${chart(D, true)}<p class="tn-say">${esc(tnSay(D))}</p>` : `<p class="muted">${esc(live ? '' : 'First Periscope finds out where in the model this belongs. Then the training starts, and a line shows how it is doing.')}</p>`}
      <p class="dim tn-fn">You can leave this page: it goes on. The model can’t answer anything else until it is done.</p></div>`, esc(R.name), 'cur');
  }
  if (R && R.state === 'failed') return head(`<div class="pb"><div class="banner err" style="margin:0 0 10px"><div class="grow"><b>It stopped.</b> ${esc(R.error || '')}</div><button class="btn sm" data-tn="change">Change the settings</button></div>${left ? tnLeft(left) : `<p class="muted">Nothing was changed. ${/memory/i.test(R.error || '') ? 'Under “All settings”, fewer examples at once and a shorter longest text need less memory; so does a smaller model.' : 'Try again; your data and settings are still there.'}</p>`}</div>`, esc(R.name), 'cur');
  if (left) return head(`<div class="pb">${tnLeft(left)}</div>`, 'not finished', 'cur');
  if (done) { const D = { curve: tr.curve, held: ((tr.training || {}).looks || []).filter((l) => l[2] != null).map((l) => [l[0], l[2]]) }, x = tr.training || {}; return head(`<div class="pb">${chart(D)}<p class="tn-say">${esc(x.stopped ? `Stopped after ${tnN(x.steps || tr.curve.length, 'step')}. ` : '')}${esc(tnSay(D))}${x.seconds ? ` It took ${secs(x.seconds)}.` : ''}</p>${table(D)}</div>`, esc(T.detail.name), 'ok'); }
  return head('', T.cur ? '' : 'starts when you press Start', '');
}
const tnLeft = (x) => `<div class="tn-left"><div><b>${esc(x.name || 'Your fine-tune')}</b> stopped after ${fmt(x.step)} of ${tnN(x.steps, 'step')}, ${ago(x.updated)}. What it had learned by then is kept.</div><button class="btn primary" data-tn="goon" data-id="${esc(x.id)}" data-name="${esc(x.name || '')}">Go on from there</button></div>`;
function tnTable(D) {
  const C = (D.curve || []).map((p, i) => (Array.isArray(p) ? p : [i + 1, p])), V = new Map((D.held || []).map((p) => [p[0], p[1]])), n = Math.max(1, Math.ceil(C.length / 16)), rows = new Map(C.filter((_, i) => i % n === 0 || i === C.length - 1).map((p) => [p[0], p[1]])); for (const k of V.keys()) if (!rows.has(k)) rows.set(k, (C.find((p) => p[0] === k) || [])[1]);
  return [...rows].sort((a, b) => a[0] - b[0]).map(([s, v]) => `<tr><td>${fmt(s)}</td><td>${v == null ? '' : v.toFixed(3)}</td><td>${V.has(s) ? V.get(s).toFixed(3) : ''}</td></tr>`).join('');
}

/* ================================================================== step 4: try it, keep it */
function tnStepFour() {
  const T = tnState(), d = T.detail, head = (x, r, st) => `<section class="panel tn-step ${x ? '' : 'tn-off'}" id="tn4" tabindex="-1" aria-label="Step 4: try it and keep it"><div class="panel-h"><span><i class="tn-n ${st}">4</i>Try it and keep it</span><span class="r">${r}</span></div>${x}</section>`;
  if (tnRunning() || !T.cur) return head('', 'after the training', '');
  if (!d) return head(`<div class="pb">${T.detailErr ? `<div class="banner err" style="margin:0"><div class="grow">${esc(T.detailErr)}</div></div>` : tnReady() ? '<span class="spin"></span>' : '<span class="muted">Open the model it was taught on to try it.</span>'}</div>`, '', 'cur');
  if (!tnReady()) return head(`<div class="pb muted">“${esc(d.name)}” was taught on ${esc(((tnTrained(d) || {}).signature || {}).name || 'another model')}. Open that model to try it.</div>`, esc(d.name), 'cur');
  const fit = d.applies && d.applies.key ? d.fits[d.applies.key] : null, tr = (fit || {}).training || {}, st = (T.all || {}).status || {}, live = st.live && st.live.id === d.id, merged = (st.merged || []).some((m) => m.id === d.id);
  if (!fit) { const on = tnTrained(d).signature || {}; return head(`<div class="pb"><p><b>${esc(d.name)}</b> was taught on <b>${esc(on.name || 'another model')}</b>. ${esc((d.applies || {}).why || '')}</p><p class="muted">What was learned belongs to that model. The same data can teach ${esc(S.struct.name)} too: that is a new training.</p><button class="btn primary" data-tn="refit">Teach it to ${esc(S.struct.name)}</button></div>`, esc(d.name), 'cur'); }
  const m = /^\s*(\d+) of (\d+)/.exec(tr.remembers || ''), good = m ? +m[1] / +m[2] : null, held = tr.held_out_right, asked = tr.answers || [], docs = asked.length > 0 && asked.every((x) => !x.meant);
  return head(`<div class="pb">
    ${m ? `<div class="tn-rep ${good >= 0.7 ? 'good' : good >= 0.4 ? 'mid' : 'low'}"><b>${m[1]} of ${m[2]}</b><div><span>${good >= 0.7 ? 'It remembers what you taught it.' : good >= 0.4 ? 'It remembers some of what you taught it.' : 'It hasn’t learned it yet.'}</span><p>${docs ? `Right after the training it was given the beginning of ${tnN(+m[2], 'text')} of yours, and could write the rest of ${m[1]} mostly by itself.` : `Right after the training it was asked ${tnN(+m[2], 'question')} it had practised with, without the answer, and got ${m[1]} right.`}${held ? ` Of the ones held back, which it had never seen: ${esc(held)}.` : docs ? '' : ' Ask it in other words too, below: that shows whether it learned the thing or only the sentence.'}</p></div></div>` : tr.text ? `<div class="tn-plan">${esc(tr.text)}</div>` : ''}
    ${tr.advice || tr.fell === false || (good != null && good < 0.7) ? `<div class="tn-w">${esc(tr.advice || (tr.fell === false ? 'Its mistakes hardly went down, so there is little new in it. More steps or a higher learning rate may help.' : '') || 'Usually more examples help most: ask each new thing in several ways. Or teach it with “Thorough”.')} <button class="lnk" data-tn="again" data-id="${esc(d.id)}">Teach it again with more</button></div>` : ''}
    ${asked.length ? `<details class="tn-how"><summary>What it was asked</summary>${asked.map((x) => `<div class="tn-as ${x.right ? 'ok' : 'no'}"><i aria-label="${x.right ? 'right' : 'wrong'}">${x.right ? '✓' : '✕'}</i><div><p>${esc(tnCut(x.question, 200))}${x.held ? ' <span class="badge" title="It never saw this one while it was taught">held back</span>' : ''}</p><p class="a">${esc(docs ? `It could write ${x.said} itself.` : tnCut(x.said || '(nothing)', 240))}</p>${x.right || !x.meant ? '' : `<p class="dim">you taught it: ${esc(tnCut(x.meant, 200))}</p>`}</div></div>`).join('')}</details>` : ''}
    <h4 class="tn-h">Ask both</h4><form class="tn-ask" id="tnAskForm"><input class="inp" id="tnAsk" value="${esc(T.q)}" placeholder="Ask something it should know now" aria-label="A question for both" autocomplete="off"><button class="btn primary" ${T.asking ? 'disabled' : ''}>${T.asking ? '<span class="spin"></span> Asking…' : 'Ask both'}</button></form>
    ${(T.hints && T.hints.id === d.id && T.hints.list.length) ? `<div class="tn-chips">${T.hints.list.map((h, i) => `<button class="chip" data-tn="hint" data-id="${i}" title="${esc(h.q)}">${esc(tnCut(h.q, 60))}</button>`).join('')}</div>` : ''}
    <div class="tn-k"><label for="tnK">How strongly</label><input type="range" id="tnK" min="0" max="2" step="0.1" value="${T.k}" aria-valuetext="${T.k.toFixed(1)}"><b>${T.k.toFixed(1)}</b><span class="dim">${T.k === 0 ? 'the original' : T.k < 1 ? 'a hint of it' : T.k === 1 ? 'as it was taught' : 'more than it was taught: may get odd'}</span></div>
    ${T.asks.length ? `<div class="tn-qa">${T.asks.map((x, i) => tnAsked(x, T.asks.length - i)).join('')}</div>` : ''}
    <h4 class="tn-h">Use it</h4><div class="tn-use"><div>${merged ? 'It is written into this model’s weights in Periscope. You can take that back on the Weights screen.' : live ? `<b>On.</b> Everything in Periscope now runs with it${st.live.k != null && st.live.k !== 1 ? `, at strength ${(+st.live.k).toFixed(1)}` : ''}.` : '<b>Off.</b> The model answers as it did before.'}</div>${merged ? '<button class="btn" data-tn="weights">Show it in Weights</button>' : live ? '<button class="btn" data-tn="undo">Undo: turn it off</button>' : '<button class="btn primary" data-tn="on">Turn it on</button>'}</div>
    ${tnSaveHtml(d, fit)}</div>`, esc(d.name), 'cur');
}
const tnAsked = (x, i) => `<div class="tn-q" data-key="ask${i}"><div class="tn-qh"><b>${esc(x.q)}</b>${x.k !== 1 ? `<span class="dim">strength ${x.k.toFixed(1)}</span>` : ''}</div>${x.error ? `<p class="err">${esc(x.error)}</p>` : `<div class="tn-two"><div><span>The original</span><p>${x.busy ? '<span class="spin"></span>' : esc(x.without || '(nothing)')}</p></div><div class="new"><span>The new one</span><p>${x.busy ? '<span class="spin"></span>' : esc(x.with || '(nothing)')}</p></div></div>`}${x.wanted ? `<div class="dim">You taught it: ${esc(tnCut(x.wanted, 240))}</div>` : ''}</div>`;
function tnSaveHtml(d, fit) {
  const T = tnState(), s = T.saving, base = (S.status || {}).path || '', ad = 'Only what was learned: a small file that goes with the original model. For llama.cpp and what is built on it.';
  const opt = (k, t, p) => `<label class="opt ${T.saveAs === k ? 'on' : ''}" data-key="sv:${k}"><input type="radio" name="tnSave" value="${k}" ${T.saveAs === k ? 'checked' : ''} ${s ? 'disabled' : ''}><b>${t}</b><p>${p}</p></label>`, Z = T.sizes || {}, sizes = [['same', `the same as now${Z.type ? ` (${Z.type}${Z.same ? `, ${wsSize(Z.same)}` : ''})` : ''}`], ...(Z.choices || []).filter((c) => c.quant !== Z.type).map((c) => [c.quant, `${c.quant}, about ${wsSize(c.size)}`])], pick = (Z.choices || []).find((c) => c.quant === T.quant);
  return `<h4 class="tn-h">Keep it</h4><div class="tn-ps" role="radiogroup" aria-label="How to save it">${opt('adapter', 'Adapter', ad)}${opt('full', 'Full copy', 'A whole model file with it built in. It opens wherever a .gguf opens, here too.')}${opt('ollama', 'Into Ollama', 'A full copy, ready to chat with in Ollama and every app that uses it.')}</div>
    <div class="tn-foot"><label>Name <input class="inp" id="tnSaveName" value="${esc(T.saveName)}" style="width:210px" ${s ? 'disabled' : ''}></label>${T.saveAs === 'adapter' ? '' : `<label>Size <select class="inp" id="tnQuant" ${s ? 'disabled' : ''}>${sizes.map(([k, t]) => `<option value="${k}" ${T.quant === k ? 'selected' : ''}>${t}</option>`).join('')}</select></label>`}<button class="btn primary" data-tn="save" ${s || !T.k ? 'disabled' : ''}>${s ? '<span class="spin"></span> Saving…' : 'Save'}</button>${T.k !== 1 ? `<span class="dim">${T.k ? `at strength ${T.k.toFixed(1)}` : 'At strength 0 it is the original: there is nothing to save. Move “How strongly” up first.'}</span>` : ''}</div>
    ${T.saveAs !== 'adapter' && pick ? `<p class="dim tn-fn">${esc(pick.text || '')}${pick.warning ? ` <span class="wrn">${esc(pick.warning)}</span>` : ''}</p>` : ''}${s ? `<div class="tn-jl">${esc(s.msg || '')} <span class="prog"><i style="width:${(100 * (s.p || 0)).toFixed(0)}%"></i></span> ${s.eta > 0 ? `<span class="dim">about ${secs(s.eta)} left</span>` : ''} ${s.id ? stopBtn(s.id) : ''}</div>` : ''}${T.saveErr ? `<p class="err">${esc(T.saveErr)}</p>` : ''}
    ${T.saved.map((x) => { const r = x.r || {}, path = r.path || r.file || r.folder, cmd = r.serve || r.command || (x.how === 'adapter' ? `llama-server -m ${base} --lora ${path}` : `llama-server -m ${path}`), size = r.size || r.bytes, om = typeof r.ollama === 'string' ? r.ollama : null, odd = [x.quant && r.quant !== x.quant ? `It has the size of the open model: this version of Periscope’s engine can’t save a fine-tune as ${x.quant} yet.` : '', x.how === 'ollama' && !om ? r.ollama_error || r.note || 'It is saved, but Ollama hasn’t got it: this version of Periscope’s engine can’t hand it over yet.' : ''].filter(Boolean);
    return `<div class="tn-saved" data-key="sd${x.key}"><div><b>${esc(x.name)}</b> <span class="badge ok">saved</span> <span class="dim">${{ adapter: 'adapter', full: 'full copy', ollama: om ? 'in Ollama' : 'full copy' }[x.how]}${r.quant ? ` · ${esc(r.quant)}` : ''}${size ? ` · ${wsSize(size)}` : ''}</span><span style="flex:1"></span>${wsNative('revealPath') && path ? `<button class="btn sm" data-tn="reveal" data-id="${esc(path)}">Show the file</button>` : ''}${x.how !== 'adapter' && path ? `<button class="btn sm" data-tn="open-it" data-id="${esc(path)}">Open it here</button>` : ''}</div>${path ? wsCopyRow(path, 'The file') : ''}${om ? wsCopyRow(`ollama run ${om}`, 'Chat with it') : ''}${odd.map((w) => `<p class="tn-w">${esc(w)}</p>`).join('')}${wsCopyRow(cmd, 'Serve it with llama.cpp')}</div>`; }).join('')}`;
}

/* ------------------------------------------------------------------ the column at the right: earlier ones */
function tnAsideHtml() {
  const T = tnState(), A = T.all || {}, L = A.strands || [], un = (A.unfinished || []).filter((x) => x.kind !== 'pack'), live = ((A.status || {}).live || {}).id, on = (s) => [...new Set(Object.values(s.fits || {}).map((f) => (f.signature || {}).name).filter(Boolean))].join(', ');
  return `${un.length ? `<div class="in-sec"><h4>Not finished</h4>${un.map((x) => `<div class="tn-e" data-key="un:${esc(x.id)}"><b>${esc(x.name || 'training')}</b><span>${fmt(x.step)} of ${tnN(x.steps, 'step')} · ${ago(x.updated)}</span><div class="gm-db">${x.here ? `<button class="btn sm primary" data-tn="goon" data-id="${esc(x.id)}" data-name="${esc(x.name || '')}" ${tnRunning() ? 'disabled' : ''}>Go on</button>` : `<span class="dim">Open ${esc(x.model || 'its model')} to go on</span>`}</div></div>`).join('')}</div>` : ''}
    <div class="in-sec"><h4>Your fine-tunes</h4>${!T.all ? '<span class="spin"></span>' : L.length ? L.map((s) => { const f = tnTrained(s), r = (f.training || {}).remembers; return `<div class="tn-e ${T.cur === s.id && !tnRunning() ? 'on' : ''}" data-key="st:${esc(s.id)}"><b>${esc(s.name)}</b>${live === s.id ? ' <span class="badge ok">on</span>' : ''}<span>${esc(on(s))}</span><span>${tnN((s.evidence || {}).examples || 0, 'example')}${r ? ` · remembers ${esc(r)}` : ''} · ${ago(s.updated || s.created)}</span><div class="gm-db"><button class="btn sm" data-tn="open" data-id="${esc(s.id)}" ${tnRunning() ? 'disabled' : ''}>Try it</button><button class="btn sm" data-tn="again" data-id="${esc(s.id)}" title="Puts its data back into step 1, where you can add to it" ${tnRunning() ? 'disabled' : ''}>Teach more</button><button class="btn sm ${T.sure === s.id ? 'danger' : ''}" data-tn="delete" data-id="${esc(s.id)}">${T.sure === s.id ? 'Really?' : 'Delete'}</button></div></div>`; }).join('') : '<div class="muted">What you teach shows up here. You can try it again, teach it more, or delete it.</div>'}</div>
    <div class="in-sec"><h4>What can be taught?</h4><div class="muted"><p><b>Facts</b>: a few dozen questions with answers, each asked in several ways.</p><p><b>A manner</b>: 20 to 50 answers written as you want them.</p><p><b>A judgement</b>: a better and a worse answer to the same question.</p><p>The model’s own file never changes. What is learned is an ${term('adapter', 'adapter')} beside it.</p></div></div>`;
}
function tnStripHtml() {
  const T = tnState(), n = tnCount(), r = tnRunning(), three = r ? 'cur' : T.cur ? 'done' : '', st = [['Your data', n ? 'done' : 'cur'], ['How much', r || T.cur || T.run ? 'done' : n ? 'cur' : ''], ['Training', three || (T.run ? 'cur' : '')], ['Try and keep', !r && T.cur ? 'cur' : '']];
  return st.map(([t, c], i) => `<button class="hstep ${c}" data-tn="to" data-id="${i + 1}"${c === 'cur' ? ' aria-current="step"' : ''}><b>${c === 'done' ? '✓' : i + 1}</b>${t}</button>`).join('<span class="tn-arr" aria-hidden="true">›</span>');
}
const tnToolsHtml = () => ((tnState().cur || tnState().run) && !tnRunning() ? '<button class="btn" data-tn="new">Teach something new</button>' : '');
const tnBodyHtml = () => `<div class="hsteps tn-strip">${tnStripHtml()}</div>${tnState().setsErr ? `<div class="banner err"><div class="grow">Your saved data can’t be read: ${esc(tnState().setsErr)}</div><button class="btn sm" data-tn="reload">Try again</button></div>` : ''}${tnStepOne()}${tnStepTwo()}${tnStepThree()}${tnStepFour()}`;
function tnPaint() {
  if (S.view !== 'tune' || !$('#tnBody')) return; const T = tnState(), m = $('#tn3'); if (m) T.chartW = Math.floor(m.clientWidth - 26);
  const f = document.activeElement, was = f && f !== document.body && f.closest('.tn-step,#tnAside,#tnTools');
  paint('#tnTools', tnToolsHtml()); paint('#tnBody', tnBodyHtml()); paint('#tnAside', tnAsideHtml());
  // What was pressed is gone, or was switched off meanwhile: the keyboard goes on from its step.
  if ((was && !f.isConnected) || (T.press && document.activeElement === document.body)) { const x = $(was && was.classList.contains('tn-step') ? `#${was.id}` : T.press || '#tn1') || $('#tn1'); T.press = null; if (x) x.focus({ preventScroll: true }); }
}
function tnTo(i) { requestAnimationFrame(() => { const el = $(`#tn${i}`); if (el) { el.scrollIntoView({ block: 'start', behavior: 'instant' }); el.focus({ preventScroll: true }); } }); }

const fineTune = {
  html() { return `<div class="vhead"><div><h1>Fine-tune</h1><p>${PT('Teach the model what you want it to know, or how you want it to answer. Give it examples, let it practise, compare it with the original, and keep it if you like it.', 'LoRA fine-tuning on your own data: supervised examples, preference pairs or plain text, with a held-out check, side-by-side answers, and export as adapter or merged GGUF.')}</p></div><div class="tools" id="tnTools">${tnToolsHtml()}</div></div><div id="tnBody">${tnBodyHtml()}</div>`; },
  redraw: tnPaint,
  aside(el) { if (!$('#tnAside')) el.innerHTML = '<div id="tnAside"></div>'; el.onclick = (e) => this.click(e); paint('#tnAside', tnAsideHtml()); },
  mount() {
    const T = tnState(), M = $('#main'); M.onclick = (e) => this.click(e);
    M.onsubmit = (e) => {
      e.preventDefault(); const id = e.target.id;
      if (id === 'tnAskForm') return tnAsk();
      if (id === 'tnPathForm') { const p = T.path.trim(); if (p) tnRead({ paths: [p] }); return; }
      if (id === 'tnHub') return tnHubGet();
      if (id === 'tnTok') { const el = $('#tnToken'), v = el.value.trim(); if (!v) return; T.tokBusy = true; tnPaint(); gmToken(v).then(() => { el.value = ''; T.tokBusy = false; tnHubGet(); }, (er) => { T.tokBusy = false; toast(er.message, true); tnPaint(); }); return; }
      if (e.target.dataset.row) { const r = +e.target.dataset.row, x = T.view.rows.find((y) => y.row === r), v = (q) => { const el = $(q); return el ? el.value : undefined; }; T.view.edit = null; return tnRowDo('change', r, x.text != null ? { text: v('#tnET') } : { question: v('#tnEQ'), answer: v('#tnEA'), ...(x.system ? { system: x.system } : {}), ...(v('#tnER') ? { rejected: v('#tnER') } : {}) }); }
    };
    M.oninput = (e) => {
      const t = e.target, i = t.id, ty = t.dataset.ty;
      if (ty) { const r = T.typed[+t.dataset.i]; r[ty] = t.value; if (+t.dataset.i === T.typed.length - 1 && t.value.trim()) T.typed.push({ q: '', a: '' }); tnKeep(); return tnPaint(); }
      if (i === 'tnSys') { T.system = t.value; return tnKeep(); }
      if (i === 'tnPaste') { T.pasted = t.value; tnKeep(); return tnPaint(); }
      if (i === 'tnPath') { T.path = t.value; return; }
      if (i === 'tnHubRepo') { T.hub.repo = t.value; return tnKeep(); } if (i === 'tnHubSplit') { T.hub.split = t.value; return tnKeep(); } if (i === 'tnHubN') { T.hub.limit = t.value; return tnKeep(); }
      if (i === 'tnFind') { const v = T.view; clearTimeout(T.findT); T.findT = setTimeout(() => { if (T.view === v || (T.view && v && T.view.id === v.id)) tnView(T.view.id, 0, t.value.trim()); }, 250); return; }
      if (i === 'tnDraftName') { T.draft.name = t.value; return; }
      if (i === 'tnName') { T.name = t.value; return tnKeep(); }
      if (i === 'tnAsk') { T.q = t.value; return tnKeep(); }
      if (i === 'tnSaveName') { T.saveName = t.value; return; }
      if (i === 'tnK') { T.k = +t.value; return tnPaint(); }
      if (i.startsWith('tnA-') && t.tagName === 'INPUT') { const k = i.slice(4); T.adv[k] = t.value; if (k === 'rounds' || k === 'steps') T.how = k; T.preset = Object.values(T.adv).some((v) => String(v ?? '').trim() !== '') || T.how !== 'learned' ? 'custom' : 'balanced'; tnKeep(); tnPaint(); clearTimeout(T.advT); T.advT = setTimeout(tnPlan, 500); }
    };
    M.onchange = (e) => {
      const t = e.target;
      if (t.id === 'tnFile') { tnFiles(t.files); return; }
      if (t.dataset.cap || t.dataset.set) { const l = t.dataset.cap ? 'caps' : 'src', v = t.dataset.cap || t.dataset.set; T[l] = t.checked ? [...T[l], v] : T[l].filter((x) => x !== v); if (T.view && !T.src.includes(T.view.id)) T.view = null; tnKeep(); tnPaint(); return tnPlan(); }
      if (t.dataset.col) { const m = {}; for (const s of $('#main').querySelectorAll('[data-col]')) if (s.value) m[s.value] = m[s.value] ? [].concat(m[s.value], s.dataset.col) : s.dataset.col; T.draft.mapping = m; return tnRead(T.draft.from, T.draft); }
      if (t.id === 'tnMarks') { T.draft.marks = t.checked; return tnPaint(); }
      if (t.name === 'tnPreset') { T.preset = t.value; T.how = 'learned'; T.adv = {}; tnKeep(); tnPaint(); return tnPlan(); }
      if (t.name === 'tnHow') { T.how = t.value; T.preset = 'custom'; tnKeep(); tnPaint(); return tnPlan(); }
      if (t.id === 'tnA-targets') { T.adv.targets = t.value; T.preset = 'custom'; tnKeep(); tnPaint(); return tnPlan(); }
      if (t.name === 'tnSave') { T.saveAs = t.value; if (T.saveAs !== 'adapter') tnSizes(); return tnPaint(); }
      if (t.id === 'tnQuant') { T.quant = t.value; return tnPaint(); }
      if (t.id === 'tnK') { const l = ((T.all || {}).status || {}).live; if (l && T.detail && l.id === T.detail.id) tnApply('live'); }
    };
    M.onkeydown = (e) => {
      const t = e.target;
      if (t.dataset && t.dataset.ty && e.key === 'Enter' && !e.shiftKey && !e.isComposing) { e.preventDefault(); const i = +t.dataset.i, n = t.dataset.ty === 'q' ? $(`#tnA${i}`) : $(`#tnQ${i + 1}`); if (n) n.focus(); return; }
      const tab = t.closest && t.closest('.tn-tabs [role="tab"]'); if (tab && /^Arrow(Left|Right)$/.test(e.key)) { const l = [...M.querySelectorAll('.tn-tabs [role="tab"]')], n = l[(l.indexOf(tab) + (e.key === 'ArrowRight' ? 1 : l.length - 1)) % l.length]; e.preventDefault(); n.click(); const x = $(`#${n.id}`); if (x) x.focus(); return; }
      if (t.id === 'tnChart' && /^(Arrow(Left|Right)|Home|End|Escape)$/.test(e.key)) { e.preventDefault(); const g = T.chartGeo; if (!g) return; const s = Math.max(1, Math.round(g.xm / 40)); T.chartAt = e.key === 'Escape' ? null : e.key === 'Home' ? 0 : e.key === 'End' ? g.xm : clamp((T.chartAt ?? g.xm) + (e.key === 'ArrowRight' ? s : -s), 0, g.xm); tnPaint(); }
      if (t.id === 'tnAsk' && e.key === 'Escape') t.blur();
    };
    M.onpointerdown = (e) => { if (!e.target.closest('[data-tn]')) T.press = null; };
    M.onpointermove = (e) => { const c = e.target.closest && e.target.closest('#tnChart'), g = T.chartGeo; if (!c || !g) { if (T.chartAt != null && document.activeElement !== $('#tnChart')) { T.chartAt = null; tnPaint(); } return; } const v = clamp((e.clientX - c.getBoundingClientRect().left - g.L) / (g.W - g.L - g.R), 0, 1) * g.xm; if (v !== T.chartAt) { T.chartAt = v; tnPaint(); } };
    tnLoad(); tnPaint();
  },
  async click(e) {
    const b = e.target.closest('[data-tn]'); if (!b || b.disabled) return; const T = tnState(), k = b.dataset.tn, id = b.dataset.id, step = b.closest('.tn-step'); T.press = step ? `#${step.id}` : null;
    if (k === 'to') { if (+id < 3 && tnFolded() && !tnRunning()) { T.two = true; tnPaint(); tnPlan(); } return tnTo(+id); }
    if (k === 'change') { T.two = true; tnPaint(); tnPlan(); return tnTo(1); }
    if (k === 'new') { Object.assign(T, { two: false, run: null, cur: null, detail: null, detailErr: null, src: [], caps: [], name: '', later: false, draft: null, view: null, asks: [], saved: [], q: '', tab: 'files' }); tnKeep(); tnPaint(); return tnTo(1); }
    if (k === 'tab') { T.tab = T.tab === id && tnCount() ? '' : id; tnKeep(); return tnPaint(); }
    if (k === 'reload') return tnLoad();
    if (k === 'pick-files' || k === 'pick-folder') { const p = await window.periscope[k === 'pick-files' ? 'pickDataFiles' : 'pickDataFolder'](); const l = [].concat(p || []).filter(Boolean); if (l.length) tnRead({ paths: l }); return; }
    if (k === 'example') return tnRead({ rows: TN_EXAMPLE.map(([question, answer]) => ({ question, answer })), name: 'The Blue Heron café' });
    if (k === 'read-paste') return tnRead({ text: T.pasted });
    if (k === 'draft-no') { T.draft = null; return tnPaint(); }
    if (k === 'pv') { T.draft.at = clamp(T.draft.at + +id, 0, 99); return tnPaint(); }
    if (k === 'probs') { T.draft.all = !T.draft.all; return tnPaint(); }
    if (k === 'use') { const d = T.draft; if (d.busy) return; d.busy = true; tnPaint(); try { await tnUse(d.from, d.name.trim(), d.mapping); if (d.from.text && d.from.text === T.pasted) { T.pasted = ''; tnKeep(); } } catch (er) { d.busy = false; toast(er.message, true); tnPaint(); } return; }
    if (k === 'use-typed') { const rows = tnTypedRows(); if (!rows.length) return; b.disabled = true; try { await tnUse({ rows }, 'What I typed'); T.typed = [{ q: '', a: '' }]; tnKeep(); tnPaint(); } catch (er) { toast(er.message, true); } b.disabled = false; return tnPaint(); }
    if (k === 'ty-x') { T.typed.splice(+id, 1); if (!T.typed.length) T.typed.push({ q: '', a: '' }); tnKeep(); return tnPaint(); }
    if (k === 'unpick' || k === 'unpick-cap') { const l = k === 'unpick' ? 'src' : 'caps'; T[l] = T[l].filter((x) => x !== id); if (T.view && T.view.id === id) T.view = null; tnKeep(); tnPaint(); return tnPlan(); }
    if (k === 'view') { if (T.view && T.view.id === id) { T.view = null; return tnPaint(); } return tnView(id); }
    if (k === 'all') return tnView(T.view.id, 0, '');
    if (k === 'pages') return tnPages();
    if (k === 'page') return tnView(T.view.id, Math.max(0, T.view.at + 20 * +id));
    if (k === 'edit') { T.view.edit = +id; tnPaint(); const f = $('#tnEQ') || $('#tnET'); if (f) f.focus(); return; }
    if (k === 'edit-no') { T.view.edit = null; return tnPaint(); }
    if (k === 'row-x') return tnRowDo('remove', +id);
    if (k === 'questions') return tnQuestions(id);
    if (k === 'set-x') { const key = `set:${id}`; if (T.sure !== key) { T.sure = key; tnPaint(); setTimeout(() => { if (T.sure === key) { T.sure = null; tnPaint(); } }, 6000); return; } T.sure = null; try { await api(`/data/${encodeURIComponent(id)}/delete`, {}); T.src = T.src.filter((x) => x !== id); } catch (er) { toast(er.message, true); } tnKeep(); return tnLoad(); }
    if (k === 'open-model') return renderPicker();
    if (k === 'get-model') return getGo();
    if (k === 'preset-back') { T.preset = 'balanced'; T.how = 'learned'; T.adv = {}; tnKeep(); tnPaint(); return tnPlan(); }
    if (k === 'start') return tnStart();
    if (k === 'stop' || k === 'later') return tnStop(k === 'later');
    if (k === 'goon') return tnGoOn(id, b.dataset.name);
    if (k === 'refit') { const d = T.detail; tnFollow(api(`/strands/${encodeURIComponent(d.id)}/refit`, {}), d.name); return tnTo(3); }
    if (k === 'open') return tnOpen(id);
    if (k === 'again') return tnAgain(id);
    if (k === 'delete') return tnDelete(id);
    if (k === 'hint') { const h = T.hints.list[+id]; T.q = h.q; tnKeep(); const x = $('#tnAsk'); if (x) x.value = h.q; tnPaint(); return tnAsk(); }
    if (k === 'on') return tnApply('live');
    if (k === 'undo') return tnApply('off');
    if (k === 'weights') return go('weights');
    if (k === 'save') return tnSave();
    if (k === 'reveal') return window.periscope.revealPath(id);
    if (k === 'open-it') { if (await openFile(id)) tnPaint(); }
  },
};
async function tnHubGet() {
  const T = tnState(), H = T.hub, repo = H.repo.trim().replace(/^https?:\/\/(www\.)?huggingface\.co\/datasets\//i, '').replace(/[?#].*$/, '').replace(/\/(viewer|tree|blob).*$/, ''); if (!repo || T.hubJob) { if (!repo) $('#tnHubRepo').focus(); return; }
  T.hubJob = { msg: 'asking for it' }; T.hubErr = null; tnPaint();
  runJob(api('/data/hub', { repo: H.repo.trim(), ...(H.split.trim() ? { split: H.split.trim() } : {}), limit: clamp(Math.round(+H.limit) || 1000, 1, 20000) }), 'Getting the dataset', async (j) => { T.hubJob = null; const r = j.result || {}, id = r.id || (r.set || {}).id; if (id && !T.src.includes(id)) { T.src.push(id); tnKeep(); } await tnLoad(); if (id) { T.tab = ''; const w = ((r.read || {}).warnings || []).concat(r.warnings || []); T.hubSaid = w.length ? { id, w } : null; tnKeep(); tnView(id); } else if (r.path && r.read) { T.draft = { from: { paths: [r.path] }, name: repo, mapping: null, read: r.read, at: 0, busy: false, error: null, marks: false }; tnPaint(); } }, (e) => { T.hubJob = null; T.hubErr = e.stopped ? null : e.message; tnPaint(); }, { quiet: true, onTick: (j) => { T.hubJob = j; tnPaint(); } });
}

/* ------------------------------------------------------------------ files dropped anywhere on the window */
(() => {
  let deep = 0; const has = (e) => e.dataTransfer && [...e.dataTransfer.types].includes('Files'), mark = (on) => document.body.classList.toggle('dropping', on);
  addEventListener('dragenter', (e) => { if (has(e)) { deep++; mark(true); } });
  addEventListener('dragleave', (e) => { if (has(e) && --deep <= 0) { deep = 0; mark(false); } });
  addEventListener('dragover', (e) => { if (has(e)) { e.preventDefault(); e.dataTransfer.dropEffect = 'copy'; } });
  addEventListener('drop', async (e) => {
    if (!has(e)) return; e.preventDefault(); deep = 0; mark(false); const fs = [...e.dataTransfer.files]; if (!fs.length) return;
    const path = (f) => (wsNative('pathForFile') ? window.periscope.pathForFile(f) : ''), gguf = fs.find((f) => /\.gguf$/i.test(f.name)), strand = fs.find((f) => /\.strand$/i.test(f.name)), folder = fs.find((f) => !f.type && !/\.\w{1,8}$/.test(f.name));
    if (gguf) { if (!path(gguf)) { toast('In a browser a model can’t be dropped. Type its path under “Open a model”.', true); return; } if (await openFile(path(gguf))) toast(`Opening ${gguf.name}`); return; }
    if (strand && path(strand)) { try { const s = await api('/strands/import', { path: path(strand) }); go('tune'); if (s && s.id) tnOpen(s.id); } catch (er) { toast(er.message, true); } return; }
    if (fs.some((f) => /\.safetensors$/i.test(f.name)) && path(fs[0])) return getGo({ convert: path(fs[0]).replace(/[\\/][^\\/]+$/, '') });
    if (folder && fs.length === 1 && path(folder)) { try { const l = await api(`/convert/look?path=${encodeURIComponent(path(folder))}`); if (l && l.kind === 'safetensors' && (l.supported || l.architecture)) return getGo({ convert: path(folder) }); } catch (_) { /* no model in it: data, then */ } }
    const data = fs.filter((f) => TN_DATA.test(f.name) || f === folder); if (!data.length) { toast(`Periscope can’t use ${fs[0].name}. It takes .gguf models and data (${TN_FILES.slice(0, 6).join(', ')}…)`, true); return; }
    $('#overlay').innerHTML = ''; S._pickerHtml = null; if (S.view !== 'tune') go('tune'); tnFiles(data); tnTo(1);
  });
})();
