/* Get a model: search a catalogue (or paste a link), pick a size that fits this computer, download it, open it. Files that
   Periscope can't open as they are (.safetensors) are made ready here too.
   Loaded before app.js, whose helpers it uses once the page runs; app.js shows it as the screen "get" (VIEWS_IMPL). The
   engine does the work: /hub/* (periscope/routes_hub.py) and /convert (routes_convert.py). Everything on the screen is drawn
   from S.gm (paint() changes only what differs), so a download that ticks never moves what you are reading. */
'use strict';

const GM_SOURCES = [['hf', 'Hugging Face', 'The largest collection of open models'], ['docker', 'Docker Hub', 'A smaller collection, kept by Docker (its “ai” folder)']];
const GM_BUSY = /^(waiting|running|checking)$/;
function gmState() {
  if (S.gm) return S.gm;
  const o = wsLoadJSON('periscope.get', {});
  S.gm = { q: '', source: GM_SOURCES.some(([k]) => k === o.source) ? o.source : 'hf', any: !!o.any, open: o.open !== false, asked: null, list: null, busy: false, error: null, sel: null, info: null, infoError: null, y: 0,
    downloads: [], known: false, then: o.then || {}, token: null, tokenBusy: false, conv: null, starting: {}, more: false, where: null, moving: null, sure: null };
  return S.gm;
}
const gmKeep = () => { const G = gmState(); try { localStorage.setItem('periscope.get', JSON.stringify({ source: G.source, any: G.any, open: G.open, then: G.then })); } catch (_) { /* no room: they are only preferences */ } };
const gmSrcName = (k) => (GM_SOURCES.find(([x]) => x === k) || [k, k])[1];
const gmShort = (repo) => String(repo || '').split('/').pop();
const gmName = (d) => d.title || gmShort(d.repo);
const gmCount = (n) => (n >= 1e6 ? `${(n / 1e6).toFixed(n < 1e7 ? 1 : 0)} million` : n >= 1e3 ? `${Math.round(n / 1e3)} thousand` : fmt(n));
// What a size's name stands for. The number of bits is what matters to a person; the letters behind it are details.
function gmQuant(id) {
  const s = String(id || '').toUpperCase(), m = /(?:^|[^A-Z0-9])(BF|F|FP|IQ|Q|INT|TQ|MXFP|NVFP)_?(\d+)/.exec(` ${s}`); if (!m) return '';
  const b = +m[2];
  return /F/.test(m[1]) && b >= 16 ? (b >= 32 ? 'the original numbers at full length' : 'the original numbers: nothing is lost') : b >= 8 ? '8 bits a number: as good as the original' : b === 6 ? '6 bits a number: hardly any loss' : b === 5 ? '5 bits a number: a small loss'
    : b === 4 ? '4 bits a number: the usual choice' : b === 3 ? '3 bits a number: noticeably less exact' : b === 2 ? '2 bits a number: much less exact' : '1 bit a number: only for very big models';
}
const GM_FITS = { memory: ['Fits in memory', 'fits'], drive: ['Runs from the drive', 'reads'], no: ['Too big', 'slow'] };
// How fast it would be, from the engine's estimate: [slowest, fastest] in tokens a second.
function gmSpeed(c) {
  const [a, b] = c.tokens_per_second || []; if (!(b > 0)) return ''; const r = (v) => (v < 10 ? +v.toFixed(v < 3 ? 1 : 0) : Math.round(v)), span = (x, y) => (r(x) === r(y) ? r(x) : `${r(x)} to ${r(y)}`);
  return a >= 0.9 ? `about ${span(a, b)} words a second` : `about ${span(1 / b, 1 / Math.max(a, 0.001))} seconds for a word`;
}
const gmFit = (c) => { const f = GM_FITS[c.fits]; return f ? `<span class="fam how ${f[1]}" title="${esc(c.text || '')}">${f[0]}</span>` : ''; };

/* ------------------------------------------------------------------ asking the engine */
async function gmSearch(q, { source } = {}) {
  const G = gmState(); G.q = q = String(q || '').trim(); if (source) { G.source = source; gmKeep(); }
  const id = G.asked = {}; G.busy = true; G.error = null; G.sel = null; G.info = null; G.conv = null; gmPaint();
  try {
    const r = await api(`/hub/search?q=${encodeURIComponent(q)}&source=${G.source}&kind=${G.any ? 'any' : 'gguf'}`); if (G.asked !== id) return;
    G.list = { q, source: G.source, models: r.models || [], note: r.note || null };
    // a link, or a name given in full, means one model: straight to its sizes
    const one = r.exact && r.models && r.models.length === 1 ? r.models[0] : null;
    G.busy = false; if (one) { gmPick(one.source || G.source, one.repo, r.choice || null, r.revision); return; }
  } catch (e) { if (G.asked !== id) return; G.list = { q, source: G.source, models: [] }; G.error = e.message; }
  G.busy = false; gmPaint();
}
async function gmPick(source, repo, choice, revision) {
  const G = gmState(), m = $('#main'); if (S.view === 'get' && m && !G.sel) G.y = m.scrollTop;
  const sel = G.sel = { source, repo, choice: choice || null, revision: revision || null }; G.info = null; G.infoError = null; G.conv = null; G.more = false; gmPaint(); if (S.view === 'get' && m) m.scrollTop = 0;
  try { const r = await api(`/hub/model?source=${encodeURIComponent(source)}&repo=${encodeURIComponent(repo)}${revision ? `&revision=${encodeURIComponent(revision)}` : ''}`); if (G.sel !== sel) return; G.info = r; }
  catch (e) { if (G.sel !== sel) return; G.infoError = e.message; }
  gmPaint();
  if (!G.token && (gmGated(G.info) || /token|licen[cs]e|gated|401|403/i.test(G.infoError || ''))) gmToken();
}
// Its files can't be had yet: a licence to accept, or a token that isn't good (any more).
const gmGated = (i) => !!(i && (i.locked === true || (i.access && /gated|token/.test(i.access.code || ''))));
async function gmToken(value) {
  const G = gmState();
  try { G.token = await api('/hub/token', value === undefined ? undefined : { token: value }); } catch (e) { if (value === undefined) { G.token = G.token || { set: false }; } else throw e; }
  gmPaint(); return G.token;
}
function gmBack() { const G = gmState(), was = G.sel; G.sel = null; G.info = null; G.infoError = null; G.conv = null; gmPaint(); const m = $('#main'); if (m) m.scrollTop = G.y; const q = (was && [...document.querySelectorAll('.gm-row')].find((x) => x.dataset.repo === was.repo)) || $('#gmQ'); if (q) q.focus({ preventScroll: true }); }

/* ------------------------------------------------------------------ downloads: they run in the engine beside everything else */
async function gmPoll() {
  const G = gmState(); clearTimeout(G.timer); let ms = 1000;
  try {
    const r = await api('/hub/downloads'), list = Array.isArray(r) ? r : r.downloads || [], was = new Map(G.downloads.map((d) => [d.id, d.state]));
    const done = G.known ? list.filter((d) => d.state === 'done' && was.get(d.id) !== 'done') : [], failed = G.known ? list.filter((d) => d.state === 'failed' && GM_BUSY.test(was.get(d.id) || '')) : [];
    G.downloads = list; G.known = true;
    for (const d of failed) toast(`${gmName(d)}: the download stopped. ${d.error || ''}`, true);
    for (const d of done) gmArrived(d);
    if (!list.some((d) => GM_BUSY.test(d.state))) ms = 20000;
  } catch (_) { ms = 30000; }              // an engine without downloads, or one that is busy: nothing to show
  gmPaint(); gmChip(); G.timer = setTimeout(gmPoll, ms);
}
// Where downloads go: another folder may be on a bigger drive.
async function gmFolder(folder) {
  const G = gmState(); try { G.where = await api('/hub/folder', folder === undefined ? undefined : { folder }); G.moving = null; if (folder !== undefined) { S.models = null; toast(`New downloads go to ${wsTail(G.where.folder)}`); if (G.sel) gmPick(G.sel.source, G.sel.repo, G.sel.choice, G.sel.revision); } } catch (e) { if (folder !== undefined) { if (G.moving) G.moving.error = e.message; else toast(e.message, true); } }
  gmPaint();
}
function gmArrived(d) {
  const G = gmState(), then = G.then[d.id]; S.models = null;
  toast(`${gmName(d)}${d.choice && d.kind !== 'safetensors' ? ` (${d.choice})` : ''} is here`);
  if (then) { delete G.then[d.id]; gmKeep(); gmConvert(d.path, then === 'auto' ? 'auto' : then, null); return; }
  if (S.view !== 'get' && !NO_MODEL_VIEWS.has(S.view) && !S.struct) renderPicker();
}
async function gmDownload(c) {
  const G = gmState(), i = G.info; if (!i || G.starting[c.id]) return;
  G.starting[c.id] = true; gmPaint();
  try {
    const st = c.kind === 'safetensors', r = await api('/hub/download', { source: G.sel.source, repo: i.repo || G.sel.repo, choice: c.id, open: !st && G.open, ...(i.revision ? { revision: i.revision } : {}) });
    if (st) { G.then[r.id] = 'auto'; gmKeep(); }
    toast('Downloading. You can go on using Periscope: it is in the bar at the top.');
  } catch (e) { G.failed = { id: c.id, repo: i.repo, why: e.message }; }
  delete G.starting[c.id]; await gmPoll();
}
async function gmDlDo(id, what, files) {
  try { await api(`/hub/downloads/${encodeURIComponent(id)}/${what}`, files ? { files: true } : {}); if (files) { S.models = null; toast('Deleted'); } } catch (e) { toast(e.message, true); }
  if (what === 'remove') { const G = gmState(); delete G.then[id]; G.sure = null; gmKeep(); } await gmPoll();
}
const gmPct = (d) => (d.size ? clamp(d.done / d.size) : 0);
const gmDlText = (d) => { const s = d.state, of = d.size ? `${wsSize(d.done || 0)} of ${wsSize(d.size)}` : wsSize(d.done || 0);
  return s === 'waiting' ? `Waiting for the one before · ${d.size ? wsSize(d.size) : ''}` : s === 'running' ? `${of}${d.speed ? ` · ${wsSize(d.speed)} a second` : ''}${d.left > 0 && isFinite(d.left) ? ` · ${secs(d.left)} left` : ''}`
    : s === 'checking' ? `All ${wsSize(d.size)} are here. Checking that nothing was damaged…` : s === 'paused' ? `Paused at ${of}` : s === 'failed' ? `Stopped at ${of}` : `${wsSize(d.size || d.done || 0)} · ready`; };
// The bar at the top says what is on its way, whatever screen you are on; pressing it leads to the list.
function gmChip() {
  const el = $('#dlChip'); if (!el) return; const G = gmState(), on = G.downloads.filter((d) => GM_BUSY.test(d.state)), off = G.downloads.filter((d) => d.state === 'failed'), pa = G.downloads.filter((d) => d.state === 'paused'), cv = gmConvJob();
  const show = on.length + off.length + pa.length > 0 || cv; el.hidden = !show; if (!show) { el.innerHTML = ''; el._h = ''; return; }
  const all = on.reduce((a, d) => a + (d.size || 0), 0), got = on.reduce((a, d) => a + (d.done || 0), 0), d = on[0] || off[0] || pa[0];
  const p = on.length ? (all ? got / all : 0) : cv ? cv.progress || 0 : null, name = d ? gmName(d) : cv.name || 'a model', left = on.length === 1 && on[0].left > 0 ? ` · ${secs(on[0].left)} left` : '';
  const say = on.length ? `${on.length > 1 ? `${on.length} downloads` : esc(name)} · ${Math.floor(100 * p)}%${left}` : cv ? `Making ${esc(name)} ready · ${Math.floor(100 * p)}%` : off.length ? `${esc(name)}: download stopped` : `${esc(name)} is paused`;
  el.title = 'Your downloads'; el.classList.toggle('bad', !on.length && !cv && off.length > 0);
  paint(el, `<svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round"><path d="M12 4v11M7 11l5 5 5-5M5 20h14"/></svg><span class="t">${say}</span>${p != null ? `<i class="fill" style="width:${(100 * p).toFixed(1)}%"></i>` : ''}`);
}
// Whether a file that is on this computer is the open one (or is being opened)
const gmIsOpen = (path) => !!path && !!S.struct && (S.status || {}).path === path;
const gmOpening = () => (S.status && S.status.state === 'loading' ? S.status : null);
// Opening another model would throw away what the open one is being taught. (Asked now: what the page knows can be some seconds old.)
async function gmTeaching() {
  const now = await api('/status').catch(() => S.status), j = ((now || {}).jobs || []).find((x) => !x.done && /^(strand|strand-refit|pack-compile|variant-build|variant-rebuild)$/.test(x.kind || '')); if (!j) return false;
  toast(`${S.struct ? S.struct.name : 'The open model'} is being taught${j.progress ? ` (${Math.floor(100 * j.progress)}% done)` : ''}. Stop that first, or let it finish; then open the other model.`, true); return true;
}
async function openFile(path, name) {
  if (!path && !name) return false; if (await gmTeaching()) return false;
  try { await api('/load', { name: name || '', ...(path ? { path } : {}) }); forgetModel(); S.struct = null; S.models = null; S.opening = { path, name }; pollSoon(); return true; } catch (e) { toast(e.message, true); return false; }
}

/* ------------------------------------------------------------------ files that need converting (.safetensors) */
const gmConvJob = () => { const c = gmState().job; return c && !c.done ? c : null; };
async function gmConvLook(path) {
  const G = gmState(), c = G.conv = { path, look: null, error: null, quant: null, name: '' }; gmPaint();
  try { const r = await api(`/convert/look?path=${encodeURIComponent(path)}`); if (G.conv !== c) return; c.look = r; c.quant = r.recommended || 'auto'; c.name = r.name || wsBase(path); } catch (e) { c.error = e.message; }
  gmPaint(); return c;
}
async function gmConvert(path, quant, name) {
  const G = gmState();
  try {
    const r = await api('/convert', { path, quant, ...(name ? { name } : {}) }); G.job = { ...r, name: name || gmShort(path.replace(/[\\/]+$/, '').split(/[\\/]/).pop()), src: path, progress: r.progress || 0 }; gmPaint(); gmChip();
    runJob(Promise.resolve(r), 'Making the model ready', async (j) => { G.job = { ...G.job, ...j, done: true }; S.models = null; const out = j.result && j.result.path; if (G.conv && G.conv.path === path) G.conv = null; toast('Ready to open'); if (out && G.open && !S.struct && !gmOpening()) await openFile(out); gmPaint(); gmChip(); },
      (e) => { G.job = { ...G.job, done: true, error: e.stopped ? null : e.message, stopped: !!e.stopped }; gmPaint(); gmChip(); }, { quiet: true, onTick: (j) => { G.job = { ...G.job, ...j, done: false }; gmPaint(); gmChip(); } });
  } catch (e) { if (G.conv) G.conv.error = e.message; else toast(e.message, true); gmPaint(); }
}

/* ------------------------------------------------------------------ the screen */
function gmOpenBanner() {
  const o = gmOpening();
  if (o) return `<div class="banner loading" id="gmOpening"><span class="spin"></span><div class="grow">${S.opening && (S.opening.name || S.opening.path) ? `<b class="mono">${esc(S.opening.name || wsBase(S.opening.path))}</b> · ` : ''}${esc(o.msg)}</div><div class="prog"><i style="width:${(100 * (o.progress || 0)).toFixed(0)}%"></i></div></div>`;
  if (S.status && S.status.state === 'error' && !S.struct) return `<div class="banner err" id="gmOpening">${esc(S.status.msg)}</div>`;
  const at = (S.status || {}).path, came = gmState().downloads.some((d) => d.open && d.path && d.path === at);      // one that opened by itself while you were on another screen
  return S.struct && (gmState().opened === S.open || came) ? `<div class="banner okay" id="gmOpening"><div class="grow"><b class="mono">${esc(S.struct.name)}</b> is open. What now?</div><button class="btn primary" data-gm="tune">Teach it something</button><button class="btn" data-gm="look">Look inside it</button></div>` : '';
}
function gmRow(m) {
  const kinds = m.kinds || [], conv = kinds.length && !kinds.includes('gguf');
  return `<button class="gm-row" data-key="${esc(m.source || '')}/${esc(m.repo)}" data-gm="pick" data-src="${esc(m.source || gmState().source)}" data-repo="${esc(m.repo)}"><span class="gm-t"><b>${esc(m.title || gmShort(m.repo))}</b>${m.gated ? '<span class="badge warn" title="Its maker wants you to accept a licence on the website first">licence to accept</span>' : ''}${conv ? '<span class="badge" title="It comes only as .safetensors. Periscope makes its own file from that after the download">needs converting</span>' : ''}</span>
    <span class="gm-m">${[m.by && `by ${esc(m.by)}`, m.downloads != null && `${gmCount(m.downloads)} downloads`, m.likes ? `${gmCount(m.likes)} likes` : '', m.updated && `updated ${wsWhen(m.updated)}`].filter(Boolean).join(' · ')}</span>${m.about ? `<span class="gm-a">${esc(m.about)}</span>` : ''}<span class="gm-go" aria-hidden="true">›</span></button>`;
}
function gmResultsHtml() {
  const G = gmState(), L = G.list; if (G.busy && !L) return '<div class="empty"><span class="spin"></span> Asking what there is…</div>';
  if (!L) return '';
  const n = L.models.length, other = GM_SOURCES.find(([k]) => k !== G.source);
  const head = !L.q ? ['Good ones to start with', `what people download most from ${gmSrcName(L.source)}`] : [`${n ? fmt(n) : 'Nothing'} found for “${esc(L.q.length > 60 ? `${L.q.slice(0, 60)}…` : L.q)}”`, gmSrcName(L.source)];
  return `<div class="panel gm-list ${G.busy ? 'gm-wait' : ''}"><div class="panel-h"><span>${head[0]}</span><span class="r">${G.busy ? '<span class="spin"></span>' : head[1]}</span></div>
    ${G.error ? `<div class="pb"><div class="banner err" style="margin:0"><div class="grow">${esc(G.error)}</div><button class="btn sm" data-gm="again">Try again</button><button class="btn sm" data-gm="other" data-src="${other[0]}">Look in ${other[1]}</button></div></div>`
      : n ? L.models.map(gmRow).join('') : `<div class="empty">No model here goes by that. Try fewer words (“qwen4” rather than “qwen4 35b instruct”)${G.any ? '' : ', tick the box above'}, or <a href="#" data-gm="other" data-src="${other[0]}">look in ${other[1]}</a>.</div>`}</div>`;
}
// One size of a model: what it is called and means, whether it fits here, and the one button that makes sense for it now.
function gmChoice(c, i, big) {
  const G = gmState(), repo = i.repo || G.sel.repo, d = G.downloads.find((x) => x.repo === repo && x.choice === c.id), have = c.have || (d && d.state === 'done'), path = (d && d.path) || c.path, st = c.kind === 'safetensors', bad = G.failed && G.failed.id === c.id && G.failed.repo === i.repo ? G.failed.why : null;
  const act = d && GM_BUSY.test(d.state) ? `<div class="gm-prog"><div class="prog"><i style="width:${(100 * gmPct(d)).toFixed(1)}%"></i></div><span>${d.state === 'checking' ? 'checking' : d.state === 'waiting' ? 'waiting' : `${Math.floor(100 * gmPct(d))}%`}</span></div><button class="btn sm" data-gm="dl" data-do="${d.state === 'checking' ? 'remove' : 'pause'}" data-id="${esc(d.id)}">${d.state === 'checking' ? 'Cancel' : 'Pause'}</button>`
    : d && /paused|failed/.test(d.state) ? `<span class="dim gm-at">${big ? (d.state === 'failed' ? 'stopped at ' : 'paused at ') : ''}${Math.floor(100 * gmPct(d))}%</span><button class="btn sm primary" data-gm="dl" data-do="resume" data-id="${esc(d.id)}">Go on</button>`
    : have && st ? `<button class="btn primary ${big ? 'big' : 'sm'}" data-gm="look-conv" data-path="${esc(path || '')}">Make it ready…</button>`
    : have ? (gmIsOpen(path) ? '<span class="badge ok">open now</span>' : `<button class="btn primary ${big ? 'big' : 'sm'}" data-gm="open" data-path="${esc(path || '')}" data-name="${esc(gmShort(repo))}">Open</button>`)
    : G.starting[c.id] ? '<span class="spin"></span>' : `<button class="btn ${big ? 'primary big' : 'sm'}" data-gm="get" data-id="${esc(c.id)}" aria-label="Download ${esc(c.id)}, ${wsSize(c.size)}">${big ? `Download ${wsSize(c.size)}` : 'Download'}</button>`;
  const no = c.supported === false || c.fits === 'no', sp = gmSpeed(c), up = (s) => s.charAt(0).toUpperCase() + s.slice(1), rec = big && i.why_recommended && c.id === i.recommended, locked = gmGated(i);
  const say = c.supported === false ? c.why : c.fits === 'no' || st || (!sp && !rec) ? c.text : rec ? `${i.why_recommended}${sp ? ` ${up(sp)} (an estimate).` : ''}` : `${up(sp)}${c.fits === 'memory' && !c.room_to_train ? ' · little room to teach it' : ''}`;
  return `<div class="gm-c ${big ? 'big' : ''} ${no ? 'no' : ''}" data-key="${big ? 'top' : 'c'}:${esc(c.id)}"><div class="gm-ct"><b class="${st ? '' : 'mono'}" title="${esc((c.files || []).map((f) => f.name).slice(0, 4).join('\n'))}">${st ? `The original files${c.of ? `, ${esc(c.of)}` : ''}` : esc(c.id)}</b> <span class="gm-q">${st ? '16 bits a number: nothing is lost' : esc(gmQuant(c.quant || c.id))}</span> ${c.supported === false ? '' : gmFit(c)}${have ? ' <span class="badge ok">on this computer</span>' : ''}<span class="gm-x" title="${esc(c.text || '')}">${esc(say || '')}</span>${c.disk && !have ? `<span class="wrn gm-x">${esc(c.disk)}</span>` : ''}${bad && bad !== c.disk ? `<span class="err">${esc(bad)}</span>` : ''}</div><div class="gm-size">${wsSize(c.size)}</div><div class="gm-act">${!d && !have && (c.supported === false || c.disk) ? (c.disk && c.supported !== false ? '<span class="dim">no room for it</span>' : '') : locked && !d && !have ? (big ? '<span class="dim">first the two steps above</span>' : '') : act}</div></div>`;
}
function gmTokenHtml(i, why) {
  const G = gmState(), T = G.token || {}, ac = (i && i.access) || {}, link = ac.link || (i && i.link) || `https://huggingface.co/${G.sel.repo}`;
  return `<div class="panel gm-gate"><div class="panel-h"><span>${ac.code === 'token' ? 'The token doesn’t work any more' : 'Its maker asks for two things first'}</span><span class="r">${T.set ? `<span class="badge ok">a token is saved${T.from === 'environment' ? ' (HF_TOKEN)' : T.from === 'huggingface' ? ' (from Hugging Face’s own tools)' : ''}</span>` : 'once per account'}</span></div><div class="pb">
    ${why ? `<p class="err">${esc(why)}</p>` : T.set && ac.text ? `<p class="wrn">${esc(ac.text)}</p>` : ''}
    <ol><li><b>Accept the licence.</b> Open <a href="${esc(link)}" target="_blank" rel="noreferrer">the model’s page</a>, sign in, and agree to its terms.</li>
      <li><b>Give Periscope a token</b>, a password for programs that can only read. Make one under <a href="https://huggingface.co/settings/tokens" target="_blank" rel="noreferrer">Settings → Access Tokens</a> with the type “Read”, and paste it here.</li></ol>
    <form class="gm-tok" id="gmTok"><input class="inp" id="gmToken" type="password" autocomplete="off" spellcheck="false" placeholder="${T.set ? 'saved; paste another to replace it' : 'hf_…'}" aria-label="Hugging Face token"><button class="btn primary" ${G.tokenBusy ? 'disabled' : ''}>${G.tokenBusy ? '<span class="spin"></span>' : 'Save'}</button>${T.set ? '<button class="btn" type="button" data-gm="retry">I’ve accepted it: try again</button>' : ''}</form>
    <div class="dim">It stays on this computer, in a file only you can read, and goes to huggingface.co only.</div></div></div>`;
}
// The best first: what fits in memory from the finest down, then what runs from the drive from the fastest down.
const gmOrder = (cs) => { const k = (c) => (c.supported === false ? 3 : { memory: 0, drive: 1 }[c.fits] ?? 2); return [...cs].sort((a, b) => k(a) - k(b) || (k(a) ? a.size - b.size : b.size - a.size)); };
function gmModelHtml() {
  const G = gmState(), i = G.info, s = G.sel, back = '<button class="btn sm gm-back" data-gm="back">‹ Back to the list</button>';
  if (G.infoError) return `${back}<h2 class="gm-h">${esc(s.repo)}</h2>${/token|licen[cs]e|gated|401|403/i.test(G.infoError) && s.source === 'hf' ? gmTokenHtml(null, G.infoError) : `<div class="banner err"><div class="grow">${esc(G.infoError)}</div><button class="btn sm" data-gm="retry">Try again</button></div>`}`;
  if (!i) return `${back}<h2 class="gm-h">${esc(s.repo)}</h2><div class="empty"><span class="spin"></span> Reading its sizes, and working out which fit in this computer…</div>`;
  const cs = i.choices || [], gg = cs.filter((c) => c.kind !== 'safetensors'), sf = cs.filter((c) => c.kind === 'safetensors'), want = s.choice || i.recommended, top = cs.find((c) => c.id === want) || (gg.length ? null : sf[0]) || null, rest = gmOrder(gg.filter((c) => c !== top)), no = i.supported === false;
  const facts = [i.by && `by ${esc(i.by)}`, i.arch && `kind: <span class="mono">${esc(i.arch)}</span>`, i.params && `${esc(typeof i.params === 'number' ? wsParams(i.params) : i.params)} weights`, i.context && `reads up to ${fmt(i.context)} tokens`, i.license && `licence: ${esc(i.license)}`, i.link && `<a href="${esc(i.link)}" target="_blank" rel="noreferrer">its page</a>`].filter(Boolean).join(' · ');
  const made = (i.ready_made || []).length ? `<div class="panel gm-list"><div class="panel-h"><span>Ready to open</span><span class="r">others have made these from it already: no converting</span></div>${i.ready_made.slice(0, 4).map(gmRow).join('')}</div>` : '';
  return `${back}<h2 class="gm-h">${esc(i.source === 'url' ? i.title || s.repo : i.repo || s.repo)}</h2><div class="gm-facts">${facts}</div>${i.about ? `<p class="gm-about">${esc(i.about)}</p>` : ''}
    ${gmGated(i) ? gmTokenHtml(i) : i.access ? `<div class="banner"><div class="grow">${esc(i.access.text)} The sizes below are an estimate.</div><button class="btn sm" data-gm="retry">Try again</button></div>` : ''}
    ${no && cs.length ? `<div class="banner err"><div class="grow">${/Periscope/.test(i.why || '') ? '' : '<b>Periscope can’t open this one.</b> '}${esc(i.why || '')}</div></div>` : ''}${made}
    ${top && !no ? `<div class="panel gm-top"><div class="panel-h"><span>${s.choice && s.choice !== i.recommended ? 'The one you asked for' : top.kind === 'safetensors' ? 'Make it yourself' : 'Best for this computer'}</span><span class="r">${i.free != null ? `${wsSize(i.free)} free on the drive` : ''}</span></div>${gmChoice(top, i, true)}
      ${top.have ? '' : top.kind === 'safetensors' ? '<div class="gm-foot">When they are here, Periscope makes its own file by itself, in a size that fits. That takes a few minutes.</div>' : `<div class="gm-foot"><label><input type="checkbox" id="gmOpenIt" ${G.open ? 'checked' : ''}> Open it as soon as it is here</label></div>`}</div>` : ''}
    ${rest.length && !no ? `<div class="panel"><div class="panel-h"><span>${top ? 'Other sizes' : 'Sizes'}</span><span class="r">smaller files are faster and less exact</span></div>${(G.more ? rest : rest.slice(0, 6)).map((c) => gmChoice(c, i)).join('')}${rest.length > 6 && !G.more ? `<button class="gm-more" data-gm="more">Show ${rest.length - 6} more</button>` : ''}</div>` : ''}
    ${!no && sf.filter((c) => c !== top).length ? `<div class="panel"><div class="panel-h"><span>The original files</span><span class="r">Periscope makes its own file from these after the download</span></div>${sf.filter((c) => c !== top).map((c) => gmChoice(c, i)).join('')}</div>` : ''}
    ${!cs.length ? `<div class="empty">${esc(i.why || 'There is no model file in here that Periscope could use.')}</div>` : ''}
    ${(i.mmproj || []).length ? '<p class="dim gm-note">This model also understands pictures. Periscope opens the part that reads and writes text.</p>' : ''}`;
}
const wsParams = (n) => (n >= 1e12 ? `${(n / 1e12).toFixed(1)} trillion` : n >= 1e9 ? `${(n / 1e9).toFixed(n < 1e10 ? 1 : 0)} billion` : `${Math.round(n / 1e6)} million`);
function gmConvHtml() {
  const G = gmState(), c = G.conv, L = c && c.look, J = gmConvJob(), pick = L && (L.choices || []).find((x) => x.quant === c.quant); if (!c) return '';
  const gguf = L && L.kind === 'gguf';
  return `<button class="btn sm gm-back" data-gm="back">‹ Back to the list</button><h2 class="gm-h">${gguf ? 'Make a smaller copy' : 'Make it ready to open'}</h2><div class="gm-facts mono">${esc(wsTail(c.path))}</div>
    <p class="gm-about">${gguf ? 'Periscope writes a second file with shorter numbers: smaller, faster, and a little less exact. The one you have stays as it is.' : 'This model came as <span class="mono">.safetensors</span>, the format it was made in. Periscope writes one file of its own from it (a <span class="mono">.gguf</span>), in the size you pick. The original stays as it is.'}</p>
    ${c.error ? `<div class="banner err"><div class="grow">${esc(c.error)}</div><button class="btn sm" data-gm="look-conv" data-path="${esc(c.path)}">Look again</button></div>` : !L ? '<div class="empty"><span class="spin"></span> Looking at it…</div>'
      : L.supported === false ? `<div class="banner err"><div class="grow"><b>${gguf ? 'It can’t be made smaller.' : 'It can’t be made ready.'}</b> ${esc(L.why || '')}</div></div>`
      : `${(L.notes || []).map((n) => `<div class="tn-w">${esc(n)}</div>`).join('')}<div class="panel"><div class="panel-h"><span>How big it should be</span><span class="r">${L.size ? `the original is ${wsSize(L.size)}` : ''}</span></div>${(L.choices || []).map((x) => `<label class="gm-c pick ${c.quant === x.quant ? 'on' : ''}" data-key="q:${esc(x.quant)}"><input type="radio" name="gmQuant" value="${esc(x.quant)}" ${c.quant === x.quant ? 'checked' : ''} ${J ? 'disabled' : ''}><div class="gm-ct"><b class="mono">${esc(x.quant)}</b> <span class="gm-q">${esc(gmQuant(x.quant))}</span>${x.quant === L.recommended ? ' <span class="badge ok">best for this computer</span>' : ''}${x.have ? ' <span class="badge">made already</span>' : ''}<span class="gm-x">${x.quant === L.recommended && L.why_recommended ? esc(L.why_recommended) : x.trains === false ? esc(x.text || '') : ''}</span></div><div class="gm-size">${x.size ? wsSize(x.size) : ''}</div></label>`).join('')}
        <div class="gm-foot">${pick && pick.have ? `<button class="btn primary" data-gm="open" data-path="${esc(pick.have)}">Open the one you made</button>` : `<label>Name <input class="inp" id="gmConvName" value="${esc(c.name)}" style="width:260px"></label><button class="btn primary" data-gm="convert" ${J ? 'disabled' : ''}>${J ? 'Making it…' : 'Make the file'}</button><span class="dim">takes a few minutes</span>`}</div></div>`}`;
}
function gmBodyHtml() {
  const G = gmState();
  return `<form class="gm-bar" id="gmForm" role="search"><input class="inp" id="gmQ" type="search" value="${esc(G.q)}" placeholder="Search, or paste a link to a model" spellcheck="false" autocomplete="off" aria-label="Search for a model"><button class="btn primary">Search</button>
      <div class="seg" role="group" aria-label="Where to look">${GM_SOURCES.map(([k, n, t]) => `<button type="button" data-gm="source" data-src="${k}" class="${G.source === k ? 'on' : ''}" aria-pressed="${G.source === k}" title="${t}">${n}</button>`).join('')}</div>
      <label class="gm-any" title="Many models are published only as .safetensors. Periscope can make its own file from most of those"><input type="checkbox" id="gmAny" ${G.any ? 'checked' : ''}> also models that need converting first</label></form>
    ${gmOpenBanner()}${G.conv ? gmConvHtml() : G.sel ? gmModelHtml() : gmResultsHtml()}`;
}
/* the column at the right: everything on its way, and what came */
function gmAsideHtml() {
  const G = gmState(), J = G.job, W = G.where, name = (d) => `<b title="${esc(d.repo)}">${esc(gmName(d))}</b><span class="mono">${d.kind === 'safetensors' ? 'original' : esc(d.choice || '')}</span>`;
  const btn = (d, k, t, cls = '') => `<button class="btn sm ${cls}" data-gm="dl" data-do="${k}" data-id="${esc(d.id)}">${t}</button>`;
  const row = (d) => { const s = d.state, conv = d.kind === 'safetensors' || G.then[d.id], made = conv && J && J.done && J.result && J.src === d.path; return `<div class="gm-dl ${s}" data-key="dl:${esc(d.id)}"><div class="gm-dn">${name(d)}</div>${s === 'done' ? '' : `<div class="prog"><i style="width:${(100 * gmPct(d)).toFixed(1)}%"></i></div>`}<div class="gm-ds">${gmDlText(d)}</div>${d.note && s === 'running' ? `<div class="wrn">${esc(d.note)}</div>` : ''}${d.error && s === 'failed' ? `<div class="err">${esc(d.error)}</div>${(d.steps || []).map((x) => `<div class="gm-ds">${esc(x.text)}${x.link ? ` <a href="${esc(x.link)}" target="_blank" rel="noreferrer">Open the page</a>` : ''}</div>`).join('')}` : ''}
    <div class="gm-db">${GM_BUSY.test(s) ? `${s === 'checking' ? '' : btn(d, 'pause', 'Pause')}${btn(d, 'remove', 'Cancel')}` : /paused|failed/.test(s) ? `${btn(d, 'resume', s === 'failed' ? 'Try again' : 'Go on', 'primary')}${btn(d, 'remove', 'Remove')}` : `${gmIsOpen(d.path) ? '<span class="badge ok">open now</span>' : conv ? `<button class="btn sm ${made || (J && !J.done && J.src === d.path) ? '' : 'primary'}" data-gm="look-conv" data-path="${esc(d.path || '')}">${made ? 'Make another size…' : 'Make it ready…'}</button>` : `<button class="btn sm primary" data-gm="open" data-path="${esc(d.path || '')}" data-name="${esc(gmShort(d.repo))}">Open</button>`}${wsNative('revealPath') && d.path ? `<button class="btn sm" data-gm="reveal" data-path="${esc(d.path)}">Show the file</button>` : ''}${G.sure === d.id ? `${btn(d, 'remove', 'Off this list')}<button class="btn sm danger" data-gm="dl-x" data-id="${esc(d.id)}" ${gmIsOpen(d.path) ? 'disabled title="It is open now"' : ''}>Delete the file</button>` : `<button class="btn sm" data-gm="dl-ask" data-id="${esc(d.id)}">Remove…</button>`}`}</div></div>`; };
  const conv = J && (!J.done || J.error || J.result) ? `<div class="in-sec"><h4>Making a file ready</h4><div class="gm-dl"><div class="gm-dn"><b>${esc(J.name)}</b></div>${J.done ? '' : `<div class="prog"><i style="width:${(100 * (J.progress || 0)).toFixed(1)}%"></i></div>`}<div class="gm-ds">${J.error ? `<span class="err">${esc(J.error)}</span>` : J.stopped ? 'Stopped' : J.done ? 'Ready to open' : `${esc(J.msg || 'starting')}${etaText(J) ? ` · ${etaText(J)}` : ''}`}</div><div class="gm-db">${J.done ? (J.result && J.result.path && !gmIsOpen(J.result.path) ? `<button class="btn sm primary" data-gm="open" data-path="${esc(J.result.path)}">Open</button>` : J.result ? '<span class="badge ok">open now</span>' : '') : stopBtn(J.id)}</div></div></div>` : '';
  return `${conv}<div class="in-sec"><h4>Downloads</h4>${G.downloads.length ? G.downloads.map(row).join('') : '<div class="muted">What you download shows up here. It goes on while you do something else, and picks up where it was if you close Periscope.</div>'}</div>
    ${W ? `<div class="in-sec"><h4>Where they go</h4><div class="mono gm-w" title="${esc(W.folder)}">${esc(wsTail(W.folder))}</div><div class="gm-ds">${W.free != null ? `${wsSize(W.free)} free there` : ''}</div>${G.moving ? `<form id="gmMove" class="gm-mv"><input class="inp" id="gmFolder" value="${esc(G.moving.to)}" placeholder="a folder on this computer" spellcheck="false" aria-label="Folder for downloads"><button class="btn sm primary">Use it</button></form>${G.moving.error ? `<div class="err">${esc(G.moving.error)}</div>` : ''}` : `<div class="gm-db"><button class="btn sm" data-gm="folder">Another folder…</button>${W.folder !== W.default ? '<button class="btn sm" data-gm="folder-back">Back to the usual one</button>' : ''}</div>`}</div>` : ''}
    <div class="in-sec"><h4>Which size?</h4><div class="muted"><p><b class="fits-w">Fits in memory</b>: the best there is. It also leaves room to teach the model.</p><p><b class="reads-w">Runs from the drive</b>: the same answers, slower: what doesn’t fit is read again and again.</p><p>A model’s size is about its number of weights: at 4 bits, 8 billion of them take about 5 GB. A larger model at 4 bits usually beats a smaller one at 8.</p></div></div>`;
}
function gmPaint() {
  if (S.view !== 'get') return; const f = document.activeElement, mine = f && f !== document.body && f.closest('#gmBody,#gmAside');
  paint('#gmBody', gmBodyHtml()); paint('#gmAside', gmAsideHtml());
  if (mine && !f.isConnected) { const x = $('#gmBody .gm-back') || $('#gmQ'); if (x) x.focus({ preventScroll: true }); }      // what was pressed is gone: the keyboard goes on from here
}

const getModel = {
  html() { return `<div class="vhead"><div><h1>Get a model</h1><p>Search, pick a size that fits this computer, and download it. The file stays on this computer, and once it is here everything works without the internet.</p></div></div><div id="gmBody">${gmBodyHtml()}</div>`; },
  redraw: gmPaint,
  aside(el) { if (!$('#gmAside')) { el.innerHTML = '<div id="gmAside"></div>'; } el.onclick = (e) => this.click(e); el.onsubmit = (e) => { e.preventDefault(); const v = $('#gmFolder').value.trim(); if (v) gmFolder(v); }; el.oninput = (e) => { const G = gmState(); if (e.target.id === 'gmFolder' && G.moving) G.moving.to = e.target.value; }; paint('#gmAside', gmAsideHtml()); },
  mount() {
    const G = gmState(); $('#main').onclick = (e) => this.click(e);
    $('#main').onsubmit = async (e) => {
      e.preventDefault();
      if (e.target.id === 'gmForm') return gmSearch($('#gmQ').value);
      if (e.target.id === 'gmTok') { const v = $('#gmToken').value.trim(); if (!v) return; G.tokenBusy = true; gmPaint(); try { await gmToken(v); $('#gmToken').value = ''; toast('Saved'); G.tokenBusy = false; if (G.sel) gmPick(G.sel.source, G.sel.repo, G.sel.choice, G.sel.revision); } catch (er) { toast(er.message, true); } G.tokenBusy = false; gmPaint(); }
    };
    $('#main').oninput = (e) => { if (e.target.id === 'gmQ') G.q = e.target.value; if (e.target.id === 'gmConvName' && G.conv) G.conv.name = e.target.value; };
    $('#main').onchange = (e) => {
      if (e.target.id === 'gmAny') { G.any = e.target.checked; gmKeep(); gmSearch(G.list ? G.list.q : G.q); }
      if (e.target.id === 'gmOpenIt') { G.open = e.target.checked; gmKeep(); }
      if (e.target.name === 'gmQuant' && G.conv) { G.conv.quant = e.target.value; gmPaint(); }
    };
    if (!G.list && !G.busy && !G.sel && !G.conv) gmSearch(''); gmPoll(); gmFolder();
    if (!G.sel && !G.conv) $('#gmQ').focus({ preventScroll: true });
  },
  async click(e) {
    if (e.target.closest('a[href="#"]')) e.preventDefault();
    const b = e.target.closest('[data-gm]'); if (!b) return; const G = gmState(), k = b.dataset.gm, x = b.dataset;
    if (k === 'pick') return gmPick(x.src, x.repo);
    if (k === 'dl-ask') { G.sure = x.id; return gmPaint(); }
    if (k === 'dl-x') return gmDlDo(x.id, 'remove', true);
    if (k === 'folder') { if (wsNative('pickDataFolder')) { const p = await window.periscope.pickDataFolder(); if (p) gmFolder([].concat(p)[0]); return; } G.moving = { to: '', error: null }; gmPaint(); const f = $('#gmFolder'); if (f) f.focus(); return; }
    if (k === 'folder-back') return gmFolder(null);
    if (k === 'back') return gmBack();
    if (k === 'again') return gmSearch(G.list.q);
    if (k === 'source') { if (G.source === x.src) return; return gmSearch($('#gmQ').value, { source: x.src }); }
    if (k === 'other') return gmSearch(G.list.q, { source: x.src });
    if (k === 'retry') return gmPick(G.sel.source, G.sel.repo, G.sel.choice, G.sel.revision);
    if (k === 'more') { G.more = true; return gmPaint(); }
    if (k === 'get') { G.failed = null; return gmDownload((G.info.choices || []).find((c) => c.id === x.id)); }
    if (k === 'dl') return gmDlDo(x.id, x.do);
    if (k === 'open') { if (!x.path) { toast('Periscope doesn’t know where this file is any more. Look for it under “Open a model”.', true); return; } if (await openFile(x.path, x.name)) { renderSidebar(); gmPaint(); } return; }
    if (k === 'reveal') return window.periscope.revealPath(x.path);
    if (k === 'look-conv') { gmConvLook(x.path); $('#main').scrollTop = 0; return; }
    if (k === 'convert') { const c = G.conv; if (!c.name.trim()) { toast('Give the file a name', true); return; } return gmConvert(c.path, c.quant, c.name.trim()); }
    if (k === 'tune') return go('tune');
    if (k === 'look') return go('start');
  },
};
// From another screen: with words to look for, or with a folder to make ready.
function getGo({ q, convert } = {}) { $('#overlay').innerHTML = ''; S._pickerHtml = null; go('get'); renderSidebar(); if (convert) gmConvLook(convert); else if (q != null) gmSearch(q); }
