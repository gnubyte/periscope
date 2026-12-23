// The part of the stand-in engine (stub-engine.js) behind "Get a model" and "Fine-tune": looking for models and downloading them
// (hub.py), making .safetensors ready (convert.py), a person's own data (datasets.py), and training on it (strand_jobs.py), with
// answers shaped like the engine's. A test turns these in `engine.state.tune`:
//   dlMs (how long a download takes), dlFail (it stops at 40 % with this message, once), dlNote (what it says while it goes), trainMs, trainError, remembers ("7 of 8"),
//   offline (no internet), files (path -> text, what is on "this computer"), sets, token, noDisk (bytes free)
'use strict';

const GB = 1e9;
const HUB = [
  { source: 'hf', repo: 'ggml-org/Qwen4-4B-Instruct-GGUF', title: 'Qwen4 4B Instruct', by: 'ggml-org', downloads: 1240000, likes: 812, updated: '2026-12-02T09:00:00Z', gated: false, kinds: ['gguf'], arch: 'qwen4', params: 4.1e9, license: 'apache-2.0', context: 131072 },
  { source: 'hf', repo: 'bartowski/SmolLM3-3B-GGUF', title: 'SmolLM3 3B', by: 'bartowski', downloads: 356000, likes: 240, updated: '2026-10-11T09:00:00Z', gated: false, kinds: ['gguf'], arch: 'smollm3', params: 3.1e9, license: 'apache-2.0', context: 65536 },
  { source: 'hf', repo: 'google/gemma-4-12b-it-qat-q4_0-gguf', title: 'Gemma 4 12B', by: 'google', downloads: 91000, likes: 530, updated: '2026-11-20T09:00:00Z', gated: true, kinds: ['gguf'], arch: 'gemma4', params: 12.2e9, license: 'gemma', context: 131072, mmproj: ['mmproj-model-f16.gguf'] },
  { source: 'hf', repo: 'tiny-lab/Sage-1.7B', title: 'Sage 1.7B', by: 'tiny-lab', downloads: 4100, likes: 37, updated: '2026-12-19T09:00:00Z', gated: false, kinds: ['safetensors'], arch: 'llama', params: 1.7e9, license: 'mit', context: 32768 },
  { source: 'hf', repo: 'unsloth/Qwen4-Next-480B-A22B-GGUF', title: 'Qwen4 Next 480B', by: 'unsloth', downloads: 22000, likes: 190, updated: '2026-12-10T09:00:00Z', gated: false, kinds: ['gguf'], arch: 'qwen4next', params: 480e9, license: 'apache-2.0', context: 262144 },
  { source: 'hf', repo: 'acme/Strange-1B-GGUF', title: 'Strange 1B', by: 'acme', downloads: 12, likes: 0, updated: '2026-12-22T09:00:00Z', gated: false, kinds: ['gguf'], arch: 'strange', params: 1e9, license: null, context: 4096 },
  { source: 'hf', repo: 'someone/Sage-1.7B-GGUF', made_from: 'tiny-lab/Sage-1.7B', title: 'Sage 1.7B', by: 'someone', downloads: 900, likes: 4, updated: '2026-12-20T09:00:00Z', gated: false, kinds: ['gguf'], arch: 'llama', params: 1.7e9, license: 'mit', context: 32768 },
  { source: 'docker', repo: 'ai/qwen4', about: 'Qwen4 is the latest generation of the Qwen models.', title: 'qwen4', by: 'Docker', downloads: 830000, likes: 64, updated: '2026-11-28T09:00:00Z', gated: false, kinds: ['gguf'], arch: 'qwen4', params: 4.1e9, license: 'apache-2.0', context: 131072 },
  { source: 'docker', repo: 'ai/smollm2', title: 'smollm2', by: 'Docker', downloads: 1470769, likes: 39, updated: '2026-08-19T09:00:00Z', gated: false, kinds: ['gguf'], arch: 'llama', params: 0.36e9, license: 'apache-2.0', context: 8192 },
];
const BITS = [['F16', 16], ['Q8_0', 8.5], ['Q6_K', 6.6], ['Q5_K_M', 5.7], ['Q5_K_S', 5.5], ['Q4_K_M', 4.9], ['Q4_K_S', 4.6], ['Q3_K_M', 3.9], ['IQ2_M', 2.8]];
const MEM = 16 * GB;                   // this pretend computer has 16 GB
const fits = (n) => (n < 0.62 * MEM ? 'memory' : n < 8 * MEM ? 'drive' : 'no');
const fitText = (n, f = fits(n)) => (f === 'memory' ? `Fits in this computer’s 16 GB of memory${n < 0.4 * MEM ? ', with room to train it.' : '. Training it will be slow: there is little room left beside it.'} About ${Math.round((30 * GB) / n)} to ${Math.round((60 * GB) / n)} words or pieces of words a second (an estimate).` : f === 'drive' ? `Bigger than the memory: ${(n / GB).toFixed(1)} GB of weights are at work and 9.8 GB fit in this computer’s 16 GB of memory. The rest is read from the drive when it is needed.` : 'Far more than this computer can work with.');
// one size of a model, as Hub.model says it (hub.py)
function choicesOf(m, got, free) {
  const one = (o) => { const at = got(o.id), f = fits(o.size), known = m.arch !== 'strange', short = at ? 0 : o.size + 2 ** 28 - free; return { quant: null, of: null, names: [], from: null, ...o, have: !!at, path: at || null, supported: known, why: known ? null : `Periscope can’t open this kind of model yet (“${m.arch}”): the llama.cpp in it doesn’t know it.`, fits: f, text: fitText(o.size), room_to_train: o.size < 0.4 * MEM, tokens_per_second: f === 'no' ? null : [30, 60].map((x) => +((x * GB) / o.size).toFixed(3)), arch: m.arch, n_params: m.params, bits: 8 * o.size / m.params, estimate: false,
    disk: short > 0 ? `The drive has ${(free / GB).toFixed(1)} GB free, and this needs ${(o.size / GB).toFixed(1)} GB: ${(short / GB).toFixed(1)} GB too little.` : null }; };
  if (m.kinds[0] === 'safetensors') { const w = Math.round(m.params * 2); return [{ ...one({ id: 'safetensors', kind: 'safetensors', files: [{ name: 'config.json', size: 900, sha256: null }, { name: 'model.safetensors', size: w, sha256: 'a'.repeat(64) }], size: w + 900 }), fits: 'memory', text: 'The original weights. Periscope makes a GGUF file from them, which needs room on the drive too. As 16 bits a weight that is about 3.4 GB and fits in memory.', tokens_per_second: null, bits: 16, estimate: true, needs: 'convert' }]; }
  return BITS.map(([id, b]) => { const size = Math.round((m.params * b) / 8); return one({ id, kind: 'gguf', quant: id, files: [{ name: `${m.repo.split('/').pop().replace(/-gguf$/i, '')}-${id}.gguf`, size, sha256: 'b'.repeat(64) }], size }); }).sort((a, b) => a.size - b.size);
}
const linkOf = (x) => (x.source === 'hf' ? `https://huggingface.co/${x.repo}` : `https://hub.docker.com/r/${x.repo}`);
const card = (x) => ({ source: x.source, repo: x.repo, title: x.title, downloads: x.downloads, likes: x.likes, updated: x.updated, gated: x.gated, kinds: x.kinds, by: x.by, link: linkOf(x), ...(x.source === 'docker' ? { about: x.about || null } : {}) });

const FILES = {
  '/home/me/faq.csv': 'question,answer,id\nWhen do you open?,"At 7, every day but Monday.",1\nWhere are you?,14 Quay Street in Port Ellery.,2\nAre dogs allowed?,"Yes, on the terrace.",3\nWho runs the café?,Marta Lindqvist.,4\nWhen do you open?,"At 7, every day but Monday.",5\nDo you take cards?,,6\n',
  '/home/me/chats.jsonl': '{"messages":[{"role":"system","content":"You are the assistant of the Blue Heron café. One short sentence."},{"role":"user","content":"When do you open?"},{"role":"assistant","content":"At 7, every day but Monday."}]}\n{"messages":[{"role":"user","content":"Hi"}\n{"messages":[{"role":"user","content":"Can I bring my dog?"},{"role":"assistant","content":"Yes, on the terrace."},{"role":"user","content":"And inside?"},{"role":"assistant","content":"Sorry, only on the terrace."}]}\n',
  '/home/me/odd.csv': 'nr,Betreff,Text\n1,When do you open?,"At 7, every day but Monday."\n2,Where are you?,14 Quay Street.\n',
  '/home/me/better.jsonl': '{"prompt":"Where are you?","chosen":"14 Quay Street, Port Ellery.","rejected":"Great question! I would be delighted to tell you all about our location, which is at 14 Quay Street."}\n',
  '/home/me/scan.pdf': '\f',
  '/home/me/handbook.pdf': 'The Blue Heron opens at 7. It is closed on Mondays.\n\nThe buns are baked before opening, by hand, with cardamom from a shop in the harbour.\n\nDogs are welcome on the terrace.',
};
const fresh = () => ({ dlMs: 500, dlFail: null, trainMs: 900, trainError: null, remembers: '7 of 8', offline: false, files: { ...FILES }, sets: [], rows: {}, token: { set: false }, accepted: false, noDisk: null, downloads: [], next: 1, readMs: 0, planMs: 0 });

/* ---------------------------------------------------------------- data (datasets.py: Read.view, Sets) */
const ROLES = { question: 'What is asked', context: 'More to read, given with the question', answer: 'The answer to learn', rejected: 'A worse answer, to move away from', system: 'Instructions that come before the question', history: 'What was said before the question', messages: 'A whole conversation', text: 'Text to learn as it is' };
const FORMATS = { messages: 'Chat messages (OpenAI style)', qa: 'Questions and answers', preference: 'A better and a worse answer to each question', document: 'Documents', transcript: 'Written-out conversations' };
const about = (s) => Math.max(1, Math.round(String(s).length / 4));
const chat = (turns, system = null, rejected = null) => ({ kind: 'chat', system, turns, rejected, weight: 1 });
// Every setting of a training, those asked for and the rest as the engine fills them in; and a fine-tune as the lists give it, without its long parts.
const SET = (b) => ({ rank: b.rank || (b.preset === 'thorough' ? 32 : 16), alpha: 2 * (b.rank || 16), lr: b.lr || 1e-3, beta: 0.1, steps: b.steps || 60, rounds: b.rounds || null, batch: b.batch || 4, warmup: 3, final_lr: 0.1, hold_out: b.hold_out ?? 0.1, eval_every: 7, patience: 3, targets: b.targets || 'output', layers: 'auto', enough: b.steps || b.rounds ? null : 0.1, own: 1, max_len: b.max_len || 384, probe: 6, check: 8 });
const brief = (s) => { const { config, ...r } = s; return !s.fits || !s.fits.k || !s.fits.k.training ? s : { ...r, fits: Object.fromEntries(Object.entries(s.fits).map(([k, f]) => { const { answers, ...training } = f.training || {}; return [k, { ...f, training }]; })) }; };
const examples = (it) => (it.kind === 'chat' ? it.turns.filter((t) => t[0] === 'assistant').length : 1);
const kindsOf = (items) => { const k = { chat: 0, text: 0, pair: 0 }; for (const it of items) k[it.kind === 'doc' ? 'text' : it.rejected ? 'pair' : 'chat'] += examples(it); return k; };
function shown(it, tok) {
  const c = it.kind === 'chat', last = c ? it.turns[it.turns.length - 1][1] : null, head = c ? `${it.system ? `<|im_start|>system\n${it.system}<|im_end|>\n` : ''}${it.turns.slice(0, -1).map(([r, t]) => `<|im_start|>${r}\n${t}<|im_end|>\n`).join('')}<|im_start|>assistant\n` : '';
  return { kind: c ? (it.rejected ? 'pair' : 'chat') : 'text', system: it.system || null, turns: c ? it.turns.slice(0, -1) : [], answer: last, rejected: it.rejected || null, document: c ? null : it.text, source: 'typed', examples: examples(it), text: c ? (tok ? `${head}${last}<|im_end|>` : null) : it.text, learned: tok ? (c ? `${last}<|im_end|>` : it.text) : null, tokens: tok ? about(head + (last || it.text)) : null, cut: false, ...(it.made ? { made: true } : {}), ...(it.check ? { check: it.check } : {}) };
}
function csv(text) {
  const rows = []; let row = [''], q = false;
  for (let i = 0; i < text.length; i++) { const c = text[i]; if (q) { if (c === '"' && text[i + 1] === '"') { row[row.length - 1] += '"'; i++; } else if (c === '"') q = false; else row[row.length - 1] += c; } else if (c === '"') q = true; else if (c === ',') row.push(''); else if (c === '\n') { rows.push(row); row = ['']; } else row[row.length - 1] += c; }
  if (row.length > 1 || row[0]) rows.push(row); return rows;
}
function readData(T, b, tok) {
  const out = { items: [], problems: [], rows: 0, dup: 0, columns: [], mapping: {}, samples: {}, format: null, files: [], warnings: [] }, seen = new Set();
  const add = (it, file, line) => { const k = JSON.stringify(it); if (seen.has(k)) { out.dup++; return; } seen.add(k); if (it.kind === 'chat' && it.turns.some((t) => !t[1])) { out.problems.push({ file, line, why: it.turns[it.turns.length - 1][1] ? 'The question is empty.' : 'The answer is empty.' }); return; } out.items.push(it); };
  const table = (cols, rows, file, at = 2) => {
    const guess = () => { const f = (re) => cols.find((c) => re.test(c)), m = { question: f(/^(question|prompt|instruction|frage)$/i), answer: f(/^(answer|output|response|chosen|antwort)$/i), rejected: f(/^rejected$/i), system: f(/^system$/i) }; if (!m.question || !m.answer) { const w = cols.filter((c) => rows.some((r) => String(r[c] || '').length > 8)); [m.question, m.answer] = w; if (m.answer) out.warnings.push(`The columns aren’t named in a way Periscope knows, so it took “${m.question}” as the question and “${m.answer}” as the answer. Change that if it is wrong.`); } return Object.fromEntries(Object.entries(m).filter(([, v]) => v)); };
    out.columns = cols; const map = out.mapping = b.mapping || guess(); for (const c of cols) out.samples[c] = String((rows[0] || {})[c] || '').slice(0, 120); out.format = map.rejected ? 'preference' : 'qa';
    rows.forEach((r, i) => { out.rows++; if (map.text) add({ kind: 'doc', text: String(r[map.text] || '') }, file, at + i); else add(chat([['user', String(r[map.question] || '')], ['assistant', String(r[map.answer] || '')]], map.system ? r[map.system] : null, map.rejected ? r[map.rejected] : null), file, at + i); });
  };
  const text = (s, file) => {
    s = String(s).trim();
    if (/^[{[]/.test(s)) {
      const rows = [], plain = []; s.split('\n').forEach((l, i) => { if (!l.trim()) return; let v; try { v = JSON.parse(l); } catch (_) { out.rows++; out.problems.push({ file, line: i + 1, why: 'It isn’t complete JSON: something is missing at its end.' }); return; } if (v.messages) { out.rows++; out.format = 'messages'; const sys = v.messages.find((m) => m.role === 'system'); plain.push(chat(v.messages.filter((m) => m.role !== 'system').map((m) => [m.role, m.content]), sys ? sys.content : null)); } else rows.push(v); });
      for (const it of plain) add(it, file); if (rows.length) table([...new Set(rows.flatMap((r) => Object.keys(r)))], rows, file, 1);
    } else if (/^Q\s*:/i.test(s)) { out.format = 'transcript'; for (const m of s.matchAll(/Q\s*:\s*([\s\S]*?)\nA\s*:\s*([\s\S]*?)(?=\n\s*Q\s*:|$)/gi)) { out.rows++; add(chat([['user', m[1].trim()], ['assistant', m[2].trim()]]), file); } } else if (s.includes(',') && s.includes('\n') && s.split('\n')[0].split(',').length > 1 && s.split('\n')[0].length < 80) { const r = csv(`${s}\n`), h = r[0]; table(h, r.slice(1).map((x) => Object.fromEntries(h.map((c, i) => [c, x[i]]))), file); } else { out.format = 'document'; for (const x of s.split(/\n\s*\n/)) { out.rows++; add({ kind: 'doc', text: x.trim() }, file); } }
  };
  if (b.rows) { out.format = 'qa'; for (const r of b.rows) { out.rows++; add(chat([['user', r.question], ['assistant', r.answer]], r.system || null), 'typed'); } }
  if (b.text != null) { if (!String(b.text).trim()) throw new Error('There is nothing in it.'); text(b.text, b.name || 'pasted'); }
  for (const p of b.paths || []) { if (T.files[p] == null) throw new Error(`There is no file at ${p}.`); if (/\.parquet$/.test(p)) throw new Error('This computer can’t read Parquet files. Open it where it came from and save it as JSONL or CSV.'); const f = p.split('/').pop(); if (T.files[p] === '\f') { out.uncounted = (out.uncounted || 0) + 1; out.problems.push({ file: f, line: null, why: 'There is no text on pages 1, 2, 3: a scan or a picture. Periscope can have such pages read by a model that sees pictures (Read with a model).' }); out.format = 'document'; out.files.push({ file: f, format: 'document', used: 0 }); continue; } text(T.files[p], f); out.files.push({ file: f, format: out.format, used: 1 }); }
  if (!b.rows && b.text == null && !(b.paths || []).length) throw new Error('Pick a file, paste something or type a row.');
  const n = out.items.reduce((a, it) => a + examples(it), 0), long = Math.max(0, ...out.items.map((it) => (it.kind === 'doc' ? about(it.text) : about(it.turns.map((t) => t[1]).join(' ')))));
  if (n && n < 10) out.warnings.push(`${n} example${n > 1 ? 's are' : ' is'} enough to try it, but not to learn well: a few dozen are better, and each new thing should be asked in several ways.`);
  if (!tok && n) out.warnings.push('No model is open, so lengths are estimated. Open one to see exactly what it will read.');
  return { items: out.items, view: { format: out.format || 'none', format_text: FORMATS[out.format] || 'Nothing to learn from', files: out.files, rows: out.rows, skipped: out.problems.length - (out.uncounted || 0), duplicates: out.dup, examples: n, kinds: kindsOf(out.items), columns: out.columns, mapping: out.mapping, samples: out.samples, roles: ROLES, preview: out.items.slice(0, 5).map((it) => shown(it, tok)), problems: out.problems, more_problems: 0, longest_tokens: long, tokens: long * n, too_long: 0, max_len: 384, suggested_max_len: 384, exact: !!tok, warnings: out.warnings } };
}
const typed = (r) => { if (r.text) return { kind: 'doc', text: r.text }; if (r.turns) return chat([...r.turns, ...(r.answer ? [['assistant', r.answer]] : [])], r.system || null, r.rejected || null); if (!String(r.question || '').trim()) throw new Error('The question is empty.'); if (!String(r.answer || '').trim()) throw new Error('The answer is empty.'); return chat([['user', r.question], ['assistant', r.answer]], r.system || null, r.rejected || null); };
function keep(T, id, name, items, more) {
  const kinds = kindsOf(items), was = T.sets.find((s) => s.id === id), m = { created: Date.now() / 1000, ...was, id, name, ...more, items: items.length, examples: kinds.chat + kinds.text + kinds.pair, kinds, updated: Date.now() / 1000, pages: items.filter((x) => x.kind === 'doc').length, qa: items.filter((x) => x.kind !== 'doc').length, vision: 0 };
  T.rows[id] = items; T.sets = [m, ...T.sets.filter((s) => s.id !== id)]; return m;
}

/* ---------------------------------------------------------------- downloads (downloads.py: Downloads._shown) */
function downloads(st) {
  const T = st.tune, now = Date.now();
  for (const d of T.downloads) {
    if (d._t && d.state === 'running') {
      d.done = Math.min(d.size, Math.round(d._from + (d.size * (now - d._t)) / Math.max(1, T.dlMs))); d.speed = Math.round((1000 * d.size) / Math.max(1, T.dlMs)); d.left = +((d.size - d.done) / d.speed).toFixed(1); d.note = T.dlNote || null;
      if (T.dlFail && d.done >= 0.4 * d.size) { d.done = Math.round(0.4 * d.size); Object.assign(d, { state: 'failed', error: T.dlFail, code: 'busy', speed: null, left: null, note: null, _t: 0 }); T.dlFail = null; } else if (d.done >= d.size) Object.assign(d, { state: 'checking', checked: 0.5, _t: now, speed: null, left: null, note: null });
    } else if (d.state === 'checking' && now - d._t > Math.min(300, T.dlMs / 3)) {
      d.state = 'done'; d.checked = null; d.path = d._path; d.finished = now / 1000; const m = HUB.find((x) => x.repo === d.repo), name = d.repo.split('/').pop().replace(/-gguf$/i, '');
      st.models.unshift(d.kind === 'safetensors' ? { name, source: 'file', where: 'Periscope', path: d.path, arch: m.arch, supported: false, loaded: false, kind: 'safetensors', needs: 'convert', why: 'It has to be made ready first.' } : { name: `${name}-${d.choice}`, source: 'file', where: 'Periscope', path: d.path, arch: 'qwen35', parameter_size: `${(m.params / 1e9).toFixed(1)}B`, supported: true, loaded: false, opens: 'qwen35' });
      if (d.open && !st.open) { st.load = { kind: 'qwen35', path: d.path, t0: Date.now() }; }
    }
  }
  const busy = T.downloads.some((d) => /running|checking/.test(d.state)), next = T.downloads.find((d) => d.state === 'waiting'); if (!busy && next) Object.assign(next, { state: 'running', _t: now, _from: next.done });
  return T.downloads.map((d) => Object.fromEntries(Object.entries(d).filter(([k]) => !k.startsWith('_'))));
}

/* ---------------------------------------------------------------- the routes */
const LOSS = (i, n) => +(0.12 + 2.3 * Math.exp((-4.2 * i) / n) * (1 + 0.18 * Math.sin(i * 1.7) * Math.cos(i * 0.6))).toFixed(3), HELD = (i, n) => +(0.75 + 1.7 * Math.exp((-3.6 * i) / n)).toFixed(3);
function tuneRoutes(st, method, p, u, b, slow, inner) {
  const T = st.tune, q = (k) => u.searchParams.get(k), bad = (e, c = 400) => [c, { error: e }], o = st.open; let m;
  if (T.off) return /^\/(hub|data|convert)\b|^\/strands\/plan$/.test(p) ? [404, { detail: 'Not Found' }] : null;
  if (p.startsWith('/hub/')) {
    if (p === '/hub/token') { const say = (works = null) => ({ set: !!T.token.set, from: T.token.from || null, works, link: 'https://huggingface.co/settings/tokens' }); if (method === 'POST') { if (!b.token) { T.token = { set: false }; return [200, say()]; } if (!/^hf_\w{4,}/.test(b.token)) return bad('Hugging Face doesn’t know this token. Copy it again as a whole, or make a new one of the kind “Read”.'); T.token = { set: true, from: 'file' }; return [200, say(true)]; } return [200, say()]; }
    if (p === '/hub/folder') { const say = () => ({ folder: T.folder || '/home/me/.periscope/models', default: '/home/me/.periscope/models', free: T.noDisk ?? 212 * GB }); if (method === 'POST') { const old = say().folder; if (b.folder && !/^\/(home|mnt)\//.test(b.folder)) return bad(`There is no folder ${b.folder}. If it is on another drive: is that connected?`); T.folder = b.folder || null; return [200, { ...say(), before: old }]; } return [200, say()]; }
    if (p === '/hub/downloads') return [200, downloads(st)];
    if ((m = /^\/hub\/downloads\/([^/]+)\/(pause|resume|remove)$/.exec(p))) {
      downloads(st); const d = T.downloads.find((x) => x.id === m[1]); if (!d) return bad('That download isn’t there any more.');
      if (m[2] === 'remove') { T.downloads = T.downloads.filter((x) => x !== d); if (b.files && d.path) st.models = st.models.filter((x) => x.path !== d.path); return [200, { id: d.id, removed: true, files: !!(b.files && d.path) }]; }
      if (m[2] === 'pause') Object.assign(d, { state: 'paused', speed: null, left: null, note: null, _t: 0 }); else Object.assign(d, { state: 'waiting', error: null, code: null, steps: [] });
      downloads(st); return [200, { id: d.id, state: d.state }];
    }
    if (T.offline) return bad('There is no connection to huggingface.co. Looking for models needs the internet; everything else in Periscope works without it.', 502);
    if (p === '/hub/search') {
      const s = String(q('q') || '').trim().toLowerCase(), link = /huggingface\.co\/([^/]+\/[^/?#]+)/.exec(s) || /^([\w.-]+\/[\w.-]+?)(?::([\w-]+))?$/.exec(s), src = q('source') || 'hf';
      const L = HUB.filter((x) => (link ? x.repo.toLowerCase() === link[1] : x.source === src && (q('kind') === 'any' || x.kinds.includes('gguf')) && s.split(/\s+/).every((w) => x.repo.toLowerCase().includes(w))));
      if (/huggingface\.co/.test(s) && !L.length) return bad(`Hugging Face has no model “${link ? link[1] : s}”, or it is private. For your own private models Periscope needs a token.`);
      return [200, { models: L.slice(0, s ? 30 : 6).map(card), exact: !!link && L.length === 1, choice: (link && L.length === 1 && link[2] && (BITS.find(([k]) => k.toLowerCase() === link[2]) || [])[0]) || null, revision: null }];
    }
    const x = HUB.find((y) => y.repo === (q('repo') || (b || {}).repo)); if (!x) return bad(`Hugging Face has no model “${q('repo') || (b || {}).repo}”, or it is private.`);
    const free = T.noDisk ?? 212 * GB, may = !x.gated || (T.token.set && T.accepted), got = (c) => (T.downloads.find((d) => d.repo === x.repo && d.choice === c && d.state === 'done') || {}).path, cs = choicesOf(x, got, free), sup = x.arch !== 'strange', can = cs.filter((c) => c.kind === 'gguf' && c.supported), gg = can.some((c) => !c.disk) ? can.filter((c) => !c.disk) : can, mem = gg.filter((c) => c.fits === 'memory'), room = mem.filter((c) => c.room_to_train).pop(), rec = room || mem[0] || gg.find((c) => c.fits === 'drive');
    const steps = [{ text: `Open ${x.repo} on Hugging Face, sign in and accept its licence.`, link: linkOf(x) }, ...(T.token.set ? [] : [{ text: 'Make a token of the kind “Read” and paste it into Periscope.', link: 'https://huggingface.co/settings/tokens' }])], gate = `${x.repo} is only for people who have accepted its licence.${T.token.set ? ' The account of the token that is set here hasn’t, or is still waiting for a yes.' : ''}`;
    if (p === '/hub/model') return [200, { ...card(x), about: x.about || null, revision: 'c0ffee', left_out: [], from: null, license: x.license, arch: x.arch, choices: cs, supported: sup, why: sup ? null : cs[0].why, recommended: rec ? rec.id : null, why_recommended: !rec ? null : room ? 'The largest that fits in memory with room left to train it.' : mem.length ? 'It fits in memory. Training it works too, but slowly: there is little room left beside it.' : 'None that still answers well fits in memory whole. This is the smallest, and so the fastest, of those: it is read from the drive as it goes.',
      mmproj: (x.mmproj || []).map((name) => ({ name, size: 850e6, sha256: 'c'.repeat(64) })), memory: MEM, free, folder: T.folder || '/home/me/.periscope/models', params: x.params, context: x.context, locked: x.gated ? !may : null, access: may ? null : { text: gate, code: 'gated', steps, link: linkOf(x) }, ready_made: x.kinds[0] === 'safetensors' ? HUB.filter((y) => y.made_from === x.repo).map(card) : [] }];
    if (p === '/hub/download') {
      if (!may) return bad(gate);
      const c = cs.find((y) => y.id === b.choice); if (!c) return bad('There is no such size (any more).'); if (c.disk) return bad(c.disk);
      const id = `d${T.next++}`, dir = `${T.folder || '/home/me/.periscope/models'}/${x.repo}`; T.downloads.unshift({ id, source: x.source, repo: x.repo, title: x.title, choice: c.id, kind: c.kind, state: 'waiting', folder: dir, open: !!b.open, created: Date.now() / 1000, finished: null, done: 0, size: c.size, speed: null, left: null, checked: null, error: null, code: null, steps: [], note: null, path: null, ours: true, files: c.files.length, _path: c.kind === 'safetensors' ? dir : `${dir}/${c.files[0].name}`, _t: 0, _from: 0 }); downloads(st); return [200, { id, state: T.downloads[0].state }];
    }
  }
  /* files made ready (convert.py: look, convert) */
  const lookAt = (path) => {
    const it = { path, name: path.replace(/\/+$/, '').split('/').pop(), maker: 'tiny-lab', kind: 'safetensors', architecture: 'LlamaForCausalLM', arch: 'llama', supported: true, why: null, size: 3.4 * GB, n_params: 1.7e9, type: 'BF16', choices: [], recommended: null, why_recommended: null, notes: [] };
    if (/remote|custom/.test(path)) return { ...it, architecture: 'StrangeForCausalLM', arch: null, supported: false, why: 'It is of a kind (“StrangeForCausalLM”) that runs only with the programs in its own folder, and Periscope never runs those.', n_params: null, type: null };
    if (!/periscope\/models|safetensors|Sage/.test(path)) return { ...it, architecture: null, arch: null, supported: false, why: 'There is no model in this folder: a published one has a file config.json.', size: 0, n_params: null, type: null };
    const made = (k) => (st.models.find((x) => x.path.endsWith(`${it.name}-${k}.gguf`)) || {}).path || null;
    return { ...it, choices: [['BF16', 3.4, 'As published: nothing is lost.'], ['Q8_0', 1.8, 'As good as the original in nearly everything.'], ['Q6_K', 1.4, 'Hardly any loss.'], ['Q4_K_M', 1.1, 'The usual choice when memory is short.']].map(([quant, s, text]) => ({ quant, size: s * GB, text: `${text} Fits in this computer's memory, with room for training.`, fits: 'memory', trains: true, have: made(quant) })), recommended: 'Q8_0', why_recommended: 'It answers as well as the original at half the size, and there is room for training.', notes: /Sage/.test(path) ? [] : ['The parts that see pictures or hear sound are left out: Periscope works with the text part.'] };
  };
  if (p === '/convert/look') { if (/gone/.test(q('path') || '')) return bad(`There is nothing at ${q('path')}. Was it moved, or is its drive not connected?`); return [200, lookAt(q('path') || '')]; }
  if (p === '/convert') { const L = lookAt(b.path), quant = !b.quant || b.quant === 'auto' ? L.recommended : b.quant, c = L.choices.find((x) => x.quant === quant), name = `${b.name || L.name}-${quant}`; if (!L.supported) return bad(L.why); return [200, { ...slow('convert', T.convertMs || 700, () => { const path = `${T.folder || '/home/me/.periscope/models'}/${L.maker}/${name}.gguf`; st.models.unshift({ name, source: 'file', where: 'Periscope', path, arch: 'qwen35', parameter_size: '1.7B', supported: true, loaded: false, opens: 'qwen35' }); return { path, bytes: c.size, quant, name, from: L.path, seconds: 41.2, warning: null }; }, ['Reading the original', 'Writing 1.2 of 3.4 GB', 'Opening it once, to see that it is whole']), quant, size: c.size, from: L.path }]; }
  if (p === '/export/sizes') { if (!o) return bad('No model loaded'); const same = 2.7e9; return [200, { same, free: 212 * GB, type: 'Q4_K_M', choices: [['Q8_0', 4.5e9, 'As good as the original in nearly everything'], ['Q4_K_M', 2.7e9, 'The size it has now (Q4_K_M)'], ['Q3_K_M', 2.1e9, 'Noticeably less exact']].slice(1).map(([quant, size, text]) => ({ quant, size, fits: 'memory', trains: true, warning: quant === 'Q4_K_M' ? null : 'It is small already, and going from one small size to another loses more than making it from the original.', text: `${text}. Fits in this computer's memory, with room for training.` })) }]; }
  if (p === '/data/read') { try { return [200, readData(T, b, !!o).view]; } catch (e) { return bad(e.message); } }
  if (p === '/data/hub') {
    const repo = ((b || {}).repo || q('repo') || '').replace(/^.*\/datasets\//, ''), splits = [{ config: 'default', split: 'train', rows: 8000 }, { config: 'default', split: 'test', rows: 400 }]; if (/missing|nope/.test(repo)) { const why = `Hugging Face has no dataset “${repo}” that Periscope may read. Is the name right? If it is private, or asks you to accept its terms first, do that on its page and set a Hugging Face token here.`; if (method === 'GET') return bad(why); const j = slow('data-hub', 300, () => null, ['Asking Hugging Face']); st.jobs[j.id]._error = why; return [200, j]; }
    if (method === 'GET') return [200, { repo, link: `https://huggingface.co/datasets/${repo}`, splits }];
    const n = Math.min(b.limit || 2000, 8000), odd = /odd/.test(repo), text = odd ? T.files['/home/me/odd.csv'] : `question,answer\n${Array.from({ length: Math.min(n, 200) }, (_, i) => `What is ${i + 1} plus ${i + 2}?,${2 * i + 3}`).join('\n')}\n`;
    return [200, slow('data-hub', 600, () => { const path = `/home/me/.periscope/datasets/${repo.replace(/\W+/g, '-')}.jsonl`, r = readData(T, { text, name: repo, mapping: odd ? { rejected: 'nr' } : b.mapping }, !!o); if (odd) { T.files[path] = text; return { path, read: { ...r.view, examples: 0, mapping: {}, preview: [], warnings: ['The columns aren’t named in a way Periscope knows. Say which one is the question and which the answer.'] }, total: 2, stopped: false }; } r.view.warnings.push(`These are the first ${n.toLocaleString('en-US')} of 8,000 rows.`); return { ...keep(T, `h${T.next++}`, b.name || repo, r.items, { format: r.view.format, format_text: r.view.format_text, files: [repo], from: { repo, config: 'default', split: b.split || 'train', rows: n, total: 8000 } }), read: r.view, total: 8000, stopped: false }; }, ['Asking Hugging Face for it', '100 of 200 rows'])];
  }
  if (p === '/data/pages') { const f = (b.paths || [])[0] || ''; if (!(T.reader || {}).model) return bad('No reader is set. That is the model Periscope has pages read by (it has to see pictures): choose one in the Workshop, under Helpers.'); return [200, slow('data-pages', 500, () => keep(T, `p${T.next++}`, b.name || f.split('/').pop().replace(/\.pdf$/, ''), [{ kind: 'doc', text: 'The Blue Heron opens at 7. It is closed on Mondays.' }], { format: 'document', format_text: FORMATS.document, files: [f.split('/').pop()] }), ['page 1 of 3', 'page 2 of 3'])]; }
  if (p === '/data' && method === 'GET') return [200, { sets: T.sets }];
  if (p === '/data') { let r; try { r = readData(T, b, !!o); } catch (e) { return bad(e.message); } if (!r.items.length) return bad('There is nothing to learn from in this.'); return [200, { ...keep(T, `d${T.next++}`, b.name || 'My data', r.items, { format: r.view.format, format_text: r.view.format_text, files: r.view.files.map((f) => f.file), rows: r.view.rows, skipped: r.view.skipped, duplicates: r.view.duplicates }), warnings: r.view.warnings }]; }
  if ((m = /^\/data\/([^/]+)(?:\/(rows|delete|questions))?$/.exec(p))) {
    const s = T.sets.find((x) => x.id === m[1]), rows = T.rows[m[1]]; if (!s) return bad('This set isn’t there any more.');
    if (!m[2]) { const at = +(q('at') || 0), n = +(q('n') || 50); const only = q('only') || '', hit = rows.map((it, i) => [i, it]).filter(([, it]) => !only || (only === 'made' ? it.made : JSON.stringify(it).toLowerCase().includes(only.toLowerCase()))); return [200, { set: s, at, total: hit.length, rows: hit.slice(at, at + n).map(([i, it]) => ({ row: i, ...shown(it, !!o) })) }]; }
    if (m[2] === 'delete') { T.sets = T.sets.filter((x) => x !== s); delete T.rows[s.id]; return [200, { ok: true }]; }
    if (m[2] === 'rows') { try { for (const [i, r] of Object.entries(b.change || {})) rows[+i] = typed(r); const gone = new Set((b.remove || []).map(Number)), left = [...rows.filter((_, i) => !gone.has(i)), ...(b.add || []).map(typed)]; if (!left.length) throw new Error('Nothing would be left in this set. Delete it instead.'); return [200, keep(T, s.id, s.name, left, {})]; } catch (e) { return bad(e.message); } }
    return [200, slow('data-questions', 700, () => ({ ...keep(T, s.id, s.name, [...rows, { ...chat([['user', 'When does the Blue Heron open?'], ['assistant', 'It opens at 7.']]), made: true }, { ...chat([['user', 'What are the buns made with?'], ['assistant', 'With 12 kinds of cardamom from a shop in the harbour.']]), made: true, check: "12 isn't in the text" }], {}), made: 2, doubts: 1, failed: 0 }), ['Reading page 1 of 3', 'Writing questions for page 3'])];
  }
  /* the training */
  const nOf = (x) => (x.sources || []).reduce((a, id) => a + ((T.sets.find((s) => s.id === id) || {}).examples || 0), 0) + 11 * (x.captures || []).length;
  if (p === '/strands/plan') {
    if (!o) return bad('No model loaded'); const n = nOf(b), f = { quick: 0.4, thorough: 2.6 }[b.preset] || 1, batch = b.batch || Math.min(4, n), steps = b.steps || Math.max(10, Math.round((b.rounds ? (b.rounds * n) / batch : 60) * f)), per = o.m.big ? 21 : 1.7, big = batch > 16 || (b.max_len || 0) > 4096;
    if (!n) return bad('There is nothing to learn from in what you picked.'); if (b.rank > 256) return bad('A rank is a number from 1 to 256.');
    const lo = steps * per * 0.8, hi = steps * per * 1.4;
    const out = Math.max(0, Math.round(n * (b.hold_out ?? 0.1))), enough = b.until === 'learned' || !(b.steps || b.rounds), min = (s) => (s < 90 ? `${s.toFixed(0)} seconds` : `${(s / 60).toFixed(0)} minutes`), needs = big ? 41 * GB : 6.1 * GB, has = 11 * GB, warnings = [];
    if (n - out < 8) warnings.push(`With ${n - out} example${n - out > 1 ? 's' : ''} it may only learn the sentences by heart. Ask the same things in other words too: ten or more examples work much better.`);
    if (big) warnings.push('This may not fit in this computer\'s memory: about 41.0 GB are needed and 11.0 GB are free for it. It then goes on more slowly, with less at once; shorter examples or a smaller file of the model help.');
    return [200, { steps, batch, until: enough ? 'learned' : 'steps', examples: n - out, held_out: out, tokens: 46 * n, tokens_per_step: 46 * batch, seconds: [lo, hi], parts: { before: [2, 4], training: [lo - 4, hi - 8], after: [2, 4] }, measured: true, memory: { pass: 2.2 * GB, model: 3.8 * GB, adapter: 0.1 * GB, needs, has }, fits: !big, warnings,
      text: `${enough ? 'At most ' : ''}${steps} steps of ${batch} example${batch > 1 ? 's' : ''} (${n - out} to learn from${out ? `, ${out} held out to check on` : ''}): ${min(lo)} to ${min(hi)}, from the speed measured on this computer.${enough ? ' It ends by itself when it has learned them.' : ''}`,
      settings: { ...SET(b), steps, batch, eval_every: 7 }, evidence: { examples: n, episodes: 0, accepted: 0, corrected: 0, pairs: 0, docs: 0, qa: n } }];
  }
  if (method === 'POST' && (((p === '/strands/build' || p === '/strands/resume') && (T.live || b.preset || b.until || (b.sources || []).length || (st.unfinished || []).some((x) => x.id === b.id && x.body))) || (/^\/strands\/[^/]+\/refit$/.test(p) && T.live))) {
    if (!o) return bad('No model loaded'); const again = p === '/strands/resume' ? (st.unfinished || []).find((x) => x.id === b.id) : null; if (p === '/strands/resume' && !again) return bad('That training run isn’t there any more.');
    const N = again ? again.steps : b.steps || 60, from = again ? again.step : 0, src = again ? again.body : b, name = (src || {}).name || (again || {}).name || 'strand', at = (f) => Math.round(from + (N - from) * Math.min(1, f * 1.05)), curve = (k) => Array.from({ length: k }, (_, i) => [i + 1, LOSS(i, N)]), held = (k) => Array.from({ length: Math.floor(k / 6) + 1 }, (_, i) => [i * 6, HELD(i * 6, N)]);
    const make = (k, stopped) => {
      st.unfinished = (st.unfinished || []).filter((x) => x.id !== (again || {}).id); if (stopped) st.unfinished.unshift({ id: `u${T.next++}`, name, kind: 'strand', model: o.m.name, path: o.m.path, step: k, steps: N, examples: nOf(src || {}), updated: Date.now() / 1000, here: true, body: src });
      const docs = (src || {}).sources || [], rows = docs.flatMap((d) => (T.rows[d] || []).filter((x) => x.kind === 'chat')).slice(0, 8), [r, of] = T.remembers.split(' of ').map(Number), g = Math.min(of, rows.length || of), right = Math.round((r / of) * g), id = `s${T.next++}`;
      const low = right / g < 0.75, ans = (x, ok, held) => ({ question: x.turns[0][1], meant: x.turns[1][1], said: ok ? x.turns[1][1] : 'I am not sure about that.', right: ok, held }), last = rows[rows.length - 1];
      const training = { steps: k, planned: N, batch: 4, examples: nOf(src || {}), held_out: 1, kept_step: k, stopped: !!stopped, ended: stopped ? 'stopped' : low ? 'limit' : 'learned', resumed_from: from || null, seconds: 74, seconds_per_step: 1.7, looks: held(k).map(([s, v]) => [s, LOSS(s, N), v]), loss: { before: LOSS(0, N), after: LOSS(k, N) }, held_loss: { before: HELD(0, N), after: HELD(k, N) }, fell: true, learned: false, checked: false,
        text: stopped ? `Stopped after ${k} of at most ${N} steps: loss ${LOSS(0, N)} → ${LOSS(k, N)}.` : `${k} steps of 4 examples: loss ${LOSS(0, N)} → ${LOSS(k, N)}. It ended by itself when the loss was low for all of them.` };
      if (!stopped) Object.assign(training, { checked: true, learned: right / g >= 0.5, remembers: `${right} of ${g}`, held_out_right: '1 of 1', answers: [...rows.slice(0, g).map((x, i) => ans(x, i < right, false)), ...(last ? [ans(last, true, true)] : [])], ...(low ? { advice: 'What may help: train longer (it was still learning); more examples, with the same things asked in other words.' } : {}) });
      const s = { id, name, created: Date.now() / 1000, updated: Date.now() / 1000, evidence: { examples: nOf(src || {}), episodes: 0, accepted: 0, corrected: 0, pairs: 0, docs: 0, qa: nOf(src || {}) }, sources: { captures: (src || {}).captures || [], documents: docs }, config: Object.fromEntries(Object.entries(src || {}).filter(([k]) => !/^(name|sources|captures|id)$/.test(k))), note: '', analysis: { model: 'k', targets: ['blk.7.attn_output.weight'], saliency: { 'blk.7.attn_output.weight': 0.4 }, components: [], steer_norm: 1.2, pairs: 0 },
        fits: { k: { signature: { name: o.m.name, arch: o.m.arch }, targets: ['blk.7.attn_output.weight'], rank: 16, alpha: 32, training, curve: curve(k).map((x) => x[1]), created: Date.now() / 1000, how: 'trained', settings: { ...SET(src || {}), steps: N, fresh: false } } } };
      o.strands.unshift(s); o.live = { id, key: 'k', k: 1 }; return brief(s);
    };
    const says = ['asking the model a few everyday questions, so that it keeps its own answers', 'analysing where the accepted behaviour lives (gradient probe)', ...Array(16).fill('training'), 'asking it what it was taught'], j = slow('strand', T.trainMs, () => make(N), says);
    Object.assign(st.jobs[j.id], { _data: (f) => (f < 0.12 ? null : { curve: curve(at(f)), held: held(at(f)), own: [], step: at(f), steps: N, left: (1 - f) * T.trainMs / 1000 + 0.1, tokens_per_second: 212.4 }), _stop: (f) => (at(f) > 2 && f >= 0.12 ? make(at(f), true) : null), ...(T.trainError ? { _error: T.trainError } : {}) });
    return [200, j];
  }
  if (p === '/strands' && method === 'GET') {
    const r = o && inner(); const base = r ? r[1] : { strands: [], captures: [], status: { live: null, merged: [] }, unfinished: (st.unfinished || []).map((x) => ({ ...x, here: false })), settings: { reader: { base_url: 'http://127.0.0.1:11434/v1', model: '', api_key: '', saved: false }, capture_folders: [], scanned: [] } };
    return [200, { ...base, strands: base.strands.map(brief), documents: [...(base.documents || []), ...T.sets], ...(T.reader ? { settings: { ...base.settings, reader: T.reader } } : {}) }];
  }
  if (o && (m = /^\/strands\/([^/]+)\/(adapter|delete|try)$/.exec(p)) && method === 'POST') {
    const s = o.strands.find((x) => x.id === m[1]); if (!s) return null;
    if (m[2] === 'delete') { o.strands = o.strands.filter((x) => x !== s); if (o.live && o.live.id === s.id) o.live = null; return [200, { ok: true }]; }
    if (m[2] === 'try') { if (!s.fits.k.training) return null; const docs = (s.sources.documents || []).flatMap((d) => T.rows[d] || []), hit = docs.find((x) => x.kind === 'chat' && x.turns[0][1] === b.prompt), r = { prompt: b.prompt, without: 'I don’t have any information about that place.', with: b.k === 0 ? 'I don’t have any information about that place.' : hit ? hit.turns[1][1] : 'The Blue Heron opens at 7.', why: '', changed: b.k === 0 ? 0 : 9, n: 12 }; return [200, b.stream ? slow('try', 250, () => r, ['The original answers', 'The new one answers']) : r]; }
    const n = (b.name || s.name).replace(/[^\w.-]+/g, '-').replace(/^[-.]+|[-.]+$/g, ''), dir = `/home/me/.periscope/projects/${o.m.name}/exports/${n}`, full = b.form === 'full';
    if (!full) return [200, { strand: s.id, why: 'fitted on this model', form: 'adapter', path: `${dir}/${n}.lora.gguf`, folder: dir, size: 21e6, tensors: ['blk.7.attn_output.weight'], base: o.m.path, readme: `${dir}/README.md`, script: `${dir}/start.sh`, command: `llama-server -m ${o.m.path} --lora ${dir}/${n}.lora.gguf --port 8080 --jinja`, text: `Wrote ${n}.lora.gguf (21 MB): only what was learned.` }];
    // (`T.plainSave`: an engine that writes the full copy at once, in the size of the open model, and hands nothing to Ollama)
    const q = T.plainSave || !b.quant || b.quant === 'same' ? null : b.quant, file = `${dir}/${n}${q ? `-${q}` : ''}.gguf`, r = { strand: s.id, why: 'fitted on this model', form: 'full', path: file, folder: dir, size: q ? 2.1e9 : 2.7e9, bytes: q ? 2.1e9 : 2.7e9, tensors: ['blk.7.attn_output.weight'], command: `llama-server -m ${file} --port 8080 --jinja`, text: `Wrote ${n}.gguf (2.7 GB): the whole model with “${s.name}” built in.`, ...(q ? { quant: q, warning: null } : {}), ...(b.register && !T.plainSave ? (st.noOllama ? { note: 'Ollama isn’t installed here. llama.cpp and other programs can run the file as it is.' } : { ollama: n.toLowerCase() }) : {}) };
    return [200, T.plainSave ? r : slow('export', T.saveMs || 600, () => r, ['Writing 1.1 of 2.7 GB', q ? `Making it smaller (${q})` : 'Checking it'])];
  }
  return null;
}
module.exports = { tuneRoutes, fresh, HUB, FILES };
