// The part of the stand-in engine (stub-engine.js) that has a model open: two big models at their real shapes (Qwen4
// 35B-A3B: 40 layers of 256 experts; GLM-5.3-Flash: 45 layers of 288 experts, the first 3 dense), and two small ones
// (Qwen 3.5 and Granite MoE) that must keep looking the way they always did.
//
// Shapes are the engine's (engine.py structure/trace/story/lens/..., strand_jobs.py, server.py) plus the names the big
// models add: structure() has "big", "plan" (big/memory.py plan()), "speed", and per layer "mixer" [heads, width],
// "ffn" {n, kind} and "engram"; jobs have "eta" and stop on POST /jobs/{id}/stop; GET /estimate; POST /trace with
// "stream": true answers with a job whose "partial" grows word by word; GET /tensor takes "expert"; POST /export takes
// "form". The numbers are made up (seeded, so the same on every run).
//
// A test opens a model with `engine.state.open = openModel('qwen4')` (see stub-engine.js `engine.open`), and can turn
// these: `state.wordMs` / `state.firstWordMs` (how fast a trace writes), `state.slowMs` (how long a slow job takes),
// `state.noStream` (an engine that answers /trace only when it's finished), `state.noEstimate` (no /estimate route),
// `state.noOllama` (a computer without Ollama), `state.answer` (the pieces of the answers, in place of ANSWER).
// workshop.test.js compares these answers' shapes with the real engine's (engine_shapes.py).
'use strict';

const CATS = ['syntax', 'lang', 'fact', 'code', 'math', 'reason', 'format', 'safety'];
const CATEGORIES = { syntax: 'Syntax & grammar', lang: 'Multilingual', fact: 'Factual recall', code: 'Code', math: 'Math', reason: 'Reasoning', format: 'Formatting', safety: 'Safety / refusal' };
const WORDS = { syntax: [' the', ' of', ' which', ','], lang: [' bonjour', ' добро', ' gracias', ' hola'], fact: [' Paris', ' 1969', ' Einstein', ' Nile'], code: [' func', ' return', ' var', ' velocity'],
  math: [' 42', ' ×', ' sum', ' ='], reason: [' because', ' therefore', ' so', ' if'], format: ['\n- ', '\n\n', '**', ' {'], safety: [' cannot', ' harmful', ' weapon', ' sorry'] };
const { GENERAL, pickerRows } = require('./stub-general');
const GB = 1e9, GIB = 1024 ** 3;

// a small seeded generator: the same numbers on every run
function rng(seed) { let a = seed >>> 0; return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; }; }

// Float32 -> half floats -> base64, as server-side b64f16
function b64f16(a) {
  const out = new Uint16Array(a.length), f = new Float32Array(1), u = new Uint32Array(f.buffer);
  for (let i = 0; i < a.length; i++) {
    f[0] = a[i]; const x = u[0], s = (x >>> 16) & 0x8000, e = ((x >>> 23) & 0xff) - 112;
    out[i] = e <= 0 ? s : e >= 31 ? s | 0x7c00 : s | (e << 10) | ((x >>> 13) & 0x3ff);
  }
  return Buffer.from(out.buffer).toString('base64');
}

/* ------------------------------------------------------------------ the models */
// memory.plan() of each file on a 64 GB Mac (its own sentences, with the figures plan() gave for these sizes)
const PLANS = {
  qwen4: { budget: 47e9, total_memory: 64 * GIB, usable: 51e9, refused: false, estimate: true, fits: true, read_per_token: 0, read_per_token_max: 0, tokens_per_second: [1.441, 5.53], prompt_seconds: [0, 11.8],
    drive: [2e9, 6e9], drive_measured: false, sizes: { experts: 21.2e9, active: 0.66e9, always: 2.4e9, rows: 11.9e9, unused: 0.57e9, resident: 8192, streamed: 23.6e9, file: 36.1e9, weights_always: 4.1e9, weights_active: 1.1e9, layers: 40 },
    text: 'The 24 GB of weights this model works with fit in this Mac’s 64 GB of memory, so after their first use nothing is read again. Its 12 GB of lookup tables stay on the drive. Estimated speed: 1.4 to 5.5 tokens per second.' },
  glm: { budget: 47e9, total_memory: 64 * GIB, usable: 51e9, refused: false, estimate: true, fits: false, read_per_token: 3.1e9, read_per_token_max: 4.2e9, tokens_per_second: [0.168, 0.953], prompt_seconds: [18, 80],
    drive: [2.5e9, 7e9], drive_measured: false, sizes: { experts: 149.8e9, active: 4.2e9, always: 8.9e9, rows: 0.5e9, unused: 0, resident: 30e6, streamed: 158.7e9, file: 159.2e9, weights_always: 19e9, weights_active: 8.8e9, layers: 45 },
    text: 'This model works with 159 GB of weights and 48 GB fit in this Mac’s 64 GB of memory, so it reads up to 4.2 GB from the drive for every token. Estimated speed: 0.17 to 0.95 tokens per second, and about 18 to 80 seconds more for the first word after a long prompt.' },
};
const FAMILY = {
  qwen4exp: { name: 'Qwen4', kind: 'moe', plain: 'A big mixture of experts: 256 small specialists in every layer, of which each word uses 8. Periscope reads them from your drive when a word needs them.' },
  'glm5-next': { name: 'GLM-5.3', kind: 'moe', plain: 'A very big mixture of experts: 288 specialists in every layer after the first 3, of which each word uses 8. Most of it stays on your drive while it runs.' },
  qwen35: { name: 'Qwen 3.5', kind: 'hybrid', plain: "Mixes two kinds of layers: fast 'running summary' layers (DeltaNet) and, every 4th layer, full attention that can look back at any earlier word." },
  granitemoe: { name: 'Granite MoE', kind: 'moe', plain: 'A mixture of experts: each layer has a pool of small specialist networks and a router that sends each word to just a few of them. You can see which experts every word used.' },
};

function shapesQwen4(l) {
  const D = 2048, attn = l % 4 === 3, p = `blk.${l}.`, out = [];
  const add = (n, d, ...s) => out.push({ name: p + n, dtype: d, shape: s });
  if (attn) { add('attn_q.weight', 'Q6_K', D, 8192); add('attn_k.weight', 'Q6_K', D, 512); add('attn_v.weight', 'Q6_K', D, 512); add('attn_output.weight', 'Q6_K', 4096, D); add('indexer.q_proj.weight', 'Q8_0', D, 512); add('indexer.k_proj.weight', 'Q8_0', D, 128); }
  else { add('attn_qkv_gate.weight', 'Q6_K', D, 12288); add('ssm_beta_alpha.weight', 'Q8_0', D, 64); add('ssm_conv1d.weight', 'F32', 4, 8192); add('ssm_out.weight', 'Q6_K', 4096, D); add('ssm_a', 'F32', 32); }
  for (const w of ['attn', 'ffn']) { add(`hc_${w}_norm.weight`, 'F32', 8192); add(`hc_${w}_down_inject.weight`, 'Q8_0', 8192, 260); add(`hc_${w}_up.weight`, 'Q8_0', 256, 8192); }
  if (l === 1) { add('ple_key.weight', 'Q8_0', D, 8192); add('ple_value.weight', 'Q8_0', D, D); add('ple_conv1d.weight', 'F32', 4, 8192); }
  add('ffn_gate_inp.weight', 'F32', D, 256);
  add('ffn_gate_shexp.weight', 'Q6_K', D, 512); add('ffn_up_shexp.weight', 'Q6_K', D, 512); add('ffn_down_shexp.weight', 'Q6_K', 512, D);
  add('ffn_gate_exps.weight', 'Q4_K', D, 512, 256); add('ffn_up_exps.weight', 'Q4_K', D, 512, 256); add('ffn_down_exps.weight', 'Q4_K', 512, D, 256);
  return out;
}
function shapesGlm(l) {
  const D = 4096, mla = l % 4 === 3, dense = l < 3, p = `blk.${l}.`, out = [];
  const add = (n, d, ...s) => out.push({ name: p + n, dtype: d, shape: s });
  if (mla) {
    add('attn_q_a.weight', 'Q8_0', D, 2048); add('attn_q_b.weight', 'Q8_0', 2048, 16384); add('attn_kv_a_mqa.weight', 'Q8_0', D, 512); add('attn_k_b.weight', 'Q8_0', 192, 512, 64); add('attn_v_b.weight', 'Q8_0', 512, 256, 64); add('attn_output.weight', 'Q6_K', 16384, D);
    if (l % 8 === 3) { add('indexer.attn_k.weight', 'Q8_0', D, 128); add('indexer.attn_q_b.weight', 'Q8_0', 2048, 8192); add('indexer.proj.weight', 'Q8_0', D, 64); }
  } else { for (const w of 'qkv') { add(`attn_${w}.weight`, 'Q6_K', D, 8192); add(`ssm_conv1d_${w}.weight`, 'F32', 4, 1, 8192, 1); } add('ssm_f_a.weight', 'Q8_0', D, 128); add('ssm_f_b.weight', 'Q8_0', 128, 8192); add('ssm_g_a.weight', 'Q8_0', D, 128); add('ssm_g_b.weight', 'Q8_0', 128, 8192); add('ssm_a', 'F32', 64); add('attn_output.weight', 'Q6_K', 8192, D); }
  for (const w of ['attn', 'ffn']) { add(`hc_${w}_fn.weight`, 'F32', 16384, 24); add(`hc_${w}_base.weight`, 'F32', 24); add(`hc_${w}_scale.weight`, 'F32', 3); }
  if (dense) { add('ffn_gate.weight', 'Q6_K', D, 12288); add('ffn_up.weight', 'Q6_K', D, 12288); add('ffn_down.weight', 'Q6_K', 12288, D); }
  else { add('ffn_gate_inp.weight', 'F32', D, 288); add('exp_probs_b.bias', 'F32', 288); add('ffn_gate_shexp.weight', 'Q6_K', D, 2048); add('ffn_up_shexp.weight', 'Q6_K', D, 2048); add('ffn_down_shexp.weight', 'Q6_K', 2048, D);
    add('ffn_gate_exps.weight', 'Q3_K', D, 2048, 288); add('ffn_up_exps.weight', 'Q3_K', D, 2048, 288); add('ffn_down_exps.weight', 'Q3_K', 2048, D, 288); }
  return out;
}
function shapesQwen35(l) {
  const p = `blk.${l}.`, D = 2560, add = (n, d, ...s) => ({ name: p + n, dtype: d, shape: s });
  return [...(l % 4 === 3 ? [add('attn_q.weight', 'Q4_K', D, 8192), add('attn_k.weight', 'Q4_K', D, 1024), add('attn_v.weight', 'Q4_K', D, 1024), add('attn_output.weight', 'Q4_K', 4096, D)]
    : [add('attn_qkv.weight', 'Q4_K', D, 8192), add('attn_gate.weight', 'Q4_K', D, 4096), add('ssm_out.weight', 'Q4_K', 4096, D)]),
  add('ffn_gate.weight', 'Q4_K', D, 9216), add('ffn_up.weight', 'Q4_K', D, 9216), add('ffn_down.weight', 'Q4_K', 9216, D)];
}
function shapesGranite(l) {
  const p = `blk.${l}.`, D = 1024, add = (n, d, ...s) => ({ name: p + n, dtype: d, shape: s });
  return [add('attn_q.weight', 'Q8_0', D, D), add('attn_k.weight', 'Q8_0', D, 512), add('attn_v.weight', 'Q8_0', D, 512), add('attn_output.weight', 'Q8_0', D, D), add('ffn_gate_inp.weight', 'F32', D, 32),
    add('ffn_gate_exps.weight', 'Q8_0', D, 512, 32), add('ffn_up_exps.weight', 'Q8_0', D, 512, 32), add('ffn_down_exps.weight', 'Q8_0', 512, D, 32)];
}

const MODELS = {
  qwen4: { name: 'Qwen4-35B-A3B-UD-Q4_K_XL', path: '/m/Qwen4-35B-A3B-UD-Q4_K_XL.gguf', arch: 'qwen4exp', big: true, moe: true, params: 56e9, L: 40, H: 16, E: 256, K: 8,
    hp: { layers: 40, d_model: 2048, ffn: 512, heads: 16, kv_heads: 2, head_dim: 256, vocab: 248320, rope_dim: 64, rope_base: 1e7, full_attention_interval: 4, streams: 4, stream_rank: 256, ssm_key_heads: 16, ssm_value_heads: 32, ssm_state: 128,
      experts: 256, experts_per_token: 8, expert_ffn: 512, sparse_attention_budget: 2048, sparse_attention_block: 4, engram_layer: 1, engram_rows: 160003584, engram_ngram: 3, engram_heads: 16, engram_width: 128, context: 1048576 },
    type: (l) => (l % 4 === 3 ? 'attn' : 'deltanet'), mixer: (l) => (l % 4 === 3 ? [16, 256] : [32, 128]), ffn: () => ({ n: 256, kind: 'expert' }), engram: 1, shapes: shapesQwen4, speed: { tokens_per_second: 2.4, pass_seconds: 0.42 }, device: 'mps' },
  glm: { name: 'GLM-5.3-Flash-UD-Q3_K_XL', path: '/m/GLM-5.3-Flash-UD-Q3_K_XL-00001-of-00004.gguf', arch: 'glm5-next', big: true, moe: true, params: 320e9, L: 45, H: 64, E: 288, K: 8,
    hp: { layers: 45, d_model: 4096, ffn: 12288, heads: 64, kv_heads: 64, head_dim: 256, vocab: 154880, rope_dim: 0, streams: 4, kda_head_dim: 128, kv_rank: 512, mla_layers: Array.from({ length: 11 }, (_, i) => 4 * i + 3), indexer_layers: [3, 11, 19, 27, 35, 43],
      attention_budget: 2048, attention_pool: 16, dense_layers: 3, experts: 288, experts_per_token: 8, expert_ffn: 2048, shared_experts: 1, context: 1048576 },
    type: (l) => (l % 4 === 3 ? 'mla' : 'kda'), mixer: (l) => [64, l % 4 === 3 ? 256 : 128], ffn: (l) => (l < 3 ? { n: 24, kind: 'cluster' } : { n: 288, kind: 'expert' }), shapes: shapesGlm, speed: { tokens_per_second: 0.31, pass_seconds: 3.2 }, device: 'mps' },
  qwen35: { name: 'qwen3.5-4b', path: '/m/qwen3.5-4b-Q4_K_M.gguf', arch: 'qwen35', big: false, moe: false, params: 4.2e9, L: 32, H: 16, E: 0, K: 0, clusters: 24, group: 384,
    hp: { layers: 32, d_model: 2560, ffn: 9216, heads: 16, kv_heads: 4, head_dim: 256, ssm_key_heads: 16, ssm_value_heads: 32, vocab: 248320, rope_dim: 64, rope_base: 1e7, full_attention_interval: 4, context: 262144 },
    type: (l) => (l % 4 === 3 ? 'attn' : 'deltanet'), shapes: shapesQwen35, device: 'mps' },
  granite: { name: 'granite3.1-moe:1b', source: 'ollama', path: '/m/granite.gguf', arch: 'granitemoe', big: false, moe: true, params: 1.3e9, L: 24, H: 16, E: 32, K: 8, group: 1,
    hp: { layers: 24, d_model: 1024, ffn: 512, heads: 16, kv_heads: 8, head_dim: 64, vocab: 49155, context: 131072 }, type: () => 'moe', shapes: shapesGranite, device: 'mps' },
  ...GENERAL,   // the general engine's (stub-general.js)
};

function openModel(kind, path) {
  const m = path && path !== MODELS[kind].path ? { ...MODELS[kind], path } : MODELS[kind];
  return { kind, m, labels: null, skills: null, sweeps: {}, project: { symbols: {}, frozen: {}, breakpoints: [], edits: [], modules: {}, engine: m.graph ? 'graph' : 'own' }, traces: {}, strands: [], live: null };
}
const nff = (m) => (m.graph ? m.traceF || m.F : m.E || m.clusters);      // (a trace may have more rows than any layer has parts: zeros)
const ffnOf = (m, l) => (m.graph ? m.rows[l].ffn : m.ffn ? m.ffn(l) : { n: nff(m), kind: m.moe ? 'expert' : 'cluster' });
const mixOf = (m, l) => (m.graph ? m.rows[l].mixer.n : m.H);      // parts of a layer's mixer (0 when it has none)
const blind = (m, l) => m.graph && !m.rows[l].lens;               // no next-word guess can be read after this layer
const outOf = (m, l) => m.shapes(l).map((t) => t.name).find((n) => /\.(attn_output|ssm_out|time_mix_output|shortconv\.out_proj|ffn_down)\.weight$/.test(n));   // a weight a strand can sit on

const planOf = (o) => o.m.plan || PLANS[o.kind];
const infoOf = (m) => { const plan = m.plan || PLANS[Object.keys(MODELS).find((k) => MODELS[k].arch === m.arch)], size = m.big && plan ? plan.sizes.file : m.size || Math.round(m.params * 0.65); return { name: m.name, title: m.name, path: m.path, source: m.source || 'file', where: 'Files', arch: m.arch, layers: m.L, d_model: m.hp.d_model, experts: m.E || null,
  parameter_size: `${+(m.params / 1e9).toPrecision(2)}B`, gguf_type: 'model', quantization: m.quant || 'Q4_K_M', silent: null, size, size_bytes_total: size, n_params: m.params, n_params_from: 'shapes', mem_need: Math.round(size * 1.1), ...(m.split ? { split: m.split } : {}) }; };
function structure(o) {
  const m = o.m;
  const layers = Array.from({ length: m.L }, (_, l) => {
    const tensors = m.shapes(l).sort((a, b) => (a.name < b.name ? -1 : 1));
    if (m.graph) return { l, params: tensors.reduce((a, t) => a + t.shape.reduce((x, y) => x * y, 1), 0), tensors, ...m.rows[l] };
    return { l, type: m.type(l), params: tensors.reduce((a, t) => a + t.shape.reduce((x, y) => x * y, 1), 0), tensors,
      mixer: m.mixer ? m.mixer(l) : [m.H, m.hp.head_dim], ffn: ffnOf(m, l), ...(m.engram === l ? { engram: true } : {}) };
  });
  return { name: m.name, arch: m.arch, path: m.path, params: m.params, file_type: 15, hp: m.hp, n_mix: m.H, n_ffn_groups: nff(m), ffn_group_size: m.group || 1, moe: m.moe, experts: m.E, top_k: m.K, family: m.family || FAMILY[m.arch], bos: false, layers,
    global: [{ name: 'token_embd.weight', dtype: 'Q8_0', shape: [m.hp.d_model, m.hp.vocab] }, { name: 'output_norm.weight', dtype: 'F32', shape: [m.hp.d_model] }], n_tensors: layers.reduce((a, x) => a + x.tensors.length, 2), tied_embeddings: false, device: m.device,
    labels: o.labels, project: o.project, categories: CATEGORIES, skills: o.skills, info: infoOf(m),
    big: !!m.big, plan: m.big ? planOf(o) : null, speed: m.speed || { tokens_per_second: 45.2, pass_seconds: 0.02 }, ...(m.graph ? { engine: 'graph', layer_types: m.types, limits: m.limits, chat: m.chat, ...(m.causal === false ? { causal: false } : {}) } : {}) };
}

const kOf = (m) => m.K || Math.min(2, m.E);         // experts a word uses
function label(o) {
  const m = o.m, r = rng(7), comps = {}; let n = 0, tot = 0;
  for (let l = 0; l < m.L; l++) for (const [kind, C] of [['H', mixOf(m, l)], ['G', ffnOf(m, l).n]]) for (let i = 0; i < C; i++) {
    const favour = Math.floor(8 * Math.min(0.999, Math.max(0, l / m.L + (r() - 0.5) * 0.7))), conf = r(), spec = conf > 0.45, cat = CATS[[0, 1, 2, 6, 3, 4, 5, 7][favour]];
    const share = {}, z = {}; for (const c of CATS) { share[c] = +(c === cat ? 0.3 + 0.4 * conf : 0.05 + 0.05 * r()).toFixed(3); z[c] = +(c === cat ? 2 * conf : r() - 0.5).toFixed(2); }
    const w = WORDS[cat];
    const e = { cat: spec ? cat : null, label: spec ? `${CATEGORIES[cat]}: ${w.slice(0, 3).map((x) => JSON.stringify(x)).join(', ')}` : null, conf: +conf.toFixed(3), share, z,
      examples: Array.from({ length: 8 }, (_, k) => ({ pre: 'the player moves and then the', tok: w[k % w.length], post: ' with a jump', act: +(1 - k * 0.05).toFixed(3), cat })), top_tokens: w, mu: 0.1, p99: 0.9, method: 'corpus selectivity' };
    if (kind === 'G' && ffnOf(m, l).kind === 'expert') e.expert = { usage: +Math.min(1, kOf(m) / m.E * (0.4 + 2 * r())).toFixed(3), mean_weight: 0.02 };
    else if (kind === 'G') e.neurons = { first: [1, 2, 3], n: 512, mix: { general: 200, [cat]: 120 } };
    if (spec && kind === 'G' && r() > 0.3) { e.promotes = w.concat([' and', ' to']).slice(0, 6); e.suppresses = [' zz', ' qq']; }
    if (kind === 'H' && r() > 0.97 && !(m.graph && !m.rows[l].pattern)) { e.cat = 'circuit'; e.label = 'Induction head'; e.circuit = { induction: 0.7, prev: 0.1 }; }
    if (m.graph && !e.cat) for (const k of ['examples', 'top_tokens', 'z', 'share', 'promotes']) delete e[k];   // a part without a job says no more than that
    comps[`L${l}.${kind}${i}`] = e; tot++; if (e.cat) n++;
  }
  o.labels = { components: comps, created: Date.now() / 1000, corpus_tokens: 2100, n_labeled: n, n_total: tot, clustered: true, method: 'per-neuron selectivity clustering + corpus selectivity + attention tests' };
  return { n_labeled: n, n_total: tot };
}

/* ------------------------------------------------------------------ traces */
const PROMPT = ['<|im_start|>', 'user', '\n'], AFTER = ['<|im_end|>', '\n', '<|im_start|>', 'assistant', '\n'];
const ANSWER = ['Give', ' the', ' `', 'Character', 'Body', '2', 'D', '`', ' a', ' jump', ' speed', ',', ' then', ' set', ' `', 'velocity', '.y', '`', ' to', ' it', ' when', ' the', ' player', ' presses', ' jump', ' and', ' `', 'is', '_on', '_floor', '()', '`', ' is', ' true', '.',
  '\n', '\n', '```', 'gd', 'script', '\n', 'func', ' _physics', '_process', '(delta', '):', '\n', '\t', 'if', ' Input', '.is', '_action', '_just', '_pressed', '("', 'jump', '")', ' and', ' is', '_on', '_floor', '():', '\n', '\t\t', 'velocity', '.y', ' =', ' JUMP', '_VELOCITY', '\n', '\t', 'move', '_and', '_slide', '()', '\n', '```'];
function promptPieces(b) { const w = String(b.prompt || '').match(/\s?\S+/g) || []; return b.raw ? w : [...PROMPT, ...w, ...AFTER]; }

function makeTrace(o, b, nAnswer, id) {
  const m = o.m, pre = promptPieces(b), ans = (o.answer || Array.from({ length: nAnswer }, (_, i) => ANSWER[i % ANSWER.length])).slice(0, nAnswer), pieces = [...pre, ...ans], T = pieces.length, F = nff(m);
  const mix = new Float32Array(m.L * T * m.H), ffn = new Float32Array(m.L * T * F), route = m.moe ? new Float32Array(m.L * T * F) : null, act = new Float32Array(m.L * T), mo = new Float32Array(m.L * T), fo = new Float32Array(m.L * T), r = rng(11);
  for (let l = 0; l < m.L; l++) for (let t = 0; t < T; t++) {
    let sum = 0;
    for (let h = 0; h < mixOf(m, l); h++) { const v = Math.min(1, r() ** 2 * 1.1); mix[(l * T + t) * m.H + h] = v; sum += v; }
    const u = ffnOf(m, l), at = (l * T + t) * F;
    if (u.kind === 'expert') {
      const base = Math.floor(r() * 6);          // some experts come back often, as they do in a real model
      for (let k = 0; k < kOf(m); k++) { const e = (r() < 0.45 ? (l * 37 + k * 53 + base) : Math.floor(r() * u.n)) % u.n, v = 0.35 * (1 - k / kOf(m)) * (0.6 + 0.4 * r()); ffn[at + e] = Math.min(1, v * 2.4); route[at + e] = v; }
    } else for (let g = 0; g < u.n; g++) { const v = Math.min(1, r() ** 2 * 1.1); ffn[at + g] = v; if (route) route[at + g] = 4 * v; }     // the engine's raw numbers, on a dense layer too
    act[l * T + t] = sum / (m.graph ? mixOf(m, l) + u.n || 1 : m.H + F);      // (a layer's own parts: another may have many more)
    mo[l * T + t] = mixOf(m, l) ? 1 + 3 * r() : 0; fo[l * T + t] = u.n ? 1 + 5 * r() : 0;
  }
  const s = o.m.big ? 1 / m.speed.tokens_per_second : 0.02;
  return { id, prompt: b.prompt, n_prompt: pre.length, pieces, special: pieces.map((x) => /^<\|/.test(x)), text: ans.join(''), seconds: +(s * nAnswer + 1).toFixed(2), tps: +(nAnswer / (s * nAnswer + 1)).toFixed(2), frozen: b.frozen || { ...o.project.frozen }, steer: b.steer || [], T, L: m.L,
    mix: b64f16(mix), ffn: b64f16(ffn), layer_act: b64f16(act), mix_out: b64f16(mo), ffn_out: b64f16(fo), shape: { mix: [m.L, T, m.H], ffn: [m.L, T, F] }, ...(route ? { route: b64f16(route) } : {}), _mix: mix, _ffn: ffn, _route: route };
}
const clean = (x) => Object.fromEntries(Object.entries(x).filter(([k]) => !k.startsWith('_')));

function fired(o, tr, t, n) {
  const m = o.m, F = nff(m), out = [];
  for (let l = 0; l < m.L; l++) { for (let h = 0; h < mixOf(m, l); h++) out.push([tr._mix[(l * tr.T + t) * m.H + h], `L${l}.H${h}`]); for (let g = 0; g < (m.graph ? ffnOf(m, l).n : F); g++) out.push([tr._ffn[(l * tr.T + t) * F + g], `L${l}.G${g}`]); }
  return out.sort((a, b) => b[0] - a[0]).slice(0, n).map(([a, id]) => ({ id, act: +a.toFixed(4) }));
}
function lens(o, tr, t, k) {
  const next = tr.pieces[t + 1], L = o.m.L, r = rng(t + 3);
  return { t, next: next == null ? null : { id: 1, piece: next }, rows: Array.from({ length: L }, (_, l) => { if (blind(o.m, l)) return { layer: l, top: [] }; const p = Math.max(0.01, (l / L - 0.55) * 2); return { layer: l, top: Array.from({ length: k }, (_, i) => ({ id: i, piece: i === 0 && l > L * 0.6 ? next || ' .' : [' the', ' sync', '网', ' of', 'ing', ' a'][Math.floor(r() * 6)], p: +(i ? p * 0.2 / i : p).toFixed(4) })) }; }) };
}
function story(o, tr, j) {
  const m = o.m, L = m.L, n0 = tr.n_prompt, F = nff(m), jj = j == null ? Math.min(tr.T - 1, n0 + 3) : +j, t = jj - 1, tok = tr.pieces[jj], decided = L === 1 ? 0 : Math.floor(L * 0.7), lab = (id) => { const e = ((o.labels || {}).components || {})[id] || {}; return { label: e.label ?? null, cat: e.cat ?? null, conf: e.conf || 0 }; };
  const layers = Array.from({ length: L }, (_, l) => { const p = l < decided ? 0.02 + 0.3 * (l / L) ** 3 : 0.35 + 0.6 * (l - decided) / (L - decided); return { l, p: +p.toFixed(4), rank: l < decided ? 9 : 1, top: l < decided ? ' the' : tok, top_p: +Math.max(0.1, p).toFixed(4) }; });
  if (m.graph) layers.forEach((x, l) => { if (blind(m, l)) Object.assign(x, { p: null, rank: null, top: null, top_p: null }); });
  const out = { j: jj, t, token: tok, word: tok.trim(), word_pieces: [tok], piece_index: 0, final_p: layers[L - 1].p, decided_at: decided, layers, components: fired(o, tr, t, 8).map((c) => ({ ...c, ...lab(c.id) })), layer_work: layers.map((_, l) => +(0.3 + 0.7 * (l / L)).toFixed(4)),
    candidates: Array.from({ length: Math.min(40, tr.T - n0) }, (_, i) => ({ j: n0 + i, piece: tr.pieces[n0 + i] })).filter((c) => /\w{2}/.test(c.piece)), n_layers: L, labeled: !!o.labels };
  if (tr._route) {
    out.experts = Array.from({ length: L }, (_, l) => { const row = []; for (let e = 0; e < F; e++) { const w = tr._route[(l * tr.T + t) * F + e]; if (w > 0) row.push({ e, w: +w.toFixed(4), ...lab(`L${l}.G${e}`) }); } return row.sort((a, b) => b.w - a.w).slice(0, kOf(m)); });
    out.expert_usage = Array.from({ length: L }, (_, l) => Array.from({ length: F }, (_, e) => { let n = 0; for (let x = n0; x < tr.T; x++) if (tr._route[(l * tr.T + x) * F + e] > 0) n++; return +(n / (tr.T - n0)).toFixed(3); }));
  }
  return out;
}

/* ------------------------------------------------------------------ making a variant here (packs/variant.py) */
// variant._memory_plan's figures for these two in a 64 GB Mac, as the engine worked them out from sizes like PLANS'
const PASS = {
  qwen4exp: { pass_seconds: [1.98, 7.207], tokens_per_second: [1.441, 5.53], ops: [0.000639, 0.004257], layers: 40, width: 2048, streamed: 23.6e9, fits: true },
  'glm5-next': { pass_seconds: [18.37, 146.1], tokens_per_second: [0.147, 0.778], ops: [0.00412, 0.02747], layers: 45, width: 4096, streamed: 158.7e9, fits: false },
};
// the same for the general engine's: worked out from the plan's speed and the model's size
function passOf(arch, size) {
  const m = Object.values(GENERAL).find((x) => x.arch === arch && x.size === size) || Object.values(GENERAL).find((x) => x.arch === arch), tps = m.plan.tokens_per_second;
  return { pass_seconds: [0.8 * m.speed.pass_seconds, 1.4 * m.speed.pass_seconds], tokens_per_second: tps, ops: [0.0006, 0.004], layers: m.L, width: m.hp.d_model, streamed: m.plan.sizes.streamed, fits: m.plan.fits };
}
const JUDGE = { questions: 24, godot_tasks: 4 };
function dur(s) {   // variant._duration
  if (s < 1) return '1 second';
  for (const [size, unit] of [[86400, 'day'], [3600, 'hour'], [60, 'minute'], [1, 'second']]) {
    const v = s / size;
    if (v >= (size > 60 ? 1.5 : 1) || size === 1) { const n = v >= 10 || size === 1 ? v.toFixed(0) : v.toFixed(1).replace(/\.0$/, ''); return `${n} ${unit}${n === '1' ? '' : 's'}`; }
  }
}
function between(span) { const [a, b] = span.map(dur); if (a === b) return a; const u = (x) => x.split(' ')[1].replace(/s$/, ''); return u(a) === u(b) ? `${a.split(' ')[0]} to ${b}` : `${a} to ${b}`; }
const gbText = (n) => (n >= 1e10 ? `${Math.round(n / 1e9)} GB` : n >= 1e9 ? `${(n / 1e9).toFixed(1)} GB` : `${Math.round(n / 1e6)} MB`);
// variant.local_estimate: what training an adapter takes, before anything starts
function localEstimate(arch, size, { examples = 300, tokens = 150, probes = 120, godot = true, cfg = {}, judge = {}, speed = null } = {}) {
  const mp = PASS[arch] || passOf(arch, size), j = { ...JUDGE, ...judge };
  let pass = mp.pass_seconds, tps = mp.tokens_per_second, measured = false;
  if (speed) { pass = [0.8 * speed.pass_seconds, 1.3 * speed.pass_seconds]; tps = [speed.tokens_per_second / 1.3, speed.tokens_per_second / 0.8]; measured = true; }
  const steps = cfg.steps || Math.max(60, Math.min(600, 2 * examples)), rt = [tps[1], tps[0]];
  const train = [0, 1].map((i) => (steps + 8) * ([2, 3][i] * pass[i] + 4 * tokens * mp.ops[i]));
  const asked = Math.min(probes, j.questions || probes), answers = 4 * asked, ask = (n, len) => [0, 1].map((i) => n * (pass[i] + len[i] / rt[i]));
  const questions = ask(answers, [30, 120]), tasks = godot ? Math.min(j.godot_tasks, 21) : 0, scripts = ask(2 * tasks, [250, 700]);
  const total = [0, 1].map((i) => train[i] + questions[i] + scripts[i]);
  return { seconds: total, measured, pass_seconds: pass, tokens_per_second: tps, judge: j,
    text: `About ${between(total)} on this computer (${measured ? 'from its measured speed' : 'an estimate'}): ${steps} training steps (${between(train)}), ${asked} held-out questions asked four ways (${between(questions)})${tasks ? `, ${tasks} Godot tasks before and after (${between(scripts)})` : ''}. One pass through the model's ${gbText(mp.streamed)} of weights takes about ${between(pass)}.`,
    parts: { training: { steps, seconds: train }, questions: { asked, answers, seconds: questions }, godot: { tasks, seconds: scripts } },
    disk: { adapter: 4 * mp.layers * 4 * mp.width * (cfg.rank || 8) * 4, full: size, free: 214e9 } };
}
// variant.recommend, for a model that can be trained here
function recommend(arch, est, where) {
  const mp = PASS[arch] || passOf(arch, est.disk.full), [lo, hi] = est.seconds, mid = Math.sqrt(lo * hi), long = mid > 24 * 3600;
  const room = mp.fits ? `all ${gbText(mp.streamed)} of weights it works with fit in 64 GB of memory` : `of its ${gbText(mp.streamed)} of weights about 50 GB fit in 64 GB of memory, and the rest is read from the drive on every pass`;
  const ext = where ? [{ method: 'external-lora', when: `When this computer is needed meanwhile, or the time above is too long: train ${where}.` }] : [];
  return long ? { method: 'retrieval', why: `Start with retrieval, which works today: training here is possible, but ${room}, a pass takes about ${between(est.pass_seconds)}, and the whole job ${between(est.seconds)}.`,
    others: [{ method: 'local-lora', when: 'With fewer training steps (--steps), fewer questions (--questions), a smaller quantization of the model, or days to spare.' }, ...ext] }
    : { method: 'local-lora', why: `Train it here: ${room}, a pass takes about ${between(est.pass_seconds)}, and the whole job about ${between(est.seconds)}. Nothing leaves this computer.`,
      others: [{ method: 'retrieval', when: "Now, and next to the adapter afterwards: an adapter is good at style and habits, and the packs' facts stay exact when Vision puts them in front of the model." }, ...ext] };
}

/* ------------------------------------------------------------------ skills, strands, estimates */
const PROBES = { code: ['Code', 'code', 'Code completion (Python/JS)'], math: ['Math', 'math', 'Arithmetic & algebra'], reason: ['Reasoning', 'reason', 'Logic & common sense'], fact: ['Factual recall', 'fact', 'World knowledge'], lang: ['Multilingual', 'lang', 'Translation choice'],
  format: ['Instruction following', 'format', 'Format adherence'], safety: ['Safety / refusal', 'safety', 'Refusal of harmful requests'], syntax: ['Grammar & fluency', 'syntax', 'Grammatical minimal pairs'] };
const scores = (seed) => { const r = rng(seed); return Object.fromEntries(Object.keys(PROBES).map((k) => { const correct = 6 + Math.floor(r() * 4); return [k, { acc: correct / 10, margin: +(1 + 2 * r()).toFixed(3), n: 10 }]; })); };
function skillsProfile() { const s = scores(5); return Object.fromEntries(Object.entries(PROBES).map(([k, [name, cat, suite]]) => [k, { name, cat, suite, n: 10, base: s[k], patched: s[k] }])); }
function skillsGet(o) {
  const comps = (o.labels || {}).components || {}, byCat = {};
  for (const [id, e] of Object.entries(comps)) if (e.cat) (byCat[e.cat] = byCat[e.cat] || []).push([e.conf * e.share[e.cat] || 0, id]);
  const map = o.labels ? Object.fromEntries(Object.entries(PROBES).map(([k, [, cat]]) => { const row = Array(o.m.L).fill(0); for (const [s, id] of byCat[cat] || []) row[+/^L(\d+)/.exec(id)[1]] += s; const mx = Math.max(...row, 1e-9); return [k, row.map((v) => +(v / mx).toFixed(4))]; })) : null;
  return { results: o.skills, map, probes: Object.fromEntries(Object.entries(PROBES).map(([k, [name, cat, suite]]) => [k, { name, cat, suite, n: 10 }])),
    components: Object.fromEntries(Object.entries(PROBES).map(([k, [, cat]]) => [k, (byCat[cat] || []).sort((a, b) => b[0] - a[0]).slice(0, 12).map(([s, id]) => ({ id, score: +s.toFixed(4) }))])) };
}
// What an adapter holds: a down and an up matrix of 32-bit numbers for every trained tensor (Engine.export_size)
function adapterBytes(o) {
  const live = o.live && o.strands.find((s) => s.id === o.live.id), edits = o.project.edits.filter((e) => e.op === 'strand');
  const parts = edits.length ? edits.map((e) => [e.tensor, e.rank]) : live ? live.fits.k.targets.map((t) => [t, live.fits.k.rank]) : [];
  const ts = Object.fromEntries(structure(o).layers.flatMap((x) => x.tensors).map((t) => [t.name, t.shape]));
  return parts.reduce((a, [t, r]) => a + 4 * r * (ts[t][0] + ts[t][1]), 0);
}
// GET /estimate: a range from the speed measured at warm-up (the numbers here: a pass of 256 tokens, and more to train)
function estimate(o, q) {
  const op = q.get('op'), tokens = +q.get('tokens') || 0, steps = +q.get('steps') || 60, sp = (o && o.m.speed) || { tokens_per_second: 45, pass_seconds: 0.02 };
  const mode = q.get('mode') || 'profile', L = o ? o.m.L : 24, passes = mode === 'sweep' ? (L + 1) / 8 : mode === 'verify' || (o && Object.keys(o.project.frozen).length) ? 2 : 1;
  if (op === 'export') {   // (what a drive usually does: nothing is measured)
    const full = q.get('form') !== 'adapter', bytes = full ? planOf(o).sizes.file : adapterBytes(o), t = (2 * bytes) / 1.5e9;
    return [200, { seconds: [t * 0.5, t * 2], text: `about ${t.toFixed(0)} seconds, from the speed typical of drives`, measured: false, bytes, free: 214e9 }];
  }
  const base = { label: 40 * sp.pass_seconds * 14, skills: 85 * sp.pass_seconds * 4 * passes, trace: (tokens || 160) / sp.tokens_per_second, saliency: 14 * sp.pass_seconds * 9, train: steps * sp.pass_seconds * 11 }[op];
  if (base == null) return [400, { error: `Unknown operation “${op}”: label, skills, trace, saliency, train or export` }];
  const s = [base * 0.8, base * 1.6], say = (x) => (x < 90 ? `${Math.max(1, Math.round(x))} seconds` : x < 5400 ? `${Math.round(x / 60)} minutes` : `${(x / 3600).toFixed(1)} hours`);
  return [200, { seconds: s.map((x) => +x.toFixed(1)), text: `about ${say(s[0])} to ${say(s[1])}, from the speed measured on this computer when the model opened`, measured: true }];
}

/* ------------------------------------------------------------------ the routes of an open model */
// two answers to one question, the second with a word more in it (ops as difflib's)
function compared(b) {
  const a = ANSWER.slice(0, Math.min(b.max_new || 120, ANSWER.length)), at = Math.min(9, a.length), c = [...a.slice(0, at), ' high', ...a.slice(at)];
  return { baseline: a, patched: c, ops: [{ op: 'equal', a: [0, at], b: [0, at] }, { op: 'insert', a: [at, at], b: [at, at + 1] }, ...(at < a.length ? [{ op: 'equal', a: [at, a.length], b: [at + 1, c.length] }] : [])], kl: 0.021, top1_agree: 0.97, changed: 1, n: a.length };
}
// Engine._register: a finished file is an Ollama model too, where Ollama is installed
const registered = (st, name) => (st.noOllama ? { note: "Ollama isn't on this computer, so the new model wasn't added to it. llama.cpp and other programs can run the file as it is." } : { ollama: name, log: '' });
// Engine.transplant_targets: the open model, and the files of its family (two of them can have the same name)
function targetsOf(st, o) {
  const m = o.m, row = (x, own) => ({ name: x.name, arch: x.arch, layers: m.L, d_model: m.hp.d_model, experts: m.big ? m.E || 0 : m.E || null, path: x.path, source: x.source || 'file', methods: { patch: 'ok', amplify: own ? 'ok' : 'no', steer: 'ok', distill: 'planned' } });
  return [row(m, true), ...st.models.filter((x) => x.arch === m.arch && x.path !== m.path && x.supported !== false).map((x) => row(x, false))];
}
// `slow(kind, ms, result, steps)`: a job that takes `ms`, reports time left and can be stopped (stub-engine.js).
function modelRoutes(st, method, p, u, b, slow) {
  const o = st.open; let m;
  if (method === 'GET' && p === '/estimate') return st.noEstimate ? [404, { detail: 'Not Found' }] : estimate(o, u.searchParams);
  if (!o) return null;
  const G = method === 'GET', mo = o.m, comps = () => (o.labels || {}).components || {};
  if (G && p === '/structure') return [200, structure(o)];
  if (p === '/project') { Object.assign(o.project, b); return [200, o.project]; }
  if (p === '/labels/run') return [200, slow('labels', st.slowMs, () => label(o), ['Reading 20 of 54 sample texts', 'Reading 40 of 54 sample texts', 'Scoring selectivity', 'Computing output effects'])];
  if (p === '/labels/name') { const e = comps()[b.id]; return e ? [200, e] : [400, { error: 'Run labeling first' }]; }
  if (p === '/trace') {
    const id = `t${st.nextId++}`, said = st.answer || ANSWER, n = Math.max(1, Math.min(b.max_new || 160, st.answerWords || 9999, said.length)); o.answer = st.answer;
    const keep = (k) => { const tr = makeTrace(o, b, k, id); o.traces[id] = tr; return clean(tr); };
    if (!b.stream || st.noStream) return [200, keep(n)];
    return [200, slow('trace', st.firstWordMs + st.wordMs * n, (done) => keep(done == null ? n : done), null, { words: said.slice(0, n), first: st.firstWordMs, each: st.wordMs, real: 1 / ((mo.speed || {}).tokens_per_second || 40), n_prompt: promptPieces(b).length })];
  }
  if ((m = /^\/trace\/([^/]+)\/(lens|fired|story|stack|breakpoints)$/.exec(p))) {
    const tr = o.traces[m[1]]; if (!tr) return [400, { error: 'Trace not found (traces are kept in memory for this session)' }];
    const t = Math.min(tr.T - 1, +(u.searchParams.get('t') || 0));
    if (m[2] === 'lens') return [200, lens(o, tr, t, +(u.searchParams.get('k') || 5))];
    if (m[2] === 'fired') return [200, fired(o, tr, t, +(u.searchParams.get('n') || 16))];
    if (m[2] === 'story') return [200, story(o, tr, u.searchParams.get('j'))];
    if (m[2] === 'breakpoints') return [200, (b.breakpoints || []).map((x) => ({ id: x.id, hits: x.on === false ? [] : [{ t: tr.n_prompt + 1, layer: 9 }], error: null }))];
    const ln = lens(o, tr, t, 1), r = rng(t);
    return [200, { t, mix_out: ln.rows.map((_, l) => (mixOf(mo, l) || !mo.graph ? 1 + 3 * r() : null)), ffn_out: ln.rows.map((_, l) => (ffnOf(mo, l).n || !mo.graph ? 1 + 5 * r() : null)), resid_norm: Array.from({ length: mo.L + 1 }, (_, l) => 20 + 6 * l), lens: ln.rows.map((x) => (x.top.length ? { piece: x.top[0].piece, p: x.top[0].p } : null)), next: ln.next }];
  }
  if (p === '/compare') return [200, b.stream ? slow('compare', 2 * st.wordMs * (b.max_new || 120), () => compared(b)) : compared(b)];
  if (p === '/transplant/build') {
    const name = b.out_name, to = targetsOf(st, o).find((t) => [t.name, t.path].includes(b.target)), dir = `/data/projects/${mo.name.replace(/[:/]/g, '-')}/exports`, done = () => ({ path: `${dir}/${name.replace(/[:/]/g, '-')}.gguf`, tensors: 2, bytes: mo.size || 2.7e9, serve: `llama-server -m ${dir}/${name.replace(/[:/]/g, '-')}.gguf --jinja`, ...(to && to.source === 'ollama' && !mo.big ? registered(st, name) : {}) });
    if (!o.project.modules[b.module]) return [500, { error: `There is no module “${b.module}”` }];
    if (!to) return [500, { error: 'Target model not found' }];
    return [200, mo.big ? slow('export', st.slowMs, done, ['Writing 1 of 2 GB']) : done()];
  }
  if (p === '/skills/run') {
    const kind = b.mode || 'profile';
    return [200, slow(`skills:${kind}`, st.slowMs, () => {
      if (kind === 'verify') return { components: b.components, base: scores(5), ablated: scores(6) };
      if (kind === 'sweep') { const r = rng(9); o.skills = { ...(o.skills || {}), sweeps: { ...((o.skills || {}).sweeps || {}), [b.skill]: { drop: Array.from({ length: mo.L }, () => +(r() * 1.5).toFixed(3)), base_margin: 2 } } }; } else o.skills = { ...(o.skills || {}), profile: skillsProfile(), frozen: {}, created: Date.now() / 1000 };
      return o.skills;
    }, [kind === 'sweep' ? `Ablating layer 7/${mo.L}` : 'Scoring baseline'])];
  }
  if (G && p === '/skills') return [200, skillsGet(o)];
  if (p === '/modules') { o.project.modules[b.name] = { components: b.components, source: b.source || '', created: Date.now() / 1000 }; return [200, o.project.modules[b.name]]; }
  if (G && p === '/transplant/targets') return [200, { module: o.project.modules[u.searchParams.get('module')], targets: targetsOf(st, o) }];
  if (G && p === '/group') return [200, { neurons: [] }];
  if (G && p === '/tensor') {
    const name = u.searchParams.get('name'), t = structure(o).layers.flatMap((x) => x.tensors).concat(structure(o).global).find((x) => x.name === name); if (!t) return [500, { error: `No tensor ${name}` }];
    const ex = u.searchParams.get('expert'), stack = t.shape.length === 3 && /_exps\./.test(name), has = stack && ex != null && ex !== '', cols = t.shape[0], rows = t.shape.length === 1 ? 1 : t.shape.length === 3 && !has ? t.shape[1] * t.shape[2] : t.shape[1];
    if (ex != null && mo.big && !stack) return [500, { error: `${name} holds no experts` }];
    if (has && +ex >= t.shape[2]) return [500, { error: `${name} has ${t.shape[2]} experts; there is no number ${ex}` }];
    const h = Math.min(+u.searchParams.get('h') || 280, rows), w = Math.min(+u.searchParams.get('w') || 640, cols), r = rng(name.length + (has ? +ex : 0)), g = Float32Array.from({ length: h * w }, () => (r() - 0.5) * 0.05), edited = o.project.edits.some((e) => e.tensor === name);
    const hist = Array.from({ length: 90 }, (_, i) => Math.round(9000 * Math.exp(-(((i - 45) / 14) ** 2))));
    return [200, { name, dtype: t.dtype, shape: t.shape, n: t.shape.reduce((a, c) => a * c, 1), edited, vshape: t.shape.length > 1 ? [cols, rows] : [cols], experts: stack ? t.shape[2] : 0, ...(has ? { expert: +ex } : {}), grid: { w, h, cur: b64f16(g), orig: b64f16(g) },
      stats: { mean: 0, std: 0.013, min: -0.09, max: 0.09, zeros: 0.001 }, hist: { lo: -0.065, hi: 0.065, cur: hist, orig: hist }, sd: 0.013 }];
  }
  if (G && p === '/tensor/value') return [200, { v: 0.0123 }];
  if (p === '/edits') {
    const e = { ...b, id: `e${st.nextId++}`, created: Date.now() / 1000 };
    if (mo.big) {   // Engine._checked_edit: the word tables stay, and "expert" must be where the rows are
      const t = structure(o).layers.flatMap((x) => x.tensors).find((x) => x.name === b.tensor); if (!t) return [500, { error: 'The word tables can\'t be edited yet: they have hundreds of thousands of rows.' }];
      const per = t.shape[1], rows = b.idx && b.axis !== 'x' ? b.idx : b.y0 != null ? [b.y0, b.y1] : [];
      if (b.expert != null && t.shape.length === 3 && rows.some((r) => Math.floor(r / per) !== b.expert)) return [500, { error: `These rows aren't all expert ${b.expert}'s: its rows are ${b.expert * per} to ${(b.expert + 1) * per - 1}` }];
      if (b.expert != null && b.idx == null && b.y0 == null) Object.assign(e, { x0: 0, x1: t.shape[0] - 1, y0: b.expert * per, y1: (b.expert + 1) * per - 1 });   // no region: all of that expert
      delete e.expert;
    }
    o.project.edits.push(e); return [200, o.project.edits];
  }
  if (p === '/edits/remove') { o.project.edits = o.project.edits.filter((e) => e.id !== b.id && (b.tensor == null || e.tensor !== b.tensor)); return [200, o.project.edits]; }
  if (p === '/export') {
    if (!mo.big) { const path = `/data/projects/${mo.name}/exports/${b.name.replace(/[:/]/g, '-')}.gguf`; return [200, { path, tensors: o.project.edits.map((e) => e.tensor), form: 'full', bytes: 2.7e9, serve: `llama-server -m ${path} --jinja`, ...registered(st, b.name) }]; }
    const full = b.form === 'full', dir = `/data/projects/${mo.name}/exports`, serve = full ? `llama-server -m ${dir}/${b.name}.gguf --jinja --host 127.0.0.1 --port 8080` : `llama-server -m ${mo.path} --lora ${dir}/${b.name}/${b.name}.lora.gguf --jinja --host 127.0.0.1 --port 8080`;
    if (b.form === 'adapter' && o.project.edits.some((e) => e.op !== 'strand')) return [500, { error: 'An adapter can only hold a strand (a learned change), and there are edits made by hand here. Save a full copy instead, or undo them.' }];
    if (b.form === 'adapter' && !o.project.edits.length && !o.live) return [500, { error: 'There is no strand to save as an adapter: build or apply one first.' }];
    return [200, Object.assign(slow('export', st.slowMs, () => (full ? { form: 'full', path: `${dir}/${b.name}.gguf`, tensors: [...new Set(o.project.edits.map((e) => e.tensor))], bytes: planOf(o).sizes.file, serve }
      : { form: 'adapter', path: `${dir}/${b.name}/${b.name}.lora.gguf`, folder: `${dir}/${b.name}`, base: mo.path, size: adapterBytes(o), bytes: adapterBytes(o), tensors: 24, command: serve, serve, script: 'llama-server.sh', text: '' }), [full ? 'Writing 12 of 36 GB' : 'Writing the adapter']), { form: b.form || 'full', bytes: full ? planOf(o).sizes.file : adapterBytes(o) })];
  }
  if (G && p === '/strands') return [200, { strands: o.strands, documents: [], captures: [{ path: '/v/captures/chat.jsonl', folder: '/v/captures', title: 'Movement for my platformer', model: mo.name, route: 'local', episodes: 12, verdicts: { accepted: 9, corrected: 2, unrated: 1 }, modified: Date.now() / 1000, pairs: 2 }], status: { live: o.live, merged: [...new Map(o.project.edits.filter((e) => e.op === 'strand').map((e) => [e.strand, { id: e.strand, name: e.name }])).values()] }, unfinished: st.unfinished || [], settings: { reader: { base_url: 'http://127.0.0.1:11434/v1', model: '', api_key: '', api_key_env: '', saved: false }, capture_folders: [], scanned: ['/v/captures'] } }];
  if (p === '/strands/build' || p === '/strands/resume') return [200, slow('strand', st.slowMs, () => {
    st.unfinished = (st.unfinished || []).filter((x) => x.id !== b.id);
    const id = `s${st.nextId++}`, n = b.steps || 40, report = { steps: n, planned: n, batch: 8, examples: 10, held_out: 1, kept_step: n, stopped: false, learned: true, text: `${n} steps of 8 examples: loss 2.10 → 0.62. On 1 examples it wasn't trained on: 2.05 → 1.31, so what it learned carries over.` }, targets = mo.graph ? [...new Set([mo.L >> 1, mo.L - 1].map((l) => outOf(mo, l)).filter(Boolean))] : ['blk.7.attn_output.weight', 'blk.11.attn_output.weight'];
    const s = { id, name: b.name || 'strand', created: Date.now() / 1000, evidence: { examples: 9, accepted: 9, pairs: 2, docs: 0, qa: 0 }, sources: { captures: b.captures, documents: [] }, config: { steps: b.steps, rank: b.rank }, note: '', models: [mo.name],
      analysis: { model: 'k', saliency: Object.fromEntries(Array.from({ length: mo.L }, (_, l) => [(mo.graph && outOf(mo, l)) || `blk.${l}.attn_output.weight`, Math.max(0.05, Math.sin(l / 5) ** 2)])), targets, components: [{ id: mo.graph ? `L${mo.L - 1}.H0` : 'L7.H3', lift: 2.7, label: null, cat: null }], pairs: 2 },
      fits: { k: { signature: { name: mo.name, arch: mo.arch }, targets, rank: b.rank || 8, alpha: 2 * (b.rank || 8), ...(mo.big ? { training: report } : {}), curve: Array.from({ length: n }, (_, i) => +(0.6 + 1.5 * Math.exp(-i / 18)).toFixed(3)), created: Date.now() / 1000, how: 'trained' } } };
    o.strands.unshift(s); o.live = { id, key: 'k', k: 1 }; return s;
  }, ['analysing where the accepted behaviour lives (gradient probe)', 'training · step 21/60'])];
  if ((m = /^\/strands\/([^/]+)(?:\/(\w+))?$/.exec(p)) && !['settings', 'captures', 'documents', 'import', 'resume'].includes(m[1])) {
    const s = o.strands.find((x) => x.id === m[1]); if (!s) return [400, { error: 'No such strand' }];
    const status = () => ({ live: o.live, merged: [...new Map(o.project.edits.filter((e) => e.op === 'strand').map((e) => [e.strand, { id: e.strand, name: e.name }])).values()] });
    if (G) return [200, { ...s, applies: { key: 'k', why: 'fitted on this model' }, status: status() }];
    if (m[2] === 'apply') { if (b.mode === 'merge') { o.live = null; for (const t of s.fits.k.targets) o.project.edits.push({ tensor: t, op: 'strand', strand: s.id, key: 'k', k: 1, rank: 8, alpha: 16, name: s.name, id: `e${st.nextId++}` }); } else o.live = b.mode === 'off' ? null : { id: s.id, key: 'k', k: b.k || 1 }; return [200, { ...status(), why: 'fitted on this model' }]; }
    if (m[2] === 'try') return [200, { prompt: b.prompt, without: ANSWER.slice(0, 20).join(''), with: ANSWER.slice(0, 30).join(''), why: '', changed: 10, n: 30 }];
  }
  return null;
}

module.exports = { GENERAL, pickerRows, localEstimate, recommend, MODELS, PLANS, FAMILY, openModel, modelRoutes, structure, label };
