// More models for the stand-in engine (stub-big.js): the kinds the general engine runs (llama.cpp's own graph, followed
// step by step: /structure says engine "graph"), with the keys the screens read for them.
//
//   llama   a plain dense model that fits in memory            deep    a dense one of 126 layers, read from the drive
//   mamba   no heads, no attention pattern, no FFN              rwkv    memory-style layers with heads
//   hybrid  118 layers that each hold ONE part (memory, attention or an ordinary network)
//   both    every layer looks back AND keeps a memory: two kinds of parts side by side (mixer.parts)
//   pair    the same as the real Falcon-H1 has it: heads beside heads, some that look back and some that keep a memory
//   lfm     blending (convolution) layers and attention, with experts after the first layers
//   k3      93 layers of 896 experts, read from the drive       odd     what a layer can lack: heads, FFN, lens, all three;
//   one     a single layer with a single head                           and a type of layer the screens have never heard of
//
// Names of weights are llama.cpp's; sizes are those of real models where they are known to us, else invented; every
// activation, label and time is invented.
//
// What /structure says about such a model, beyond the five hand-written families' keys:
//   engine "graph" · layer_types {code: {short, name, plain, word?, back?}} · family {name, kind, plain}
//   layers[i]: type, mixer {n, dim, unit "head"|"channel"|"group", parts? [{n, dim, unit, back}]} (n may be 0), pattern, lens,
//   ffn {n, kind "cluster"|"expert"|"none", k?, size?}, window (null: it doesn't look back), why {mixer?, pattern?, lens?, ffn?,
//   experts?} · limits {look, text} (how long a text the engine looks inside) · chat {own, problem, thinks}
//   causal false (reads the whole text at once)
'use strict';
const GB = 1e9, GIB = 1024 ** 3;

// the engine's own words for the kinds of layers (graph/general.py LAYER_TYPES, engine.py _layer_types)
const TYPES = {
  attn: { short: 'A', name: 'Full attention', plain: 'Looks directly at any earlier word it finds useful.' },
  mla: { short: 'M', name: 'Multi-head latent attention (MLA)', plain: 'Looks at the earlier words themselves, through a compressed copy of them.' },
  kda: { short: 'K', name: 'Kimi Delta Attention (KDA)', plain: 'Keeps a small running memory for each of its heads instead of reading the text again.' },
  ssm: { short: 'SSM', name: 'State space (Mamba)', plain: 'Keeps a running summary of the text and updates it with every word.' },
  rwkv: { short: 'R', name: 'RWKV time mixing', plain: 'Keeps a running summary of the text that fades with time.' },
  conv: { short: 'C', name: 'Short convolution', plain: 'Blends each word with the few words just before it.' },
  none: { short: 'FFN', name: 'No mixer', plain: 'Works on each word by itself, without looking at the others.' },
};
const pick = (...codes) => Object.fromEntries(codes.map((c) => [c, TYPES[c]]));
// a layer's weights, named and shaped as in a GGUF (shape[0] is a row's length)
const weights = (l, q, list) => list.map(([n, ...shape]) => ({ name: `blk.${l}.${n}${/\.|^ssm_a$|^ssm_d$/.test(n) ? '' : '.weight'}`, dtype: shape.length === 1 || /norm|conv1d|inp|lerp|_scale|res_score|^ssm_a$/.test(n) ? 'F32' : q, shape }));
const attention = (D, H, KV, h) => [['attn_norm', D], ['attn_q', D, H * h], ['attn_k', D, KV * h], ['attn_v', D, KV * h], ['attn_output', H * h, D]];
const network = (D, F) => [['ffn_norm', D], ['ffn_gate', D, F], ['ffn_up', D, F], ['ffn_down', F, D]];
const experts = (D, F, E, shared) => [['ffn_norm', D], ['ffn_gate_inp', D, E], ['exp_probs_b.bias', E], ...(shared ? [['ffn_gate_shexp', D, shared], ['ffn_up_shexp', D, shared], ['ffn_down_shexp', shared, D]] : []), ['ffn_gate_exps', D, F, E], ['ffn_up_exps', D, F, E], ['ffn_down_exps', F, D, E]];
const heads = (n, dim) => ({ n, dim, unit: 'head' });
const fits = (size, tps, more) => ({ budget: 47e9, total_memory: 64 * GIB, usable: 51e9, refused: false, estimate: true, fits: true, read_per_token: 0, read_per_token_max: 0, tokens_per_second: tps, prompt_seconds: [0, 1], drive: [2e9, 6e9], drive_measured: false,
  sizes: { experts: 0, active: 0, always: size, rows: 0, unused: 0, resident: 8192, streamed: size, file: size, weights_always: size, weights_active: 0, layers: 1 },
  text: `The ${gb(size)} of weights this model works with fit in this Mac’s 64 GB of memory, so after their first use nothing is read again.${more || ''} Estimated speed: ${tps[0]} to ${tps[1]} tokens per second.` });
const reads = (size, each, tps, wait) => ({ budget: 47e9, total_memory: 64 * GIB, usable: 51e9, refused: false, estimate: true, fits: false, read_per_token: each * 0.8, read_per_token_max: each, tokens_per_second: tps, prompt_seconds: wait, drive: [2.5e9, 7e9], drive_measured: false,
  sizes: { experts: size * 0.9, active: each, always: size * 0.1, rows: 0, unused: 0, resident: 30e6, streamed: size, file: size, weights_always: size * 0.1, weights_active: each, layers: 1 },
  text: `This model works with ${gb(size)} of weights and 48 GB fit in this Mac’s 64 GB of memory, so it reads up to ${gb(each)} from the drive for every token. Estimated speed: ${tps[0]} to ${tps[1]} tokens per second, and about ${wait[0]} to ${wait[1]} seconds more for the first word after a long prompt.` });
function gb(n) { return n >= 1e10 ? `${Math.round(n / 1e9)} GB` : `${(n / 1e9).toFixed(1)} GB`; }

const nemotron = (l) => (l === 117 || l % 12 === 11 ? 'attn' : l % 2 ? 'none' : 'ssm');
const GENERAL = {
  llama: { name: 'Llama-3.1-8B-Instruct-Q4_K_M', arch: 'llama', size: 4.9 * GB, params: 8.03e9, L: 32, group: 598, quant: 'Q4_K_M',
    hp: { layers: 32, d_model: 4096, ffn: 14336, heads: 32, kv_heads: 8, head_dim: 128, vocab: 128256, context: 131072 },
    family: { name: 'Llama', kind: 'dense', plain: 'A classic transformer. Every word goes through every part. Every layer can look back at any earlier word.' }, types: pick('attn'),
    layer: () => ({ type: 'attn', mixer: heads(32, 128), pattern: true, lens: true, window: 0, ffn: { n: 24, kind: 'cluster' } }),
    shapes: (l) => weights(l, 'Q4_K', [...attention(4096, 32, 8, 128), ...network(4096, 14336)]), speed: { tokens_per_second: 21, pass_seconds: 0.09 }, plan: fits(4.9 * GB, [14, 30]) },
  deep: { name: 'Llama-3.1-405B-Instruct-Q4_K_M', arch: 'llama', size: 243 * GB, params: 405e9, L: 126, group: 2219, split: 6, quant: 'Q4_K_M',
    hp: { layers: 126, d_model: 16384, ffn: 53248, heads: 128, kv_heads: 8, head_dim: 128, vocab: 128256, context: 131072 },
    family: { name: 'Llama', kind: 'dense', plain: 'A classic transformer. Every word goes through every part. Every layer can look back at any earlier word.' }, types: pick('attn'),
    layer: () => ({ type: 'attn', mixer: heads(128, 128), pattern: true, lens: true, window: 0, ffn: { n: 24, kind: 'cluster' } }),
    shapes: (l) => weights(l, 'Q4_K', [...attention(16384, 128, 8, 128), ...network(16384, 53248)]), speed: { tokens_per_second: 0.021, pass_seconds: 48 }, plan: reads(243 * GB, 195 * GB, [0.013, 0.034], [30, 78]) },
  mamba: { name: 'falcon-mamba-7b-instruct-Q4_K_M', arch: 'mamba', traceF: 24, size: 4.2 * GB, params: 7.27e9, L: 64, group: 1, quant: 'Q4_K_M',
    hp: { layers: 64, d_model: 4096, ffn: 0, ssm_state: 16, vocab: 65024, context: 1048576 },
    family: { name: 'Mamba', kind: 'hybrid', plain: 'A model that takes notes instead of looking back: it never rereads the text, so long texts cost it no more than short ones. Every layer keeps a running summary of the text.' }, types: pick('ssm'),
    layer: () => ({ type: 'ssm', mixer: { n: 1024, dim: 8, unit: 'group' }, pattern: false, lens: true, window: null, ffn: { n: 0, kind: 'none' } }),
    shapes: (l) => weights(l, 'Q4_K', [['attn_norm', 4096], ['ssm_in', 4096, 16384], ['ssm_conv1d', 4, 8192], ['ssm_conv1d.bias', 8192], ['ssm_x', 8192, 288], ['ssm_dt', 256, 8192], ['ssm_dt.bias', 8192], ['ssm_a', 16, 8192], ['ssm_d', 8192], ['ssm_out', 8192, 4096]]), speed: { tokens_per_second: 9, pass_seconds: 0.4 }, plan: fits(4.2 * GB, [6, 14]) },
  rwkv: { name: 'rwkv7-g1-2.9b-Q8_0', arch: 'rwkv7', size: 3.2 * GB, params: 2.95e9, L: 32, group: 427, quant: 'Q8_0',
    hp: { layers: 32, d_model: 2560, ffn: 10240, heads: 40, head_dim: 64, vocab: 65536, context: 1048576 },
    family: { name: 'RWKV7', kind: 'hybrid', plain: 'A model that takes notes instead of looking back: it never rereads the text, so long texts cost it no more than short ones. Every layer keeps a running summary of the text.' }, types: pick('rwkv'),
    layer: () => ({ type: 'rwkv', mixer: heads(40, 64), pattern: false, lens: true, window: null, ffn: { n: 24, kind: 'cluster' } }),
    shapes: (l) => weights(l, 'Q8_0', [['attn_norm', 2560], ['time_mix_lerp_fused', 2560, 1, 1, 6], ['time_mix_receptance', 2560, 2560], ['time_mix_key', 2560, 2560], ['time_mix_value', 2560, 2560], ['time_mix_w0', 2560], ['time_mix_w1', 2560, 96], ['time_mix_w2', 96, 2560], ['time_mix_a0', 2560], ['time_mix_a1', 2560, 96], ['time_mix_a2', 96, 2560],
      ...(l ? [['time_mix_v0', 2560], ['time_mix_v1', 2560, 64], ['time_mix_v2', 64, 2560]] : []), ['time_mix_g1', 2560, 320], ['time_mix_g2', 320, 2560], ['time_mix_k_k', 2560], ['time_mix_k_a', 2560], ['time_mix_r_k', 2560], ['time_mix_ln', 2560], ['time_mix_ln.bias', 2560], ['time_mix_output', 2560, 2560],
      ['attn_norm_2', 2560], ['channel_mix_lerp_k', 2560, 1, 1], ['channel_mix_key', 2560, 10240], ['channel_mix_value', 10240, 2560]]), speed: { tokens_per_second: 24, pass_seconds: 0.2 }, plan: fits(3.2 * GB, [16, 34]) },
  both: { name: 'Falcon-H1-7B-Instruct-Q4_K_M', arch: 'falcon-h1', size: 4.6 * GB, params: 7.59e9, L: 44, group: 512, quant: 'Q4_K_M',
    hp: { layers: 44, d_model: 3072, ffn: 12288, heads: 12, kv_heads: 2, head_dim: 128, vocab: 130049, context: 262144 },
    family: { name: 'Falcon H1', kind: 'hybrid', plain: 'Reads the text in two ways at once. Every layer can look back at any earlier word and keeps a running summary of the text.' }, types: pick('attn'),
    layer: () => ({ type: 'attn', mixer: { n: 24, dim: 128, unit: 'head', parts: [{ n: 12, dim: 128, unit: 'head', back: true }, { n: 12, dim: 256, unit: 'group', back: false }] }, pattern: true, lens: true, window: 0, ffn: { n: 24, kind: 'cluster' } }),
    shapes: (l) => weights(l, 'Q4_K', [...attention(3072, 12, 2, 128), ['ssm_in', 3072, 6400], ['ssm_conv1d', 4, 3328], ['ssm_conv1d.bias', 3328], ['ssm_dt.bias', 24], ['ssm_a', 1, 24], ['ssm_d', 1, 24], ['ssm_out', 3072, 3072], ...network(3072, 12288)]), speed: { tokens_per_second: 11, pass_seconds: 0.25 }, plan: fits(4.6 * GB, [7, 15]) },
  pair: { name: 'Falcon-H1-0.5B-Instruct-Q8_0', arch: 'falcon-h1', size: 0.56 * GB, params: 0.52e9, L: 36, group: 85, quant: 'Q8_0',
    hp: { layers: 36, d_model: 1024, ffn: 2048, heads: 8, kv_heads: 2, head_dim: 128, vocab: 32784, context: 16384 },
    family: { name: 'Falcon H1', kind: 'hybrid', plain: 'Reads the text in two ways at once. Every layer can look back at any earlier word and keeps a running summary of the text.' }, types: pick('attn'),
    layer: () => ({ type: 'attn', mixer: { n: 32, dim: 128, unit: 'head', parts: [{ n: 8, dim: 128, unit: 'head', back: true }, { n: 24, dim: 64, unit: 'head', back: false }] }, pattern: true, lens: true, window: 0, ffn: { n: 24, kind: 'cluster' } }),
    shapes: (l) => weights(l, 'Q8_0', [...attention(1024, 8, 2, 128), ['ssm_in', 1024, 3608], ['ssm_conv1d', 4, 2048], ['ssm_conv1d.bias', 2048], ['ssm_dt.bias', 24], ['ssm_a', 1, 24], ['ssm_d', 1, 24], ['ssm_out', 1536, 1024], ...network(1024, 2048)]), speed: { tokens_per_second: 155.391, pass_seconds: 0.03 }, plan: fits(0.56 * GB, [97, 212]) },
  hybrid: { name: 'Nemotron-H-56B-Base-8K-Q4_K_M', arch: 'nemotron_h', size: 33.6 * GB, params: 56e9, L: 118, group: 1366, quant: 'Q4_K_M',
    hp: { layers: 118, d_model: 8192, ffn: 32768, heads: 64, kv_heads: 8, head_dim: 128, vocab: 131072, context: 8192 },
    family: { name: 'Nemotron H', kind: 'hybrid', plain: 'Mixes three kinds of layers. 10 layers can look back at any earlier word; 59 layers keep a running summary of the text; 49 layers think about each word on its own.' }, types: pick('ssm', 'none', 'attn'),
    layer: (l) => ({ ssm: { type: 'ssm', mixer: heads(256, 64), pattern: false, lens: true, window: null, ffn: { n: 0, kind: 'none' } }, attn: { type: 'attn', mixer: heads(64, 128), pattern: true, lens: true, window: 0, ffn: { n: 0, kind: 'none' } },
      none: { type: 'none', mixer: { n: 0, dim: 0, unit: 'head' }, pattern: false, lens: true, window: null, ffn: { n: 24, kind: 'cluster' } } })[nemotron(l)],
    shapes: (l) => weights(l, 'Q4_K', { attn: attention(8192, 64, 8, 128), none: [['attn_norm', 8192], ['ffn_up', 8192, 32768], ['ffn_down', 32768, 8192]],
      ssm: [['attn_norm', 8192], ['ssm_in', 8192, 37120], ['ssm_conv1d', 4, 20480], ['ssm_conv1d.bias', 20480], ['ssm_dt.bias', 256], ['ssm_a', 1, 256], ['ssm_d', 1, 256], ['ssm_norm', 2048, 8], ['ssm_out', 16384, 8192]] }[nemotron(l)]), speed: { tokens_per_second: 1.9, pass_seconds: 1.1 }, plan: fits(33.6 * GB, [1.2, 3.1]) },
  lfm: { name: 'LFM2-8B-A1B-Q4_K_M', arch: 'lfm2moe', size: 5.1 * GB, params: 8.3e9, L: 24, K: 4, group: 299, quant: 'Q4_K_M',
    hp: { layers: 24, d_model: 2048, ffn: 7168, heads: 32, kv_heads: 8, head_dim: 64, vocab: 65536, experts: 32, experts_per_token: 4, expert_ffn: 1792, dense_layers: 2, context: 128000 },
    family: { name: 'LFM2 MoE', kind: 'moe', plain: 'A mixture of experts: 22 of the 24 layers have a pool of 32 small specialist networks and a router that sends each word to 4 of them. 6 layers can look back at any earlier word; the others blend each word with the few just before it.' }, types: pick('conv', 'attn'),
    layer: (l) => ({ ...(l % 4 === 2 ? { type: 'attn', mixer: heads(32, 64), pattern: true, window: 0 } : { type: 'conv', mixer: { n: 512, dim: 4, unit: 'group' }, pattern: false, window: null }), lens: true, ffn: l < 2 ? { n: 24, kind: 'cluster' } : { n: 32, kind: 'expert', k: 4 } }),
    shapes: (l) => weights(l, 'Q4_K', [...(l % 4 === 2 ? [...attention(2048, 32, 8, 64), ['attn_q_norm', 64], ['attn_k_norm', 64]] : [['attn_norm', 2048], ['shortconv.in_proj.weight', 2048, 6144], ['shortconv.conv.weight', 3, 2048], ['shortconv.out_proj.weight', 2048, 2048]]), ...(l < 2 ? network(2048, 7168) : experts(2048, 1792, 32))]), speed: { tokens_per_second: 26, pass_seconds: 0.12 }, plan: fits(5.1 * GB, [18, 38]) },
  k3: { name: 'Kimi-K3-UD-Q2_K_XL', arch: 'kimi-k3', size: 812 * GB, params: 2.8e12, L: 93, K: 16, group: 853, split: 18, quant: 'Q2_K_XL',
    hp: { layers: 93, d_model: 7168, ffn: 20480, heads: 64, head_dim: 128, vocab: 163840, experts: 896, experts_per_token: 16, expert_ffn: 3072, dense_layers: 1, context: 1048576 },
    family: { name: 'Kimi K3', kind: 'moe', plain: 'A mixture of experts: 92 of the 93 layers have a pool of 896 small specialist networks and a router that sends each word to 16 of them. The first layer has one ordinary network that every word goes through. 23 layers can look back at any earlier word; the others keep a running summary of the text.' }, types: pick('kda', 'mla'),
    layer: (l) => ({ ...(l % 4 === 3 ? { type: 'mla', mixer: heads(64, 128), pattern: true, window: 0 } : { type: 'kda', mixer: heads(64, 128), pattern: false, window: null }), lens: true, ffn: l < 1 ? { n: 24, kind: 'cluster' } : { n: 896, kind: 'expert', k: 16 } }),
    shapes: (l) => weights(l, 'Q2_K', [...(l % 4 === 3 ? [['attn_norm', 7168], ['attn_q_a', 7168, 1536], ['attn_q_a_norm', 1536], ['attn_q_b', 1536, 12288], ['attn_kv_a_mqa', 7168, 576], ['attn_kv_a_norm', 512], ['attn_k_b', 128, 512, 64], ['attn_v_b', 512, 128, 64], ['attn_gate', 7168, 8192], ['attn_output', 8192, 7168]]
      : [['attn_norm', 7168], ['attn_q', 7168, 8192], ['attn_k', 7168, 8192], ['attn_v', 7168, 8192], ['ssm_conv1d_q', 4, 1, 8192, 1], ['ssm_conv1d_k', 4, 1, 8192, 1], ['ssm_conv1d_v', 4, 1, 8192, 1], ['ssm_f_a', 7168, 128], ['ssm_f_b', 128, 8192], ['ssm_beta', 7168, 64], ['ssm_a', 64], ['ssm_g', 7168, 8192], ['ssm_norm', 128], ['attn_output', 8192, 7168]]),
      ['attn_res_score', 7168], ['ffn_res_score', 7168], ...(l < 1 ? network(7168, 20480) : [...experts(3584, 3072, 896, 6144), ['ffn_routed_down', 7168, 3584], ['ffn_routed_norm', 3584], ['ffn_routed_up', 3584, 7168]])]), speed: { tokens_per_second: 0.06, pass_seconds: 34 }, plan: reads(812 * GB, 19 * GB, [0.03, 0.2], [140, 420]) },
  odd: { name: 'odd-little-model', arch: 'never-seen-before', size: 0.4 * GB, params: 0.35e9, L: 5, group: 16, quant: 'F16', causal: false,
    hp: { layers: 5, d_model: 512, ffn: 384, heads: 8, head_dim: 64, vocab: 32000 },
    family: { name: 'Never Seen Before', kind: 'dense', plain: 'Reads the whole text at once instead of from left to right. Its layers are built in four different ways.' },
    types: { ...pick('attn', 'none'), fft: { short: 'FFT', name: 'Fourier mixing', plain: 'Mixes all the words with a fixed recipe that isn’t learned.', word: 'fixed-recipe layer' } },
    limits: { look: 512, text: 'Looking inside a longer text would need more memory than this computer has.' },
    layer: (l) => [{ type: 'fft', mixer: { n: 0, dim: 0, unit: 'head' }, pattern: false, lens: false, ffn: { n: 24, kind: 'cluster' }, why: { mixer: 'This layer mixes the words with a fixed recipe: there are no separate parts to watch in it.' } },
      { type: 'attn', mixer: heads(8, 64), pattern: true, lens: false, window: 128, ffn: { n: 0, kind: 'none' }, why: { lens: 'This layer works on a shortened copy of the text, so there is no guess to read here.' } },
      { type: 'none', mixer: { n: 0, dim: 0, unit: 'head' }, pattern: false, lens: false, ffn: { n: 0, kind: 'none' } }, { type: 'attn', mixer: heads(8, 64), pattern: true, lens: true, window: 0, ffn: { n: 6, kind: 'expert' } }, { type: 'attn', mixer: heads(4, 128), pattern: true, lens: true, window: 0, ffn: { n: 24, kind: 'cluster' } }][l],
    shapes: (l) => weights(l, 'F16', [network(512, 384), attention(512, 8, 8, 64), [['some_new_thing', 512, 512], ['layer_output_norm', 512]], [...attention(512, 8, 2, 64), ...experts(512, 384, 6)], [...attention(512, 4, 4, 128), ...network(512, 384)]][l]), speed: { tokens_per_second: 40, pass_seconds: 0.05 }, plan: fits(0.4 * GB, [30, 60]) },
  one: { name: 'one-layer-demo', arch: 'gpt2', size: 9e6, params: 4.3e6, L: 1, group: 32, quant: 'F16',
    hp: { layers: 1, d_model: 64, ffn: 256, heads: 1, head_dim: 64, vocab: 50257, context: 1024 },
    family: { name: 'GPT2', kind: 'dense', plain: 'A classic transformer. Every word goes through every part. Its only layer can look back at any earlier word.' }, types: pick('attn'),
    layer: () => ({ type: 'attn', mixer: heads(1, 64), pattern: true, lens: true, window: 0, ffn: { n: 8, kind: 'cluster' } }),
    shapes: (l) => weights(l, 'F16', [['attn_norm', 64], ['attn_norm.bias', 64], ['attn_qkv', 64, 192], ['attn_qkv.bias', 192], ['attn_output', 64, 64], ['attn_output.bias', 64], ['ffn_norm', 64], ['ffn_norm.bias', 64], ['ffn_up', 64, 256], ['ffn_up.bias', 256], ['ffn_down', 256, 64], ['ffn_down.bias', 64]]), speed: { tokens_per_second: 300, pass_seconds: 0.004 }, plan: fits(0.01 * GB, [200, 400]) },
};
for (const [, m] of Object.entries(GENERAL)) finish(m);

// What stub-big.js needs from a model, worked out from its layers.
function finish(m) {
  const ls = Array.from({ length: m.L }, (_, l) => { const x = m.layer(l); if (x.ffn.kind === 'cluster') x.ffn.size = m.group; if (m.arch !== 'never-seen-before') x.why = whyOf(x, (m.types[x.type] || {}).name); return x; });
  if (!m.limits) m.limits = { look: Math.min(m.hp.context, 4096), text: m.hp.context > 4096 ? 'It keeps what every part of every layer did at every word, and a longer text would be more than the app can show.' : 'That is the longest text this model was made for.' };
  m.chat = m.chat || { own: true, problem: null, thinks: false };
  return Object.assign(m, { graph: true, big: true, path: m.path || `/m/${m.name}.gguf`, device: 'mps', rows: ls, H: Math.max(...ls.map((x) => x.mixer.n)), F: Math.max(...ls.map((x) => x.ffn.n)), E: Math.max(0, ...ls.filter((x) => x.ffn.kind === 'expert').map((x) => x.ffn.n)), K: m.K || 0,
    moe: ls.some((x) => x.ffn.kind === 'expert') });
}

// Why a layer has nothing to show in one place, as GraphModel.why() says it. ("odd" says less, as a newer kind of model might:
// then the screens have words of their own.)
function whyOf(x, name) {
  const out = {}, look = /^(attn|mla|moe|global|local)$/.test(x.type), alone = x.type === 'none';
  if (!x.mixer.n) out.mixer = alone ? 'This layer has no part that looks at other words: it works on each word by itself.' : `This layer (${name}) has no separate heads or channels that Periscope could show one by one.`;
  if (!x.pattern) out.pattern = alone ? 'This layer doesn\'t look at other words.' : look ? 'Which word looked at which can\'t be read out of this layer.' : `This layer (${name}) keeps a summary of the text and never looks back at single words, so there is no picture of which word looked at which.`;
  if (!x.ffn.n) out.ffn = 'This layer has no feed-forward network of its own.';
  if (x.ffn.kind !== 'expert') out.experts = 'This layer has no experts: every word goes through all of it.';
  return out;
}

// GET /models rows for them, and for files that can't be opened, with the reason the engine gives
function pickerRows() {
  const rows = Object.values(GENERAL).map((m) => ({ name: m.name, source: 'file', where: m.split ? 'Hugging Face' : 'Files', path: m.path, arch: m.arch, parameter_size: m.params >= 1e12 ? `${(m.params / 1e12).toFixed(1)}T` : m.params >= 1e9 ? `${Math.round(m.params / 1e9)}B` : `${Math.round(m.params / 1e6)}M`, supported: true, why: null, loaded: false, big: true,
    ...(m.split ? { split: m.split } : {}), size: m.size, size_bytes_total: m.size, n_params: m.params, layers: m.L, experts: m.E, quantization: m.quant, family: m.family, missing_parts: [], plan_text: m.plan.text, fits: m.plan.fits, tokens_per_second: m.plan.tokens_per_second }));
  return [...rows,
    { name: 'brand-new-7b-Q4_K_M', source: 'file', where: 'Files', path: '/m/brand-new-7b-Q4_K_M.gguf', arch: 'brandnew', supported: false, big: true, loaded: false, size: 4.4e9, size_bytes_total: 4.4e9, layers: 32, missing_parts: [], plan_text: null, family: null,
      why: "Its architecture is “brandnew”, which the llama.cpp in this version of Periscope doesn't know. A newer Periscope may." },
    { name: 'nomic-embed-text-v2-Q8_0', source: 'file', where: 'Files', path: '/m/nomic-embed-text-v2-Q8_0.gguf', arch: 'nomic-bert-moe', supported: false, big: true, loaded: false, size: 0.5e9, size_bytes_total: 0.5e9, layers: 12, missing_parts: [], plan_text: null, family: null,
      why: "This model (bert) doesn't write text: it turns a text into numbers, to compare or to judge it. Periscope works with models that write." }];
}
module.exports = { GENERAL, TYPES, finish, pickerRows };
