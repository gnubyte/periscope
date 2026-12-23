/* What a layer is made of, for any model: the kinds of layers, how to say which layers have something, and the drawing of
   one layer from the names of its weights. There is no list of architectures here: the names are the ones every GGUF
   uses, and what a name doesn't tell comes from the engine's /structure (layer_types, mixer, ffn, window).

   Loaded before app.js as window.LAYERS; the tests load it in Node. Nothing in it touches the page. */
'use strict';
(function (root) {
  /* The kinds of layers. The engine describes each kind a model has in layer_types ({short, name, plain}); this table
     says the same for the codes Periscope knows, so an engine that sends only the code still reads well.
     back: looks back at the text itself (else it keeps a memory, blends neighbours, or does neither). */
  const KINDS = {
    attn: { short: 'A', name: 'Full attention', word: 'full look-back layer', term: 'attn', back: true, does: 'can look directly at any earlier word' },
    global: { short: 'G', name: 'Global attention', word: 'full look-back layer', term: 'attn', back: true, does: 'can look directly at any earlier word' },
    local: { short: 'S', name: 'Sliding-window attention', word: 'short look-back layer', term: 'sliding', back: true, does: 'looks back at the most recent words only' },
    mla: { short: 'M', name: 'Multi-head latent attention (MLA)', word: 'full look-back layer', term: 'mla', back: true, does: 'looks at the earlier words themselves, through a compressed copy of them' },
    moe: { short: 'A', name: 'Attention + mixture of experts', word: 'look-back + experts layer', term: 'attn', back: true, does: 'can look directly at any earlier word' },
    deltanet: { short: 'Δ', name: 'Gated DeltaNet', word: 'memory-style layer', term: 'deltanet', back: false, does: 'keeps a compressed running memory instead of re-reading the text' },
    kda: { short: 'K', name: 'Kimi Delta Attention (KDA)', word: 'memory-style layer', term: 'kda', back: false, does: 'keeps a small running memory for each of its heads instead of re-reading the text' },
    linear: { short: 'L', name: 'Linear attention', word: 'memory-style layer', term: 'memory', back: false, does: 'keeps a running memory instead of re-reading the text' },
    ssm: { short: 'M', name: 'State space (Mamba)', word: 'memory-style layer', term: 'memory', back: false, does: 'keeps a running memory instead of re-reading the text' },
    rwkv: { short: 'R', name: 'RWKV time mixing', word: 'memory-style layer', term: 'memory', back: false, does: 'keeps a running memory instead of re-reading the text' },
    conv: { short: 'C', name: 'Short convolution', word: 'blending layer', term: 'conv', back: false, does: 'blends each word with the few words just before it' },
    none: { short: 'FFN', name: 'No mixer', word: 'word-by-word layer', term: 'nomixer', back: false, does: 'works on each word by itself, without looking at the others' },
  };
  // The kind `code` of a model, as {code, short, name, word, term, back, plain}. What the engine says comes first.
  function kind(code, types) {
    const k = KINDS[code], e = (types || {})[code] || null, name = (e && e.name) || (k && k.name) || String(code || 'unknown');
    return { code, short: String((e && e.short) || (k && k.short) || name[0] || '?').slice(0, 3), name, word: (e && e.word) || (k && k.word) || `${name} layer`, term: k ? k.term : null,
      back: k ? k.back : !!(e && e.back), plain: (e && e.plain) || (k ? `This layer ${k.does}.` : '') };
  }

  /* ---------- which layers, in words ---------- */
  const and = (xs) => (xs.length < 2 ? xs.join('') : `${xs.slice(0, -1).join(', ')} and ${xs[xs.length - 1]}`);
  // "layer 3", "layers 0 to 2", "layers 3, 7 and 11", "every 4th layer, from layer 3", "12 of the 48 layers"
  function which(ls, L) {
    ls = [...ls].sort((a, b) => a - b); const n = ls.length;
    if (!n) return 'no layer';
    if (n === L) return L === 1 ? 'its one layer' : `all ${L} layers`;
    if (n === 1) return `layer ${ls[0]}`;
    if (ls[n - 1] - ls[0] === n - 1) return `layers ${ls[0]} to ${ls[n - 1]}`;
    if (n <= 4) return `layers ${and(ls)}`;
    const step = ls[1] - ls[0];
    if (step > 1 && ls.every((l, i) => l === ls[0] + i * step) && ls[n - 1] + step >= L) return step === 2 ? `every other layer, from layer ${ls[0]}` : `every ${step}${step === 3 ? 'rd' : 'th'} layer, from layer ${ls[0]}`;
    const runs = []; for (const l of ls) { const r = runs[runs.length - 1]; if (r && r[1] === l - 1) r[1] = l; else runs.push([l, l]); }
    if (runs.length <= 3) return `layers ${and(runs.map(([a, b]) => (a === b ? `${a}` : b === a + 1 ? `${a}, ${b}` : `${a} to ${b}`)))}`;
    return `${n} of the ${L} layers`;
  }

  /* ---------- one layer, drawn from the names of its weights ---------- */
  const base = (name) => String(name).replace(/^(?:enc\.|dec\.)?blk\.\d+\./, '');
  const stem = (name) => base(name).replace(/\.(weight|bias|scales?)$/, '');
  // [what the name looks like, where it goes, what it does]. The place: a row (A look back or keep a memory, F the network or
  // the experts, X the rest) and how far along it. The first line that fits counts.
  const PLACE = [
    [/\.[kv]_scale$/, 'A', 46, 'how the remembered words are packed when they are stored compressed'],
    [/^hc_attn_(write|inject|mix)/, 'A', 90, 'shares out what this half adds over the parallel scratchpads'],
    [/^hc_attn_/, 'A', 5, 'blends the parallel scratchpads into one'],
    [/^hc_ffn_(write|inject|mix)/, 'F', 90, 'shares out what this half adds over the parallel scratchpads'],
    [/^hc_ffn_/, 'F', 5, 'blends the parallel scratchpads into one'],
    [/^attn_res_(score|query)/, 'A', 4, 'weighs which of the earlier layers’ results to read from'],
    [/^ffn_res_(score|query)/, 'F', 4, 'weighs which of the earlier layers’ results to read from'],
    [/^attn_(res_|resid_)/, 'A', 88, 'weighs what this half adds against what was there'],
    [/^ffn_(res_|resid_)/, 'F', 88, 'weighs what this half adds against what was there'],
    [/^attn_(value_res|vres)/, 'A', 34, 'mixes in what the first layer passed on'],
    // looking back at the text
    [/^attn_norm/, 'A', 10, 'evens out the numbers before they are used'],
    [/^attn_[qkv]_inp_norm|^attn_compressor/, 'A', 14, 'prepares the words to be compared'],
    [/^attn_(q_a|kv_a|k_a|v_a)/, 'A', 20, 'squeezes each word into a smaller form'],
    [/^attn_([qkv]|kv|qkv)_norm$|^attn_(q|k)_clip|^attn_[qkv]_conv|^attn_(sinks?|rel|ssmax|xsa)|^cca_/, 'A', 40, 'keeps the comparison between words steady'],
    [/^attn_q(_b)?$/, 'A', 30, 'what each word is looking for (query)'],
    [/^attn_k(_b)?$/, 'A', 30, 'what each word offers to be found by (key)'],
    [/^attn_v(_b|_exps)?$/, 'A', 30, 'what each word passes on when it is looked at (value)'],
    [/^attn_kv(_b)?$/, 'A', 30, 'what each word offers and passes on (key and value)'],
    [/^attn_qkv/, 'A', 30, 'what each word looks for, offers and passes on (query, key, value)'],
    [/^attn_(v_gate|ve_gate)/, 'A', 32, 'decides how much of each word is passed on'],
    [/^attn_(gate|pass_)/, 'A', 66, 'decides how much of the result is let through'],
    [/^indexer/, 'A', 50, 'finds the parts of a long text that are worth reading'],
    [/^(attn_out(put)?_norm|post_attention_norm|attn_post)/, 'A', 80, 'evens out what this half adds'],
    [/^attn_out/, 'A', 70, 'turns what was gathered into a note for the scratchpad'],
    [/^local_mix/, 'A', 75, 'blends in the neighbouring words'],
    // keeping a memory of it
    [/^ssm_in$/, 'A', 20, 'what each word writes into the memory'],
    [/^ssm_conv1d/, 'A', 35, 'blends each word with the few before it'],
    [/^ssm_norm/, 'A', 65, 'evens out what comes from the memory'],
    [/^ssm_g(_|$)/, 'A', 66, 'decides how much of the result is let through'],
    [/^ssm_out/, 'A', 70, 'turns what the memory says into a note for the scratchpad'],
    [/^ssm_/, 'A', 45, 'how the memory is written, read and forgotten'],
    [/^time_mix_(ln|norm)/, 'A', 65, 'evens out what comes from the memory'],
    [/^time_mix_output/, 'A', 70, 'turns what the memory says into a note for the scratchpad'],
    [/^time_mix_(key|value|receptance|gate)$/, 'A', 30, 'what each word writes into the memory and asks of it'],
    [/^time_mix_(lerp|w[12]$)/, 'A', 20, 'blends each word with the one before it'],
    [/^time_mix_v[012]$/, 'A', 34, 'mixes in what the first layer passed on'],
    [/^time_mix_g[12]$/, 'A', 66, 'decides how much of the result is let through'],
    [/^time_mix_/, 'A', 45, 'how the memory is written, read and forgotten'],
    [/^shortconv\.(in_proj|norm)/, 'A', 20, 'prepares the words to be blended'],
    [/^shortconv\.(out_proj)/, 'A', 70, 'turns the blend into a note for the scratchpad'],
    [/^shortconv\./, 'A', 45, 'how much each of the last few words counts'],
    // the network or the experts
    [/^(ffn_norm|ffn_pre|pre_ffw)/, 'F', 10, 'evens out the numbers before they are used'],
    [/^ffn_exp_embd/, 'F', 62, 'a small addition of its own for each expert'],
    [/^(ffn_gate_inp$|ffn_router|exp_probs)/, 'F', 20, 'scores the experts for each word (the router)'],
    [/^ffn_(latent|routed)_down/, 'F', 25, 'squeezes the word for the experts'],
    [/^ffn_(latent|routed)_(up|norm)/, 'F', 48, 'brings the experts’ answer back to full size'],
    [/^ffn_down_exps/, 'F', 40, 'what the experts add to the scratchpad'],
    [/^ffn_\w+_exps/, 'F', 30, 'what the experts look for'],
    [/^ffn_\w+_chexps/, 'F', 52, 'a second, smaller pool of experts'],
    [/shexp/, 'F', 56, 'the shared expert, which works on every word'],
    [/^(ffn_down|channel_mix_value)$/, 'F', 40, 'what the neurons add to the scratchpad'],
    [/^(ffn_(up|gate)|channel_mix_(key|receptance))$/, 'F', 30, 'the patterns the neurons look for'],
    [/^channel_mix_/, 'F', 20, 'blends each word with the one before it'],
    [/^ffn\.act/, 'F', 34, 'how strongly the neurons react'],
    [/^(post_ffw_norm|ffn_post|ffn_sub_norm|layer_output_norm)/, 'F', 80, 'evens out what this half adds'],
    [/^ffn_/, 'F', 36, 'part of this layer’s network'],
    [/^attn_/, 'A', 40, 'part of how this layer looks back'],
    // what only some models have
    [/^(engram|ple_)/, 'P', 10, 'reads a table of short phrases'],
    [/^mudd/, 'P', 20, 'mixes in what earlier layers wrote'],
    [/^(inp_gate|proj|post_norm|per_layer|altup|laurel|layer_output_scale)/, 'X', 20, 'an extra input or shortcut of this layer'],
    [/^vis_/, 'X', 40, 'used for pictures, which Periscope doesn’t read'],
    [/^/, 'X', 30, 'another weight of this layer'],
  ];
  const place = (s) => PLACE.find(([re]) => re.test(s));

  // Which parts this layer has, from its names: looks (attention), notes (a memory), blends (a convolution), experts, neurons.
  function has(tensors, type) {
    const s = new Set(tensors.map((t) => stem(t.name)).filter((x) => !/_scale$/.test(x) || /resid|_hs/.test(x))), any = (re) => [...s].some((x) => re.test(x)), asks = any(/^attn_(q|k|v|kv|qkv|q_a|q_b|kv_a|kv_b|v_b)/), back = KINDS[type] && KINDS[type].back;
    const looks = asks && any(/^attn_out/), rwkv = any(/^time_mix_/), ssm = any(/^ssm_(in|out)/) || (any(/^ssm_/) && !back), blends = any(/^shortconv\./);
    // DeltaNet and KDA have both names, but it is one part: what is asked for goes into a memory
    const joined = ssm && asks && !(any(/^attn_out/) && any(/^ssm_out/));
    return { names: s, looks: looks && !joined, linear: joined, ssm: ssm && !joined, rwkv, blends, experts: any(/_exps$/), neurons: any(/^(ffn_down|channel_mix_value)$/), shared: any(/shexp/), router: any(/^(ffn_gate_inp|ffn_router)/), streams: any(/^hc_/) };
  }

  const num = (n) => Number(n).toLocaleString('en-US');
  /* The layer as rows of stages, in the order the work is done:
       [{key: "first" | "look" | "memory" | "blend" | "ffn" | "more", half: 0 to 3, stages: [[box | op, ...], ...]}]
     box: {name, tensors (the weight first, then its bias), say}; op: {op, sub}: what is computed there.
     layer: one of /structure's. o: {streams, topK, window} where the model has them. */
  function rows(layer, o = {}) {
    const ts = layer.tensors || [], h = has(ts, layer.type), of = {}, m = layer.mixer && !Array.isArray(layer.mixer) ? layer.mixer : null, ffn = layer.ffn || null;
    for (const t of ts) {
      const s = stem(t.name); let [, row, at, say] = place(s);
      if (/^post_attention_norm/.test(s) && !h.names.has('ffn_norm') && !h.names.has('post_ffw_norm') && (h.experts || h.neurons)) { row = 'F'; at = 10; say = 'evens out the numbers before they are used'; }
      if (/^time_mix_w[12]$/.test(s) && h.names.has('time_mix_w0')) { at = 45; say = 'how the memory is written, read and forgotten'; }      // the same names mean something else in RWKV 6
      if (s === 'attn_norm_2' && [...h.names].some((x) => /^channel_mix/.test(x))) { row = 'F'; at = 10; }
      if (s === 'attn_norm_2' && layer.type === 'linear') { at = 65; say = 'evens out what comes from the memory'; }
      if (h.experts && /^ffn_(up|gate|down)$/.test(s)) { at = 60; say = 'an ordinary network beside the experts, which works on every word'; }
      if (/\.[kv]_scale$/.test(s) && !h.looks) row = 'X';
      if (row === 'A') row = (/^(ssm_|time_mix_)/.test(s) && (h.ssm || h.rwkv)) || h.linear ? 'M' : /^shortconv/.test(s) ? 'C' : 'A';
      ((of[row] = of[row] || {})[at] = of[row][at] || {})[s] = of[row][at][s] || { name: s, tensors: [], say };
      const b = of[row][at][s].tensors; if (/\.weight$/.test(t.name)) b.unshift(t); else b.push(t);
    }
    // one row for each way of reading the text; norms and what comes around them go to the one there is
    const reads = [h.looks && 'A', (h.linear || h.ssm || h.rwkv) && 'M', h.blends && 'C'].filter(Boolean);
    if (reads.length && !reads.includes('A') && of.A) { const to = of[reads[0]] = of[reads[0]] || {}; for (const [at, bs] of Object.entries(of.A)) to[at] = { ...bs, ...to[at] }; delete of.A; }
    if (!reads.length && of.A && of.F) { for (const [at, bs] of Object.entries(of.A)) of.F[at] = { ...bs, ...of.F[at] }; delete of.A; }     // nothing reads the text here: its norm is the network's
    const lists = (r, ops = {}) => {
      const at = of[r] || {}, all = [...new Set([...Object.keys(at), ...Object.keys(ops)].map(Number))].sort((a, b) => a - b);
      return all.map((k) => [...(at[k] ? Object.values(at[k]).sort(byRole) : []), ...(ops[k] ? [ops[k]] : [])]).filter((x) => x.length);
    };
    const size = (re, i) => { const t = ts.find((x) => re.test(base(x.name))); return t && t.shape && t.shape[i]; };
    const said = (u) => `${num(u.n)} ${u.unit === 'head' ? 'head' : u.unit}${u.n === 1 ? '' : 's'}${u.dim > 1 && u.unit !== 'channel' ? (u.unit === 'group' ? ` of ${num(u.dim)} channels` : ` · ${num(u.dim)} numbers each`) : ''}`;
    const both = ways(m), heads = both.length ? said(both[0]) : '', second = both.length > 1 ? said(both[1]) : '';
    const streams = o.streams > 1 ? { op: `${o.streams} streams → 1`, sub: 'weighed together' } : null, add = { op: o.streams > 1 ? `⊕ ${o.streams} streams` : '⊕ residual', sub: '' };
    const win = o.window > 0 ? `the last ${num(o.window)} tokens` : '';
    const out = [], opsIn = () => (h.streams && streams ? { 5: streams } : {});
    if (of.P) out.push({ key: 'first', half: 0, stages: lists('P') });
    if (of.A) out.push({ key: 'look', half: 1, stages: lists('A', { ...opsIn(), ...(h.looks ? { 60: { op: win ? 'Attention, close by' : 'Attention', sub: [reads.length > 1 && !(m && m.unit === 'head') ? '' : heads, win].filter(Boolean).join(' · ') } } : {}), 99: add }) });
    if (of.M) out.push({ key: 'memory', half: 1, stages: lists('M', { ...(reads[0] === 'M' ? opsIn() : {}), 46: { op: 'Running memory', sub: (reads.length > 1 ? second : heads) || 'updated with every word' }, 99: add }) });
    if (of.C) { const w = size(/^shortconv\.conv/, 0); out.push({ key: 'blend', half: 1, stages: lists('C', { ...(reads[0] === 'C' ? opsIn() : {}), 46: { op: 'Blend', sub: w > 1 && w < 64 ? `${w} words at a time` : 'a word with the few before it' }, 99: add }) }); }
    if (of.F) {
      const n = (ffn && ffn.kind === 'expert' && ffn.n) || size(/^ffn_down_exps/, 2) || size(/^ffn_gate_inp\.weight/, 1), k = (ffn && ffn.k) || o.topK, each = size(/^ffn_(up|gate|gate_up)_exps/, 1), wide = size(/^ffn_up\.weight|^channel_mix_key\.weight/, 1) || size(/^ffn_down\.weight/, 0);
      const ops = h.experts ? { ...(h.router ? { 21: { op: 'Router', sub: k && n ? `top ${num(k)} of ${num(n)}` : 'picks the experts' } } : {}), 31: { op: 'Experts', sub: n ? `${num(n)}${each ? ` × ${num(each)} neurons` : ''}` : '' }, ...(h.shared ? { 57: { op: '+ shared expert', sub: 'runs for every word' } } : {}), ...(of.F[60] ? { 61: { op: '+ ordinary network', sub: 'runs for every word' } } : {}) }
        : h.neurons ? { 35: { op: 'Neurons', sub: wide ? `${num(wide)}, all of them for every word` : '' } } : {};
      out.push({ key: 'ffn', half: 2, experts: h.experts, stages: lists('F', { ...(h.streams && streams && of.F[5] ? { 5: streams } : {}), ...ops, 99: add }) });
    }
    if (of.X) out.push({ key: 'more', half: 3, stages: lists('X') });
    return out;
  }
  /* A layer that reads the text in two ways side by side (heads, and a running memory) lists both in mixer.parts:
     [{n, dim, unit, back}, …], in the order of their components, the one that looks back first; mixer.n counts all of them.
     unitAt says what component i is: {n, dim, unit, at: its place among its own kind, way: which of the two, and where there
     are two, back: whether its way looks back at the words (else it keeps a memory)}. */
  function ways(m) { const ps = (m && Array.isArray(m.parts) ? m.parts : []).filter((p) => p && p.n > 0); return ps.length ? ps : m && m.n ? [m] : []; }
  const looksBack = (p, way) => (p.back != null ? !!p.back : way === 0);
  /* The ways of a layer with a name for each: `one` and `many`, and where both are made of the same thing (heads beside heads),
     what tells them apart: "2 heads that look back and 2 heads that keep a memory". names: {head: [one, many], ...} */
  function named(m, names) {
    const ws = ways(m);
    return ws.map((p, way) => {
      const [one, more] = names[p.unit] || names.head, twin = ws.some((x, i) => i !== way && x.unit === p.unit), back = looksBack(p, way);
      return { ...p, back, twin, one: one + (twin ? (back ? ' that looks back' : ' that keeps a memory') : ''), many: more + (twin ? (back ? ' that look back' : ' that keep a memory') : '') };
    });
  }
  function unitAt(m, i) {
    const ws = ways(m); let a = 0;
    for (const [way, p] of ws.entries()) { if (i < a + p.n) return { n: p.n, dim: p.dim || 0, unit: p.unit || 'head', at: i - a, way, ...(ws.length > 1 ? { back: looksBack(p, way) } : {}) }; a += p.n; }
    return { n: (m && m.n) || 0, dim: (m && m.dim) || 0, unit: (m && m.unit) || 'head', at: i, way: 0 };
  }

  // within a stage: norms last, then q before k before v, and otherwise the order the names have
  const ROLE = ['qkv', 'q_a', 'q', 'kv', 'k', 'v', 'gate', 'up', 'down'];
  function byRole(a, b) { const r = (x) => { const s = x.name, n = /norm/.test(s) ? 100 : 0, i = ROLE.findIndex((p) => new RegExp(`(^|_)${p}(_|$)`).test(s)); return n + (i < 0 ? 50 : i); }; return r(a) - r(b) || (a.name < b.name ? -1 : 1); }

  // The weight that writes a layer's knowledge into the scratchpad, or its look-back part's, or whatever it has: what "Open
  // weights" opens. part: "ffn" or "mixer"; way: 1 for the second of two ways of reading the text.
  function mainTensor(layer, part = 'ffn', way = 0) {
    const ts = layer.tensors || [], by = (...res) => { for (const re of res) { const t = ts.find((x) => re.test(base(x.name))); if (t) return t.name; } return null; };
    const F = [/^ffn_down_exps\.weight/, /^ffn_down\.weight/, /^channel_mix_value\.weight/], M = [/^attn_output\.weight/, /^ssm_out\.weight/, /^time_mix_output\.weight/, /^shortconv\.out_proj\.weight/, /^attn_out\w*\.weight/];
    const wide = () => { const t = ts.filter((x) => (x.shape || []).length > 1).sort((a, b) => size(b) - size(a))[0]; return t ? t.name : ts.length ? ts[0].name : null; }, size = (t) => t.shape.reduce((a, c) => a * c, 1);
    if (way) { const two = M.map((re) => by(re)).filter(Boolean); if (two[way]) return two[way]; }
    return by(...(part === 'mixer' ? [...M, ...F] : [...F, ...M])) || wide();
  }

  const api = { KINDS, kind, which, and, base, stem, place, has, rows, ways, named, unitAt, mainTensor };
  if (typeof module !== 'undefined' && module.exports) module.exports = api; else root.LAYERS = api;
})(typeof window !== 'undefined' ? window : globalThis);
