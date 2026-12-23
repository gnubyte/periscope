// A stand-in for Periscope's engine, for the Workshop screen's tests: the routes the screen calls, with the same
// response shapes as the real engine (engine/periscope/server.py), and the renderer's files served under /__app/ so
// the page and the API share one origin.
//
// Shapes kept from the real engine, because the screen once relied on fields it never sends:
// - GET /jobs/{id} is Job.as_dict(): {id, kind, progress, msg, done, error, result}; a failed job has done=true and
//   error set (the request itself succeeds). An unknown job id is a plain-text 500, as a KeyError there is.
// - GET /packs summaries are Pack.summary() plus "controls": no licence field. The licence, contains_personal_copies,
//   the pack's own "teacher" and "reader" live in pack.json, returned by GET /packs/{key} as "meta".
// - Errors are {"error": "..."} with status 400 (the engine's ValueError handler) or {"detail": "Not Found"} (404).
//
// - The Godot benchmark, LoRA recipe, cloud training and adapter-eval routes (POST /godot/bench, /lora/recipe,
//   /lora/eval, /lora/cloud/*) check their bodies the way server.py does: "n" a whole number from 1 to 50, an
//   "api_key_env" that is a variable's name, exactly one judging mode, a consent naming the provider with uploads_ok
//   (and private_data_ok for book text), and nothing clipped quietly. Their texts (where a LoRA trains, the routes'
//   reasons, the privacy refusal) are the engine modules' own: variant.EXTERNAL_LORA, lora_recipe.choose_route,
//   jobs.require_private_targets.
// - A pack built from books you own, asked of a server outside your machines, is refused at the route (403, like
//   _refuse_hosted). Vision's API server (port 8337) passes there and is refused by the job unless
//   `state.visionPrivate` is true, as books._privacy does when Vision doesn't vouch for the route.
//
// - The helper routes (GET /helpers, POST /helpers/models, /teacher, /reader, /packs/{key}/helpers) follow the
//   contract the engine is built from: keys are kept raw in `state` and only ever answered masked (jobs.mask_key);
//   a masked key sent back keeps the stored one, and pointing a helper at another server forgets its key and key
//   variable unless new ones are sent (jobs.teacher_settings); a pack's own helper or reader never holds a key (400);
//   listing a server's models saves nothing and never echoes a key. `state.reader` is settings.json "reader" (null:
//   nobody saved one, so the Strands default is shown and books use the helper), `state.visionUp` whether Vision's
//   Local API server answers, `state.listed` how each listing was authorised ("typed", "variable", "saved", "none").
//   For the screen's timing and failure tests: `state.visionExtra` more Vision routes, `state.helperDelayMs` how long
//   a POST to a helper route takes, `state.helpersFail` an HTTP status GET /helpers fails with (a plain-text body,
//   as an unhandled error in the engine), and SERVERS' slow.local, which takes its time to list its models.
//
// - A model can be open (stub-big.js): `engine.open('qwen4' | 'glm' | 'qwen35' | 'granite')` or one of the
//   general engine's (stub-general.js: 'llama', 'mamba', 'k3'…; `engine.general()` puts them in the picker), or POST /load, which takes
//   `state.loadMs`. Slow jobs (labeling, skills, a trace that streams, a strand, an export) take `state.slowMs`, report
//   "eta" and stop on POST /jobs/{id}/stop. A variant build is slow too when `state.buildMs` is set.
//
// Everything is in-process: a test changes `engine.state` directly (teacher, what the import route should do...)
// and reads `engine.state.log` to see what the screen sent.
'use strict';
const http = require('http');
const fs = require('fs');
const path = require('path');
const BIG = require('./stub-big');
const TUNE = require('./stub-tune');

const RENDERER = path.join(__dirname, '..', 'renderer');
const TYPES = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css' };
// periscope.packs.books.DRM_MESSAGE
const DRM_MESSAGE = "This EPUB is DRM-protected. Periscope won't remove DRM; use a DRM-free copy, or scan/photograph pages of a print copy you own.";

function summary(p) {
  return {
    id: p.id, slug: p.slug, name: p.name, path: `/home/me/KnowledgePacks/${p.slug}`, description: p.description || '',
    version: p.version || 1, updated: '2026-12-20T10:00:00Z', teacher: (p.meta && p.meta.teacher) || null,
    facts: { proposed: p.facts.proposed || 0, confirmed: p.facts.confirmed || 0, rejected: 0 },
    behaviours: { proposed: 0, confirmed: p.behaviours || 0, rejected: 0 },
    sources: p.sources || 0, probes: p.probes || 0, usage: 0, scorecards: 0, last_scorecard: null, compiled: [], controls: 0,
  };
}

function initialState() {
  return {
    teacher: { base_url: 'http://127.0.0.1:11434/v1', model: 'gemma3:27b' },
    packs: [
      { id: 'p1', slug: 'godot-4-8-official-docs', name: 'Godot 4.8 (official docs)', facts: { confirmed: 1874 }, behaviours: 96, sources: 3, probes: 120,
        meta: { license: 'CC-BY-3.0' } },
      { id: 'p2', slug: 'my-godot-book', name: 'My Godot book', facts: { confirmed: 3, proposed: 9 }, sources: 1,
        meta: { license: 'personal-copy', contains_personal_copies: true } },
    ],
    models: [
      { name: 'qwen3.5-4b', source: 'file', where: 'Files', path: '/m/qwen3.5-4b-Q4_K_M.gguf', arch: 'qwen35', parameter_size: '4.2B', supported: true, loaded: false },
      { name: 'GLM-5.3-Flash-Q8_0', source: 'file', where: 'Files', path: '/m/GLM-5.3-Flash-Q8_0.gguf', arch: 'glm5-next', parameter_size: '320B', supported: true, why: null, loaded: false, big: true, size: 345.2e9, size_bytes_total: 345.2e9, n_params: 320e9, layers: 45, experts: 288, quantization: 'Q8_0', family: BIG.FAMILY['glm5-next'], missing_parts: [],
        plan_text: 'This model works with 345 GB of weights and 48 GB fit in this Mac’s 64 GB of memory, so it reads up to 9.4 GB from the drive for every token. Estimated speed: 0.082 to 0.51 tokens per second, and about 42 to 170 seconds more for the first word after a long prompt.' },
      { name: 'Модель-тест', source: 'file', where: 'Files', path: '/m/Модель-тест.gguf', arch: 'qwen35', supported: true, loaded: false },
      { name: 'Qwen4-35B-A3B-UD-Q4_K_XL', source: 'file', where: 'Files', path: '/m/Qwen4-35B-A3B-UD-Q4_K_XL.gguf', arch: 'qwen4exp', parameter_size: '35B-A3B', supported: true, why: null, loaded: false, big: true, size: 36.1e9, size_bytes_total: 36.1e9, n_params: 56e9, layers: 40, experts: 256, quantization: 'Q4_K_XL', family: BIG.FAMILY.qwen4exp, missing_parts: [], plan_text: BIG.PLANS.qwen4.text },
      { name: 'GLM-5.3-Flash-UD-Q3_K_XL', source: 'file', where: 'Hugging Face', path: '/m/GLM-5.3-Flash-UD-Q3_K_XL-00001-of-00004.gguf', arch: 'glm5-next', parameter_size: '320B', supported: true, why: null, loaded: false, big: true, split: 4, size: 159.2e9, size_bytes_total: 159.2e9, n_params: 320e9, layers: 45, experts: 288, quantization: 'Q3_K_XL', family: BIG.FAMILY['glm5-next'], missing_parts: [], plan_text: BIG.PLANS.glm.text },
      { name: 'GLM-5.3-Flash-UD-Q2_K_XL', source: 'file', where: 'Hugging Face', path: '/m/GLM-5.3-Flash-UD-Q2_K_XL-00001-of-00003.gguf', arch: 'glm5-next', parameter_size: '320B', supported: false, why: 'Two of its three files aren’t here.', loaded: false, big: true, split: 3, size: 47.1e9, size_bytes_total: 47.1e9, n_params: 320e9, layers: 45, experts: 288, quantization: 'Q2_K_XL', family: BIG.FAMILY['glm5-next'],
        missing_parts: ['GLM-5.3-Flash-UD-Q2_K_XL-00002-of-00003.gguf', 'GLM-5.3-Flash-UD-Q2_K_XL-00003-of-00003.gguf'], plan_text: null },
    ],
    variants: [],
    // what POST /packs/{key}/import/book does: readerLocal is the engine's verdict on the reader it would use
    // (reader_privacy(...).local), refusedHost the host its refusal names, refuseAt "start" (a 400 from the route)
    // or "job" (a job that fails); book "ok" or "drm" (a DRM-protected EPUB).
    readerLocal: true, refusedHost: 'api.example-llm.com', refuseAt: 'start', book: 'ok',
    deleteRoute: true, createDelayMs: 150, explainDelayMs: 0, buildError: null, jobPolls: 1,
    // the newer routes: saved benchmark reports, LoRA recipes, saved cloud credentials (names only), cloud jobs, and
    // what Vision says about its routes (true: private; anything else: the job refuses book text)
    reports: [], recipes: [], creds: {}, cloudJobs: [], visionPrivate: null,
    // the helper settings: settings.json "reader" (null until someone saves one), whether settings.json names a
    // teacher (teacherSaved false: `teacher` is Vision's default), whether Vision answers, listings; helpersRoute
    // false: an older engine with only /teacher (no /helpers, /reader, /helpers/models, /packs/{key}/helpers)
    reader: null, teacherSaved: true, visionUp: true, listed: [], helpersRoute: true, visionExtra: [], helperDelayMs: 0, helpersFail: 0,
    // an open model (stub-big.js) and how fast it works: a trace's first word and each word, slow jobs, loading; a
    // variant build that takes time; noStream / noEstimate: an engine without those; methods: what the plan offers
    // opened: how many models were opened so far (/status "opened"); noOllama, answer: see stub-big.js
    open: null, load: null, planDelayMs: 0, wordMs: 25, firstWordMs: 60, answerWords: 0, slowMs: 400, loadMs: 400, buildMs: 0, noStream: false, noEstimate: false, noStop: false, localLora: true, opened: 0, noOllama: false, answer: null,
    tune: TUNE.fresh(),              // models to download, your own data, fine-tuning: stub-tune.js
    jobs: {}, nextId: 1, log: [],
  };
}

// variant.EXTERNAL_LORA, word for word: where a LoRA of each family trains (plan.model.external_lora.train_where; a
// glm5-next model smaller than GLM-5.3-Flash, under BIG's "flagship" of 200B weights, gets train_where_other)
const EXTERNAL_LORA = {
  qwen4: { train_where: "on your DGX Spark with Unsloth on the GGUF you serve (about 8 GB by Unsloth's Qwen4 guide; never run yet), or a 16-bit LoRA on rented GPUs (lora cloud): it needs ~130 GB, since Qwen4 35B-A3B is ~56B parameters counting its per-layer n-gram embedding table, more than a Spark's 128 GB",
    serve_where: 'llama-server loads it with --lora on your Spark, after `lora fuse` (convert_and_serve.sh qwen4)', eval: '`lora eval --toggle-lora` switches the adapter off and on in that one server and scores both' },
  glm: { train_where: 'on rented GPUs: a 16-bit LoRA needs the bf16 weights (~640 GB), so an 8x H200/B200-class box over ssh, or Hugging Face Jobs when one of its flavors is big enough (lora cloud)',
    serve_where: '`lora merge` puts it into the weights on your Spark (shard by shard), it is requantized to EXL3, and gnubyte/glm-5.3-flash-1210-dgx-spark serves it (scripts/variant.sh use)',
    eval: 'one Spark serves one checkpoint, so `lora eval --save-base-report` scores the stock model first and `--against-report` scores the variant against that report' },
};
// what inspect_model counts: Qwen4 35B-A3B is ~56B with its PLE table, GLM-5.3-Flash 320B; memory_needed = 1.1 x params
const PARAMS = { qwen4exp: 56e9, 'glm5-next': 320e9 };
function plan(st, b) {
  const m = st.models.find((x) => x.path === b.model_path) || { name: path.basename(String(b.model_path || '')), arch: 'qwen35' };
  if (/^nomic-bert/.test(m.arch)) throw Object.assign(new Error(`There is no variant to make of ${m.name}: ${m.why}`), { status: 400 });      // (it doesn't write text)
  const can = ['qwen35', 'gemma3', 'granitemoe'].includes(m.arch);
  const lm = m.arch === 'qwen4exp' ? 'qwen4' : m.arch === 'glm5-next' ? 'glm' : null, params = m.params || PARAMS[m.arch] || null;
  if (lm && st.localLora && m.supported !== false) return bigPlan(st, b, m, lm, params);
  if (!can && !lm && m.supported !== false && BIG.pickerRows().some((x) => x.path === m.path)) return bigPlan(st, b, m, null, m.n_params);   // the general engine trains every model it runs
  return {
    model: { name: m.name, arch: m.arch, params, memory_needed: params ? Math.round(params * 1.1) : null, supported: { compile: can, reason: can ? `${m.arch} is trained here` : `${m.arch} can't be trained here: retrieval only` },
      external_lora: lm ? { model: lm, ...EXTERNAL_LORA[lm], ...(lm === 'glm' && params && params < 200e9 ? { train_where: `on rented GPUs with room for a 16-bit LoRA of it (about ${Math.round((2 * params) / 1e9)} GB of bf16 weights, plus working room): \`lora cloud plan\` sizes the box` } : {}) } : null },
    // the real engine's shape (variant.plan): one method for the plan, the pack entries carry none of their own
    method: can ? 'compile' : 'retrieval', methods: can ? ['compile', 'retrieval'] : lm ? ['retrieval', 'external-lora'] : ['retrieval'],
    packs: (b.packs || []).map((k) => ({ key: k, name: k, version: 1, counts: { facts: 1, probes: 1 } })),
    steps: [{ id: 'score', what: 'Score the original model', command: `python -m periscope.packs score ${(b.packs || [])[0] || '<pack>'}`, can_run_now: true }],
    missing: [], summary: can ? `${m.name} can be trained here.` : `${m.name} can't be trained here, so your variant will be this model plus your packs.`,
  };
}
// A plan for Qwen4 or GLM-5.3-Flash (variant.plan with "local-lora" first): trained here piece by piece, as an adapter.
function externalLora(lm, params) {
  return { model: lm, ...EXTERNAL_LORA[lm], ...(lm === 'glm' && params && params < 200e9 ? { train_where: `on rented GPUs with room for a 16-bit LoRA of it (about ${Math.round((2 * params) / 1e9)} GB of bf16 weights, plus working room): \`lora cloud plan\` sizes the box` } : {}) };
}
function bigPlan(st, b, m, lm, params) {
  const methods = lm ? ['local-lora', 'retrieval', 'external-lora'] : ['local-lora', 'retrieval'], method = b.method || methods[0], ext = lm ? externalLora(lm, params) : null, packs = b.packs || [];
  const open = st.open && st.open.m.path === m.path ? st.open.m.speed : null, size = m.size_bytes_total || m.size || 2 * params;
  const local = BIG.localEstimate(m.arch, size, { cfg: b.cfg, judge: b.judge, godot: packs.some((k) => /godot/.test(k)), speed: open }), rec = BIG.recommend(m.arch, local, ext && ext.train_where);
  const name = b.name || 'my-variant', serve = `llama-server -m ${m.path} --lora /data/projects/${m.name}/exports/${name}/${name}.lora.gguf --jinja --host 127.0.0.1 --port 8080`;
  return {
    format: 'variant-plan/1', name, model: { name: m.name, arch: m.arch, params, size, big: true, plan_text: m.plan_text, memory_needed: 2.3e9, supported: { compile: true, how: 'local-lora', reason: null, reasons: [] }, methods, external_lora: ext },
    method, methods, recommended: rec, local, external_lora: ext, judge: method === 'local-lora' ? local.judge : null,
    packs: packs.map((k) => ({ key: k, name: k, version: 1, counts: { facts: 1, probes: 1 } })),
    steps: method === 'local-lora' ? [
      { id: 'build', what: `Train ${packs.length} pack${packs.length === 1 ? '' : 's'} into an adapter for ${m.name} here, test it against the base, and keep it only if it helped`, why: `Periscope opens the file (all parts of a split one) and runs it piece by piece, so it needn't fit in memory. ${local.text} It can be stopped at any time.`, command: `python -m periscope.packs variant build --model ${m.path} --name ${name} ${packs.join(' ')}`, can_run_now: packs.length > 0, estimate: { seconds: local.seconds, text: local.text, measured: local.measured }, method },
      { id: 'try', what: `Try ${name}`, why: 'Ask it the questions that went wrong before.', command: serve, can_run_now: false, blocked_by: ['build the variant first'], method }]
      : [{ id: 'score', what: 'Score the original model', command: `python -m periscope.packs score ${packs[0] || '<pack>'}`, can_run_now: true, method: 'retrieval' }],
    missing: [], warnings: [], ready: true,
    summary: method === 'local-lora' ? `Variant “${name}”: ${m.name} + ${packs.length} pack${packs.length === 1 ? '' : 's'}.\nMethod: local-lora. Periscope opens the file and trains an adapter on the packs together, on this computer.` : `${m.name}: Vision serves the packs' facts in every chat.`,
  };
}
// What variant.build returns for one (variant._build_trained): the adapter, the start command, the verdict.
function bigBuild(st, b) {
  const p = plan(st, b), n = b.name || 'my-variant', dir = `/packs/variants/${n}`, adapter = `/data/projects/${p.model.name}/exports/${n}/${n}.lora.gguf`;
  const output = { at: new Date().toISOString(), method: 'local-lora', trained: true, reused: false, promoted: true, gguf: null, adapter, ollama: null, modelfile: null, llama_server: `${dir}/llama-server.sh`, llama_server_command: `llama-server -m ${b.model_path} --lora ${adapter} --jinja --host 127.0.0.1 --port 8080`, note: null, scorecard_id: 'sc1' };
  const verdict = { promote: true, gain: 0.31, reasons: ['closed-book went from 42% to 73% on 24 held-out questions', 'Godot tasks: 2 of 4 before, 3 of 4 after'] };
  st.variants.unshift({ slug: n, name: n, method: 'local-lora', model: { name: p.model.name, path: b.model_path }, model_path: b.model_path, packs: b.packs || [], verdict, updated: output.at, kept: output.promoted, last: output, outputs: { adapter, llama_server: output.llama_server } });
  if (st.open) st.open.strands.unshift({ id: `v${st.nextId++}`, name: `${n} (variant)`, created: Date.now() / 1000, evidence: { examples: 96, accepted: 96, pairs: 0, docs: 0, qa: 0 }, sources: { captures: [], documents: [] }, config: {}, note: '', models: [p.model.name], fits: {} });
  return { variant: n, name: n, path: dir, method: 'local-lora', trained: true, reused: false, promoted: true, verdict, output, notes: [],
    scorecard: { id: 'sc1', conditions: { closed: { accuracy: 10 / 24, correct: 10, n: 24 }, retrieval: { accuracy: 21 / 24, correct: 21, n: 24 }, compiled: { accuracy: 17.5 / 24, correct: 17, n: 24 }, 'compiled+retrieval': { accuracy: 22 / 24, correct: 22, n: 24 } } } };
}

/* ------------------------------------------------------------------ the benchmark, LoRA, cloud and adapter-eval routes */
const TASKS = [
  { id: 'move3d_camera_relative', title: '3D: W/A/S/D move relative to the camera', category: 'camera, WASD and direction' },
  { id: 'move2d_topdown', title: '2D top-down movement (+Y is down)', category: 'camera, WASD and direction' },
  { id: 'coyote_time_2d', title: 'Coyote time', category: 'game feel' },
  { id: 'jump_buffer_2d', title: 'Jump buffering', category: 'game feel' },
  { id: 'cooldown_timer', title: 'A cooldown timer in game seconds', category: 'time and frame rate' },
];
const ENV_NAME = /^[A-Za-z_][A-Za-z0-9_]*$/;   // server.py _ENV_NAME
const bad = (msg) => [400, { error: msg }];
// server.py _number: a whole number in range, or a 400 naming the field (nothing clipped)
function number(b, key, dflt, lo, hi) {
  const v = b[key];
  if (v == null || v === '') return { n: dflt };
  if (typeof v !== 'number' || !Number.isInteger(v)) return { err: bad(`"${key}" must be a whole number (got ${JSON.stringify(v)})`) };
  if (v < lo || v > hi) return { err: bad(`"${key}" must be between ${lo} and ${hi} (got ${v})`) };
  return { n: v };
}
const personalSlugs = (st, keys) => (keys || []).filter((k) => { const pk = st.packs.find((x) => x.slug === k); return pk && pk.meta && (pk.meta.license === 'personal-copy' || pk.meta.contains_personal_copies); });
const hostOf = (url) => { try { return new URL(url).hostname.replace(/^\[|\]$/g, ''); } catch (_) { return String(url); } };
// a simplified books.is_local_url (the screen's own port is checked against the Python one in workshop.test.js)
const localish = (url) => { const h = hostOf(url); return h === 'localhost' || /^(127\.|10\.|192\.168\.)/.test(h) || h.endsWith('.local') || !h.includes('.'); };
// jobs.require_private_targets' refusal, word for word
function refusal(personal, role, host, said, what) {
  return `${personal.join(', ')} hold(s) text from books you own, and the ${role} at ${host} is outside your machines: ${said} So nothing was sent. Use a model on your own machines, leave those packs out, or allow a hosted model (--allow-hosted / "allow_hosted": true).`;
}
// The route's check (URL and model name alone: 403) and the job's (it also asks Vision about port 8337): a message, or null.
function privacyRefusal(st, personal, targets, allowHosted, what, inJob) {
  if (!personal.length || allowHosted) return null;
  for (const [role, t] of targets) {
    const host = hostOf(t.base_url);
    if (!localish(t.base_url)) return refusal(personal, role, host, `${what[0].toUpperCase() + what.slice(1)} would be sent to ${host} (${t.base_url}), which is not on this computer or your local network.`);
    if (inJob && isVisionUrl(t.base_url) && st.visionPrivate !== true) {
      return refusal(personal, role, host, `${t.base_url} is Vision's local API server, which can forward ${what} to a hosted provider, and Periscope couldn't confirm that the route '${t.model || '(Vision main model)'}' runs on your own hardware (Vision's answer doesn't say whether the route is private).`);
    }
  }
  return null;
}
// lora_recipe.choose_route's answers for "auto", word for word
const ROUTE_WHY = {
  gguf: "Qwen4 35B-A3B is ~56B parameters with its PLE n-gram table (~112 GB in bf16), so a 16-bit LoRA with everything on the GPU needs ~130 GB: more than one DGX Spark (128 GB, shared with the OS). Unsloth's training on the quantized GGUF you serve fits the Spark; the 16-bit route is the fallback for a rented H200 141GB (or 2x H100 80GB), or with the PLE table offloaded (~84 GB)",
  lora16: 'no Qwen4 GGUF given, so the 16-bit route on the Hugging Face checkpoint. Qwen4 35B-A3B is ~56B parameters with its PLE n-gram table (~112 GB in bf16), so a 16-bit LoRA with everything on the GPU needs ~130 GB: more than one DGX Spark (128 GB, shared with the OS): train it on a rented H200 141GB (or 2x H100 80GB), or with the PLE table offloaded (~84 GB), or pass base_gguf (the GGUF you serve) for the route that trains on the Spark',
  cloud: "GLM needs a 16-bit LoRA (~640 GB of bf16 weights), which one Spark can't hold",
};
const PROVIDERS = [
  { name: 'hf-jobs', title: 'Hugging Face Jobs', key_env: ['HF_TOKEN'], docs: ['https://huggingface.co/docs/huggingface_hub/guides/jobs'], available: true, reason: null },
  { name: 'ssh', title: 'Your own GPU box (SSH)', key_env: [], docs: [], available: true, reason: null },
];
function providers(st) {
  return PROVIDERS.map((p) => { const src = Object.fromEntries(p.key_env.map((k) => [k, (st.creds[p.name] || {})[k] ? 'file' : null])); return { ...p, configured: Object.values(src).every(Boolean), sources: src }; });
}
// cloud_train.plan_job: the provider's plan plus the consent block (what would leave, bound to files, options, endpoint)
function cloudPlan(st, b) {
  const rec = st.recipes.find((r) => r.path === b.recipe || r.slug === b.recipe);
  if (!rec) return [404, { error: `No LoRA recipe ${JSON.stringify(b.recipe)}` }];
  const prov = PROVIDERS.find((x) => x.name === b.provider);
  if (!prov) return [404, { error: `No cloud provider ${JSON.stringify(b.provider)}; known: ${PROVIDERS.map((x) => x.name).join(', ')}` }];
  const opts = b.options || {}, priv = rec.personal_copies.length > 0, books = priv ? ['Godot 4 Game Development'] : [];
  const uploads = [{ path: 'data/train.jsonl', bytes: 2140000, sha256: 'ab12', what: 'training examples', to: `periscope/${rec.slug}-data` },
    { path: 'train_lora.py', bytes: 48000, sha256: 'cd34', what: 'the training script', to: `periscope/${rec.slug}-data` }];
  const kept = ['data/heldout.json', 'data/manifest.json', 'recipe.json'];
  const text = `This uploads 2 files (2.1 MB of training examples${priv ? `, including text from ${books.length} book you own` : ''}, 48 KB of the training script) to ${prov.title} (a private dataset repo in your account). Kept on this machine, not sent: ${kept.join(', ')}. They stay there until you run forget.`;
  return [200, { provider: prov.name, recipe_dir: rec.path, supported: true, why: '', base_model_id: rec.model === 'glm' ? 'zai-org/GLM-5.3-Flash' : 'Qwen/Qwen4-35B-A3B', hardware: opts.flavor || 'h200x2', estimate: { gpu_hours: 0.4 }, uploads, downloads: ['adapter/'], notes: [],
    consent: { provider: prov.name, provider_title: prov.title, uploads, bytes: 2188000, private_data: priv, private_books: books, private_why: null, uploads_ok: false, private_data_ok: false,
      keeps_data_until: 'until you run forget', warnings: [], kept_home: kept, text, binding: { options: JSON.stringify(opts, Object.keys(opts).sort()), files: uploads.map((x) => x.sha256) } } }];
}
const jobRow = (j) => ({ id: `${j.provider}-${j.job_id}`, provider: j.provider, job_id: j.job_id, state: j.state, created: j.created, recipe_dir: j.recipe_dir, record: j.record, base_model_id: null, fetched: false, forgotten: false, trusted: true, foreign: false, warning: null });
function benchReport(st, b, packs) {
  const conds = b.conditions || ['closed', 'rules', 'retrieval'], n = b.n || 3, tasks = {}, info = {}, totals = {}, overall = {};
  const ts = b.category ? TASKS.filter((t) => t.category === b.category) : TASKS;
  for (const t of ts) { info[t.id] = { title: t.title, category: t.category }; tasks[t.id] = Object.fromEntries(conds.map((c) => [c, { n, answered: n, passed: 1, rate: 1 / n, failed_checks: {} }])); }
  for (const c of conds) { totals[c] = { answered: n * ts.length, passed: ts.length }; overall[c] = 1 / n; }
  const id = `${String((b.target || {}).model || 'model').toLowerCase().replace(/[^a-z0-9]+/g, '-')}-2026122${st.reports.length}T100000Z.json`;
  return { format: 'godot-bench/1', model: (b.target || {}).model || '', target: b.target, godot_version: '4.8.stable', at: '2026-12-21T10:00:00Z', settings: { n }, conditions: conds, tasks, task_info: info, overall, totals,
    by_pain_point: {}, skipped: { tasks: [], conditions: [] }, notes: [], saved: `/home/me/.periscope/godot-bench/${id}`, id, summary: `${ts.length} tasks, ${n} tries each.`, privacy_warnings: [], packs };
}
function evalResult(b) {
  if (b.save_base_report) {
    return { format: 'adapter-eval-base/1', id: 'base-20261221T101500Z', mode: 'base_report', base: { base_url: b.url, model: b.model, kind: b.kind }, packs: {}, regression: { n: 40, accuracy: 0.95 }, godot: { skipped: 'not asked' }, private: false, notes: [],
      saved: `${b.recipe_dir || '/home/me/.periscope/lora-evals'}/base-20261221T101500Z.json` };
  }
  return { format: 'adapter-eval/1', mode: b.toggle_lora ? 'toggle_lora' : b.against_report ? 'against_report' : 'two_targets',
    verdict: { keep: true, reasons: ['keep it', 'closed-book accuracy on the packs’ tests rose 38% → 52% (+14.0 points, n=81; needs +5)'], checks: { closed: { ok: true, base: 0.38, adapter: 0.52, delta: 0.14, n: 81 } } },
    notes: [], saved: `${b.recipe_dir || '/home/me/.periscope/lora-evals'}/adapter-eval-20261221T100000Z.json`, summary: 'keep it', privacy_warnings: [] };
}
function newerRoutes(st, method, p, u, b, job, pack) {
  let m;
  if (method === 'GET') {
    if (p === '/godot/bench') return [200, { reports: st.reports.map((r) => ({ id: r.id, model: r.model, created: r.at, at: r.at, overall: r.overall, tasks: Object.keys(r.tasks).length, conditions: r.conditions, path: r.saved })), dir: '/home/me/.periscope/godot-bench' }];
    if (p === '/lora/recipes') return [200, { recipes: st.recipes }];
    if (p === '/lora/cloud/providers') return [200, { providers: providers(st), credentials_file: '/home/me/.periscope/credentials.json' }];
    if (p === '/lora/cloud/jobs') return [200, { jobs: st.cloudJobs.map(jobRow) }];
    if ((m = /^\/lora\/cloud\/jobs\/([^/]+)$/.exec(p))) {
      const j = st.cloudJobs.find((x) => `${x.provider}-${x.job_id}` === decodeURIComponent(m[1]));
      if (!j) return [404, { error: `No cloud job ${m[1]}` }];
      return [200, { id: `${j.provider}-${j.job_id}`, job: { provider: j.provider, job_id: j.job_id, record: j.record }, trusted: true, foreign: false, warning: null, status: { state: j.state, progress: null, message: 'waiting for an H200' }, status_error: null, logs: null }];
    }
    return null;
  }
  if (p === '/godot/bench') {
    const t = b.target || {};
    if (!t.base_url) return bad('Name the model to benchmark: "target": {"base_url": "http://127.0.0.1:8080/v1", "model": ...}');
    if (t.api_key_env && !ENV_NAME.test(t.api_key_env)) return bad(`"api_key_env" must be an environment variable name (got ${JSON.stringify(t.api_key_env)})`);
    if (b.tasks && b.category) return bad('Give "tasks" or "category", not both');
    const N = number(b, 'n', 3, 1, 50); if (N.err) return N.err;
    const conds = b.conditions || ['closed', 'rules', 'retrieval'], retr = conds.some((c) => c.split('+').includes('retrieval'));
    if (b.conditions && retr && !(b.packs || []).length) return bad('The retrieval conditions put facts from your packs in front of the prompt: name them, "packs": ["godot-4-8-official-docs"], or leave retrieval out of "conditions"');
    const personal = retr ? personalSlugs(st, b.packs) : [], targets = [['model being benchmarked', t]];
    const no = privacyRefusal(st, personal, targets, b.allow_hosted === true, 'their facts', false); if (no) return [403, { error: no }];
    const inJob = privacyRefusal(st, personal, targets, b.allow_hosted === true, 'their facts', true);
    return [200, job('godot-bench', () => { const r = benchReport(st, { ...b, n: N.n }, b.packs || []); st.reports.unshift(r); return r; }, inJob)];
  }
  if (p === '/lora/recipe') {
    const packs = b.packs || []; if (!packs.length) return bad('Name the packs to train on: "packs": ["godot-4"]');
    const lm = b.model === 'qwen4' || b.model === 'glm' ? b.model : /glm/i.test(b.base_gguf || '') ? 'glm' : 'qwen4';
    const route = b.route && b.route !== 'auto' ? b.route : lm === 'glm' ? 'cloud' : b.base_gguf ? 'gguf' : 'lora16';
    const slug = `${lm}-${packs.join('-')}`.slice(0, 60), dir = `/home/me/KnowledgePacks/_lora/${slug}`, personal = personalSlugs(st, packs);
    const rec = { format: 'lora-recipe/1', slug, name: `${packs.map((k) => (pack(k) || {}).name || k).join(' + ')} -> ${lm}`, model: lm, route, route_why: b.route && b.route !== 'auto' ? 'asked for' : ROUTE_WHY[route], fallback_route: route === 'gguf' ? 'lora16' : null,
      packs: packs.map((k) => ({ slug: k, name: (pack(k) || {}).name || k, version: 1, personal_copies: personal.includes(k) })), private: true, personal_copies: personal, book_count: personal.length ? 1 : 0,
      notice: personal.length ? 'Holds material from personal copies of books: exported for the owner’s private training only.' : 'For your private training: nothing in this folder uploads anything.',
      base: { gguf: b.base_gguf || null, hf: b.base_hf || null }, commands: { dry_run: 'python train_lora.py --dry-run', train: 'python train_lora.py' }, steps_estimate: 412,
      created: '2026-12-21T09:00:00Z', updated: `2026-12-21T09:0${st.recipes.length}:00Z`, warnings: [], notes: [] };
    return [200, job('lora-recipe', () => {
      st.recipes = [{ slug, name: rec.name, model: lm, route, packs, private: true, personal_copies: personal, book_count: rec.book_count, base_arch: null, created: rec.created, updated: rec.updated, path: dir, adapter: null }, ...st.recipes.filter((r) => r.slug !== slug)];
      return { ...rec, path: dir };
    })];
  }
  if (p === '/lora/eval') {
    if (!b.url) return bad('Name the base model\'s endpoint: "url": "http://127.0.0.1:8080/v1"');
    for (const k of ['api_key_env', 'adapter_api_key_env']) if (b[k] && !ENV_NAME.test(b[k])) return bad(`"${k}" must be an environment variable name (got ${JSON.stringify(b[k])})`);
    if ('api_key' in b || 'adapter_api_key' in b) return bad('An API key is never sent in a body: name the environment variable that holds it ("api_key_env")');
    const modes = [['adapter_url/adapter_model', !!(b.adapter_url || b.adapter_model)], ['toggle_lora', b.toggle_lora === true], ['save_base_report', b.save_base_report === true], ['against_report', !!b.against_report]].filter(([, on]) => on).map(([k]) => k);
    if (modes.length !== 1) return bad(`Give exactly one of "adapter_url"/"adapter_model" (a second endpoint), "toggle_lora": true, "save_base_report": true or "against_report"${modes.length ? ` (got ${modes.join(', ')})` : ''}`);
    const N = number(b, 'n', 3, 1, 50); if (N.err) return N.err;
    if (b.recipe_dir && !st.recipes.some((r) => r.path === b.recipe_dir)) return [404, { error: `No LoRA recipe ${JSON.stringify(b.recipe_dir)}` }];
    const targets = [['base model', { base_url: b.url, model: b.model }]];
    if (b.adapter_url || b.adapter_model) targets.push(['adapter model', { base_url: b.adapter_url || b.url, model: b.adapter_model || b.model }]);
    const personal = personalSlugs(st, b.packs);
    const no = privacyRefusal(st, personal, targets, b.allow_hosted === true, 'their test questions and facts', false); if (no) return [403, { error: no }];
    return [200, job('lora-eval', () => evalResult(b), privacyRefusal(st, personal, targets, b.allow_hosted === true, 'their facts and test questions', true))];
  }
  if (p === '/lora/cloud/login') {
    const prov = PROVIDERS.find((x) => x.name === b.provider); if (!prov) return [404, { error: `No cloud provider ${JSON.stringify(b.provider)}` }];
    if (!b.values || typeof b.values !== 'object' || !Object.keys(b.values).length) return bad('Send the credentials as "values": {"NAME": "value"}');
    const saved = [], removed = [];
    for (const [k, v] of Object.entries(b.values)) { if (v) { (st.creds[prov.name] = st.creds[prov.name] || {})[k] = true; saved.push(k); } else { delete (st.creds[prov.name] || {})[k]; removed.push(k); } }
    const entry = providers(st).find((x) => x.name === prov.name);
    return [200, { provider: prov.name, saved, removed, path: '/home/me/.periscope/credentials.json', configured: entry.configured, sources: entry.sources }];
  }
  if (p === '/lora/cloud/plan') return cloudPlan(st, b);
  const fg = p.match(/^\/lora\/cloud\/jobs\/([^/]+)\/forget$/);
  if (fg) {
    const j = st.cloudJobs.find((x) => `${x.provider}-${x.job_id}` === decodeURIComponent(fg[1]));
    if (!j) return [404, { error: `No cloud job ${decodeURIComponent(fg[1])}` }];
    j.forgotten = true;
    const keepAdapter = j.provider === 'hf-jobs' && b.delete_adapter !== true;
    return [200, { deleted: ['the dataset repo'], kept: keepAdapter ? ['the adapter repository'] : [], note: null }];
  }
  if (p === '/lora/cloud/submit') {
    const c = b.consent;
    if (!c || typeof c !== 'object' || !Object.keys(c).length) return [403, { error: `Nothing was sent. Uploading to ${b.provider} needs your consent.` }];
    if (c.provider !== b.provider) return [403, { error: `Nothing was sent. This consent names ${JSON.stringify(c.provider)}, not ${JSON.stringify(b.provider)}: consent is given to one provider at a time.` }];
    if (c.uploads_ok !== true) return [403, { error: `Nothing was sent. The consent doesn't say yes to uploading to ${b.provider} ("uploads_ok" must be true).` }];
    const [code, pl] = cloudPlan(st, b); if (code !== 200) return [code, pl];
    if (pl.consent.private_data && c.private_data_ok !== true) return [403, { error: 'Nothing was sent: the training data holds text from books you own, and the consent doesn\'t say "private_data_ok".' }];
    if (JSON.stringify(c.binding) !== JSON.stringify(pl.consent.binding)) return [403, { error: 'Nothing was sent: the files, destination or settings changed since the plan was agreed. Plan again.' }];
    const j = { provider: b.provider, job_id: `job-${st.cloudJobs.length + 1}`, state: 'queued', created: '2026-12-21T10:00:00Z', recipe_dir: pl.recipe_dir };
    j.record = `${j.recipe_dir}/cloud/jobs/${j.provider}-${j.job_id}.json`;
    st.cloudJobs.unshift(j);
    return [200, { provider: j.provider, job_id: j.job_id, record: j.record, created: j.created, recipe_dir: j.recipe_dir, id: `${j.provider}-${j.job_id}` }];
  }
  return null;
}

function isVisionUrl(u) { try { const x = new URL(u); return ['127.0.0.1', 'localhost'].includes(x.hostname) && x.port === '8337'; } catch (_) { return false; } }

/* ------------------------------------------------------------------ the helper models */
const VISION_URL = 'http://127.0.0.1:8337/v1';                                        // jobs.VISION_URL
const STRANDS_READER = { base_url: 'http://127.0.0.1:11434/v1', model: 'gemma3:4b' };  // strand_jobs.reader_settings' default
// what Vision's /v1/models lists (its routes: jobs.list_models' "routes"), and what other servers answer when asked
const VISION_ROUTES = [{ id: 'kimi-for-coding', name: 'Kimi for Coding', main: false, private: false }, { id: 'qwen4-35b-a3b', name: 'qwen4-35b-a3b', main: true, private: true },
  { id: 'claude-sonnet-4-5', name: 'claude-sonnet-4-5', main: false, private: false }, { id: 'gemma3:27b', name: 'gemma3:27b', main: false, private: true }];
const SERVERS = {
  'http://spark.local:8000/v1': { models: ['qwen4-35b-a3b', 'glm-5.3-flash'] },
  'https://api.moonshot.ai/v1': { models: ['kimi-k2.5', 'kimi-k2-thinking'], key: true },
  'http://127.0.0.1:11434/v1': { models: ['gemma3:27b', 'gemma3:4b', 'qwen2.5vl:7b'] },
  'http://slow.local:8000/v1': { models: ['slow-model'], delayMs: 900 },
};
const mask = (k) => (k ? '•'.repeat(8) + String(k).slice(-4) : '');   // jobs.mask_key
const sameUrl = (a, b) => String(a || '').replace(/\/+$/, '') === String(b || '').replace(/\/+$/, '');
const HOSTED_MODEL = /(^|[/:\s])(claude|anthropic|gpt-(?!oss)|chatgpt|openai|o[1345](-|$)|gemini|grok|kimi|moonshot|sonnet|opus|haiku|command-r|mistral-(large|medium)|deepseek-(chat|reasoner)|sonar|perplexity)/i;
// The contract's P (jobs.helper_privacy), from books.reader_privacy: "vision" for Vision's API server with a
// non-hosted model name, "hosted" for anything reader_privacy calls not local ("via": "vision" or "gateway" when that
// is a hosted model behind a server on your machines).
// Python's repr() of a string, as the engine's f-strings quote it ({x!r})
const pyRepr = (s) => { const v = String(s); return v.includes("'") && !v.includes('"') ? `"${v}"` : `'${v.replace(/\\/g, '\\\\').replace(/'/g, "\\'")}'`; };
// books.url_location, for the hosts this stub knows
const urlLocation = (url) => { const h = hostOf(url); return h === 'localhost' || /^127\./.test(h) ? 'on this computer' : /^(10\.|192\.168\.)/.test(h) ? 'on your local network' : 'on your own network'; };
function privacyP(url, model) {
  const host = hostOf(url);
  if (!localish(url)) return { where: 'hosted', local: false, host, warning: `Book pages would be sent to ${host} (${url}), which is not on this computer or your local network.`, via: null };
  let port = ''; try { port = new URL(url).port; } catch (_) { /* not a URL */ }
  const via = port === '8337' ? "Vision's local API server" : `the server at ${url}`;
  if (model && HOSTED_MODEL.test(model)) return { where: 'hosted', local: false, host, warning: `${url} is ${urlLocation(url)}, but the model ${pyRepr(model)} looks like a hosted model: ${via} would forward book pages to its provider. Use a model that runs on your own hardware (your Spark, Ollama…).`, via: port === '8337' ? 'vision' : 'gateway' };
  if (port === '8337') return { where: 'vision', local: true, host, warning: `${url} is Vision's local API server: book pages go wherever the route ${pyRepr(model || '(Vision main model)')} sends them. Make sure that route runs on your own hardware, not a hosted provider.`, via: null };
  return { where: urlLocation(url) === 'on this computer' ? 'this computer' : 'your network', local: true, host, warning: null, via: null };
}
// GET /teacher and POST /teacher (jobs.teacher_settings); GET /helpers' "teacher" adds "saved" and "privacy" (jobs.teacher_view)
const teacherSettings = (st) => { const t = st.teacher; return { base_url: t.base_url, model: t.model || '', api_key: mask(t.api_key), api_key_env: t.api_key_env || '', is_vision: isVisionUrl(t.base_url), default_url: VISION_URL }; };
const teacherShape = (st) => { const t = st.teacher; return { saved: st.teacherSaved !== false, ...teacherSettings(st), privacy: privacyP(t.base_url, t.model || '') }; };
// jobs.reader_view
const readerShape = (st) => { const r = st.reader || STRANDS_READER; return { saved: !!st.reader, base_url: r.base_url, model: r.model || '', api_key: mask(r.api_key), api_key_env: r.api_key_env || '', default_url: STRANDS_READER.base_url, privacy: privacyP(r.base_url, r.model || '') }; };
const noPack = (k) => [404, { error: `No knowledge pack ${pyRepr(k)} under /home/me/KnowledgePacks` }];   // PackStore.get
const ENV_WHY = 'must be the name of an environment variable (letters, digits and _, such as OPENAI_API_KEY), not the key itself.';
// server.py _text_fields: each named field present is text or null (a 400 names the field, never its value)
const notText = (b, keys) => keys.find((k) => k in b && b[k] != null && typeof b[k] !== 'string');
// GET /helpers' "pack": the pack's own pack.json layers, and the order book pages would be offered (jobs.default_book_reader)
function packHelpers(st, pk) {
  const m = pk.meta || {}, t = st.teacher;
  const raw = (x) => (x && typeof x === 'object' ? { base_url: x.base_url || '', model: x.model || '', api_key_env: x.api_key_env || '' } : null);
  // resolve_teacher: a layer naming another server starts afresh, else it overrides the setting field by field
  const over = (x) => (x.base_url && !sameUrl(x.base_url, t.base_url) ? { base_url: x.base_url, model: x.model || '' } : { base_url: t.base_url, model: x.model || t.model || '' });
  const own = { teacher: raw(m.teacher), reader: raw(m.reader) };
  if (own.teacher) { own.teacher.effective = over(m.teacher); own.teacher.privacy = privacyP(own.teacher.effective.base_url, own.teacher.effective.model); }
  if (own.reader) own.reader.privacy = own.reader.base_url ? privacyP(own.reader.base_url, own.reader.model) : null;
  const ROLE = { "the pack's reader": 'pack_reader', "Periscope's reader": 'reader', "the pack's teacher": 'pack_teacher', "Periscope's teacher": 'teacher' };
  const cands = [];
  if (m.reader && m.reader.base_url) cands.push(["the pack's reader", m.reader]);
  if (st.reader) cands.push(["Periscope's reader", st.reader]);
  if (m.teacher && typeof m.teacher === 'object') cands.push(["the pack's teacher", over(m.teacher)]);
  cands.push(["Periscope's teacher", t]);
  const seen = new Set(), book_readers = [];
  for (const [label, x] of cands) {
    const k = `${String(x.base_url).replace(/\/+$/, '')}|${x.model || ''}`;
    if (!seen.has(k)) { seen.add(k); book_readers.push({ label, role: ROLE[label], base_url: x.base_url, model: x.model || '', privacy: privacyP(x.base_url, x.model || '') }); }
  }
  return { slug: pk.slug, name: pk.name, personal_copy: !!(m.license === 'personal-copy' || m.contains_personal_copies), ...own, book_readers };
}
// jobs.URL_MAX, MODEL_MAX, ENV_MAX, KEY_MAX
const URL_MAX = 2048, MODEL_MAX = 512, ENV_MAX = 256, KEY_MAX = 8192;
const netlocOf = (url) => String(url || '').replace(/^[A-Za-z][A-Za-z0-9+.-]*:\/\//, '').split(/[/?#]/)[0];
// jobs.check_base_url: an error in plain words starting with `what`, or null. The value is never quoted back (a key
// pasted into the wrong box must not come back in an error).
function urlRefusal(url, what) {
  const v = String(url || '').trim();
  if (!/^https?:\/\//.test(v)) return `${what} must start with http:// or https://`;
  if (v.length > URL_MAX) return `${what} is too long (at most ${URL_MAX} characters).`;
  if (/[\x00-\x20\x7f-\x9f]/.test(v)) return `${what} can't have spaces or line breaks in it.`;
  let u; try { u = new URL(v); } catch (_) { return `${what} isn't an address that works: check the host name and the port.`; }
  if (netlocOf(v).includes('@')) return `${what} can't hold a user name or password (user:password@): it would be shown and stored as plain text. Give the key's environment variable as "api_key_env" instead.`;
  if (v.includes('?') || v.includes('#')) return `${what} can't have a ?query or #fragment: a key in it would be shown and stored as plain text. Give just the server's address, such as http://127.0.0.1:11434/v1, and the key's environment variable as "api_key_env".`;
  if (!u.hostname) return `${what} has no host name, such as 127.0.0.1 or spark.local.`;
  return null;
}
// jobs._checked: a non-empty helper field from a request (never quoting it), an error or null
function fieldRefusal(k, v, what) {
  if (k === 'base_url') return urlRefusal(v, `The ${what}'s URL`);
  if (k === 'model' && (v.length > MODEL_MAX || /[\x00-\x1f\x7f-\x9f]/.test(v))) return `The ${what}'s model name must be one line of at most ${MODEL_MAX} characters.`;
  if (k === 'api_key_env' && (v.length > ENV_MAX || !ENV_NAME.test(v))) return `The ${what}'s key variable ${ENV_WHY}`;
  if (k === 'api_key' && (v.length > KEY_MAX || !/^[\x21-\x7e]+$/.test(v))) return `The ${what}'s API key can only hold letters, digits and punctuation, with no spaces (at most ${KEY_MAX} characters). Was something else pasted into it?`;
  return null;
}
// jobs._patched, the rules Periscope's teacher and reader share: {t} or {err}. An api_key starting with "•" is the
// masked one shown: it keeps the stored key. Another server forgets the stored key, and the key variable unless a
// different one is sent with it (the same name is a form still holding what it was filled with).
function patchHelper(cur, b, what, dflt) {
  const t = { base_url: cur.base_url || dflt, model: cur.model || '', api_key: cur.api_key || '', api_key_env: cur.api_key_env || '' }, old = t.base_url, oldEnv = t.api_key_env;
  for (const k of ['base_url', 'model', 'api_key', 'api_key_env']) {
    if (!(k in b)) continue;
    if (b[k] != null && typeof b[k] !== 'string') return { err: `"${k}" must be text` };
    const v = String(b[k] ?? '').trim();
    if (k === 'api_key' && v.startsWith('•')) continue;
    const no = v ? fieldRefusal(k, v, what) : null; if (no) return { err: no };
    t[k] = v;
  }
  t.base_url = t.base_url || dflt;
  if (!sameUrl(t.base_url, old)) {
    const sent = String(b.api_key || '').trim(), sentEnv = String(b.api_key_env || '').trim();
    if (!sent || sent.startsWith('•')) t.api_key = '';
    if (!sentEnv || sentEnv === oldEnv) t.api_key_env = '';
  }
  return { t };
}
function helperRoutes(st, method, p, u, b, pack) {
  let m;
  if (!st.helpersRoute && (/^\/helpers(\/|$)/.test(p) || p === '/reader' || /^\/packs\/[^/]+\/helpers$/.test(p))) return [404, { detail: 'Not Found' }];
  if (method === 'GET') {
    if (p !== '/helpers') return null;
    const out = { vision_url: VISION_URL, teacher: teacherShape(st), reader: readerShape(st), pack: null };
    const k = u.searchParams.get('pack');
    if (k) { const pk = pack(k); if (!pk) return noPack(k); out.pack = packHelpers(st, pk); }
    return [200, out];
  }
  if (p === '/teacher') {
    const r = patchHelper(st.teacher, b, 'teacher', VISION_URL); if (r.err) return bad(r.err);
    st.teacher = r.t; st.teacherSaved = true;
    return [200, teacherSettings(st)];
  }
  if (p === '/reader') {
    if (b.clear === true) { st.reader = null; return [200, readerShape(st)]; }
    const nt = notText(b, ['base_url', 'model', 'api_key', 'api_key_env']); if (nt) return bad(`"${nt}" must be text`);
    if (!['base_url', 'model', 'api_key', 'api_key_env'].some((k) => k in b)) return bad('Send the reader as "base_url" and "model" (and "api_key_env", the name of an environment variable holding its key, if it needs one), or "clear": true to stop using one.');
    const r = patchHelper(st.reader || STRANDS_READER, b, 'reader', STRANDS_READER.base_url); if (r.err) return bad(r.err);
    st.reader = r.t;
    return [200, readerShape(st)];
  }
  if (p === '/helpers/models') {
    // jobs.list_models' checks and answers, word for word
    const nt = notText(b, ['base_url', 'api_key', 'api_key_env', 'for']); if (nt) return bad(`"${nt}" must be text`);
    const url = String(b.base_url || '').trim(), role = { helper: 'teacher' }[String(b.for || '').trim()] || String(b.for || '').trim();
    if (!url) return bad('Give the server\'s address ("base_url"), such as http://127.0.0.1:11434/v1');
    const nu = urlRefusal(url, "The server's address"); if (nu) return bad(nu);
    if (!['', 'teacher', 'reader'].includes(role)) return bad('"for" must be "teacher" (the helper) or "reader"');
    let env = String(b.api_key_env || '').trim();
    if (env && (env.length > ENV_MAX || !ENV_NAME.test(env))) return bad(`The key variable ${ENV_WHY}`);
    const typed = String(b.api_key || '').trim();
    if (typed && !typed.startsWith('•') && (typed.length > KEY_MAX || !/^[\x21-\x7e]+$/.test(typed))) return bad(`An API key can only hold letters, digits and punctuation, with no spaces (at most ${KEY_MAX} characters). Was something else pasted into it?`);
    const saved = role === 'teacher' ? st.teacher : role === 'reader' ? st.reader : null;
    const same = !!saved && sameUrl(saved.base_url, url);
    // the saved helper's key variable sent along with another server: not used for it
    const carried = env && saved && !same && env === String(saved.api_key_env || '').trim() ? netlocOf(saved.base_url) || 'another server' : null;
    if (carried) env = '';
    const auth = typed && !typed.startsWith('•') ? 'typed' : env ? 'variable' : same && (saved.api_key || saved.api_key_env) ? 'saved' : 'none';
    st.listed.push({ base_url: url, for: role || null, auth });
    if (sameUrl(url, VISION_URL)) {
      const routes = [...VISION_ROUTES, ...(st.visionExtra || [])];
      return [200, st.visionUp ? { base_url: url, reachable: true, error: null, models: routes.map((r) => r.id), routes }
        : { base_url: url, reachable: false, error: "Vision isn't answering at 127.0.0.1:8337 (connection refused). Is it running, with the Local API server on (Vision ▸ Settings ▸ General ▸ Local API server)?", models: null, routes: null }];
    }
    const s = SERVERS[url.replace(/\/+$/, '')];
    if (!s) return [200, { base_url: url, reachable: false, error: `Nothing is answering at ${url} (connection refused). Is the server running, and is the address right? It usually ends in /v1.`, models: null, routes: null }];
    if (s.key && auth === 'none') {
      const more = carried ? ` The key variable given is the one saved for the ${role === 'teacher' ? 'helper' : role} at ${carried}, so it wasn't sent to this server: name the variable that holds this server's key.` : ' Give the name of the environment variable that holds its key, or type the key.';
      return [200, { base_url: url, reachable: true, error: `The server at ${url} wants an API key, or didn't accept the one given (HTTP 401).${more}`, models: null, routes: null }];
    }
    return [200, { base_url: url, reachable: true, error: null, models: s.models, routes: null }];
  }
  if ((m = /^\/packs\/([^/]+)\/helpers$/.exec(p))) {
    // jobs.set_pack_helpers / _pack_helper: both fields checked before either is written; only base_url, model and
    // api_key_env are kept; a change bumps the version, a request that changes nothing writes nothing
    const k = decodeURIComponent(m[1]), pk = pack(k);
    if (!pk) return noPack(k);
    if (!('teacher' in b) && !('reader' in b)) return bad('Send "teacher" and/or "reader": an object such as {"base_url": "...", "model": "..."}, or null to stop using the pack\'s own one');
    const wanted = {};
    for (const role of ['teacher', 'reader']) {
      if (!(role in b)) continue;
      const x = b[role], what = role === 'teacher' ? 'helper' : 'reader';
      if (x === null) { wanted[role] = null; continue; }
      if (typeof x !== 'object' || Array.isArray(x)) return bad(`"${role}" must be an object such as {"base_url": "${VISION_URL}", "model": ""}, or null to stop using the pack's own ${what}`);
      if (x.api_key != null && x.api_key !== '') return bad(`A pack can't keep an API key: pack.json goes with the pack when it's exported or backed up. Give the name of an environment variable that holds the key instead ("api_key_env"), or set the key on Periscope's own ${what}, which keeps it in Periscope's settings on this computer.`);
      const nt = ['base_url', 'model', 'api_key_env'].filter((f) => x[f] != null && typeof x[f] !== 'string');
      if (nt.length) return bad(`"${role}": ${nt.join(', ')} must be text`);
      const url = String(x.base_url || '').trim(), env = String(x.api_key_env || '').trim(), model = String(x.model || '').trim();
      if (!url) return bad(`"${role}" needs a base_url: the server's address, such as "${VISION_URL}" for Vision`);
      const nu = urlRefusal(url, `"${role}": the base_url`); if (nu) return bad(nu);
      if (model.length > MODEL_MAX || /[\x00-\x1f\x7f-\x9f]/.test(model)) return bad(`"${role}": the model name must be one line of at most ${MODEL_MAX} characters.`);
      if (env && (env.length > ENV_MAX || !ENV_NAME.test(env))) return bad(`"${role}": api_key_env ${ENV_WHY}`);
      wanted[role] = { base_url: url, model, api_key_env: env };
    }
    // jobs._carried_key_env: a key variable saved for another server (the pack's own, or Periscope's) is refused
    for (const [role, v] of Object.entries(wanted)) {
      if (!v || !v.api_key_env) continue;
      const what = role === 'teacher' ? 'helper' : 'reader', own = (pk.meta && pk.meta[role]) || {}, peri = (role === 'teacher' ? st.teacher : st.reader) || {};
      for (const [whose, sv] of [[`this pack's ${what}`, own], [`Periscope's ${what}`, peri]]) {
        if (String(sv.api_key_env || '').trim() === v.api_key_env && sv.base_url && !sameUrl(sv.base_url, v.base_url)) {
          return bad(`"${role}": that key variable is the one saved for ${whose} at ${netlocOf(sv.base_url) || 'another server'}. A key is for the server it was given for, so it isn't used for ${netlocOf(v.base_url)}: name the environment variable that holds this server's key, or leave "api_key_env" empty.`);
        }
      }
    }
    pk.meta = pk.meta || {};
    let changed = false;
    for (const [role, v] of Object.entries(wanted)) {
      if (v === null) { if (role in pk.meta) { delete pk.meta[role]; changed = true; } }
      else if (JSON.stringify(pk.meta[role]) !== JSON.stringify(v)) { pk.meta[role] = v; changed = true; }
    }
    if (changed) pk.version = (pk.version || 1) + 1;
    return [200, packHelpers(st, pk)];
  }
  return null;
}

function start(st) {
  const job = (kind, result, error = null) => {
    const id = `j${st.nextId++}`;
    st.jobs[id] = { id, kind, progress: 0, msg: 'starting', done: false, error: null, result: null, _left: st.jobPolls, _result: result, _error: error };
    return { id, kind, progress: 0, msg: 'starting', done: false, error: null, result: null };
  };
  const pack = (k) => st.packs.find((p) => p.slug === k || p.id === k);
  // a job that takes `ms`: progress and "eta" from the clock, `result()` at the end; a trace also has "partial"
  const slow = (kind, ms, result, msgs, words) => {
    const id = `j${st.nextId++}`;
    st.jobs[id] = { id, kind, progress: 0, msg: 'starting', done: false, error: null, result: null, eta: +(ms / 1000).toFixed(2), stopped: false, stoppable: true, _t0: Date.now(), _ms: ms, _result: result, _msgs: msgs || ['Working'], _words: words };
    return pub(st.jobs[id]);
  };
  const pub = (j) => Object.fromEntries(Object.entries(j).filter(([k]) => !k.startsWith('_')));
  const partial = (j, t) => {
    const w = j._words, n = Math.max(0, Math.min(w.words.length, Math.floor((t - w.first) / Math.max(1, w.each)) + (t >= w.first ? 1 : 0)));
    j.partial = { n_prompt: w.n_prompt, pieces: w.words.slice(0, n), text: w.words.slice(0, n).join(''), seconds: w.words.slice(0, n).map((_, i) => +(w.real * (i ? 1 : 3)).toFixed(3)), max_new: w.words.length };
    j.msg = n ? `Word ${n} of at most ${w.words.length}` : 'Reading the prompt';
    return n;
  };
  const advance = (j) => {
    if (j.done || j._ms == null) return;
    const t = Date.now() - j._t0, f = Math.min(1, t / Math.max(1, j._ms));
    j.progress = +f.toFixed(4); j.eta = +((j._ms - t) / 1000).toFixed(2); j.msg = j._msgs[Math.min(j._msgs.length - 1, Math.floor(f * j._msgs.length))];
    if (j._words) partial(j, t); if (j._data) { const d = j._data(f); if (d) j.data = d; }
    if (f >= 1) { j.done = true; j.eta = 0; if (j._error) { j.error = j._error; j.msg = 'failed'; } else { j.result = j._result(); j.msg = 'Done'; } }
  };
  // POST /jobs/{id}/stop: the job ends early, "stopped", with what it has (a trace keeps its words)
  const stop = (j) => {
    advance(j);
    if (!j.done) { const n = j._words ? partial(j, Date.now() - j._t0) : 0; Object.assign(j, { done: true, stopped: true, eta: 0, msg: 'Stopped', result: j._words && n ? j._result(n) : j._stop ? j._stop(j.progress) : null }); }
    return pub(j);
  };

  const server = http.createServer(async (req, res) => {
    const u = new URL(req.url, 'http://x'), p = u.pathname;
    const send = (code, obj, type = 'application/json') => {
      const body = typeof obj === 'string' ? obj : JSON.stringify(obj);
      res.writeHead(code, { 'content-type': type, 'access-control-allow-origin': '*', 'access-control-allow-headers': 'content-type' });
      res.end(body);
    };
    if (req.method === 'OPTIONS') return send(204, '');
    if (p.startsWith('/__app/')) {
      const f = path.join(RENDERER, path.normalize(p.slice(7)).replace(/^(\.\.[/\\])+/, ''));
      if (!f.startsWith(RENDERER) || !fs.existsSync(f)) return send(404, 'no such file', 'text/plain');
      return send(200, fs.readFileSync(f, 'utf8'), TYPES[path.extname(f)] || 'text/plain');
    }
    let b = {};
    if (req.method === 'POST') {
      const chunks = []; for await (const c of req) chunks.push(c);
      try { b = chunks.length ? JSON.parse(Buffer.concat(chunks).toString('utf8')) : {}; } catch (_) { b = {}; }
      st.log.push({ path: p, body: b, t: Date.now() });
    }
    const wait = (ms) => new Promise((r) => setTimeout(r, ms));
    let m;
    if (req.method === 'GET' && p === '/helpers' && st.helpersFail) return send(st.helpersFail, 'Internal Server Error', 'text/plain');
    if (req.method === 'POST' && st.helperDelayMs && (p === '/teacher' || p === '/reader' || /^\/packs\/[^/]+\/helpers$/.test(p))) await wait(st.helperDelayMs);
    if (req.method === 'POST' && p === '/helpers/models') { const sv = SERVERS[String(b.base_url || '').trim().replace(/\/+$/, '')]; if (sv && sv.delayMs) await wait(sv.delayMs); }
    if (req.method === 'GET') {
      if (p === '/status') {
        const about = (o) => ({ model: o ? o.m.name : null, path: o ? o.m.path : null, opened: st.opened, gpu_bytes: o ? (o.m.big ? 21.3e9 : 4.6e9) : null, jobs: Object.values(st.jobs).filter((j) => !j.done && j._data).map((j) => { advance(j); return pub(j); }), n_edits: o ? o.project.edits.length : 0, pid: 1 });
        if (st.load) {
          const f = (Date.now() - st.load.t0) / Math.max(1, st.loadMs);
          if (f >= 1) { st.open = BIG.openModel(st.load.kind, st.load.path); st.opened++; st.load = null; } else return send(200, { state: 'loading', msg: f < 0.5 ? `loading weights ${Math.round(80 * f)}/40` : 'Warming up: measuring how fast it runs here', progress: +f.toFixed(3), ...about(null), ...((BIG.MODELS[st.load.kind].plan || BIG.PLANS[st.load.kind]) ? { plan_text: (BIG.MODELS[st.load.kind].plan || BIG.PLANS[st.load.kind]).text } : {}) });
        }
        if (st.open) return send(200, { state: 'ready', msg: `${st.open.m.name} loaded on mps`, progress: 1, ...about(st.open), ...((st.open.m.plan || BIG.PLANS[st.open.kind]) ? { plan_text: (st.open.m.plan || BIG.PLANS[st.open.kind]).text } : {}) });
        return send(200, { state: st.failed ? 'error' : 'idle', msg: st.failed || 'No model loaded', progress: 0, ...about(null) });
      }
      const tr = TUNE.tuneRoutes(st, 'GET', p, u, null, slow, () => BIG.modelRoutes(st, 'GET', p, u, null, slow)); if (tr) return send(...tr);
      const mr = BIG.modelRoutes(st, 'GET', p, u, null, slow); if (mr) return send(...mr);
      if (p === '/structure') return send(400, { error: 'No model loaded' });
      if (p === '/models') return send(200, st.models.map((m) => ({ title: m.name, gguf_type: 'model', d_model: null, n_params: null, n_params_from: 'shapes', layers: null, experts: null, quantization: null, size: null, size_bytes_total: null, big: false,
        mem_need: m.size ? Math.round(1.1 * m.size) : null, why: null, fits: null, tokens_per_second: null, plan_text: null, missing_parts: [], family: BIG.FAMILY[m.arch] || null, ...m, loaded: !!st.open && st.open.m.path === m.path })));
      if (p === '/models/folders') return send(200, { known: [], custom: [] });
      if (p === '/packs') return send(200, { packs: st.packs.map(summary), roots: ['/home/me/KnowledgePacks'], home: '/home/me/KnowledgePacks' });
      if (p === '/variants') return send(200, { variants: st.variants });
      if (p === '/godot') return send(200, { available: true, binary: '/home/me/.periscope/godot/Godot_v4.8-stable_linux.x86_64', version: '4.8.stable' });
      if (p === '/godot/tasks') return send(200, { tasks: TASKS });
      if (p === '/teacher') return send(200, teacherSettings(st));
      const rh = helperRoutes(st, 'GET', p, u, null, pack); if (rh) return send(...rh);
      if ((m = /^\/packs\/([^/]+)$/.exec(p))) {
        const pk = pack(decodeURIComponent(m[1]));
        return pk ? send(200, { ...summary(pk), meta: { name: pk.name, ...(pk.meta || {}) }, compiled_detail: [] }) : send(404, { error: `No pack ${m[1]}` });
      }
      const r3 = newerRoutes(st, 'GET', p, u, null, job, pack); if (r3) return send(...r3);
      if ((m = /^\/jobs\/([^/]+)$/.exec(p))) {
        const j = st.jobs[decodeURIComponent(m[1])];
        if (!j) return send(500, 'Internal Server Error', 'text/plain');
        advance(j);
        if (!j.done && j._ms == null && --j._left <= 0) {
          j.done = true; j.progress = 1;
          if (j._error) { j.error = j._error; j.msg = 'failed'; } else { j.result = typeof j._result === 'function' ? j._result() : j._result; j.msg = 'done'; }
        }
        return send(200, pub(j));
      }
      return send(404, { detail: 'Not Found' });
    }
    if (p === '/load') {
      // (a second file of a model's name, in another folder, is opened as that model from there)
      const file = st.models.find((x) => x.path === b.path), kind = (file && file.opens) || Object.keys(BIG.MODELS).find((k) => BIG.MODELS[k].path === b.path) || Object.keys(BIG.MODELS).find((k) => BIG.MODELS[k].name === (b.name || (file && file.name)));
      if (!kind) return send(400, { error: `File not found: ${b.path || b.name}` });
      for (const j of Object.values(st.jobs)) if (!j.done && j._ms != null && /^(labels|skills|trace|compare|export)/.test(j.kind)) stop(j);      // they worked on the model that goes
      st.open = null; st.load = { kind, path: b.path, t0: Date.now() }; const plan = BIG.MODELS[kind].plan || BIG.PLANS[kind];
      return send(200, { state: 'loading', msg: 'Reading GGUF', progress: 0.02, ...(plan ? { plan_text: plan.text } : {}) });
    }
    if ((m = /^\/jobs\/([^/]+)\/stop$/.exec(p))) {
      const j = st.jobs[decodeURIComponent(m[1])];
      return st.noStop ? send(404, { detail: 'Not Found' }) : j ? send(200, stop(j)) : send(500, 'Internal Server Error', 'text/plain');
    }
    const tr = TUNE.tuneRoutes(st, 'POST', p, u, b, slow); if (tr) return send(...tr);
    const mr = BIG.modelRoutes(st, 'POST', p, u, b, slow); if (mr) return send(...mr);
    const r3 = newerRoutes(st, 'POST', p, u, b, job, pack); if (r3) return send(...r3);
    const rh = helperRoutes(st, 'POST', p, u, b, pack); if (rh) return send(...rh);
    if (p === '/variants/plan') await wait(st.planDelayMs);
    if (p === '/variants/plan') { if (!b.model_path) return send(400, { error: 'model_path is required' }); try { return send(200, plan(st, b)); } catch (e) { return send(e.status || 500, { error: e.message }); } }
    if (p === '/variants/build' && plan(st, b).method === 'local-lora') {
      if (st.buildError) return send(200, job('variant', null, st.buildError));
      return send(200, slow('variant-build', st.buildMs || 400, () => bigBuild(st, b), ['combined 1 pack: 1874 facts, 96 behaviours, 120 tests', 'Finding where to train', 'Training: step 214 of 600', 'Asking 24 held-out questions', 'Writing the adapter']));
    }
    if (p === '/variants/explain') {
      await wait(st.explainDelayMs);
      return send(200, { text: `You're making your own version of ${((b.plan || {}).model || {}).name}.` });
    }
    if (p === '/variants/build') {
      return send(200, job('variant', () => ({ recipe: { name: b.name, method: 'retrieval' }, outputs: {}, verdict: null }), st.buildError));
    }
    if (p === '/packs') {
      await wait(st.createDelayMs);   // a real create touches the disk
      const base = String(b.name || '').toLowerCase().replace(/[^a-z0-9]+/g, '-').replace(/^-|-$/g, '') || 'pack';
      let slug = base; for (let k = 2; pack(slug); k++) slug = `${base}-${k}`;
      const pk = { id: `p${st.nextId++}`, slug, name: b.name, description: b.description, facts: {}, meta: {} };
      st.packs.push(pk);
      return send(200, summary(pk));
    }
    if ((m = /^\/packs\/([^/]+)\/delete$/.exec(p))) {
      if (!st.deleteRoute) return send(404, { detail: 'Not Found' });
      const k = decodeURIComponent(m[1]), i = st.packs.findIndex((x) => x.slug === k);
      if (i < 0) return send(404, { error: `No pack ${k}` });
      st.packs.splice(i, 1); return send(200, { deleted: k });
    }
    if ((m = /^\/packs\/([^/]+)\/import\/book$/.exec(p))) {
      const pk = pack(decodeURIComponent(m[1]));
      if (!pk) return send(404, { error: `No pack ${m[1]}` });
      const t = st.teacher;
      if (!st.readerLocal && !b.allow_hosted) {
        const msg = `Refusing to send book pages to the reader at ${st.refusedHost}: Book pages would be sent to ${st.refusedHost} (${t.base_url}), which is not on this computer or your local network. Pass allow_hosted=True to send them anyway.`;
        return st.refuseAt === 'start' ? send(400, { error: msg }) : send(200, job('book', null, msg));
      }
      if (st.book === 'drm') return send(200, job('book', null, DRM_MESSAGE));
      return send(200, job('book', () => {
        pk.meta = { ...(pk.meta || {}), license: 'personal-copy', contains_personal_copies: true };
        pk.facts.proposed = (pk.facts.proposed || 0) + 12;
        return {
          books: [{ title: 'Godot 4 Game Development', kind: 'epub' }], sections: 12, samples_added: 4, facts_proposed: 12, sections_pending: 0,
          privacy: { reader: { local: st.readerLocal, host: '127.0.0.1', url: t.base_url, model: t.model, warning: st.readerLocal ? null : `Book pages would be sent to ${st.refusedHost}.` } },
          warnings: b.allow_hosted ? [`The reader at ${st.refusedHost} is hosted; you allowed book pages to be sent there (allow_hosted=True).`] : [], license: 'personal-copy',
        };
      }));
    }
    return send(404, { detail: 'Not Found' });
  });
  return new Promise((resolve) => server.listen(0, '127.0.0.1', () => resolve(server)));
}

async function startEngine() {
  const state = initialState();
  const server = await start(state);
  const port = server.address().port;
  return {
    state, port, url: `http://127.0.0.1:${port}`,
    reset() { const fresh = initialState(); for (const k of Object.keys(state)) delete state[k]; Object.assign(state, fresh); },
    general() { state.models.push(...BIG.pickerRows()); },
    open(kind, labeled) { state.open = kind ? BIG.openModel(kind) : null; if (kind) state.opened++; if (labeled) BIG.label(state.open); return state.open; },
    posts(re) { return state.log.filter((x) => re.test(x.path)); },
    close() { return new Promise((r) => server.close(() => r())); },
  };
}

module.exports = { startEngine, DRM_MESSAGE, BIG };
