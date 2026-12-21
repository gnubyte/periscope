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
// Everything is in-process: a test changes `engine.state` directly (teacher, what the import route should do...)
// and reads `engine.state.log` to see what the screen sent.
'use strict';
const http = require('http');
const fs = require('fs');
const path = require('path');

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
      { name: 'GLM-5.3-Flash-Q8_0', source: 'file', where: 'Files', path: '/m/GLM-5.3-Flash-Q8_0.gguf', arch: 'glm5-next', parameter_size: '320B', supported: false, why: 'Needs about 345 GB of memory.', loaded: false },
      { name: 'Модель-тест', source: 'file', where: 'Files', path: '/m/Модель-тест.gguf', arch: 'qwen35', supported: true, loaded: false },
      { name: 'Qwen4-35B-A3B-UD-Q4_K_XL', source: 'file', where: 'Files', path: '/m/Qwen4-35B-A3B-UD-Q4_K_XL.gguf', arch: 'qwen4exp', parameter_size: '35B-A3B', supported: false, why: 'Periscope can’t open qwen4exp.', loaded: false },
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
    jobs: {}, nextId: 1, log: [],
  };
}

// variant.EXTERNAL_LORA, word for word: where a LoRA of each family trains (plan.model.external_lora.train_where; a
// glm5-next model smaller than GLM-5.3-Flash, under NOT_TRAINABLE's big_params of 200B, gets train_where_other)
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
  const can = ['qwen35', 'gemma3', 'granitemoe'].includes(m.arch);
  const lm = m.arch === 'qwen4exp' ? 'qwen4' : m.arch === 'glm5-next' ? 'glm' : null, params = m.params || PARAMS[m.arch] || null;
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

function start(st) {
  const job = (kind, result, error = null) => {
    const id = `j${st.nextId++}`;
    st.jobs[id] = { id, kind, progress: 0, msg: 'starting', done: false, error: null, result: null, _left: st.jobPolls, _result: result, _error: error };
    return { id, kind, progress: 0, msg: 'starting', done: false, error: null, result: null };
  };
  const pack = (k) => st.packs.find((p) => p.slug === k || p.id === k);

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
    if (req.method === 'GET') {
      if (p === '/status') return send(200, { state: 'idle', msg: 'No model loaded', progress: 0, model: null });
      if (p === '/structure') return send(400, { error: 'No model loaded' });
      if (p === '/models') return send(200, st.models);
      if (p === '/models/folders') return send(200, { known: [], custom: [] });
      if (p === '/packs') return send(200, { packs: st.packs.map(summary), roots: ['/home/me/KnowledgePacks'], home: '/home/me/KnowledgePacks' });
      if (p === '/variants') return send(200, { variants: st.variants });
      if (p === '/godot') return send(200, { available: true, binary: '/home/me/.periscope/godot/Godot_v4.8-stable_linux.x86_64', version: '4.8.stable' });
      if (p === '/godot/tasks') return send(200, { tasks: TASKS });
      if (p === '/teacher') return send(200, { base_url: st.teacher.base_url, model: st.teacher.model || '', api_key: '', api_key_env: '', is_vision: isVisionUrl(st.teacher.base_url), default_url: 'http://127.0.0.1:8337/v1' });
      if ((m = /^\/packs\/([^/]+)$/.exec(p))) {
        const pk = pack(decodeURIComponent(m[1]));
        return pk ? send(200, { ...summary(pk), meta: { name: pk.name, ...(pk.meta || {}) }, compiled_detail: [] }) : send(404, { error: `No pack ${m[1]}` });
      }
      const r3 = newerRoutes(st, 'GET', p, u, null, job, pack); if (r3) return send(...r3);
      if ((m = /^\/jobs\/([^/]+)$/.exec(p))) {
        const j = st.jobs[decodeURIComponent(m[1])];
        if (!j) return send(500, 'Internal Server Error', 'text/plain');
        if (!j.done && --j._left <= 0) {
          j.done = true; j.progress = 1;
          if (j._error) { j.error = j._error; j.msg = 'failed'; } else { j.result = typeof j._result === 'function' ? j._result() : j._result; j.msg = 'done'; }
        }
        return send(200, Object.fromEntries(Object.entries(j).filter(([k]) => !k.startsWith('_'))));
      }
      return send(404, { detail: 'Not Found' });
    }
    const r3 = newerRoutes(st, 'POST', p, u, b, job, pack); if (r3) return send(...r3);
    if (p === '/variants/plan') return b.model_path ? send(200, plan(st, b)) : send(400, { error: 'model_path is required' });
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
    posts(re) { return state.log.filter((x) => re.test(x.path)); },
    close() { return new Promise((r) => server.close(() => r())); },
  };
}

module.exports = { startEngine, DRM_MESSAGE };
