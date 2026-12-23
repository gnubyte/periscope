// The stand-in engine (stub-big.js, stub-general.js) answers as the real one does: the same requests go to both, about an
// open model, and every answer has the same keys with the same kinds of values. A key only one of them has fails here, so
// the screens' tests can't pass on something the engine doesn't send, or never see something that it does.
//
// The real engine runs once per model (engine_shapes.py, with $PERISCOPE_PY, else python3): always with the tiny random
// model of its own tests, and also with a few of llama.cpp's tiny models, which the general engine runs, where
// $PERISCOPE_TINY names their folder (`python engine/native/build.py tests FOLDER`; CI's engine job has them).
// Loaded from the end of workshop.test.js; on its own: node --test app/tests/engine-shapes.js
'use strict';
const { test, describe } = require('node:test');
const assert = require('node:assert/strict');
const fs = require('fs');
const path = require('path');
const { execFileSync } = require('child_process');
const { startEngine, BIG } = require('./stub-engine');

const ENGINE = path.join(__dirname, '..', '..', 'engine'), TINY = process.env.PERISCOPE_TINY || '';
// [the stand-in's model, the tiny model it stands for]
const PAIRS = [['qwen35', 'gemma'], ['llama', 'llama-dense'], ['pair', 'falcon-h1-dense'], ['lfm', 'lfm2moe-moe'], ['mamba', 'mamba-dense']];

/* ------------------------------------------------------------------ the shape of an answer */
// objects whose keys are names of things (parts, layers, skills …), not fields
const NAMES = [/\.components$/, /\.(symbols|frozen|modules|share|z|mix|probes|map|layer_types|saliency|samples|mapping|fits)$/];
// what differs from one model to the next, and not from one engine to the other
const SOME_FILES = /^\[\]\.split(\.|$)/;      // /models: only a file in parts says how many
const MODELS_OWN = /^\.hp(\.|$)/;
const SIGNATURE = /\.signature\.(?!(name|arch)$)/;      // what a strand's model is known by: nothing a screen shows
const ty = (x) => (x === null ? 'null' : Array.isArray(x) ? 'list' : typeof x);
// {path: kinds of value} of everything in `x`; the items of a list share one path, and so do the values of a NAMES object
function shape(x, at = '', out = new Map()) {
  const t = ty(x); if (!out.has(at)) out.set(at, new Set()); out.get(at).add(t);
  if (t === 'list') { if (!x.length) out.set(`${at}[]`, out.get(`${at}[]`) || new Set()); x.forEach((v) => shape(v, `${at}[]`, out)); }
  else if (t === 'object') { const names = NAMES.some((m) => m.test(at)), all = Object.entries(x); if (names && !all.length) out.set(`${at}.*`, out.get(`${at}.*`) || new Set()); for (const [k, v] of all) shape(v, `${at}.${names ? '*' : k}`, out); }
  return out;
}
// the paths only one of two shapes has, or that hold another kind of value there. What hangs under a list that is empty,
// or under something that is null, on the other side can't be compared.
function differ(engine, stub) {
  const out = [], up = (p) => p.replace(/(\[\]|\.[^.[\]]+)$/, ''), bare = (m, p) => { for (let q = p; q; q = up(q)) { const k = m.get(q); if (k && (!k.size || [...k].every((x) => x === 'null'))) return true; } return false; };
  for (const [a, b, who] of [[engine, stub, 'the engine'], [stub, engine, 'the stand-in']]) for (const p of a.keys()) if (!b.has(p) && a.get(p).size && !bare(b, up(p) || p)) out.push(`only ${who} has ${p}`);
  for (const [p, k] of engine) { const s = stub.get(p), of = (x) => [...x].filter((y) => y !== 'null').sort().join(); if (s && of(k) && of(s) && of(k) !== of(s)) out.push(`${p} is ${of(k)} from the engine, ${of(s)} from the stand-in`); }
  return out;
}

/* ------------------------------------------------------------------ the same requests as engine_shapes.py's */
async function standIn(kind) {
  const e = await startEngine(), got = {}, m = BIG.MODELS[kind]; Object.assign(e.state, { slowMs: 20, firstWordMs: 2, wordMs: 1, loadMs: 5, noOllama: true });
  e.general();
  const send = async (p, body) => { const r = await fetch(e.url + p, body === undefined ? {} : { method: 'POST', headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) }); return [r.status, await r.json()]; };
  const ask = async (name, method, p, body) => {
    let [status, g] = await send(p, method === 'GET' ? undefined : body || {});
    if (g && !Array.isArray(g) && 'id' in g && 'kind' in g && 'done' in g) {
      got[`${name} (job)`] = [status, g];
      while (!g.done) { await new Promise((k) => setTimeout(k, 5)); [, g] = await send(`/jobs/${g.id}`); }
      got[`${name} (job done)`] = [200, { ...g, result: null }]; assert.equal(g.error, null, `${name}: ${g.error}`); g = g.result;
    }
    got[name] = [status, g]; return g;
  };
  try {
    await ask('status, no model', 'GET', '/status'); await ask('load', 'POST', '/load', { name: '', path: m.path }); delete got.load[1].plan_text;      // (there as soon as it is worked out: a moment later or not)
    for (let s; (s = (await send('/status'))[1].state) !== 'ready';) { assert.equal(s, 'loading'); await new Promise((k) => setTimeout(k, 5)); }
    await ask('status', 'GET', '/status');
    const st = await ask('structure', 'GET', '/structure'), stream = st.big ? { stream: true } : {};
    const tr = await ask('trace', 'POST', '/trace', { prompt: 'What is the capital of France?', max_new: 6, ...stream }), t = `/trace/${tr.id}`;
    await ask('story', 'GET', `${t}/story?j=${tr.n_prompt + 1}`); await ask('lens', 'GET', `${t}/lens?t=2&k=3`); await ask('fired', 'GET', `${t}/fired?t=2&n=5`); await ask('stack', 'GET', `${t}/stack?t=2`);
    await ask('breakpoints', 'POST', `${t}/breakpoints`, { breakpoints: [{ id: 'a', on: true, cond: 'act(L0.G0) > 0' }] });
    await ask('compare', 'POST', '/compare', { prompt: 'Hello', frozen: { 'layer:1': 'zero' }, max_new: 4, ...stream }); await ask('compare, streamed', 'POST', '/compare', { prompt: 'Hello', max_new: 2, stream: true });
    await ask('labels', 'POST', '/labels/run'); await ask('structure, labeled', 'GET', '/structure'); await ask('skills', 'GET', '/skills');
    await ask('modules', 'POST', '/modules', { name: 'm', components: ['L0.H0'], source: 'skills:code' }); await ask('targets', 'GET', '/transplant/targets?module=m');
    const tensor = st.layers.flatMap((x) => x.tensors).find((x) => x.shape.length === 2).name; await ask('tensor', 'GET', `/tensor?name=${tensor}&w=8&h=8`);
    await ask('edits', 'POST', '/edits', { tensor, op: 'zero', x0: 0, x1: 1, y0: 0, y1: 1, k: 0, note: 'zero' }); await ask('project', 'POST', '/project', {});
    await ask('build', 'POST', '/transplant/build', { module: 'm', target: st.path, method: 'amplify', k: 1.5, out_name: 'copy' }); await ask('export', 'POST', '/export', { name: 'mine', form: 'full' });
    await ask('estimate', 'GET', '/estimate?op=trace&tokens=20');
    await ask('data, read', 'POST', '/data/read', { text: 'question,answer,id\nWhen do you open?,At 7.,1\nWho runs it?,,2\nWhere are you?,14 Quay Street.,3\n' });
    const s = await ask('data, saved', 'POST', '/data', { rows: [{ question: 'When do you open?', answer: 'At 7.' }, { question: 'Where are you?', answer: '14 Quay Street.' }], name: 'Set' }); await ask('data', 'GET', '/data'); await ask('data, rows', 'GET', `/data/${s.id}?at=0&n=5`);
    await ask('data, changed', 'POST', `/data/${s.id}/rows`, { add: [{ question: 'Who runs it?', answer: 'Marta.' }], change: { 0: { question: 'When?', answer: 'At 7.' } }, remove: [1] }); await ask('plan', 'POST', '/strands/plan', { sources: [s.id], preset: 'quick' });
    const one = await ask('teach', 'POST', '/strands/build', { sources: [s.id], name: 'Taught', steps: 6, rank: 2, batch: 2, hold_out: 0.5 }), at = `/strands/${one.id}`; await ask('taught', 'GET', at); await ask('try', 'POST', `${at}/try`, { prompt: 'When?', k: 1, max_new: 3, stream: true }); await ask('on', 'POST', `${at}/apply`, { mode: 'live', k: 0.5 });
    await ask('saved, adapter', 'POST', `${at}/adapter`, { form: 'adapter', name: 'a', k: 1 }); await ask('saved, full', 'POST', `${at}/adapter`, { form: 'full', name: 'f', k: 1 }); await ask('sizes', 'GET', '/export/sizes'); await ask('file, looked at', 'GET', `/convert/look?path=${st.path}`);
    await ask('token', 'GET', '/hub/token'); await ask('folder', 'GET', '/hub/folder'); await ask('downloads', 'GET', '/hub/downloads'); await ask('strands', 'GET', '/strands'); await ask('models', 'GET', '/models');
  } finally { await e.close(); }
  return got;
}

describe('The stand-in engine answers in the real one’s shapes', () => {
  test('two shapes are told apart', () => {
    const d = (a, b) => differ(shape(a), shape(b));
    assert.deepEqual(d({ a: 1, b: [{ c: 1 }] }, { a: 2, b: [{ c: 3 }] }), []);
    assert.deepEqual(d({ a: 1 }, {}), ['only the engine has .a']); assert.deepEqual(d({}, { a: 1 }), ['only the stand-in has .a']);
    assert.deepEqual(d({ a: 1 }, { a: '1' }), ['.a is number from the engine, string from the stand-in']);
    assert.deepEqual(d({ a: [], b: null }, { a: [{ c: 1 }], b: { d: 1 } }), []);
    assert.deepEqual(d({ l: [{ a: 1, b: 1 }] }, { l: [{ a: 1 }] }), ['only the engine has .l[].b']);
  });
  for (const [kind, file] of PAIRS) {
    const gguf = file === 'gemma' ? file : path.join(TINY, `${file}.gguf`);
    // (not a skipped test: in the job that has no tiny models there is nothing to miss, and CI counts skipped tests as failures)
    if (file !== 'gemma' && !(TINY && fs.existsSync(gguf))) continue;
    test(`${kind} here, ${file} there`, async (t) => {
      const py = process.env.PERISCOPE_PY || 'python3'; let want;
      try { execFileSync(py, ['-c', 'import fastapi, httpx, torch, gguf'], { stdio: 'pipe', timeout: 120000 }); }
      catch (e) { t.skip(`the engine's Python can't run the engine here (${py}: ${String(e.message).split('\n').filter(Boolean).pop()}); set PERISCOPE_PY`); return; }
      want = JSON.parse(execFileSync(py, [path.join(__dirname, 'engine_shapes.py'), ENGINE, gguf], { encoding: 'utf8', timeout: 240000, maxBuffer: 1 << 28, stdio: ['ignore', 'pipe', 'pipe'], env: { ...process.env, PYTHONWARNINGS: 'ignore' } }));
      delete want.load[1].plan_text; const got = await standIn(kind), out = [];
      assert.deepEqual(Object.keys(got).sort(), Object.keys(want).sort(), 'the same requests are jobs');
      for (const [k, [status, body]] of Object.entries(want)) {
        if (k === 'sizes' && /isn't built yet/.test(body.error || '')) continue;      // (this job has no helper program; CI's engine job has)
        if (got[k][0] !== status) out.push(`${k}: ${status} from the engine, ${got[k][0]} from the stand-in`);
        const own = k.startsWith('structure');
        out.push(...differ(shape(body), shape(got[k][1])).filter((x) => !(own ? MODELS_OWN : k === 'models' ? SOME_FILES : SIGNATURE).test(x.replace(/^only the \S+ has /, '').split(' ')[0])).map((x) => `${k}: ${x}`));
      }
      assert.deepEqual(out, []);
    });
  }
});
