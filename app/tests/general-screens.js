// Tests for the screens with any other model: the ones the general engine runs (tests/stub-general.js: dense, state space,
// RWKV, hybrids whose layers lack this or that, hundreds of experts, one layer, 126 layers). Every screen is opened with
// each and looked at the way a person would (tests/look.js): no wrong words, nothing cut off, nothing on top of anything
// else. The picture of a layer is checked against the weights of 158 tiny models, one for (nearly) every kind of model
// llama.cpp knows, in the order its own graph uses them (tests/arch-tensors.json).
//
// Loaded from the end of workshop.test.js (`node --test app/tests/workshop.test.js` runs all of it; on its own: node
// app/tests/general-screens.js). Sizes and names are those of real files, numbers are invented; nothing here runs a model.
'use strict';
const { test, describe, before, after } = require('node:test');
const assert = require('node:assert/strict');
const path = require('path');
const { execFileSync } = require('child_process');
const { startEngine } = require('./stub-engine');
const { GENERAL } = require('./stub-general');
const { look } = require('./look');
const LY = require('../renderer/layers');

function loadPlaywright() {
  const tries = ['playwright', process.env.PLAYWRIGHT_PATH, '/opt/node-tools/node_modules/playwright'];
  try { tries.push(path.join(execFileSync('npm', ['root', '-g'], { encoding: 'utf8', timeout: 10000 }).trim(), 'playwright')); } catch (_) { /* no npm */ }
  for (const t of tries.filter(Boolean)) { try { return require(t); } catch (_) { /* next */ } }
  return null;
}

/* ------------------------------------------------------------------ one layer as a picture, without a browser */
describe('A layer drawn from the names of its weights', () => {
  const all = require('./arch-tensors.json');       // {model: [[type, weights in the order they are used, weights not used], …]}
  const full = (n) => `blk.0.${/\.(bias|scales?|[kv]_scale)$|^ssm_a$|^ssm_d$/.test(n) ? n : `${n}.weight`}`;
  const layers = Object.entries(all).flatMap(([k, rows]) => rows.map(([type, used, rest]) => ({ k, type, used: used.split(' ').filter(Boolean), rest: rest.split(' ').filter(Boolean) })));
  const draw = (x) => LY.rows({ type: x.type, mixer: { n: 4, dim: 8, unit: 'head' }, tensors: [...x.used, ...x.rest].map((n) => ({ name: full(n), shape: [8, 8], dtype: 'F32' })) }, { topK: 2, streams: 1 });

  test('every weight of every kind of model is in the picture, once', () => {
    assert.ok(Object.keys(all).length >= 150 && layers.length > 200, `${layers.length} layers of ${Object.keys(all).length} models`);
    for (const x of layers) {
      const drawn = draw(x).flatMap((r) => r.stages.flat()).flatMap((b) => (b.tensors || []).map((t) => t.name));
      assert.deepEqual([...drawn].sort(), [...x.used, ...x.rest].map(full).sort(), `${x.k} (${x.type})`);
    }
  });
  test('in the order the model works: what is asked, then the answer, then the network', () => {
    // [earlier, later]: where a layer has both and its own graph uses them in this order, so does the picture
    const main = [/^attn_norm$/, /^(attn_q|attn_qkv|attn_q_a|ssm_in|shortconv\.in_proj)$/, /^(attn_output|ssm_out|shortconv\.out_proj)$/, /^ffn_norm$/, /^ffn_gate_inp$/, /^ffn_(up|gate)(_exps)?$/, /^ffn_down(_exps)?$/];
    let pairs = 0; const wrong = [];
    for (const x of layers) {
      const drawn = draw(x).flatMap((r, i) => r.stages.flatMap((s, j) => s.filter((b) => b.name).map((b) => [b.name, i * 100 + j]))), at = Object.fromEntries(drawn);
      const keys = x.used.filter((n) => main.some((re) => re.test(n)));
      for (let i = 0; i < keys.length; i++) for (let k = i + 1; k < keys.length; k++) { if (Math.floor(at[keys[i]] / 100) !== Math.floor(at[keys[k]] / 100)) continue; pairs++; if (at[keys[i]] > at[keys[k]]) wrong.push(`${x.k}: ${keys[k]} drawn before ${keys[i]}`); }
    }
    assert.ok(pairs > 1000, `${pairs} pairs`);
    // these do two things side by side (a network next to the experts, a network next to the look back) and share a norm
    // between them, so their graphs begin with the other branch; SmallThinker picks its experts before the layer has read the text
    assert.deepEqual(wrong.filter((w) => !/^(arctic-moe|falcon-dense|gemma4-moe|smallthinker-moe): (ffn|attn)_norm drawn before/.test(w)), []);
  });
  test('which layers, in words', () => {
    assert.equal(LY.which([0], 1), 'its one layer'); assert.equal(LY.which([0, 1, 2], 45), 'layers 0 to 2'); assert.equal(LY.which([3, 7, 11, 15, 19], 20), 'every 4th layer, from layer 3');
    assert.equal(LY.which([1, 9], 20), 'layers 1 and 9'); assert.equal(LY.which([], 20), 'no layer'); assert.equal(LY.which([1, 2, 4, 7, 9, 12, 13, 18], 20), '8 of the 20 layers');
  });
  test('a type of layer nobody here has heard of takes its words from the engine, or from its code', () => {
    const k = LY.kind('fft', { fft: { short: 'FFTX', name: 'Fourier mixing', plain: 'Mixes the words.' } });
    assert.deepEqual([k.short, k.name, k.word, k.back, k.plain], ['FFT', 'Fourier mixing', 'Fourier mixing layer', false, 'Mixes the words.']);
    assert.equal(LY.kind('zzz', null).name, 'zzz');
  });
});

/* ------------------------------------------------------------------ every screen with every model */
const pw = loadPlaywright();
const VIEWS = ['start', 'atlas', 'trace', 'debug', 'skills', 'transplant', 'strands', 'weights', 'workshop'];
// what no screen may say about any of them
const OLD = /can’t open it|can’t train|can't be trained|isn.t supported|not supported|unsupported|needs a Spark/i;

describe('Any other model on every screen', { skip: pw ? false : 'Playwright is not installed (npm i -D playwright)', concurrency: 2 }, () => {
  let browser;
  before(async () => { try { browser = await pw.chromium.launch(); } catch (e) { browser = null; console.log(`# skipping the screens of other models: Chromium won't start (${e.message.split('\n')[0]})`); } });
  after(async () => { if (browser) await browser.close(); });

  // A window of its own, with an engine of its own: two of these tests run at the same time.
  async function open(t, kind, { labeled = true, view, width = 1280, height = 800, scheme = 'dark', plain = true, guides = false, setup } = {}) {
    if (!browser) { t.skip('Chromium is not available'); return null; }
    const engine = await startEngine(); engine.general(); Object.assign(engine.state, { slowMs: 40, wordMs: 1, firstWordMs: 10, answerWords: 30 });
    if (setup) setup(engine);
    if (kind) engine.open(kind, labeled);
    const ctx = await browser.newContext({ viewport: { width, height }, colorScheme: scheme }), page = await ctx.newPage(), errors = [];
    page.setDefaultTimeout(12000);
    page.on('pageerror', (e) => errors.push(`threw: ${e.message}`)); page.on('console', (m) => { if (m.type() === 'error') errors.push(`console: ${m.text()}`); });
    t.after(async () => { await ctx.close(); await engine.close(); assert.deepEqual(errors, [], 'nothing in the console'); });
    await page.addInitScript(([p, vs]) => { localStorage.setItem('periscope.plain', p); for (const v of vs) localStorage.setItem(`periscope.guide.${v}`, 'hidden'); }, [plain ? '1' : '0', guides ? [] : VIEWS]);
    await page.goto(`${engine.url}/__app/index.html?port=${engine.port}`);
    if (kind) await page.waitForFunction(() => S.struct, null, { timeout: 20000 });
    const o = { engine, page,
      text: (sel) => page.$eval(sel, (e) => e.innerText.replace(/\s+/g, ' ').trim()),
      until: (f, a) => page.waitForFunction(f, a),
      go: async (v) => { await page.evaluate((x) => go(x), v); await page.waitForTimeout(60); },
      pick: (sel) => page.evaluate((s) => select(s), sel),
      // click what starts a job; when it is a long one the screen asks first, and this says yes
      start: async (sel, post) => {
        const n = engine.posts(post).length; await page.click(sel);
        for (let i = 0; i < 600; i++) { if (engine.posts(post).length > n) return; const b = await page.$('[data-ask="1"]'); if (b) await b.click().catch(() => {}); await page.waitForTimeout(20); }
        assert.fail(`${sel} started nothing`);
      },
      fine: async (where) => { const got = await page.evaluate(look, {}); assert.deepEqual(got, [], `${kind} at ${width} × ${height}, ${where}`); const s = await o.text('body'); assert.doesNotMatch(s, OLD, `${kind}, ${where}`); },
      ask: async (words = 'How do I make the player jump in Godot when space is pressed') => { await o.go('trace'); await page.fill('#prompt', words); await o.start('#runTrace', /^\/trace$/); await o.until(() => S.trace && !document.querySelector('.live')); await page.waitForTimeout(120); } };
    if (view) await o.go(view);
    return o;
  }
  // one layer of each kind this model has
  const kinds = (m) => { const seen = {}; m.rows.forEach((x, l) => { const k = [x.type, x.mixer.n, x.ffn.kind, x.lens].join(); if (!(k in seen)) seen[k] = l; }); return Object.values(seen); };

  for (const [kind, m] of Object.entries(GENERAL)) {
    test(`${kind}: every screen, before and after the parts have names`, async (t) => {
      const o = await open(t, kind, { labeled: false, guides: true, scheme: 'light' }); if (!o) return;
      for (const v of VIEWS) { await o.go(v); await o.fine(`${v}, nothing done yet`); }
      o.engine.open(kind, true); await o.page.reload(); await o.until(() => S.struct && S.struct.labels);
      await o.page.evaluate((vs) => { for (const v of vs) localStorage.setItem(`periscope.guide.${v}`, 'hidden'); }, VIEWS);
      for (const v of VIEWS) { await o.go(v); await o.fine(v); }
      await o.go('atlas');
      for (const l of kinds(m)) {
        await o.pick({ type: 'layer', l }); await o.page.evaluate(() => document.querySelector('#blockDetail').scrollIntoView()); await o.fine(`layer ${l}`);
        const flow = await o.text('#blockDetail'); assert.ok(flow.startsWith(`Layer ${l} · `), flow.slice(0, 60));
        for (const [p, n] of [['H', m.rows[l].mixer.n], ['G', m.rows[l].ffn.n]]) if (n) { await o.pick({ type: 'cell', id: `L${l}.${p}${n - 1}` }); await o.fine(`the last ${p} of layer ${l}`); assert.match(await o.text('#inspector'), new RegExp(`L${l}\\.${p}${n - 1}\\b`)); }
      }
    });
    test(`${kind}: asking, looking inside, freezing, training, the Workshop, in a bigger window`, async (t) => {
      const o = await open(t, kind, { width: 1512, height: 982 }); if (!o) return; const { page } = o;
      await o.ask(); await o.fine('trace');
      await page.evaluate(() => { document.querySelector('#main').scrollTop = 99999; }); await o.fine('trace, further down');
      for (const v of ['start', 'atlas', 'debug']) { await o.go(v); await page.waitForTimeout(80); await o.fine(`${v} after an answer`); }
      await page.click('[data-d="layer"]'); await page.click('[data-d="tok"]'); await page.waitForTimeout(60); await o.fine('debug, a step further');
      const l = m.rows.findIndex((x) => x.mixer.n || x.ffn.n), id = m.rows[l].mixer.n ? `L${l}.H0` : `L${l}.G0`;
      await o.pick({ type: 'cell', id }); await page.click('#aFz'); await o.until((x) => S.struct.project.frozen[x], id); await o.go('debug'); await o.fine('debug with a frozen part');
      await o.go('atlas'); await o.fine('atlas with a frozen part');
      await page.click('#aW'); await page.waitForTimeout(120); await o.fine('the weights of a part'); assert.equal(await page.evaluate(() => S.view), 'weights');
      await o.go('skills'); await o.start('#runProfile', /^\/skills\/run$/); await o.until(() => S.skills.results && S.skills.results.profile); await page.waitForTimeout(60); await o.fine('skills, measured');
      await o.go('strands'); await page.check('[data-cap]'); await page.fill('#strandName', 'my taste'); await o.start('#strandBuild', /^\/strands\/build$/); await o.until(() => S.strands && document.querySelector('[data-strand]') && !Object.keys(S.jobs).length); await page.waitForTimeout(150); await o.fine('strands, one built');
      await o.go('workshop'); await page.fill('#wsPath', m.path); await page.click('[data-ws="usePath"]'); await o.until(() => /Train a small adapter on this computer/.test(document.querySelector('#main').innerText)); await page.click('[data-wspack]'); await page.waitForTimeout(300); await o.fine('workshop, with a plan');
      const s = await o.text('#main'); assert.match(s, /recommended here/); assert.ok(!/Unsloth|DGX Spark, or|rented GPUs with room/.test(await o.page.evaluate(() => (document.querySelector('.ws-method, [data-method]') || {}).innerText || '')), 'no recipe meant for another model');
    });
  }

  test('the technical words fit as well, and the picture is the same on a light desktop', async (t) => {
    const o = await open(t, 'hybrid', { plain: false }); if (!o) return;
    for (const v of VIEWS) { await o.go(v); await o.fine(`${v}, technical`); }
    // there is one look: what the desktop is set to changes nothing
    const shot = async () => { await o.go('atlas'); await o.page.waitForTimeout(100); return (await o.page.screenshot()).toString('base64'); }, dark = await shot(); await o.page.emulateMedia({ colorScheme: 'light' }); const light = await shot();
    const most = await o.page.evaluate(async (two) => { const px = await Promise.all(two.map(async (b) => { const i = new Image(); i.src = `data:image/png;base64,${b}`; await i.decode(); const c = document.createElement('canvas'); c.width = i.width; c.height = i.height; const x = c.getContext('2d'); x.drawImage(i, 0, 0); return x.getImageData(0, 0, i.width, i.height).data; })); let d = 0; for (let k = 0; k < px[0].length; k++) d = Math.max(d, Math.abs(px[0][k] - px[1][k])); return d; }, [dark, light]);
    assert.ok(most <= 3, `the same picture (a colour differs by ${most} of 255)`);
  });

  /* ---------------------------------------------------------------- choosing one */
  test('the picker says how each model will run here, and why a file can’t be opened', async (t) => {
    const o = await open(t, null); if (!o) return; const { page } = o;
    await page.waitForSelector('.m-row, [data-open], .model-row, .tgt', { state: 'attached' }).catch(() => {}); await page.waitForTimeout(200);
    const s = await o.text('body');
    assert.doesNotMatch(s, OLD);
    for (const m of Object.values(GENERAL)) assert.ok(s.includes(m.name), `${m.name} is listed`);
    assert.match(s, /Its architecture is “brandnew”, which the llama\.cpp in this version of Periscope doesn't know/);
    assert.match(s, /doesn't write text: it turns a text into numbers/);
    const how = await page.evaluate(() => Object.fromEntries([...document.querySelectorAll('.how')].map((h) => { let p = h; while (p && !/\.gguf/.test(p.innerText)) p = p.parentElement; return [p.innerText.split('\n')[0].trim().split(' ')[0], [h.className.replace(/\s+/g, ' '), h.innerText]]; })));
    assert.match(how[GENERAL.llama.name][1], /Fits in memory/); assert.match(how[GENERAL.lfm.name][1], /Fits in memory/);
    assert.match(how[GENERAL.k3.name][1], /Read from the drive/); assert.match(how[GENERAL.deep.name][1], /Read from the drive · a word every 29 to 77 s/);
    assert.deepEqual(await page.evaluate(look, {}), []);
    const shut = await page.evaluate(() => [...document.querySelectorAll('button')].filter((b) => /^Open$/.test(b.textContent.trim())).map((b) => { let p = b; while (p && !/\.gguf/.test(p.innerText)) p = p.parentElement; return [p.innerText.split('\n')[0].trim().split(' ')[0], b.disabled]; }));
    assert.ok(shut.find(([n]) => n === 'brand-new-7b-Q4_K_M')[1], 'its Open button is off'); assert.equal(shut.find(([n]) => n === GENERAL.mamba.name)[1], false);
  });

  /* ---------------------------------------------------------------- what only some models have */
  test('a model without heads and without a network says so instead of drawing empty charts', async (t) => {
    const o = await open(t, 'mamba', { view: 'atlas' }); if (!o) return;
    assert.match(await o.text('#main'), /1,024 groups of channels \(8 in each\)\. There are no bottom rows: its layers have no network of their own/);
    const g = await o.page.evaluate(() => ({ ffn: bigMap().geo.eH, mix: bigMap().geo.rH })); assert.equal(g.ffn, 0); assert.ok(g.mix > 100);
    await o.pick({ type: 'cell', id: 'L3.H5' });
    const s = await o.text('#inspector'); assert.match(s, /group of 8 channels/); assert.match(s, /no picture of which word looked at which/); assert.doesNotMatch(s, /\bhead 5\b/);
    await o.pick({ type: 'cell', id: 'L3.G0' }); assert.match(await o.text('#inspector'), /no such part.*no network of its own/);
    await o.ask(); assert.equal(await o.page.$('#route'), null, 'nothing about experts');
    await o.go('weights'); assert.match(await o.page.evaluate(() => S.tensor), /ssm_out\.weight$/, 'the weight it opens with is one it has');
  });
  test('a layer that reads the text in two ways: its heads and its memory are told apart', async (t) => {
    const o = await open(t, 'both', { view: 'atlas' }); if (!o) return; const { page } = o;
    assert.match(await o.text('#main'), /Top rows: 12 context readers; 12 groups of channels \(256 in each\)/);
    await o.pick({ type: 'cell', id: 'L2.H3' }); assert.match(await o.text('#inspector'), /context reader in layer 2 of 44: it looks back.*head 3 of 12 \(shares/);
    await o.pick({ type: 'cell', id: 'L2.H15' }); const s = await o.text('#inspector'); assert.match(s, /channel group 3 of 12, 256 channels/); assert.match(s, /group of 256 channels in layer 2 of 44: beside its heads this layer works on/);
    await o.pick({ type: 'layer', l: 2 }); const d = await o.text('#blockDetail'); assert.match(d, /12 context readers and 12 groups of channels/); assert.match(d, /Attention 12 heads · 128 numbers each/); assert.match(d, /Running memory 12 groups of 256 channels/);
    await o.pick({ type: 'cell', id: 'L2.H15' }); await page.click('#aW'); await o.until(() => S.view === 'weights' && S.tview);
    assert.deepEqual(await page.evaluate(() => [S.tensor, S.wsel.x0, S.wsel.x1]), ['blk.2.ssm_out.weight', 768, 1023]);
  });
  test('layers that hold one part each: the missing half is explained', async (t) => {
    const o = await open(t, 'hybrid', { view: 'atlas' }); if (!o) return;
    await o.pick({ type: 'layer', l: 1 }); let s = await o.text('#blockDetail'); assert.match(s, /word-by-word layer.*24 knowledge groups/); assert.doesNotMatch(s, /look back/);
    await o.pick({ type: 'layer', l: 0 }); s = await o.text('#blockDetail'); assert.match(s, /memory-style layer/); assert.match(s, /no network of its own/);
    assert.match(await o.text('#inspector'), /no network of its own/);
    const fits = await o.page.evaluate(() => { const g = bigMap().geo; return [g.W <= g.view, g.cw]; }); assert.ok(fits[0] && fits[1] >= 3, `118 columns of ${fits[1]} px fit without scrolling`);
  });
  test('hundreds of experts: quick, every one reachable, and what a word used stays readable', async (t) => {
    const o = await open(t, 'k3', { view: 'atlas' }); if (!o) return; const { page } = o;
    await o.until(() => bigMap().ms > 0);
    const whole = await page.evaluate(() => ({ ms: bigMap().ms, nodes: document.querySelectorAll('#atlas *').length, say: document.querySelector('#bamSay').textContent, W: bigMap().geo.W <= bigMap().geo.view }));
    assert.ok(whole.ms < 1500, `painted in ${whole.ms} ms`); assert.ok(whole.nodes < 600, `${whole.nodes} elements`); assert.match(whole.say, /a cell stands for .*6 experts next to each other/); assert.ok(whole.W);
    const big = await page.evaluate(async () => { [...document.querySelectorAll('.bam-bar button')].find((b) => b.textContent === 'Large cells').click(); await new Promise((r) => setTimeout(r, 100)); let lost = 0, n = 0; const a = bigMap();
      for (let l = 0; l < 93; l++) for (const [k, c] of [['mixer', LM(l).n], ['ffn', LF(l).n]]) for (let i = 0; i < c; i++) { const id = compId(l, k, i), r = a.rect(id); n++; if (!r || a.hit(r[0] + r[2] / 2, r[1] + r[3] / 2) !== id) lost++; } return { n, lost, px: document.querySelector('#bam canvas').height, ms: a.ms }; });
    assert.deepEqual([big.n, big.lost], [93 * 64 + 24 + 92 * 896, 0], 'every part has its place and is found under the pointer'); assert.ok(big.px < 6000 && big.ms < 1500);
    await o.ask();
    // the first layer has no experts and 24 small parts that always work; the others, 16 of 896: all of them were busy
    const busy = await page.evaluate(() => { const a = S.trace._la, T = S.trace.T, of = (l) => a.slice(l * T, l * T + T).reduce((x, y) => x + y, 0) / T; return [of(0), of(5), of(92)]; });
    assert.ok(busy[1] > 0.4 * busy[0] && busy[2] > 0.4 * busy[0], `an expert no word was sent to doesn't make its layer look asleep: ${busy}`);
    const row = () => page.evaluate(() => { const r = [...document.querySelectorAll('#route .rrow')].find((x) => x.innerText.startsWith('L5')); return [...r.querySelectorAll('.xchip')].map((x) => x.textContent); });
    const few = await row(); assert.match(few.at(-1), /^\+\d+$/, 'the least used of 16 experts are one chip'); assert.ok(few.length >= 5);
    await page.evaluate(() => [...document.querySelectorAll('#route .xchip.more')].find((x) => x.dataset.rest === '5').click()); const all = await row(); assert.ok(all.length > few.length && !all.some((x) => x.startsWith('+')), 'and a click shows them');
    assert.match(await o.text('#route'), /L0 no experts here: all 24 knowledge groups/);
  });
  test('what can’t be read is named, a longest text is kept to, and a model that reads everything at once says so', async (t) => {
    const o = await open(t, 'odd'); if (!o) return; const { page } = o;
    assert.match(await o.text('#main'), /doesn’t write from left to right/);
    await o.ask(); assert.match(await o.text('#lens'), /The guess after layers 0 to 2 can’t be read out/);
    await page.fill('#prompt', 'word '.repeat(700)); await page.dispatchEvent('#prompt', 'input'); await page.waitForTimeout(60);
    const room = await o.text('#trRoom'); assert.match(room, /512/); assert.match(room, /more memory than this computer has/); await o.fine('a text that is too long');
    const sent = o.engine.posts(/^\/trace$/).at(-1).body; assert.ok(sent.max_new <= 512, `asked for ${sent.max_new}`);
    await o.go('atlas'); await o.pick({ type: 'layer', l: 0 }); assert.match(await o.text('#blockDetail'), /fixed-recipe layer.*no separate parts to watch in it/);
    await o.pick({ type: 'layer', l: 2 }); assert.match(await o.text('#blockDetail'), /some_new_thing/, 'a weight nobody knows is still shown');
  });
  test('one layer with one head: nothing to step to, and the words are right', async (t) => {
    const o = await open(t, 'one', { view: 'atlas' }); if (!o) return;
    const s = await o.text('#main'); assert.match(s, /one column, for its one layer/); assert.doesNotMatch(s, /\b1 layers\b|\b1 context readers\b|\b1 heads\b/);
    assert.equal(await o.page.$('[data-a="nextL"]'), null); await o.ask(); await o.go('start'); await o.fine('the story of a word'); await o.go('debug'); await o.page.click('[data-d="back"]'); await o.page.waitForTimeout(50); await o.fine('a step back');
  });
  test('opening a head’s weights selects the columns that are its own', async (t) => {
    const o = await open(t, 'llama', { view: 'atlas' }); if (!o) return;
    await o.pick({ type: 'cell', id: 'L4.H3' }); await o.page.click('#aW'); await o.until(() => S.view === 'weights' && S.tview);
    assert.deepEqual(await o.page.evaluate(() => [S.tensor, S.wsel.x0, S.wsel.x1]), ['blk.4.attn_output.weight', 384, 511]);
  });
});
