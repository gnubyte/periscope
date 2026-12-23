// Tests for the screens with the two big models (Qwen4 35B-A3B: 40 layers of 256 experts; GLM-5.3-Flash: 45 layers of
// 288 experts, the first 3 dense), which run piece by piece from their files, and for the smaller ones staying as they are.
//
// Loaded from the end of workshop.test.js (`node --test app/tests/workshop.test.js` runs both; on its own: node
// app/tests/big-screens.js). The engine is tests/stub-engine.js with tests/stub-big.js: shapes and sizes of the real
// files, invented numbers. Nothing here runs a real model, and the times are this computer's.
'use strict';
const { test, describe, before, after, beforeEach, afterEach } = require('node:test');
const assert = require('node:assert/strict');
const path = require('path');
const { execFileSync } = require('child_process');
const { startEngine } = require('./stub-engine');

function loadPlaywright() {
  const tries = ['playwright', process.env.PLAYWRIGHT_PATH, '/opt/node-tools/node_modules/playwright'];
  try { tries.push(path.join(execFileSync('npm', ['root', '-g'], { encoding: 'utf8', timeout: 10000 }).trim(), 'playwright')); } catch (_) { /* no npm */ }
  for (const t of tries.filter(Boolean)) { try { return require(t); } catch (_) { /* next */ } }
  return null;
}

const NAME = { qwen4: 'Qwen4-35B-A3B-UD-Q4_K_XL', glm: 'GLM-5.3-Flash-UD-Q3_K_XL' };
const SHAPE = { qwen4: { L: 40, E: 256, H: 16, dense: 0 }, glm: { L: 45, E: 288, H: 64, dense: 3 } };
// What no text of the app may say about a model Periscope opens, edits and trains.
const OLD = /can’t open it|can’t train|too big|too large|needs a Spark|not supported/i;

const pw = loadPlaywright();
describe('Big models on every screen', { skip: pw ? false : 'Playwright is not installed (npm i -D playwright)' }, () => {
  let engine, browser, ctx, page, errors;
  before(async () => {
    engine = await startEngine();
    try { browser = await pw.chromium.launch(); } catch (e) { browser = null; console.log(`# skipping the big-model screens: Chromium won't start (${e.message.split('\n')[0]})`); }
  });
  after(async () => { if (browser) await browser.close(); await engine.close(); });
  beforeEach(() => { engine.reset(); errors = []; });
  afterEach(async () => { if (ctx) await ctx.close(); ctx = null; assert.deepEqual(errors, [], 'the page threw'); });

  async function open(t, kind, { labeled = true, view, width = 1500, height = 950, storage } = {}) {
    if (!browser) { t.skip('Chromium is not available'); return false; }
    if (kind) engine.open(kind, labeled);
    ctx = await browser.newContext({ viewport: { width, height } });
    page = await ctx.newPage();
    page.setDefaultTimeout(12000);
    page.on('pageerror', (e) => errors.push(e.message));
    await page.addInitScript((s) => { for (const [k, v] of Object.entries(s || {})) localStorage.setItem(k, v); }, storage);
    await page.goto(`${engine.url}/__app/index.html?port=${engine.port}`);
    if (kind) await page.waitForFunction(() => S.struct, null, { timeout: 20000 });
    if (view) { await page.evaluate((v) => go(v), view); await page.waitForTimeout(150); }
    return true;
  }
  const text = (sel) => page.$eval(sel, (e) => e.innerText.replace(/\s+/g, ' ').trim());
  const until = (f, a, ms = 12000) => page.waitForFunction(f, a, { timeout: ms });
  const shows = (sel, words) => until(([s, w]) => { const e = document.querySelector(s); return !!e && e.innerText.replace(/\s+/g, ' ').includes(w); }, [sel, words]);
  const lastBody = (re) => { const xs = engine.posts(re); return xs.length ? xs.at(-1).body : null; };
  const yes = async () => { await page.waitForSelector('#askTime'); const s = await text('#askTime'); await page.click('[data-ask="1"]'); return s; };
  const noJobs = () => until(() => !Object.keys(S.jobs).length);
  // Presses Stop on the job that is running and waits until the engine has been told and the app has dropped the job.
  async function stopIt(scope) {
    await page.waitForSelector(`${scope} [data-jobstop]`);
    const n = engine.posts(/\/stop$/).length;
    await page.click(`${scope} [data-jobstop]`);
    await noJobs();
    assert.equal(engine.posts(/\/stop$/).length, n + 1, 'the engine is told once');
  }

  /* ---------------------------------------------------------------- opening one */
  test('the picker offers both, with their size on disk and how they will run here, and says which files are missing', async (t) => {
    if (!await open(t, null)) return;
    await page.waitForSelector(`[data-load="${NAME.glm}"]`);
    const rows = await page.$$eval('.mrow', (rs) => rs.map((r) => ({ name: r.querySelector('b').textContent, text: r.innerText.replace(/\s+/g, ' '), off: r.querySelector('[data-load]').disabled })));
    const row = (n) => rows.find((r) => r.name === n);
    for (const [kind, size] of [['qwen4', '36.1 GB on disk'], ['glm', '159.2 GB on disk in 4 files']]) {
      const r = row(NAME[kind]);
      assert.equal(r.off, false, `${kind} can be opened`);
      assert.ok(r.text.includes(size), r.text);
      assert.match(r.text, /How it runs here: .*(memory|drive)/);
      assert.match(r.text, new RegExp(`${SHAPE[kind].L} layers · ${SHAPE[kind].E} experts per layer`));
      assert.doesNotMatch(r.text, OLD);
    }
    const part = rows.find((r) => /missing/.test(r.text));
    assert.ok(part.off, 'a model with files missing waits for them');
    assert.match(part.text, /2 of its files are missing.*00002-of-00003\.gguf.*00003-of-00003\.gguf.*Download them/);
  });

  for (const kind of ['qwen4', 'glm']) {
    test(`${kind}: while it opens, the picker shows how far it is and the plan’s sentence`, async (t) => {
      if (!await open(t, null)) return;
      engine.state.loadMs = 3000;
      await page.click(`[data-load="${NAME[kind]}"]`);
      await shows('.banner.loading', 'loading weights');
      const said = await text('.banner.loading');
      assert.ok(said.includes(NAME[kind]), said);
      assert.match(said, /memory/);
      await until(() => S.struct && S.struct.big);
      assert.equal(await page.evaluate(() => S.struct.layers.length), SHAPE[kind].L);
      await shows('#main', kind === 'glm' ? 'GLM' : 'Qwen4');
    });
  }

  /* ---------------------------------------------------------------- the map */
  for (const kind of ['qwen4', 'glm']) {
    const { L, E, H, dense } = SHAPE[kind];
    test(`${kind}: the Atlas draws ${L} × ${E} cells quickly, all reachable, and scrolls`, async (t) => {
      if (!await open(t, kind, { view: 'atlas' })) return;
      await until(() => bigAtlas.ms > 0);
      const m = await page.evaluate(() => {
        // every part of every layer has a place, no two share one, and pointing at it finds it again
        const at = () => { const seen = new Set(); let lost = 0, n = 0; for (const [l] of S.struct.layers.entries()) for (const [k, cnt] of [['mixer', NMIX()], ['ffn', LF(l).n]]) for (let i = 0; i < cnt; i++) { const id = compId(l, k, i), r = bigAtlas.rect(id); n++; seen.add(r.map((x) => x.toFixed(2)).join()); if (bigAtlas.hit(r[0] + r[2] / 2, r[1] + r[3] / 2) !== id) lost++; } return { n, places: seen.size, lost }; };
        const small = at(), g = { ...bigAtlas.geo };
        return { small, cw: g.cw, cell: g.cw / g.ef, eh: g.eh, H: g.H, W: g.W, nodes: document.querySelectorAll('#atlas *').length, view: document.querySelector('#main').clientHeight };
      });
      assert.equal(m.small.n, (L - dense) * E + dense * 24 + L * H, 'every part is on the map');
      assert.deepEqual([m.small.places, m.small.lost], [m.small.n, 0], 'each in its own place, and found under the pointer');
      assert.ok(m.cell >= 4 && m.eh >= 4, `cells of ${m.cell.toFixed(1)} × ${m.eh} px can be told apart`);
      assert.ok(m.nodes < 400, `${m.nodes} elements: the cells are painted, not built`);
      const zoom = await page.evaluate(async () => {
        [...document.querySelectorAll('.bam-bar button')].find((b) => b.textContent === 'Large cells').click();
        const main = document.querySelector('#main'), ms = [bigAtlas.ms], from = document.querySelector('#bam').offsetTop; let blank = 0;
        for (let y = 0; y < bigAtlas.geo.H; y += 700) {
          main.scrollTop = from + y; await new Promise((r) => requestAnimationFrame(() => requestAnimationFrame(r)));
          const b = document.querySelector('#bam').getBoundingClientRect(), v = main.getBoundingClientRect(), v0 = Math.max(0, v.top - b.top), v1 = Math.min(bigAtlas.geo.H, v.bottom - b.top);
          if (v1 > v0 && !(bigAtlas.drawn[0] <= v0 && bigAtlas.drawn[1] >= v1)) blank++; ms.push(bigAtlas.ms);
        }
        return { ms: Math.max(...ms), blank, eh: bigAtlas.geo.eh, H: bigAtlas.geo.H, px: document.querySelector('#bam canvas').height };
      });
      assert.equal(zoom.eh, 13);
      assert.equal(zoom.blank, 0, 'what is on screen is always painted');
      assert.ok(zoom.px < 6000, 'only the part near the screen is painted');
      assert.ok(zoom.ms < 1500, `painting took ${zoom.ms.toFixed(0)} ms`);   // tens of ms on a free machine; CI's are shared
    });

    test(`${kind}: the Atlas marks the layers that differ and explains their type`, async (t) => {
      if (!await open(t, kind, { view: 'atlas' })) return;
      const heads = await page.$$eval('#bamHead .ah', (hs) => hs.map((h) => ({ t: h.textContent, title: h.title, dn: h.classList.contains('dn') })));
      assert.equal(heads.length, L);
      assert.equal(heads.filter((h) => h.dn).length, dense);
      assert.deepEqual(heads.map((h, l) => (h.dn ? l : -1)).filter((l) => l >= 0), kind === 'glm' ? [0, 1, 2] : []);
      if (kind === 'qwen4') { assert.match(heads[1].t, /◆/); assert.equal(heads.filter((h) => /◆/.test(h.t)).length, 1); }
      const layer = async (l) => { await page.click(`#bamHead .ah[data-l="${l}"]`); await until((x) => S.layer === x, l); return `${await text('#blockDetail')} ${await text('#inspector')}`; };
      const [a, b] = [await layer(3), await layer(4)];
      if (kind === 'glm') {
        assert.match(a, /MLA|look-back/i); assert.match(b, /KDA|running memory/i);
        assert.match(await layer(0), /dense|no experts|without experts/i);
      } else { assert.match(await layer(1), /engram|phrases/i); assert.match(b, /memory/i); }
      assert.match(a, /4 streams|streams → 1/i);
    });
  }

  test('the Atlas keeps the keyboard, the colours by activity, and “by number”', async (t) => {
    if (!await open(t, 'glm', { view: 'atlas' })) return;
    await page.focus('#bam');
    await page.keyboard.press('ArrowRight');
    const id = await page.evaluate(() => S.sel && S.sel.id); assert.match(id, /^L\d+\.G\d+$/);
    await page.keyboard.press('ArrowRight');
    assert.equal(await page.evaluate(() => parseComp(S.sel.id).l), +/^L(\d+)/.exec(id)[1] + 1);
    await page.keyboard.press('ArrowDown');
    await page.click('.bam-bar [data-order="num"]');
    assert.equal(await page.evaluate(() => { const g = bigAtlas.geo, r = bigAtlas.rect('L5.G9'); return Math.round((r[1] - g.ey) / g.eh) * g.ef + Math.round((r[0] - bigAtlas.colX(5)) / r[2]); }), 9);
  });

  test('labeling says how long it takes first, shows the time left, and can be stopped or finished', async (t) => {
    if (!await open(t, 'qwen4', { labeled: false, view: 'atlas' })) return;
    // “Not now” and Escape start nothing
    await page.click('#labelBtn'); await page.waitForSelector('#askTime'); await page.keyboard.press('Escape');
    await until(() => !document.querySelector('#askTime'));
    await page.click('#labelBtn'); await page.click('[data-ask="0"]');
    await until(() => !document.querySelector('#askTime'));
    assert.equal(engine.posts(/labels\/run/).length, 0);
    engine.state.slowMs = 20000;
    await page.click('#labelBtn');
    const ask = await yes();
    assert.match(ask, /\d+ (min|h|s)/); assert.match(ask, /measured on this computer/); assert.match(ask, /stop it at any moment/);
    await shows('#jobBanner', 'left');
    assert.ok(await page.$eval('#labelBtn', (b) => b.disabled), 'not started twice');
    await stopIt('#jobBanner');
    assert.equal(await page.evaluate(() => !!(S.struct.labels && S.struct.labels.components)), false, 'nothing half-made is shown');
    engine.state.slowMs = 200;
    await page.click('#labelBtn'); await yes();
    await until(() => S.struct.labels && Object.keys(S.struct.labels.components).length === 40 * (256 + 16), null, 30000);
  });

  /* ---------------------------------------------------------------- words, one by one */
  for (const kind of ['qwen4', 'glm']) {
    test(`${kind}: an answer arrives word by word with the time of each, and stopping keeps the words`, async (t) => {
      engine.state.wordMs = 150;
      if (!await open(t, kind, { view: 'trace' })) return;
      const max = +await page.inputValue('#maxNew');
      assert.equal(max, kind === 'glm' ? 16 : 160, 'about a minute’s worth of words');
      await page.fill('#maxNew', '60');
      await page.click('#runTrace');   // straight from the number box: the new estimate must not move the button away
      await until(() => S.live && S.live.pieces.length >= 2);
      assert.equal(lastBody(/^\/trace$/).stream, true);
      const a = await page.$$eval('.live .lw:not(.next)', (x) => x.length);
      await until((n) => document.querySelectorAll('.live .lw:not(.next)').length > n, a);
      const live = await text('.live');
      assert.match(live, /Word \d+ of at most 60/); assert.match(live, /[\d.]+ s a word/); assert.match(live, /up to .* left/);
      assert.ok((await page.$$eval('.live .lw:not(.next) i', (x) => x.map((e) => e.textContent))).every((s) => /^[\d.]+ s$/.test(s)), 'each word has its time');
      await page.click('.live button');
      await until(() => !S.live && S.trace);
      const r = await page.evaluate(() => ({ n: S.trace.T - S.trace.n_prompt, words: document.querySelectorAll('.live').length }));
      assert.ok(r.n >= 2 && r.n < 60, `${r.n} words were kept`);
      assert.equal(r.words, 0);
      assert.equal(await page.$eval('#runTrace', (b) => b.disabled), false);
      assert.match(await text('#main'), kind === 'glm' ? /s a word/ : /tok\/s|s a word/);
    });
  }

  test('an answer asked on Start and finished on Trace leaves Trace ready for the next one', async (t) => {
    engine.state.wordMs = 80; engine.state.answerWords = 12;
    if (!await open(t, 'qwen4')) return;
    await page.click('#hRun');
    await until(() => S.live && S.live.pieces.length >= 1);
    await page.evaluate(() => go('trace'));
    assert.equal(await page.$eval('#runTrace', (b) => b.disabled), true, 'one answer at a time');
    await until(() => !S.live && S.home.story);
    assert.equal(await page.$eval('#runTrace', (b) => b.disabled), false);
    assert.equal(await page.evaluate(() => S.trace.prompt === S.home.prompt && !!document.querySelector('#fired')), true, 'the answer is shown there');
  });

  test('what is typed while an answer is on its way is still there when it arrives', async (t) => {
    engine.state.wordMs = 60; engine.state.answerWords = 12;
    if (!await open(t, 'glm', { view: 'trace' })) return;
    await page.fill('#prompt', 'First question'); await page.click('#runTrace');
    await until(() => S.live && S.live.pieces.length >= 1);
    await page.fill('#prompt', 'Second question'); await page.fill('#maxNew', '9'); await page.focus('#prompt');
    await until(() => !S.live && S.trace && document.querySelector('#fired'));
    assert.deepEqual(await page.evaluate(() => [document.querySelector('#prompt').value, document.querySelector('#maxNew').value, document.activeElement.id, S.trace.prompt]), ['Second question', '9', 'prompt', 'First question']);
    await page.click('#runTrace');
    await until(() => S.trace.prompt === 'Second question' && !S.live);
    assert.equal(lastBody(/^\/trace$/).max_new, 9);
    // the same on Start
    await page.evaluate(() => go('start'));
    await page.fill('#hPrompt', 'Third question'); await page.click('#hRun');
    await until(() => S.live && S.live.pieces.length >= 1);
    await page.fill('#hPrompt', 'Fourth question');
    await until(() => !S.live && S.home.story);
    assert.deepEqual(await page.evaluate(() => [document.querySelector('#hPrompt').value, S.home.prompt]), ['Fourth question', 'Third question']);
  });

  test('an engine that answers all at once still works', async (t) => {
    engine.state.noStream = true;
    if (!await open(t, 'glm', { view: 'trace' })) return;
    await page.click('#runTrace');
    await until(() => S.trace && !S.live);
    assert.equal(await page.evaluate(() => S.trace.T - S.trace.n_prompt), 16);
  });

  /* ---------------------------------------------------------------- long jobs */
  test('Skills: every measurement says its time before it starts and can be stopped', async (t) => {
    if (!await open(t, 'glm', { view: 'skills' })) return;
    engine.state.slowMs = 20000;
    await page.click('#runProfile');
    const profile = await yes(); assert.match(profile, /\d+ to \d+ (min|h)|\d+ (min|h)/);
    await shows('#main', 'left');
    assert.ok(await page.isDisabled('#runProfile'), 'one profile at a time');
    await page.evaluate(() => { go('atlas'); go('skills'); });
    assert.ok(await page.isDisabled('#runProfile'), 'also after looking at another screen');
    await stopIt('#main');
    assert.ok(await page.isEnabled('#runProfile'));
    engine.state.slowMs = 150;
    await page.click('#runProfile'); await yes();
    await until(() => S.skills.results && S.skills.results.profile);
    engine.state.slowMs = 20000;
    await page.click('#runSweep');
    const sweep = await yes(); assert.match(sweep, /(min|h|day)/);
    assert.notEqual(/([\d.]+ (?:s|min|h)?.*?(?:min|h))/.exec(sweep)[1], /([\d.]+ (?:s|min|h)?.*?(?:min|h))/.exec(profile)[1], 'skipping every layer takes longer than one profile');
    await stopIt('#main');
  });

  test('Strands: training a taste shows the time for its steps, stops, and says what it learned', async (t) => {
    if (!await open(t, 'glm', { view: 'strands' })) return;
    await page.click('[data-cap]');
    await shows('#main', 'about 40 steps');
    await shows('#main', 'hasn’t been tried yet');
    const few = await page.evaluate(() => estSum([['saliency', {}], ['train', { steps: 40 }]]));
    assert.ok(few.seconds[1] > 60);
    await page.fill('#strandSteps', '200');
    await shows('#main', '200 steps');
    await page.fill('#strandSteps', '');
    await page.fill('#strandName', 'Movement taste');
    await page.fill('#strandLr', '1e-3');
    engine.state.slowMs = 20000;
    await page.click('#strandBuild'); if (await page.waitForSelector('#askTime', { timeout: 1500 }).catch(() => null)) await yes();
    await shows('#main', 'left');
    assert.ok(await page.isDisabled('#strandBuild'), 'one training at a time');
    await stopIt('#main');
    assert.deepEqual([await page.inputValue('#strandName'), await page.inputValue('#strandLr')], ['Movement taste', '1e-3'], 'training again with the same settings goes on, so they stay');
    engine.state.slowMs = 150;
    await page.click('#strandBuild'); if (await page.waitForSelector('#askTime', { timeout: 1500 }).catch(() => null)) await yes();
    await until(() => S.strandSel);
    const b = lastBody(/strands\/build/); assert.equal(b.rank, 16); assert.ok(b.steps == null, 'the engine picks the steps');
    await shows('#main', 'what it learned carries over');
  });

  test('Strands: a training that was interrupted is listed, and goes on', async (t) => {
    engine.state.unfinished = [{ id: 'r1', name: 'Night run', kind: 'strand', model: NAME.glm, step: 120, steps: 300, updated: Date.now() / 1000 - 7200, here: true },
      { id: 'r2', name: 'Godot pack', kind: 'pack', model: NAME.glm, step: 40, steps: 200, updated: Date.now() / 1000 - 9000, here: true },
      { id: 'r3', name: 'Other', kind: 'strand', model: NAME.qwen4, step: 4, steps: 40, updated: Date.now() / 1000 - 9900, here: false }];
    t.after(() => { engine.state.unfinished = []; });
    if (!await open(t, 'glm', { view: 'strands' })) return;
    await shows('#main', 'stopped after 120 of 300 steps');
    await shows('#main', 'Build it again in the Workshop');
    await shows('#main', 'Open that model to go on');
    assert.equal(await page.$$eval('[data-goon]', (x) => x.length), 1);
    engine.state.slowMs = 150;
    await page.click('[data-goon="r1"]');
    await until(() => S.strandSel);
    assert.equal(lastBody(/strands\/resume/).id, 'r1');
    assert.doesNotMatch(await text('#main'), /Night run/);
  });

  /* ---------------------------------------------------------------- weights and export */
  for (const kind of ['qwen4', 'glm']) {
    test(`${kind}: Weights reads one expert at a time, edits that one, and saves an adapter or a full copy`, async (t) => {
      if (!await open(t, kind, { labeled: false })) return;
      const T = 'blk.9.ffn_down_exps.weight';
      await page.evaluate((n) => { S.layer = 9; S.tensor = n; go('weights'); }, T);
      await until(() => S.tview && S.tview.expert === 0);
      const sh = await page.evaluate(() => [S.tview.shape, S.tview.vshape]);
      assert.equal(sh[0][2], E9(kind)); assert.deepEqual(sh[1], sh[0].slice(0, 2), 'one expert’s matrix');
      await page.fill('#expNo', '77'); await page.press('#expNo', 'Enter');
      await until(() => S.tview && S.tview.expert === 77);
      await page.click('[data-ex="1"]');
      await until(() => S.tview && S.tview.expert === 78);
      const asked = engine.state.log.filter((x) => x.path === '/tensor').length;
      assert.ok(asked <= 6, `${asked} reads for three experts looked at: only what is on screen is read`);
      await page.click('[data-op="zero"]');
      await until(() => S.struct.project.edits.length === 1);
      const b = lastBody(/^\/edits$/), per = sh[0][1], e = await page.evaluate(() => S.struct.project.edits[0]);
      assert.deepEqual([b.tensor, b.op, b.expert], [T, 'zero', 78]);
      assert.deepEqual([e.y0, e.y1], [78 * per, 79 * per - 1], 'all of expert 78, and nothing of the others');
      assert.match(await text('#main'), /expert 78/);
      // edits made by hand need a full copy, and it says how big that is
      assert.equal(await page.isChecked('input[name=expForm][value="full"]'), true);
      await shows('#expEst', kind === 'glm' ? '159' : '36.1');
      await page.click('#export');
      await until(() => S.exportRes && !S.exporting);
      assert.deepEqual(lastBody(/^\/export$/).form, 'full');
      await shows('#expRes', 'llama-server -m');
      assert.doesNotMatch(await text('.bigexport'), /ollama/i);
    });

    test(`${kind}: a trained strand saves as an adapter, with its size and the command that starts it`, async (t) => {
      if (!await open(t, kind, { view: 'strands' })) return;
      await page.click('[data-cap]'); await page.fill('#strandName', 'Movement taste');
      engine.state.slowMs = 100;
      await page.click('#strandBuild'); if (await page.waitForSelector('#askTime', { timeout: 1500 }).catch(() => null)) await yes();
      await until(() => S.strandSel);
      await page.evaluate(() => go('weights'));
      await page.waitForSelector('#export:not([disabled])');
      assert.equal(await page.isChecked('input[name=expForm][value="adapter"]'), true, 'the small one is offered first');
      assert.match(await text('.bigexport'), /Your model file stays as it is/);
      await page.click('#export');
      await until(() => S.exportRes && !S.exporting);
      assert.equal(lastBody(/^\/export$/).form, 'adapter');
      const cmd = await page.$eval('#expRes [data-copy]', (b) => b.dataset.copy);
      assert.match(cmd, /^llama-server -m \/m\/.*\.gguf --lora .*\.lora\.gguf/);
      assert.match(await text('#expRes'), /MB|KB/);
      const w = await page.$eval('#expRes code, #expRes .ws-cmd', (x) => x.getBoundingClientRect().width);
      assert.ok(w > 120, `the command has room to be read (${w.toFixed(0)} px)`);
    });
  }

  /* ---------------------------------------------------------------- the Workshop */
  async function shop(t, kind, o) {
    if (!await open(t, kind, { view: 'workshop', ...o })) return false;
    await until(() => S.ws.loaded && S.ws.packs);
    await page.click('[data-ws="useOpen"]');
    await page.click('.ws-pack input');
    await until(() => S.ws.plan && !S.ws.planBusy && (S.ws.plan.packs || []).length === 1 && document.querySelector('.ws-ways'));
    return true;
  }
  for (const kind of ['qwen4', 'glm']) {
    test(`${kind}: the Workshop offers training on this computer first, with its time, and builds an adapter`, async (t) => {
      if (!await shop(t, kind)) return;
      await page.evaluate(() => loadStrands());
      const ways = await page.$$eval('input[name=wsWay]', (xs) => xs.map((x) => x.value));
      assert.deepEqual(ways, ['local-lora', 'retrieval', 'external-lora']);
      assert.match(await text('.ws-ways'), /Train a small adapter on this computer.*(min|h|day)/);
      assert.match(await text('.ws-recwhy'), /Why:/);
      assert.doesNotMatch(await text('#ws-model'), OLD);
      await page.check('input[name=wsWay][value="local-lora"]');
      await until(() => S.ws.plan && !S.ws.planBusy && S.ws.plan.method === 'local-lora');
      await shows('#ws-plan', 'How long it takes on this computer'.toUpperCase());
      await shows('#ws-plan', 'hasn’t been tried yet');   // what is estimated and what is untested is said
      const long = await page.evaluate(() => S.ws.plan.local.seconds[1]);
      await page.fill('#wsSteps', '60'); await page.press('#wsSteps', 'Tab');
      await until((x) => S.ws.plan && !S.ws.planBusy && S.ws.plan.local.seconds[1] < x, long);
      engine.state.buildMs = 20000;
      await page.fill('#wsName', 'my-godot'); await page.click('#wsBuildBtn');
      const ask = await page.waitForSelector('[data-ask="1"]', { timeout: 1500 }).catch(() => null); if (ask) await ask.click();
      await shows('#ws-build', 'left');
      assert.deepEqual((({ name, method, cfg }) => ({ name, method, cfg }))(lastBody(/^\/variants\/build$/)), { name: 'my-godot', method: 'local-lora', cfg: { steps: 60 } });
      await stopIt('#ws-build');
      await shows('#ws-build', 'You stopped it before it was finished');
      engine.state.buildMs = 100;
      await page.click('#wsBuildBtn');
      const again = await page.waitForSelector('[data-ask="1"]', { timeout: 1500 }).catch(() => null); if (again) await again.click();
      await until(() => S.ws.build && S.ws.build.result);
      await shows('#ws-build', 'Kept: your variant beats the original on your tests');
      await shows('#ws-build', '--lora');
      await shows('#ws-variants', 'an adapter next to the model file');
      assert.match(await page.$eval('#ws-variants [data-copy]', (b) => b.dataset.copy), /^llama-server -m .* --lora /);
      await page.evaluate(() => go('strands'));   // looked at before the build (below): its strand is there without a Refresh
      await shows('#main', 'my-godot (variant)');
    });
  }

  test('Workshop: a build with nothing to test it on says it was trained, not that it only looks things up', async (t) => {
    if (!await shop(t, 'glm')) return;
    const say = (output, method) => page.evaluate(([o, m]) => { S.ws.build = { name: 'x', at: Date.now(), result: { method: m, verdict: null, output: o } }; go('workshop'); }, [output, method]);
    await say({ trained: true, adapter: '/x/x.lora.gguf' }, 'local-lora');
    await shows('#ws-build', 'Trained and saved, but not tested');
    await say({ trained: false }, 'retrieval');
    await shows('#ws-build', 'no training step');
  });

  test('a number typed while the plan is still being worked out is kept, and Build uses it', async (t) => {
    if (!await shop(t, 'qwen4')) return;
    engine.state.planDelayMs = 900;
    await page.evaluate(() => { wsPlan(); });
    await page.click('#wsSteps', { clickCount: 3 });
    await page.keyboard.type('12');
    assert.equal(await page.evaluate(() => S.ws.planBusy), true);
    await until(() => !S.ws.planBusy);   // the panel was drawn again around the field
    assert.deepEqual(await page.evaluate(() => [document.activeElement.id, document.activeElement.value]), ['wsSteps', '12']);
    await page.keyboard.type('0');
    engine.state.buildMs = 20000;
    await page.click('#wsBuildBtn');     // straight from the field
    await until(() => S.ws.build === null || Object.keys(S.jobs).length);
    await shows('#ws-build', 'left');
    assert.deepEqual(lastBody(/^\/variants\/build$/).cfg, { steps: 120 });
    await until(() => S.ws.plan && !S.ws.planBusy && S.ws.plan.local.parts.training.steps === 120);
  });

  test('a build that Force kept says so, not that nothing was saved', async (t) => {
    if (!await open(t, 'qwen4', { view: 'workshop' })) return;
    const say = (promoted, forced) => page.evaluate(([p, f]) => { const d = document.createElement('div'); d.innerHTML = wsBuildResultHtml({ name: 'x', at: Date.now(), result: { method: 'local-lora', promoted: p, verdict: { promote: false, gain: 0, reasons: [] }, output: { forced: f, adapter: p ? '/a.lora.gguf' : null } } }); return d.innerText; }, [promoted, forced]);
    assert.match(await say(true, true), /Kept because you ticked Force/);
    assert.match(await say(false, false), /Not kept: .* no adapter was saved/);
  });

  test('without a pack the Workshop asks for one instead of showing the engine’s refusal', async (t) => {
    if (!await open(t, 'qwen4', { view: 'workshop' })) return;
    await until(() => S.ws.loaded && S.ws.packs);
    await page.route('**/variants/plan', (r) => r.fulfill({ status: 400, contentType: 'application/json', body: JSON.stringify({ error: 'Name the packs: "packs": ["godot-4", ...]' }) }));
    await page.click('[data-ws="useOpen"]');
    await shows('#ws-plan', 'Tick at least one pack in step 2');
    const s = await text('#ws-model');
    assert.match(s, /Can be trained here/); assert.match(s, /Tick a pack in step 2/);
    assert.equal(await page.$('.toast.err'), null);
  });

  /* ---------------------------------------------------------------- words */
  test('Plain English explains every new term, and nothing says these models can’t be opened or trained', async (t) => {
    for (const kind of ['qwen4', 'glm']) {
      if (!await open(t, kind)) return;
      const terms = ['streams', 'streamed', 'indexer', ...(kind === 'glm' ? ['kda', 'mla', 'dense_layers'] : ['engram'])];
      const got = await page.evaluate((ks) => ks.map((k) => ({ k, ...PLAIN.term(k) })), terms);
      for (const g of got) {
        assert.ok(g.name && g.plain && g.plain.length > 60, `${kind}: ${g.k} is explained`);
        assert.ok(g.code, `${g.k} has the “if you think in code” line`);
        assert.doesNotMatch(`${g.name} ${g.plain} ${g.code}`, /\{[A-Z_]+\}|undefined|NaN/, g.k);
      }
      for (const v of ['start', 'atlas', 'trace', 'debug', 'skills', 'transplant', 'strands', 'weights', 'workshop']) {
        await page.evaluate((x) => go(x), v); await page.waitForTimeout(120);
        const s = await text('body');
        assert.doesNotMatch(s, /\{[A-Z_]{2,}\}|undefined|NaN/, `${kind} on ${v}`);
        assert.doesNotMatch(s, OLD, `${kind} on ${v}`);
        const wide = await page.evaluate(() => document.querySelector('#main').scrollWidth - document.querySelector('#main').clientWidth);
        assert.ok(wide <= 1, `${kind} on ${v} is ${wide} px wider than the window`);
      }
      await ctx.close(); ctx = null; engine.reset();
    }
  });

  test('a smaller window still fits every screen of the biggest model', async (t) => {
    if (!await open(t, 'glm', { width: 1100, height: 800, view: 'atlas' })) return;
    const map = await page.evaluate(() => {
      const box = document.querySelector('#bam').getBoundingClientRect(), g = bigAtlas.geo, heads = [...document.querySelectorAll('#bamHead .ah')], nums = heads.map((h) => { const r = document.createRange(), x = [...h.childNodes].find((k) => k.nodeType === 3); if (!x) return null; r.selectNode(x); const b = r.getBoundingClientRect(); return [b.left, b.right]; }).filter(Boolean);
      return { room: box.width, end: bigAtlas.colX(g.L - 1) + g.cw, last: bigAtlas.hit(bigAtlas.colX(44) + g.cw / 2, g.ey + 3), n: nums.length, over: nums.filter((b, i) => i && b[0] < nums[i - 1][1] + 1).length, pill: document.querySelector('#modelPill').getBoundingClientRect().height };
    });
    assert.ok(map.end <= map.room + 0.5, `the last layer ends at ${map.end} of ${map.room} px`);
    assert.match(map.last, /^L44\./);
    assert.ok(map.n >= 22 && !map.over, `${map.n} layer numbers, ${map.over} of them on top of another`);
    assert.ok(map.pill <= 34, `the model’s name takes ${map.pill} px of a 40 px bar`);
    for (const [i, v] of ['start', 'atlas', 'trace', 'skills', 'strands', 'weights', 'workshop', 'start', 'atlas', 'trace', 'skills', 'strands', 'weights', 'workshop'].entries()) {
      if (i === 7) await page.addStyleTag({ content: '#main *{letter-spacing:.9px}' });      // and with a wider font, as other computers have
      await page.evaluate((x) => go(x), v); await page.waitForTimeout(150);
      const wide = await page.evaluate(() => document.querySelector('#main').scrollWidth - document.querySelector('#main').clientWidth);
      assert.ok(wide <= 1, `${v} is ${wide} px wider than the window`);
      const out = await page.evaluate(() => [document.querySelector('.titlebar').getBoundingClientRect().right, ...[...document.querySelectorAll('#main .panel .btn')].map((b) => b.getBoundingClientRect().right - b.closest('.panel').getBoundingClientRect().right + 1100)].filter((x) => x > 1100.5));
      assert.deepEqual(out, [], `${v}: something sticks out`);
      if (v === 'trace') assert.ok((await page.locator('#prompt').boundingBox()).width > 300, 'room to write a question');
    }
  });

  /* ---------------------------------------------------------------- the smaller models */
  for (const kind of ['qwen35', 'granite']) {
    test(`${kind}: the small models’ screens are as they were`, async (t) => {
      if (!await open(t, kind, { view: 'atlas' })) return;
      const cells = await page.$$eval('#atlas .ac', (x) => x.length);
      assert.equal(cells, kind === 'granite' ? 24 * (16 + 32) : 32 * (16 + 24), 'the map is made of cells, as before');
      assert.equal(await page.$('#bam'), null);
      await page.evaluate(() => go('trace'));
      assert.equal(await page.inputValue('#maxNew'), '160');
      await page.click('#runTrace');
      await until(() => S.trace && !document.querySelector('.live'));
      assert.equal(lastBody(/^\/trace$/).stream, undefined, 'the whole answer at once');
      await page.evaluate(() => go('skills'));
      engine.state.slowMs = 60;
      await page.click('#runProfile');
      await until(() => S.skills.results && S.skills.results.profile);
      assert.equal(await page.$('#askTime'), null, 'nothing is asked first');
      await page.evaluate(() => go('strands'));
      assert.equal(await page.inputValue('#strandSteps'), '60');
      await page.evaluate(() => go('weights'));
      assert.equal(await page.$('.bigexport'), null);
      assert.equal(engine.state.log.filter((x) => x.path === '/estimate').length, 0, 'no estimates are asked for');
    });
  }
});

function E9(kind) { return SHAPE[kind].E; }
