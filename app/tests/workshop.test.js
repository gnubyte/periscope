// Tests for the Workshop screen (app/renderer/app.js) and its native pickers (main.js, preload.js).
//
//   node --test app/tests/*.test.js   (or node app/tests/workshop.test.js; Node 22 doesn't take the folder itself)
//
// The screen runs in headless Chromium (Playwright) against tests/stub-engine.js, which answers with the real
// engine's shapes. The privacy port in the renderer (wsReaderPrivacy) is also checked line by line against the
// engine's Python periscope.packs.books.reader_privacy / is_local_url ($PERISCOPE_PY, else python3). Each part skips,
// saying why, when Playwright, its Chromium or that Python isn't available. No network is used.
'use strict';
const { test, describe, before, after, beforeEach, afterEach } = require('node:test');
const assert = require('node:assert/strict');
const path = require('path');
const Module = require('module');
const { execFileSync } = require('child_process');
const { startEngine, DRM_MESSAGE } = require('./stub-engine');

const ENGINE_DIR = path.join(__dirname, '..', '..', 'engine');

function loadPlaywright() {
  const tries = ['playwright', process.env.PLAYWRIGHT_PATH, '/opt/node-tools/node_modules/playwright'];
  try { tries.push(path.join(execFileSync('npm', ['root', '-g'], { encoding: 'utf8', timeout: 10000 }).trim(), 'playwright')); } catch (_) { /* no npm */ }
  for (const t of tries.filter(Boolean)) { try { return require(t); } catch (_) { /* next */ } }
  return null;
}

/* ------------------------------------------------------------------ the screen, in a browser */
const pw = loadPlaywright();
describe('Workshop screen', { skip: pw ? false : 'Playwright is not installed (npm i -D playwright)' }, () => {
  let engine, browser, ctx, page, errors;
  before(async () => {
    engine = await startEngine();
    try { browser = await pw.chromium.launch(); } catch (e) { browser = null; console.log(`# skipping the screen tests: Chromium won't start (${e.message.split('\n')[0]})`); }
  });
  after(async () => { if (browser) await browser.close(); await engine.close(); });
  beforeEach(() => { engine.reset(); errors = []; });
  afterEach(async () => { if (ctx) await ctx.close(); ctx = null; assert.deepEqual(errors, [], 'the page threw'); });

  // A fresh window. `periscope` stands in for preload.js's window.periscope (native pickers), when given.
  async function open(t, { periscope, storage } = {}) {
    if (!browser) { t.skip('Chromium is not available'); return false; }
    ctx = await browser.newContext({ viewport: { width: 1500, height: 1300 } });
    page = await ctx.newPage();
    page.on('pageerror', (e) => errors.push(e.message));
    page.on('dialog', (d) => d.dismiss());
    await page.addInitScript(({ periscope, port, storage }) => {
      // every toast ever shown (they fade after a few seconds)
      window.__toasts = [];
      new MutationObserver((ms) => ms.forEach((m) => m.addedNodes.forEach((n) => { if (n.classList && n.classList.contains('toast')) window.__toasts.push(n.textContent); }))).observe(document, { childList: true, subtree: true });
      if (storage) for (const [k, v] of Object.entries(storage)) localStorage.setItem(k, v);
      if (periscope) {
        window.__picks = 0;
        window.periscope = { port, platform: 'linux', pickBooks: () => { window.__picks++; return new Promise((r) => setTimeout(() => r(periscope.books), periscope.delay || 0)); } };
      }
    }, { periscope, port: engine.port, storage });
    await page.goto(`${engine.url}/__app/index.html?port=${engine.port}`);
    await page.waitForSelector('#goWorkshop');
    return true;
  }
  async function workshop(t, opts) {
    if (!(await open(t, opts))) return false;
    await page.click('#goWorkshop');
    await page.waitForFunction(() => S.ws && S.ws.loaded && S.ws.teacher && S.ws.packs);
    return true;
  }
  const toasts = () => page.evaluate(() => window.__toasts);
  const text = (sel) => page.$eval(sel, (e) => e.textContent.replace(/\s+/g, ' ').trim());
  const hasBox = async () => !!(await page.$('#wsAllowHosted'));
  const bookPosts = () => engine.posts(/\/import\/book$/);
  async function setTeacher(base_url, model) {
    engine.state.teacher = { base_url, model };
    await page.click('[data-ws="refresh"]');
    await page.waitForFunction((u) => S.ws.loaded && S.ws.teacher && S.ws.teacher.base_url === u, base_url);
  }
  async function bookForm() { if (!(await page.$('.ws-form #wsBookTarget'))) await page.click('[data-ws="bookForm"]'); await page.waitForSelector('#wsBookTarget'); }
  async function importBook(file, { tick = false } = {}) {
    await bookForm();
    await page.fill('#wsBookPaths', file);
    if (tick) await page.check('#wsAllowHosted');
    const n = bookPosts().length, before = await page.evaluate(() => S.ws.last);
    await page.click('[data-ws="importBooks"]');
    return { n, before };
  }
  const settle = () => page.waitForFunction(() => !S.ws.running.book);
  // true once the element's text holds `words` (a result is drawn just after the state that holds it changes)
  const shows = (sel, words, ms = 5000) => page.waitForFunction(([s, w]) => { const e = document.querySelector(s); return !!e && e.textContent.replace(/\s+/g, ' ').includes(w); }, [sel, words], { timeout: ms }).then(() => true, () => false);
  const posts = (re) => engine.posts(re);
  const lastBody = (re) => { const xs = engine.posts(re); return xs.length ? xs.at(-1).body : null; };
  async function benchForm({ url = 'http://spark.local:8080/v1', model = 'qwen4-35b-a3b', packs = ['godot-4-8-official-docs'] } = {}) {
    for (const k of packs) await page.check(`[data-wspack="${k}"]`);
    await page.fill('#wsBenchUrl', url);
    await page.fill('#wsBenchModel', model);
  }
  async function setN(sel, v) { await page.fill(sel, v); await page.press(sel, 'Tab'); }
  async function runBench() { const n = posts(/^\/godot\/bench$/).length; await page.click('[data-ws="runBench"]'); return n; }
  // the Qwen4 file, its LoRA panel open on a tab
  async function qwen4(tab) {
    await page.selectOption('#wsModelSel', '/m/Qwen4-35B-A3B-UD-Q4_K_XL.gguf');
    await page.waitForFunction(() => S.ws.plan && !S.ws.planBusy && document.querySelector('#ws-model .ws-offer'));
    if (tab) { await page.click(`#ws-model [data-ws="loraTab"][data-tab="${tab}"]`); await page.waitForFunction((t) => S.ws.lora.tab === t && S.ws.lora._loaded, tab); }
  }
  async function makeRecipe(route) {
    await page.click('#ws-lora [data-ws="loraTab"][data-tab="recipe"]');
    if (route) await page.selectOption('#wsLoraRoute', route);
    const n = posts(/^\/lora\/recipe$/).length;
    await page.click('[data-ws="makeRecipe"]');
    // the result is drawn once the recipe list is read again (in the same turn as that list arrives)
    await page.waitForFunction(() => { const M = S.ws.lora.made; return M && !S.ws.running.recipe && (M.error || (S.ws.lora.recipes || []).some((r) => r.slug === M.slug)); });
    assert.equal(posts(/^\/lora\/recipe$/).length, n + 1);
    const made = await page.evaluate(() => S.ws.lora.made);
    if (!made.error) assert.ok(await shows('#ws-lora .ws-result .exp-h', `${made.model} · ${made.route}`), 'the recipe is shown');
    return made;
  }
  async function judge(mode) {
    await page.click('#ws-lora [data-ws="loraTab"][data-tab="judge"]');
    await page.click(`[data-ws="judgeMode"][data-mode="${mode}"]`);
    await page.waitForFunction((m) => S.ws.lora.judge.mode === m, mode);
  }
  // Run the judge and return the body the engine got; with `refused`, check that the screen sent nothing.
  async function until(fn, ms = 5000) { const end = Date.now() + ms; while (!fn()) { if (Date.now() > end) return false; await new Promise((r) => setTimeout(r, 25)); } return true; }
  async function runJudge({ refused = false } = {}) {
    const n = posts(/^\/lora\/eval$/).length;
    await page.click('[data-ws="runJudge"]');
    if (refused) { await page.waitForTimeout(300); assert.equal(posts(/^\/lora\/eval$/).length, n, 'sent, though the screen should have refused'); return null; }
    assert.ok(await until(() => posts(/^\/lora\/eval$/).length > n), 'nothing was sent');
    await page.waitForFunction(() => !S.ws.running.judge && S.ws.lora.judge.result);
    assert.equal(posts(/^\/lora\/eval$/).length, n + 1);
    return lastBody(/^\/lora\/eval$/);
  }

  test('a job that ends with an error (a DRM-protected EPUB) is shown, and the pack made for it is removed', async (t) => {
    if (!(await workshop(t))) return;
    engine.state.book = 'drm';
    await bookForm();
    await page.selectOption('#wsBookTarget', '__new');
    await page.fill('#wsBookNew', 'Locked book');
    await page.fill('#wsBookPaths', '/home/me/books/locked.epub');
    await page.click('[data-ws="importBooks"]');
    await page.waitForFunction(() => S.ws.last && S.ws.last.error);
    const panel = await text('#ws-packs');
    assert.ok(panel.includes(DRM_MESSAGE.replace(/\s+/g, ' ')), panel);
    assert.ok((await toasts()).some((x) => /failed: This EPUB is DRM-protected/.test(x)), 'a toast says the job failed and why');
    assert.ok(panel.includes('removed again'), 'it says the empty pack was removed');
    assert.equal(engine.posts(/^\/packs\/locked-book\/delete$/).length, 1);
    assert.ok(!engine.state.packs.some((p) => p.slug === 'locked-book'), 'no empty pack left behind');
    assert.equal(await page.$eval('#wsBookTarget', (e) => e.value), '__new');
    assert.equal(await page.$eval('#wsBookNew', (e) => e.value), 'Locked book', 'the name typed is kept for another try');
    assert.equal(await text('[data-ws="importBooks"]'), 'Read these files');
  });

  test('a refused book keeps the new pack when the engine has no delete route, and the next book goes into it', async (t) => {
    if (!(await workshop(t))) return;
    Object.assign(engine.state, { book: 'drm', deleteRoute: false });
    await bookForm();
    await page.selectOption('#wsBookTarget', '__new');
    await page.fill('#wsBookNew', 'Locked book');
    await importBook('/home/me/books/locked.epub');
    await page.waitForFunction(() => S.ws.last && S.ws.last.error);
    assert.ok((await text('#ws-packs')).includes('still there, empty'));
    assert.equal(await page.$eval('#wsBookTarget', (e) => e.value), 'locked-book');
    engine.state.book = 'ok';
    await importBook('/home/me/books/free.epub');
    await page.waitForFunction(() => S.ws.last && /Read into/.test(S.ws.last.title));
    assert.equal(engine.posts(/^\/packs$/).length, 1, 'no second pack was made');
  });

  test('runJob reports job errors and lost jobs on every screen', async (t) => {
    if (!(await open(t))) return;
    engine.state.buildError = 'Out of memory while merging';
    const r1 = await page.evaluate(() => new Promise((res) => runJob(api('/variants/build', { name: 'x' }), 'Merging', () => res('done'), (e) => res(`fail: ${e.message}`))));
    assert.equal(r1, 'fail: Out of memory while merging');
    const r2 = await page.evaluate(() => new Promise((res) => runJob(Promise.resolve({ id: 'gone' }), 'Ghost job', () => res('done'), (e) => res(`fail: ${e.message}`))));
    assert.match(r2, /^fail: lost track of the job/);
    const ts = await toasts();
    assert.ok(ts.includes('Merging failed: Out of memory while merging'), JSON.stringify(ts));
    assert.ok(ts.some((x) => /^Ghost job: lost track of the job/.test(x)), JSON.stringify(ts));
    assert.deepEqual(await page.evaluate(() => Object.keys(S.jobs)), []);
  });

  test('a build that fails says why in step 4', async (t) => {
    if (!(await workshop(t))) return;
    engine.state.buildError = 'Not enough memory to merge the LoRA';
    await page.selectOption('#wsModelSel', '/m/qwen3.5-4b-Q4_K_M.gguf');
    await page.check('[data-wspack="godot-4-8-official-docs"]');
    await page.waitForFunction(() => S.ws.plan && !S.ws.planBusy);
    await page.click('#wsBuildBtn');
    await page.waitForFunction(() => S.ws.build && S.ws.build.error);
    assert.ok((await text('#ws-build')).includes('Not enough memory to merge the LoRA'));
    assert.equal(await page.$eval('#wsBuildBtn', (e) => e.disabled), false);
  });

  test('consent to a hosted reader is for that reader only, and for one import', async (t) => {
    if (!(await workshop(t))) return;
    Object.assign(engine.state, { readerLocal: false, refusedHost: 'api.example-llm.com' });
    await setTeacher('https://api.example-llm.com/v1', 'big-model');
    await bookForm();
    assert.equal(await page.$eval('#wsBookTarget', (e) => e.value), 'my-godot-book');
    assert.ok(await hasBox(), 'a hosted reader needs the box');
    await importBook('/home/me/books/a.epub');
    assert.equal(bookPosts().length, 0, 'not sent without the tick');
    assert.ok((await toasts()).some((x) => /would go to api\.example-llm\.com/.test(x)));
    // ticked, then another target: the tick is gone
    await page.check('#wsAllowHosted');
    await page.selectOption('#wsBookTarget', 'godot-4-8-official-docs');
    await page.selectOption('#wsBookTarget', 'my-godot-book');
    assert.equal(await page.$eval('#wsAllowHosted', (e) => e.checked), false, 'changing the target clears the tick');
    await importBook('/home/me/books/a.epub', { tick: true });
    await page.waitForFunction(() => S.ws.last && /Read into/.test(S.ws.last.title));
    assert.equal(bookPosts().at(-1).body.allow_hosted, true);
    assert.ok(await shows('#ws-packs', 'you allowed book pages to be sent there'), 'the engine’s warning is shown in full');
    // the teacher becomes a local gateway serving a hosted model (the engine: not local): asked again
    await setTeacher('http://127.0.0.1:4000/v1', 'claude-sonnet-4');
    await bookForm();
    assert.ok(await hasBox(), 'a local gateway to a hosted model still needs the box');
    assert.equal(await page.$eval('#wsAllowHosted', (e) => e.checked), false, 'the old tick does not carry over');
    assert.ok((await text('.ws-form .ws-priv')).includes('looks like a hosted model'));
    await importBook('/home/me/books/b.epub');
    assert.equal(bookPosts().length, 1, 'not sent on the old consent');
    // a reader on this computer: no box, and allow_hosted is false
    engine.state.readerLocal = true;
    await setTeacher('http://127.0.0.1:11434/v1', 'gemma3:27b');
    await bookForm();
    assert.equal(await hasBox(), false);
    assert.ok((await text('.ws-form .ws-priv')).includes('on this computer'));
    await importBook('/home/me/books/b.epub');
    await settle();
    assert.equal(bookPosts().length, 2);
    assert.equal(bookPosts().at(-1).body.allow_hosted, false);
  });

  test('the note and the box agree with the engine for IPv6, tailnet, 0.0.0.0, look-alike names and hosted model names', async (t) => {
    if (!(await workshop(t))) return;
    await bookForm();
    // [url, model, box expected (= not local for the engine), words in the note]
    const cases = [
      ['http://[2606:4700:4700::1111]:8000/v1', 'llama3', true, 'not on this computer'],
      ['http://127.example.com/v1', 'llama3', true, 'not on this computer'],
      ['http://10.1.example.com/v1', 'llama3', true, 'not on this computer'],
      ['http://127.0.0.1:4000/v1', 'gpt-5', true, 'looks like a hosted model'],
      ['http://127.0.0.1:11434/v1', 'kimi-k2', true, 'looks like a hosted model'],
      ['http://spark.tail1234.ts.net:8000/v1', 'qwen4-35b', false, 'on your own network'],
      ['http://0.0.0.0:11434/v1', 'gemma3', false, 'on this computer'],
      ['http://[fd12:3456::7]:8000/v1', 'glm-5.3-flash', false, 'on your own network'],
      ['http://spark:8000/v1', 'qwen4-35b', false, 'on your own network'],
    ];
    for (const [url, model, box, words] of cases) {
      await setTeacher(url, model);
      await bookForm();
      assert.equal(await hasBox(), box, `${url} ${model}`);
      assert.ok((await text('.ws-form .ws-priv')).includes(words), `${url}: ${await text('.ws-form .ws-priv')}`);
    }
  });

  test('Vision’s API server on another machine (port 8337) can read a book: no box, no deadlock', async (t) => {
    if (!(await workshop(t))) return;
    await setTeacher('http://spark.tail1234.ts.net:8337/v1', 'qwen4-35b');
    await bookForm();
    assert.equal(await hasBox(), false);
    assert.ok((await text('.ws-form .ws-priv')).includes('Vision’s local API server'));
    await importBook('/home/me/books/a.epub');
    await page.waitForFunction(() => S.ws.last && /Read into/.test(S.ws.last.title));
    assert.equal(bookPosts().length, 1);
    assert.equal(bookPosts()[0].body.allow_hosted, false);
  });

  test('a reader the engine refuses as hosted brings up the box for the host it named', async (t) => {
    if (!(await workshop(t))) return;
    Object.assign(engine.state, { readerLocal: false, refusedHost: 'proxy.example.com', refuseAt: 'job' });
    await importBook('/home/me/books/a.epub');
    await page.waitForFunction(() => S.ws.last && S.ws.last.error);
    assert.ok(await hasBox());
    assert.ok((await text('.ws-form .ws-priv')).includes('proxy.example.com'));
    await importBook('/home/me/books/a.epub', { tick: true });
    await page.waitForFunction(() => S.ws.last && /Read into/.test(S.ws.last.title));
    assert.equal(bookPosts().length, 2);
    assert.deepEqual(bookPosts().map((x) => x.body.allow_hosted), [false, true]);
  });

  test('the pack’s own teacher is the reader that counts', async (t) => {
    engine.state.packs[1].meta.teacher = { base_url: 'https://hosted.example.com/v1', model: 'big' };
    if (!(await workshop(t))) return;
    await bookForm();
    assert.equal(await page.$eval('#wsBookTarget', (e) => e.value), 'my-godot-book');
    assert.ok(await hasBox());
    const note = await text('.ws-form .ws-priv.hosted');
    assert.ok(note.includes('hosted.example.com') && note.includes('this pack’s teacher'), note);
    await page.selectOption('#wsBookTarget', '__new');
    assert.equal(await hasBox(), false, 'a new pack is read by your (local) teacher');
  });

  test('a double click starts one pack and one import, with typed paths or the native picker', async (t) => {
    if (!(await workshop(t))) return;
    await bookForm();
    await page.selectOption('#wsBookTarget', '__new');
    await page.fill('#wsBookNew', 'Dbl book');
    await page.fill('#wsBookPaths', '/home/me/books/a.epub');
    await page.dblclick('[data-ws="importBooks"]');
    await page.waitForFunction(() => S.ws.last && /Read into/.test(S.ws.last.title));
    assert.equal(engine.posts(/^\/packs$/).length, 1);
    assert.equal(bookPosts().length, 1);
    await ctx.close(); ctx = null;
    engine.reset();
    if (!(await workshop(t, { periscope: { books: ['/home/me/books/a.epub'], delay: 300 } }))) return;
    await bookForm();
    assert.equal(await text('[data-ws="importBooks"]'), 'Choose books…');
    await page.dblclick('[data-ws="importBooks"]');
    await page.waitForFunction(() => S.ws.last && /Read into/.test(S.ws.last.title));
    assert.equal(await page.evaluate(() => window.__picks), 1, 'one file dialog');
    assert.equal(bookPosts().length, 1);
    assert.deepEqual(bookPosts()[0].body.paths, ['/home/me/books/a.epub']);
  });

  test('personal copies are read from pack.json (summaries carry no licence)', async (t) => {
    if (!(await workshop(t))) return;
    const rows = await page.$$eval('.ws-pack', (rs) => rs.map((r) => r.textContent.replace(/\s+/g, ' ')));
    assert.ok(rows.find((r) => r.includes('My Godot book')).includes('personal copy'));
    assert.ok(!rows.find((r) => r.includes('official docs')).includes('personal copy'));
    await bookForm();
    assert.equal(await page.$eval('#wsBookTarget', (e) => e.value), 'my-godot-book', 'books go to the personal-copy pack by default');
    assert.ok((await text('.ws-form')).includes('already a personal copy pack'));
    await page.selectOption('#wsBookTarget', 'godot-4-8-official-docs');
    const warn = await text('.ws-form');
    assert.ok(warn.includes('shareable now') && warn.includes('CC-BY-3.0') && warn.includes('+ A new pack'), warn);
  });

  test('results show warnings, privacy notes and every list item in full', async (t) => {
    if (!(await open(t))) return;
    const out = await page.evaluate(() => {
      const warning = "http://127.0.0.1:8337/v1 is Vision's local API server: book pages go wherever the route 'qwen4-35b' sends them. Make sure that route runs on your own hardware, not a hosted provider.";
      const r = { sections: 12, privacy: { reader: { local: true, host: '127.0.0.1', url: 'http://127.0.0.1:8337/v1', model: 'qwen4-35b', warning } }, warnings: [warning],
        dropped: Array.from({ length: 20 }, (_, i) => ({ page: i + 1, reason: 'blank page' })), odd: [{ blob: 'x'.repeat(1000) }] };
      const d = document.createElement('div'); d.innerHTML = wsResultHtml(r);
      return { text: d.textContent.replace(/\s+/g, ' '), items: d.querySelectorAll('.ws-list li').length, warns: d.querySelectorAll('.ws-warn li').length, more: d.querySelector('.ws-more summary').textContent };
    });
    assert.ok(out.text.includes('Make sure that route runs on your own hardware, not a hosted provider.'), out.text);
    assert.equal(out.warns, 1, 'the same warning from privacy and warnings is shown once');
    assert.equal(out.items, 21, 'all 20 dropped pages and the odd item');
    assert.equal(out.more, 'Show the other 12');
    assert.match(out.text, /\+[\d,]+ more characters/, 'a long value says how much is hidden');
  });

  test('damaged saved settings don’t stop the app from starting', async (t) => {
    if (!(await open(t, { storage: { 'periscope.ws.packs': '{"godot":true}', 'periscope.ws.model': '"just a string"' } }))) return;
    assert.equal((await page.$$('#rail button')).length, 9);
    await page.click('#goWorkshop');
    await page.waitForFunction(() => S.ws.loaded);
    assert.equal(await page.evaluate(() => S.ws.model), null);
    assert.equal(await page.evaluate(() => S.ws.picked.size), 0);
  });

  test('an explanation that arrives after the plan changed is dropped', async (t) => {
    if (!(await workshop(t))) return;
    engine.state.explainDelayMs = 700;
    await page.selectOption('#wsModelSel', '/m/qwen3.5-4b-Q4_K_M.gguf');
    await page.waitForFunction(() => S.ws.plan && !S.ws.planBusy);
    await page.click('[data-ws="explain"]');
    await page.selectOption('#wsModelSel', '/m/GLM-5.3-Flash-Q8_0.gguf');
    await page.waitForFunction(() => S.ws.plan && /GLM/.test(S.ws.plan.summary) && !S.ws.planBusy);
    await page.waitForTimeout(1000);
    assert.equal(await page.evaluate(() => S.ws.explain), null);
    assert.ok(!(await text('#ws-plan')).includes('qwen3.5-4b'));
    await page.click('[data-ws="explain"]');
    await page.waitForFunction(() => S.ws.explain);
    assert.ok((await text('#ws-plan')).includes('your own version of GLM-5.3-Flash-Q8_0'));
  });

  test('back to the Workshop by key, the model picker goes away', async (t) => {
    if (!(await workshop(t))) return;
    await page.keyboard.press('2');
    await page.waitForSelector('#overlay .picker');
    await page.keyboard.press('9');
    assert.equal(await page.evaluate(() => S.view), 'workshop');
    assert.equal(await page.$('#overlay .picker'), null);
    await page.waitForTimeout(3300);   // a status poll later, it stays away
    assert.equal(await page.$('#overlay .picker'), null);
    assert.ok(await page.$('#main #ws-packs'));
  });

  test('a model file with a non-ASCII name gets a valid default variant name', async (t) => {
    if (!(await workshop(t))) return;
    await page.selectOption('#wsModelSel', '/m/Модель-тест.gguf');
    await page.check('[data-wspack="godot-4-8-official-docs"]');
    const name = await page.$eval('#wsName', (e) => e.value);
    assert.match(name, /^[a-z0-9][a-z0-9._-]*$/, name);
    assert.ok(name.startsWith('my-model'), name);
  });

  /* ---- the Godot benchmark, the private LoRA path, cloud training and the judge */
  test('the benchmark sends the tries per task it shows, and refuses a count the engine would refuse', async (t) => {
    if (!(await workshop(t))) return;
    await benchForm();
    await page.fill('#wsBenchKey', 'SPARK_API_KEY');
    const count = () => text('#wsBenchCount');
    // 30 is allowed (the engine takes 1 to 50): shown and sent as 30
    await setN('#wsBenchN', '30');
    assert.match(await count(), /5 tasks × 3 × 30\)/);
    assert.match(await count(), /up to 450 scripts/);
    await runBench();
    await page.waitForFunction(() => !S.ws.running.bench && S.ws.bench.report);
    let b = lastBody(/^\/godot\/bench$/);
    assert.equal(b.n, 30);
    assert.equal(b.target.api_key_env, 'SPARK_API_KEY');
    assert.deepEqual(b.packs, ['godot-4-8-official-docs']);
    // a blank box is the default, and the line says so
    await setN('#wsBenchN', '');
    assert.match(await count(), /× 3 tries, the default\)/);
    const before = await runBench();
    await page.waitForFunction(() => !S.ws.running.bench);
    assert.equal(posts(/^\/godot\/bench$/).length, before + 1);
    assert.equal(lastBody(/^\/godot\/bench$/).n, 3);
    // 2.5 and 51: refused on screen with the limit named, nothing sent, nothing clamped
    for (const v of ['2.5', '51', '0']) {
      await setN('#wsBenchN', v);
      assert.match(await count(), /Tries per task is a whole number from 1 to 50/, v);
      const n = await runBench();
      assert.equal(await page.evaluate(() => !!S.ws.running.bench), false, `${v} was started`);
      await page.waitForTimeout(300);
      assert.equal(posts(/^\/godot\/bench$/).length, n, `${v} was sent`);
    }
    assert.ok((await toasts()).some((x) => /Tries per task is a whole number from 1 to 50 \(you typed 51\)/.test(x)));
    // a key in place of the variable's name is refused before anything is sent
    await setN('#wsBenchN', '2');
    await page.fill('#wsBenchKey', 'sk-live 1234');
    const n = await runBench();
    assert.equal(await page.evaluate(() => !!S.ws.running.bench), false);
    await page.waitForTimeout(300);
    assert.equal(posts(/^\/godot\/bench$/).length, n);
    assert.ok((await toasts()).some((x) => /NAME of an environment variable/.test(x)));
    assert.deepEqual(JSON.parse(await page.evaluate(() => localStorage.getItem('periscope.ws.bench'))).keyEnv, 'SPARK_API_KEY', 'the variable’s name is remembered, as sent');
  });

  test('a Vision route the engine refuses brings up the box in the benchmark and the judge, for one run each', async (t) => {
    if (!(await workshop(t))) return;
    const vision = 'http://127.0.0.1:8337/v1';
    await benchForm({ url: vision, model: 'qwen4-35b', packs: ['my-godot-book'] });
    // before the run: the screen takes Vision's server for local, and says the route decides
    assert.equal(await page.$('#wsBenchAllow'), null);
    assert.ok((await text('#wsBenchPriv .ws-priv.vision')).includes('Vision’s local API server'), await text('#wsBenchPriv'));
    await runBench();
    await page.waitForFunction(() => !S.ws.running.bench && S.ws.bench.err);
    assert.match(await text('#ws-bench .ws-result.failed'), /outside your machines/);
    // the engine said no (Vision didn't vouch for the route): the box comes up for the host it named
    await page.waitForSelector('#wsBenchAllow');
    assert.ok((await text('#wsBenchPriv')).includes('127.0.0.1'));
    assert.equal(lastBody(/^\/godot\/bench$/).allow_hosted, undefined);
    const n = await runBench();
    assert.equal(await page.evaluate(() => !!S.ws.running.bench), false);
    await page.waitForTimeout(300);
    assert.equal(posts(/^\/godot\/bench$/).length, n, 'not sent again without the tick');
    await page.check('#wsBenchAllow');
    await runBench();
    await page.waitForFunction(() => !S.ws.running.bench && S.ws.bench.report);
    assert.equal(lastBody(/^\/godot\/bench$/).allow_hosted, true);
    assert.equal(await page.$('#wsBenchAllow:checked'), null, 'the agreement was for one run');
    // another server: the old refusal and tick don't carry over
    await page.fill('#wsBenchUrl', 'http://127.0.0.1:8080/v1');
    assert.equal(await page.$('#wsBenchAllow'), null);

    // the judge, the same way
    await qwen4('judge');
    await page.fill('#wsJudgeUrl', vision);
    await page.fill('#wsJudgeModel', 'qwen4-35b');
    assert.ok((await text('#wsJudgePriv .ws-priv.vision')).includes('Vision’s local API server'));
    const b1 = await runJudge();
    assert.equal(b1.allow_hosted, undefined);
    assert.match(await page.evaluate(() => S.ws.lora.judge.result.error), /outside your machines/);
    await page.waitForSelector('#wsJudgeAllow');
    await runJudge({ refused: true });   // not sent again without the tick
    await page.check('#wsJudgeAllow');
    const b2 = await runJudge();
    assert.equal(b2.allow_hosted, true);
    assert.ok(await page.evaluate(() => S.ws.lora.judge.result.verdict));
    assert.equal(await page.$('#wsJudgeAllow:checked'), null, 'the agreement was for one run');
  });

  test('the judge sends the API key variables and only a recipe chosen in its own tab', async (t) => {
    if (!(await workshop(t))) return;
    await page.check('[data-wspack="godot-4-8-official-docs"]');
    await qwen4('recipe');
    const made = await makeRecipe();
    assert.equal(await page.evaluate(() => S.ws.lora.recipe), made.slug, 'the Recipe and Cloud tabs pick up the new recipe');
    await judge('toggle');
    // none by default, with the matching recipe offered, not used
    assert.equal(await page.$eval('#wsJudgeRecipe', (e) => e.value), '');
    assert.ok((await text('#wsJudgeRecipeNote')).includes('was made from the ticked packs'));
    assert.ok((await page.$eval(`#wsJudgeRecipe option[value="${made.slug}"]`, (e) => e.textContent)).includes('made from the ticked packs'));
    await page.fill('#wsJudgeUrl', 'http://spark.local:8080/v1');
    await page.fill('#wsJudgeModel', 'qwen4-35b-a3b');
    await page.fill('#wsJudgeKey', 'SPARK_API_KEY');
    let b = await runJudge();
    assert.equal(b.api_key_env, 'SPARK_API_KEY');
    assert.equal(b.toggle_lora, true);
    assert.equal(b.recipe_dir, undefined, 'no recipe unless chosen here');
    assert.equal(b.adapter_api_key_env, undefined);
    assert.equal(b.n, 3);
    // a key typed in place of a name: refused, nothing sent
    await page.fill('#wsJudgeKey', 'sk-abc 123');
    await runJudge({ refused: true });
    assert.ok((await toasts()).some((x) => /NAME of an environment variable/.test(x)));
    // two servers: the adapter's own variable, and a recipe chosen in the list
    await page.fill('#wsJudgeKey', 'SPARK_API_KEY');
    await judge('two');
    await page.fill('#wsJudgeAUrl', 'http://spark.local:8081/v1');
    await page.fill('#wsJudgeAModel', 'qwen4-godot');
    await page.fill('#wsJudgeAKey', 'ADAPTER_KEY');
    await page.selectOption('#wsJudgeRecipe', made.slug);
    assert.ok((await text('#wsJudgeRecipeNote')).includes('held-out questions'));
    b = await runJudge();
    assert.equal(b.api_key_env, 'SPARK_API_KEY');
    assert.equal(b.adapter_api_key_env, 'ADAPTER_KEY');
    assert.equal(b.recipe_dir, made.path);
    // tries per Godot task: 1 to 50 like the engine; out of range is refused, not clamped
    await setN('#wsJudgeN', '60');
    assert.match(await text('#wsJudgeCount'), /Tries per Godot task is a whole number from 1 to 50/);
    await runJudge({ refused: true });
    await setN('#wsJudgeN', '40');
    await page.selectOption('#wsJudgeRecipe', '');
    b = await runJudge();
    assert.equal(b.n, 40);
    assert.equal(b.recipe_dir, undefined, 'back to none');
    const saved = JSON.parse(await page.evaluate(() => localStorage.getItem('periscope.ws.judge')));
    assert.equal(saved.keyEnv, 'SPARK_API_KEY'); assert.equal(saved.akeyEnv, 'ADAPTER_KEY');
  });

  test('Qwen4’s LoRA text says where each route trains: the GGUF route on the Spark, 16-bit on rented GPUs', async (t) => {
    if (!(await workshop(t))) return;
    await page.check('[data-wspack="godot-4-8-official-docs"]');
    await qwen4();
    const badges = await page.$$eval('#ws-plan .ws-ppack .badge', (bs) => bs.map((b) => b.textContent));
    assert.ok(badges.length && badges.every((b) => b === 'looked up while it answers'), `the plan's own method, not "?": ${badges}`);
    const offer = await text('#ws-model .ws-offer');
    assert.ok(offer.includes('with Unsloth on the GGUF you serve') && offer.includes('~130 GB'), `the engine’s train_where: ${offer}`);
    assert.ok(!/16-bit Hugging Face checkpoint/.test(offer), offer);
    await page.click('#ws-model [data-ws="loraTab"][data-tab="recipe"]');
    await page.waitForSelector('#wsLoraRoute');
    assert.ok((await text('#ws-lora .ws-lwhere')).includes('Training runs on your DGX Spark with Unsloth on the GGUF you serve'));
    assert.equal(await page.$eval('#wsLoraGguf', (e) => e.value), '/m/Qwen4-35B-A3B-UD-Q4_K_XL.gguf');
    let route = await text('#ws-lora .ws-lroute');
    assert.ok(route.includes('gguf') && route.includes('your DGX Spark') && route.includes('because you give the GGUF you serve'), route);
    const opts = await page.$$eval('#wsLoraRoute option', (os) => os.map((o) => o.textContent));
    assert.ok(!opts.some((o) => /default/.test(o)), opts.join(' | '));
    assert.ok(opts.find((o) => o.startsWith('lora16')).includes('rented H200'), opts.join(' | '));
    await page.selectOption('#wsLoraRoute', 'lora16');
    route = await text('#ws-lora .ws-lroute');
    assert.ok(route.includes('rented GPUs') && route.includes('130 GB') && !route.includes('Trains on your DGX Spark'), route);
    // a made recipe is described by its own route, with the engine's reason
    let rec = await makeRecipe('auto');
    assert.equal(rec.route, 'gguf');
    let where = await text('#ws-lora .ws-result .ws-lwhere');
    assert.ok(where.includes('Trains on your DGX Spark') && where.includes('Unsloth') && where.includes('more than one DGX Spark'), where);
    rec = await makeRecipe('lora16');
    assert.equal(rec.route, 'lora16');
    where = await text('#ws-lora .ws-result .ws-lwhere');
    assert.ok(where.includes('Trains on rented GPUs') && where.includes('H200') && !where.includes('Trains on your DGX Spark'), where);
    // the technical wording too
    await page.click('#plainToggle button[data-p="0"]');
    await page.waitForSelector('#ws-model .ws-offer');
    const tech = await text('#ws-model .ws-offer');
    assert.ok(tech.includes('gguf on the Spark') && !tech.includes('Spark: lora16'), tech);
  });

  test('GLM-5.3-Flash’s size is its own, never the open file’s', async (t) => {
    if (!(await workshop(t))) return;
    await qwen4('recipe');
    await page.selectOption('#wsLoraModel', 'glm');
    let where = await text('#ws-lora .ws-lwhere');
    assert.ok(where.includes('about 352 GB at 8-bit') && !where.includes('62 GB'), where);
    assert.equal(await page.$eval('#wsLoraGguf', (e) => e.value), '', 'a Qwen4 file is no base for a GLM recipe');
    // GLM-5.3-Flash itself: the engine's words
    await page.selectOption('#wsModelSel', '/m/GLM-5.3-Flash-Q8_0.gguf');
    await page.waitForFunction(() => S.ws.plan && /GLM/.test(S.ws.plan.model.name) && !S.ws.planBusy);
    assert.ok((await text('#ws-model .ws-offer')).includes('~640 GB'));
    // a smaller glm5-next model isn't GLM-5.3-Flash: its own wording, no flagship figure
    engine.state.models.push({ name: 'GLM-mini-30B', source: 'file', where: 'Files', path: '/m/GLM-mini-30B.gguf', arch: 'glm5-next', params: 30e9, parameter_size: '30B', supported: false, loaded: false });
    await page.click('[data-ws="refresh"]');
    await page.waitForFunction(() => S.ws.loaded && S.ws.models.some((m) => m.name === 'GLM-mini-30B'));
    await page.selectOption('#wsModelSel', '/m/GLM-mini-30B.gguf');
    await page.waitForFunction(() => S.ws.plan && S.ws.plan.model.name === 'GLM-mini-30B' && !S.ws.planBusy);
    const offer = await text('#ws-model .ws-offer');
    assert.ok(offer.includes('this GLM model') && offer.includes('60 GB of bf16 weights') && !offer.includes('352 GB'), offer);
  });

  test('cloud training: nothing uploads until both boxes are ticked for the plan on screen, one agreement per submission', async (t) => {
    if (!(await workshop(t))) return;
    engine.state.creds = { 'hf-jobs': { HF_TOKEN: true } };
    await page.check('[data-wspack="my-godot-book"]');
    await qwen4('recipe');
    const rec = await makeRecipe();
    assert.deepEqual(rec.personal_copies, ['my-godot-book']);
    await page.click('#ws-lora [data-ws="loraTab"][data-tab="cloud"]');
    await page.waitForSelector('[data-wsprov="hf-jobs"]');
    await page.check('[data-wsprov="hf-jobs"]');
    await page.fill('#wsOptFlavor', 'h200x2'); await page.press('#wsOptFlavor', 'Tab');
    await page.fill('#wsOptBase', 'Qwen/Qwen4-35B-A3B'); await page.press('#wsOptBase', 'Tab');
    await page.click('[data-ws="cloudPlan"]');
    await page.waitForSelector('#ws-lora .ws-consent');
    assert.deepEqual(engine.posts(/^\/lora\/cloud\/plan$/).at(-1).body.options, { flavor: 'h200x2', base_model_id: 'Qwen/Qwen4-35B-A3B' },
      'Hugging Face Jobs takes the base model’s Hub id from the form (its plan asks for one when the recipe has a folder)');
    const off = () => page.$eval('#wsSubmit', (b) => b.disabled);
    assert.equal(await off(), true, 'nothing ticked');
    assert.ok((await text('.ws-quote')).includes('including text from 1 book you own'), 'the engine’s sentence, as it is');
    assert.ok(await page.$('#wsOkBooks'), 'book text needs a second box');
    await page.check('#wsOkUploads');
    assert.equal(await off(), true, 'the upload box alone is not enough for book text');
    // a setting changed after the plan: stale, everything off
    await page.fill('#wsOptFlavor', 'h100'); await page.press('#wsOptFlavor', 'Tab');
    assert.ok(await shows('#ws-lora .ws-consent', 'Plan again'));
    assert.equal(await off(), true, 'a stale plan');
    assert.equal(await page.$eval('#wsOkUploads', (e) => e.disabled), true);
    assert.equal(posts(/^\/lora\/cloud\/submit$/).length, 0);
    // a fresh plan starts unticked
    await page.click('[data-ws="cloudPlan"]');
    await page.waitForSelector('#ws-lora .ws-consent #wsOkUploads:not(:checked):not([disabled])');
    await page.check('#wsOkUploads'); await page.check('#wsOkBooks');
    assert.equal(await off(), false);
    await page.click('#wsSubmit');
    await page.waitForFunction(() => S.ws.lora.job && !S.ws.lora.plan);
    const sub = posts(/^\/lora\/cloud\/submit$/);
    assert.equal(sub.length, 1);
    const c = sub[0].body.consent, planned = engine.posts(/^\/lora\/cloud\/plan$/).at(-1).body;
    assert.equal(c.provider, 'hf-jobs'); assert.equal(c.uploads_ok, true); assert.equal(c.private_data_ok, true);
    assert.deepEqual(sub[0].body.options, planned.options);
    assert.equal(sub[0].body.recipe, rec.path);
    assert.deepEqual(await page.evaluate(() => [S.ws.lora.okUploads, S.ws.lora.okBooks]), [false, false], 'one agreement, one submission');
    assert.ok((await toasts()).some((x) => /Training started at Hugging Face Jobs/.test(x)));
    // forget with "also the adapter repository" left unticked: the switch is sent as false (keep it), not left out
    await page.waitForSelector('[data-ws="jobForget"]:not([disabled])');
    const asked = [];
    await page.exposeFunction('__confirmed', (m) => asked.push(m));
    await page.evaluate(() => { window.confirm = (m) => { window.__confirmed(m); return true; }; });
    await page.click('[data-ws="jobForget"]');
    await page.waitForFunction(() => Object.keys(S.ws.lora.forgot).length === 1);
    const fg = posts(/^\/lora\/cloud\/jobs\/[^/]+\/forget$/);
    assert.equal(fg.length, 1);
    assert.deepEqual(fg[0].body, { delete_adapter: false }, 'an unticked box is sent as false');
    assert.ok(asked[0].includes('Kept there, as you left those boxes unticked: the adapter repository'), asked[0]);
  });

  test('the credentials dialog: a masked field, sent once, then gone from the page and the screen', async (t) => {
    if (!(await workshop(t))) return;
    await qwen4('cloud');
    await page.waitForSelector('[data-ws="cloudLogin"][data-prov="hf-jobs"]');
    await page.click('[data-ws="cloudLogin"][data-prov="hf-jobs"]');
    const field = '#wsModal input[data-key="HF_TOKEN"]';
    await page.waitForSelector(field);
    assert.equal(await page.$eval(field, (e) => e.type), 'password');
    assert.equal(await page.$eval(field, (e) => e.autocomplete), 'off');
    const secret = 'hf_TEST_ONLY_not_a_real_token';
    await page.fill(field, secret);
    await page.click('#wsModal [data-login="save"]');
    await page.waitForFunction(() => !document.getElementById('wsModal') && S.ws.lora.providers.find((p) => p.name === 'hf-jobs').configured);
    const logins = posts(/^\/lora\/cloud\/login$/);
    assert.equal(logins.length, 1);
    assert.deepEqual(logins[0].body, { provider: 'hf-jobs', values: { HF_TOKEN: secret } });
    assert.ok(!(await page.content()).includes(secret), 'not left in the page');
    assert.ok(!(await page.evaluate(() => JSON.stringify(S.ws, (k, v) => (v instanceof Set ? [...v] : v)))).includes(secret), 'not kept in the screen’s state');
    assert.ok(!(await page.evaluate(() => JSON.stringify(localStorage))).includes(secret), 'not saved in the window');
    assert.ok((await text('#ws-lora')).includes('key saved'));
    assert.ok((await toasts()).some((x) => /Saved HF_TOKEN for Hugging Face Jobs/.test(x)));
  });

  test('wsReaderPrivacy matches the engine’s reader_privacy and is_local_url', async (t) => {
    const py = process.env.PERISCOPE_PY || 'python3';
    const cases = [
      ['http://127.0.0.1:11434/v1', 'gemma3'], ['http://localhost:8000/v1', ''], ['http://LOCALHOST:8000/v1', ''], ['http://localhost./v1', ''],
      ['http://foo.localhost:8000/v1', ''], ['http://0.0.0.0:11434/v1', ''], ['http://[::]/v1', ''], ['http://[::1]:8000/v1', ''],
      ['http://[2606:4700:4700::1111]:8000/v1', 'llama3'], ['http://[fe80::1%25eth0]:8000/v1', ''], ['http://[fd12:3456::1]:8000/v1', ''],
      ['http://[::ffff:192.168.1.5]:8000/v1', ''], ['http://[::ffff:8.8.8.8]/v1', ''], ['http://[64:ff9b::1]/v1', ''], ['http://[2001:db8::1]/v1', ''],
      ['http://[2001:20::1]/v1', ''], ['http://[2001:2::1]/v1', ''], ['http://[1:2:3:4:5:6:7:8]/v1', ''], ['http://[1::2::3]/v1', ''],
      ['http://127.example.com/v1', ''], ['http://10.x.example.com/v1', ''], ['http://10.0.0.5:8000/v1', ''], ['http://172.16.0.1/v1', ''],
      ['http://172.32.0.1/v1', ''], ['http://192.168.1.20:8000/v1', ''], ['http://100.64.0.1/v1', ''], ['http://100.128.0.1/v1', ''],
      ['http://169.254.1.1/v1', ''], ['http://192.0.0.9/v1', ''], ['http://255.255.255.255/v1', ''], ['http://127.1/v1', ''], ['http://010.0.0.1/v1', ''],
      ['http://spark:8000/v1', 'qwen4-35b'], ['http://spark.tail1234.ts.net:8000/v1', ''], ['http://spark.local:8000/v1', ''], ['http://nas.home.arpa/v1', ''],
      ['http://box.lan/v1', ''], ['http://x.internal/v1', ''], ['http://x.localdomain/v1', ''], ['https://api.example-llm.com/v1', ''],
      ['https://api.openai.com/v1', 'gpt-5'], ['http://127.0.0.1:4000/v1', 'gpt-5'], ['http://127.0.0.1:4000/v1', 'gpt-oss-120b'],
      ['http://127.0.0.1:11434/v1', 'kimi-k2'], ['http://127.0.0.1:8337/v1', 'qwen4-35b'], ['http://127.0.0.1:8337/v1', 'claude-sonnet-4'],
      ['http://127.0.0.1:8337/v1', ''], ['http://spark.tail1234.ts.net:8337/v1', 'qwen4-35b'], ['http://spark:8000/v1', 'o3'], ['http://spark:8000/v1', 'o3-mini'],
      ['http://spark:8000/v1', 'library/claude-x'], ['http://spark:8000/v1', 'my-claude-tune'], ['http://spark:8000/v1', 'oss-20b'],
      ['127.0.0.1:8000', ''], ['localhost:11434/v1', ''], ['api.example.com/v1', ''], ['', ''], ['http://[localhost]/v1', ''], ['http://[127.0.0.1]/v1', ''],
      ['http://user@10.0.0.2:8000/v1', ''], ['http://[x]@example.com/v1', ''], ['http://127.0.0.1:99999/v1', ''], ['http://127.0.0.1:abc/v1', ''],
      ['http://[::1/v1', ''], ['http://a]b/v1', ''], ['http://[v1.fe]/v1', ''], ['spark:8000//v1', ''],
    ];
    let want;
    try {
      const src = 'import json, sys\nsys.path.insert(0, sys.argv[1])\nfrom periscope.packs.books import reader_privacy, is_local_url\n'
        + 'print(json.dumps([{"is_local": is_local_url(u), **{k: v for k, v in reader_privacy({"base_url": u, "model": m}).items() if k in ("local", "host", "warning")}} for u, m in json.load(sys.stdin)]))';
      want = JSON.parse(execFileSync(py, ['-I', '-c', src, ENGINE_DIR], { input: JSON.stringify(cases), encoding: 'utf8', timeout: 60000 }));
    } catch (e) { t.skip(`the engine's Python isn't usable here (${py}: ${String(e.message).split('\n')[0]}); set PERISCOPE_PY`); return; }
    if (!(await open(t))) return;
    const got = await page.evaluate((cases) => cases.map(([u, m]) => { const p = wsReaderPrivacy({ base_url: u, model: m }); return { is_local: wsIsLocalUrl(u), local: p.local, host: p.host, warning: p.warning != null }; }), cases);
    const norm = (x) => ({ is_local: x.is_local, local: x.local, host: x.host, warning: x.warning != null && x.warning !== false });
    const diff = cases.map((c, i) => ({ c, got: norm(got[i]), want: norm(want[i]) }))
      .filter((x) => JSON.stringify(x.got) !== JSON.stringify(x.want));
    assert.deepEqual(diff, [], JSON.stringify(diff, null, 1));
  });
});

/* ------------------------------------------------------------------ the native pickers (main.js, preload.js) */
// Both files are loaded under Node with a stand-in 'electron' module: no window opens and no engine starts.
function withElectron(fake, fn) {
  const load = Module._load;
  Module._load = function (req, ...rest) { return req === 'electron' ? fake : load.call(this, req, ...rest); };
  try { return fn(); } finally { Module._load = load; }
}

describe('native pickers', () => {
  test('main.js answers pick-books with the chosen EPUB/PDF/photo paths, or null when cancelled', async () => {
    const handlers = {}, dialogs = [];
    let answer = { canceled: false, filePaths: ['/home/me/books/a.epub', '/home/me/scans/p1.jpg'] };
    const fake = {
      app: { whenReady: () => new Promise(() => {}), on() {}, quit() {}, isPackaged: false, getPath: () => '/tmp' },
      BrowserWindow: function () {}, shell: { showItemInFolder() {} },
      ipcMain: { handle: (name, fn) => { handlers[name] = fn; } },
      dialog: { showOpenDialog: async (_win, opts) => { dialogs.push(opts); return answer; } },
    };
    const file = require.resolve('../main.js');
    delete require.cache[file];
    const exitListeners = process.listeners('exit');
    withElectron(fake, () => require(file));
    for (const l of process.listeners('exit')) if (!exitListeners.includes(l)) process.removeListener('exit', l);
    assert.equal(typeof handlers['pick-books'], 'function');
    assert.equal(typeof handlers['pick-model-file'], 'function', 'pickModelFile still exists');
    assert.deepEqual(await handlers['pick-books']({}), ['/home/me/books/a.epub', '/home/me/scans/p1.jpg']);
    const o = dialogs[0];
    assert.ok(o.properties.includes('openFile') && o.properties.includes('multiSelections'));
    const exts = new Set(o.filters.flatMap((f) => f.extensions));
    for (const x of ['epub', 'pdf', 'jpg', 'jpeg', 'png']) assert.ok(exts.has(x), x);
    answer = { canceled: true, filePaths: [] };
    assert.equal(await handlers['pick-books']({}), null);
  });

  test('preload.js exposes pickBooks() over the pick-books channel', async () => {
    let api = null; const calls = [];
    const fake = {
      contextBridge: { exposeInMainWorld: (name, obj) => { if (name === 'periscope') api = obj; } },
      ipcRenderer: { invoke: async (ch, ...a) => { calls.push([ch, ...a]); return ['/x/book.pdf']; }, on() {} },
    };
    const had = Object.getOwnPropertyDescriptor(globalThis, 'location');
    Object.defineProperty(globalThis, 'location', { value: { search: '?port=9001&platform=linux' }, configurable: true });
    try {
      const file = require.resolve('../preload.js');
      delete require.cache[file];
      withElectron(fake, () => require(file));
    } finally { if (had) Object.defineProperty(globalThis, 'location', had); else delete globalThis.location; }
    assert.equal(api.port, 9001);
    assert.deepEqual(await api.pickBooks(), ['/x/book.pdf']);
    assert.deepEqual(calls, [['pick-books']]);
    assert.equal(typeof api.pickModelFile, 'function');
  });
});
