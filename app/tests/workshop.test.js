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
    assert.ok((await text('.ws-form .ws-priv')).includes('a Vision route. Periscope asks Vision first: if Vision says this route is hosted, or can’t say, the import stops and asks you here.'));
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

  test('the pack’s own helper (its teacher) is the reader that counts', async (t) => {
    engine.state.packs[1].meta.teacher = { base_url: 'https://hosted.example.com/v1', model: 'big' };
    if (!(await workshop(t))) return;
    await bookForm();
    assert.equal(await page.$eval('#wsBookTarget', (e) => e.value), 'my-godot-book');
    assert.ok(await hasBox());
    const note = await text('.ws-form .ws-priv.hosted');
    assert.ok(note.includes('hosted.example.com') && note.includes('this pack’s helper'), note);
    await page.selectOption('#wsBookTarget', '__new');
    assert.equal(await hasBox(), false, 'a new pack is read by your (local) helper');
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
    assert.equal((await page.$$('#rail button')).length, 11);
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
    const badgeTexts = () => page.$$eval('#ws-plan .ws-ppack .badge', (bs) => bs.map((b) => b.textContent));
    let badges = await badgeTexts();   // Periscope trains Qwen4 itself, so that is the plan until another way is picked
    assert.ok(badges.length && badges.every((b) => b === 'trained here, into a small adapter'), `the plan's own method, not "?": ${badges}`);
    await page.check('#ws-model input[name="wsWay"][value="retrieval"]');
    await page.waitForFunction(() => S.ws.plan && S.ws.plan.method === 'retrieval' && !S.ws.planBusy);
    badges = await badgeTexts();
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

  /* ---- the Helpers panel: which helper ("teacher") and reader Periscope uses, and the forms that change them */
  const VISION = 'http://127.0.0.1:8337/v1';
  const hpLine = () => text('#ws-helpers .ws-hp-line');
  const hpCard = (i) => page.$$eval('#ws-helpers .ws-hp-card', (cs, n) => cs[n].textContent.replace(/\s+/g, ' ').trim(), i);
  async function hpRefresh(check) { await page.click('[data-ws="refresh"]'); await page.waitForFunction(check); }
  async function hpForm(role) {
    if (!(await page.$('#ws-helpers .ws-hp-cards'))) await page.click('[data-ws="hpToggle"]');
    await page.click(`#ws-helpers [data-ws="hpForm"][data-for="${role}"]`);
    await page.waitForSelector(`.ws-hp-form[data-role="${role}"]`);
  }
  // the form's listing for the URL it points at (wsHpList), once nothing is on its way for that URL
  const hpListed = () => page.waitForFunction(() => S.ws.hp.form && wsHpList(S.ws.hp.form) && !wsHpListing(S.ws.hp.form));
  const hpL = (fn) => page.waitForFunction(fn);
  async function hpSave(re) {
    const n = posts(re).length;
    await page.click('[data-ws="hpSave"]');
    assert.ok(await until(() => posts(re).length > n), 'nothing was saved');
    await page.waitForFunction(() => !S.ws.hp.form && !document.querySelector('.ws-hp-form') && S.ws.loaded);
    assert.equal(posts(re).length, n + 1);
    return lastBody(re);
  }
  // every request body the engine got that holds `s`
  const sentWith = (s) => engine.state.log.filter((x) => JSON.stringify(x.body).includes(s));

  test('the Helpers panel says which helper and reader Periscope uses, and where each runs', async (t) => {
    if (!(await workshop(t))) return;
    assert.equal(await hpLine(), 'Helper: gemma3:27b · on this computer Reader: uses the helper Change');
    assert.equal(await page.$('#ws-helpers .ws-hp-pack'), null, 'no pack ticked: no pack line');
    Object.assign(engine.state, { teacher: { base_url: VISION, model: '' }, reader: { base_url: 'http://127.0.0.1:11434/v1', model: 'qwen2.5vl:7b' } });
    await hpRefresh(() => S.ws.loaded && S.ws.helpers.reader.saved);
    assert.equal(await hpLine(), 'Helper: Vision’s main model · a Vision route Reader: qwen2.5vl:7b · on this computer Change');
    // a cloud route set up in Vision, and a reader on another machine of yours
    Object.assign(engine.state, { teacher: { base_url: VISION, model: 'kimi-for-coding' }, reader: { base_url: 'http://spark.local:8000/v1', model: 'qwen4-35b-a3b' } });
    await hpRefresh(() => S.ws.loaded && S.ws.helpers.teacher.model === 'kimi-for-coding');
    assert.equal(await hpLine(), 'Helper: kimi-for-coding · hosted, through Vision Reader: qwen4-35b-a3b · on your own network Change');
    await page.click('[data-ws="hpToggle"]');
    assert.equal(await text('[data-ws="hpToggle"]'), 'Done');
    const helper = await hpCard(0), reader = await hpCard(1);
    assert.ok(helper.includes('Proposes facts from PDFs and books (from books only when it runs on your machines), writes test questions, explains plans, and judges answers Godot can’t check.'), helper);
    assert.ok(helper.includes('A hosted model (kimi-for-coding) through Vision: packs made from your books won’t send it pages or questions unless you allow it.'), helper);
    assert.ok(reader.includes('Runs on your own network (spark.local:8000).') && reader.includes('Strands screen'), reader);
    assert.ok(reader.includes('Reads book pages (EPUB, PDF, photos of pages), so it must be a model that can see images. The helper proposes the book’s facts when it runs on your machines; otherwise the reader does.'), 'the reader reads; a local helper proposes the facts');
    // Vision's main model: the route decides, and Vision is asked before book pages go there
    engine.state.teacher = { base_url: VISION, model: '' };
    await hpRefresh(() => S.ws.loaded && S.ws.helpers.teacher.model === '');
    assert.ok((await hpCard(0)).includes('A Vision route: book pages go there only if Vision says the route is private.'));
    // a hosted reader: the Strands screen doesn't ask before sending it PDF pages, so the card says so
    engine.state.reader = { base_url: 'https://api.example.com/v1', model: 'some-vision-model' };
    await hpRefresh(() => S.ws.loaded && S.ws.helpers.reader.base_url === 'https://api.example.com/v1');
    assert.ok((await hpCard(1)).includes('The Strands screen sends its PDF pages to this reader without asking first.'), await hpCard(1));
  });

  test('picking a Vision route saves it as the helper: POST /teacher {base_url: Vision’s server, model}', async (t) => {
    if (!(await workshop(t))) return;
    await hpForm('teacher');
    assert.equal(await page.$eval('input[name="wsHpSrc"]:checked', (e) => e.value), 'other', 'the helper is on another server: the form starts there');
    await page.check('input[name="wsHpSrc"][value="vision"]');
    await hpListed();
    assert.deepEqual(await page.$$eval('#wsHpRoute option', (os) => os.map((o) => [o.value, o.textContent])),
      [['', 'Vision’s main model (qwen4-35b-a3b)'], ['kimi-for-coding', 'kimi-for-coding (Kimi for Coding) · hosted'], ['qwen4-35b-a3b', 'qwen4-35b-a3b · private'],
        ['claude-sonnet-4-5', 'claude-sonnet-4-5 · hosted'], ['gemma3:27b', 'gemma3:27b · private']], 'Vision’s routes, with what Vision says of each');
    assert.deepEqual(engine.state.listed.at(-1), { base_url: VISION, for: 'teacher', auth: 'none' });
    assert.ok((await text('#wsHpListOut')).includes('Vision answers: 4 routes'));
    assert.equal(posts(/^\/teacher$/).length, 0, 'listing saves nothing');
    await page.selectOption('#wsHpRoute', 'kimi-for-coding');
    assert.ok((await text('#wsHpPriv')).includes('A hosted model (kimi-for-coding) through Vision: packs made from your books won’t send it pages or questions unless you allow it.'));
    assert.deepEqual(await hpSave(/^\/teacher$/), { base_url: VISION, model: 'kimi-for-coding' });
    assert.ok(await shows('#ws-helpers .ws-hp-line', 'Helper: kimi-for-coding · hosted, through Vision'));
    assert.equal(await page.evaluate(() => S.ws.teacher.model), 'kimi-for-coding', '“Explain” and the writer use the new helper');
    assert.ok((await toasts()).includes('The helper is now kimi-for-coding through Vision'));
    // opened again, the form starts on that route; Vision's main model is the first choice
    await hpForm('teacher');
    await hpListed();
    assert.equal(await page.$eval('#wsHpRoute', (e) => e.value), 'kimi-for-coding');
    await page.selectOption('#wsHpRoute', '');
    assert.deepEqual(await hpSave(/^\/teacher$/), { base_url: VISION, model: '' });
    assert.ok(await shows('#ws-helpers .ws-hp-line', 'Helper: Vision’s main model · a Vision route'));
  });

  test('another server with a key variable: base_url, model and api_key_env are saved, and no key is sent', async (t) => {
    if (!(await workshop(t))) return;
    await hpForm('teacher');
    await page.fill('#wsHpUrl', 'https://api.moonshot.ai/v1');
    await page.click('[data-ws="hpList"]');
    await hpListed();
    assert.equal(await text('#wsHpListOut'), "The server at https://api.moonshot.ai/v1 wants an API key, or didn't accept the one given (HTTP 401). Give the name of the environment variable that holds its key, or type the key.");
    await page.fill('#wsHpKeyEnv', 'MOONSHOT_API_KEY');
    await page.click('[data-ws="hpList"]');
    await hpL(() => (wsHpList(S.ws.hp.form) || {}).models);
    assert.deepEqual(engine.state.listed.at(-1), { base_url: 'https://api.moonshot.ai/v1', for: 'teacher', auth: 'variable' });
    assert.deepEqual(await page.$$eval('#wsHpModels option', (os) => os.map((o) => o.value)), ['kimi-k2.5', 'kimi-k2-thinking'], 'the models are suggested');
    assert.ok((await text('#wsHpListOut')).includes('api.moonshot.ai answers: 2 models'));
    await page.fill('#wsHpModel', 'kimi-k2.5');
    // where it would run, before it is saved: the hosted line, in the screen's words
    assert.equal(await text('#wsHpPriv'), 'If you save this, it runs: Hosted at api.moonshot.ai: packs made from your books won’t send it pages or questions unless you allow it.');
    const body = await hpSave(/^\/teacher$/);
    assert.deepEqual(body, { base_url: 'https://api.moonshot.ai/v1', model: 'kimi-k2.5', api_key_env: 'MOONSHOT_API_KEY' });
    assert.ok(!('api_key' in body), 'a key variable alone sends no key');
    assert.ok(!posts(/^\/helpers\/models$/).some((x) => 'api_key' in x.body), 'nor does listing');
    assert.ok(await shows('#ws-helpers .ws-hp-line', 'Helper: kimi-k2.5 · hosted at api.moonshot.ai'));
    const card = await hpCard(0);
    assert.ok(card.includes('Hosted at api.moonshot.ai: packs made from your books won’t send it pages or questions unless you allow it.'), card);
    assert.ok(card.includes('Key variable MOONSHOT_API_KEY. Sent only to api.moonshot.ai.'), card);
    // a key pasted in the variable box is refused, never sent
    await hpForm('teacher');
    const n = engine.state.log.length;
    await page.fill('#wsHpKeyEnv', 'sk-live-abc123');
    await page.click('[data-ws="hpSave"]');
    await page.waitForTimeout(200);
    assert.equal(engine.state.log.length, n, 'nothing was sent');
    assert.ok((await toasts()).some((x) => x.startsWith('The API key variable is the NAME of an environment variable')), JSON.stringify(await toasts()));
  });

  test('a typed key is sent once, with Save; afterwards only the engine’s masked copy is on screen', async (t) => {
    if (!(await workshop(t))) return;
    const secret = 'sk-TEST_ONLY_moonshot_9f3e';
    await hpForm('teacher');
    assert.equal(await page.$eval('#wsHpKey', (e) => e.type), 'password');
    assert.equal(await page.$eval('#wsHpKey', (e) => e.autocomplete), 'off');
    assert.ok((await text('.ws-hp-form')).includes('A key typed here is saved in Periscope’s settings on this computer'));
    await page.fill('#wsHpUrl', 'https://api.moonshot.ai/v1');
    await page.fill('#wsHpModel', 'kimi-k2.5');
    await page.fill('#wsHpKey', secret);
    // a redraw of the form (Vision and back) keeps what was typed, without writing it into the page or the state
    await page.check('input[name="wsHpSrc"][value="vision"]');
    await hpListed();
    await page.check('input[name="wsHpSrc"][value="other"]');
    assert.equal(await page.$eval('#wsHpKey', (e) => e.value), secret);
    assert.ok(!(await page.content()).includes(secret), 'not in the page’s HTML');
    assert.ok(!(await page.evaluate(() => JSON.stringify(S.ws, (k, v) => (v instanceof Set ? [...v] : v)))).includes(secret), 'not in the screen’s state');
    const body = await hpSave(/^\/teacher$/);
    assert.deepEqual(body, { base_url: 'https://api.moonshot.ai/v1', model: 'kimi-k2.5', api_key_env: '', api_key: secret });
    assert.deepEqual(sentWith(secret).map((x) => x.path), ['/teacher'], 'sent once, with Save');
    assert.equal(engine.state.teacher.api_key, secret);
    await page.waitForFunction(() => S.ws.helpers.teacher.api_key);
    assert.ok((await hpCard(0)).includes('Key ••••••••9f3e, saved in Periscope’s settings on this computer'));
    assert.ok(!(await page.content()).includes(secret), 'gone from the page');
    assert.ok(!(await page.evaluate(() => JSON.stringify(S.ws, (k, v) => (v instanceof Set ? [...v] : v)) + wsHpTyped)).includes(secret), 'gone from the screen');
    assert.ok(!(await page.evaluate(() => JSON.stringify(localStorage))).includes(secret), 'never saved in the window');
    // opened again: the field is empty, the saved key shows masked; another model keeps it (no key sent)
    await hpForm('teacher');
    assert.equal(await page.$eval('#wsHpKey', (e) => e.value), '');
    assert.ok((await page.$eval('#wsHpKey', (e) => e.placeholder)).includes('saved: ••••••••9f3e'));
    await page.fill('#wsHpModel', 'kimi-k2-thinking');
    const again = await hpSave(/^\/teacher$/);
    assert.ok(!('api_key' in again), JSON.stringify(again));
    assert.equal(engine.state.teacher.api_key, secret, 'the saved key is kept');
    assert.equal(sentWith(secret).length, 1);
  });

  test('a listing that fails says so plainly: Vision off, a server that isn’t there, a bad URL', async (t) => {
    engine.state.visionUp = false;
    if (!(await workshop(t))) return;
    await hpForm('teacher');
    await page.check('input[name="wsHpSrc"][value="vision"]');
    await hpListed();
    // the engine's own sentence (jobs.list_models); a bare reason is put in one by the screen
    assert.equal(await text('#wsHpListOut'), "Vision isn't answering at 127.0.0.1:8337 (connection refused). Is it running, with the Local API server on (Vision ▸ Settings ▸ General ▸ Local API server)?");
    assert.equal(await page.evaluate(() => wsHpUnreachable('http://127.0.0.1:8337/v1', 'connection refused')), 'Vision isn’t answering at 127.0.0.1:8337: is it running with the Local API server on? (connection refused)');
    assert.equal(await page.evaluate(() => wsHpUnreachable('http://spark.local:8000/v1', 'timed out')), 'Nothing answered at spark.local:8000 (timed out). Is the server running, and is the URL right (it usually ends in /v1)?');
    assert.deepEqual(await page.$$eval('#wsHpRoute option', (os) => os.map((o) => o.textContent)), ['Vision’s main model'], 'Vision’s main model can still be chosen');
    engine.state.visionUp = true;
    await page.click('[data-ws="hpList"]');
    await hpL(() => (wsHpList(S.ws.hp.form) || {}).reachable);
    assert.ok((await text('#wsHpListOut')).includes('Vision answers: 4 routes'));
    await page.check('input[name="wsHpSrc"][value="other"]');
    await page.fill('#wsHpUrl', 'http://nowhere.local:9999/v1');
    await page.click('[data-ws="hpList"]');
    await hpL(() => String((wsHpList(S.ws.hp.form) || {}).base_url || '').includes('nowhere'));
    assert.equal(await text('#wsHpListOut'), "Nothing is answering at http://nowhere.local:9999/v1 (connection refused). Is the server running, and is the address right? It usually ends in /v1.");
    const [bb, ob, rb] = await Promise.all(['[data-ws="hpList"]', '#wsHpListOut', '.ws-hp-listrow'].map((sel) => page.$eval(sel, (e) => e.getBoundingClientRect().toJSON())));
    assert.ok(ob.top >= bb.bottom - 1 && ob.width >= rb.width - 1, `the error has a row of its own, under the button (${JSON.stringify([bb, ob, rb])})`);
    await page.fill('#wsHpUrl', 'ftp://files.local/v1');
    assert.equal(await text('#wsHpListOut'), '', 'a listing for another URL is not shown');
    await page.click('[data-ws="hpList"]');
    await hpL(() => (wsHpList(S.ws.hp.form) || {}).err);
    assert.equal(await text('#wsHpListOut'), "The server's address must start with http:// or https://", 'the engine’s words, which never quote what was typed');
    assert.equal(posts(/^\/teacher$/).length, 0);
  });

  test('the reader: saved with POST /reader, and “Use the helper to read pages” clears it', async (t) => {
    if (!(await workshop(t))) return;
    await page.click('[data-ws="hpToggle"]');
    const before = await hpCard(1);
    assert.ok(before.includes('Not set: books use the helper to read pages and propose their facts, and the Strands screen reads only the text in a PDF (no page images, no questions) until you set one.'), before);
    assert.equal(await page.$('[data-ws="hpUseHelper"]'), null, 'nothing to clear yet');
    await hpForm('reader');
    assert.equal(await page.$eval('#wsHpUrl', (e) => e.value), 'http://127.0.0.1:11434/v1');
    await page.click('[data-ws="hpList"]');
    await hpListed();
    assert.deepEqual(engine.state.listed.at(-1), { base_url: 'http://127.0.0.1:11434/v1', for: 'reader', auth: 'none' });
    await page.fill('#wsHpModel', 'qwen2.5vl:7b');
    assert.deepEqual(await hpSave(/^\/reader$/), { base_url: 'http://127.0.0.1:11434/v1', model: 'qwen2.5vl:7b', api_key_env: '' });
    assert.ok(await shows('#ws-helpers .ws-hp-line', 'Reader: qwen2.5vl:7b · on this computer'));
    assert.equal(posts(/^\/teacher$/).length, 0, 'the helper is left alone');
    assert.ok((await hpCard(1)).includes('Runs on this computer (127.0.0.1:11434).'));
    // a Vision route as the reader
    await hpForm('reader');
    await page.check('input[name="wsHpSrc"][value="vision"]');
    await hpListed();
    await page.selectOption('#wsHpRoute', 'qwen4-35b-a3b');
    assert.deepEqual(await hpSave(/^\/reader$/), { base_url: VISION, model: 'qwen4-35b-a3b' });
    assert.ok(await shows('#ws-helpers .ws-hp-line', 'Reader: qwen4-35b-a3b · a Vision route'));
    // back to the helper
    await page.click('#ws-helpers .ws-hp-card [data-ws="hpUseHelper"]');
    assert.ok(await until(() => posts(/^\/reader$/).length === 3));
    assert.deepEqual(lastBody(/^\/reader$/), { clear: true });
    assert.ok(await shows('#ws-helpers .ws-hp-line', 'Reader: uses the helper'));
    assert.equal(engine.state.reader, null);
  });

  test('only for this pack: POST /packs/{key}/helpers with no key, and “Use Periscope’s for this pack” sends null', async (t) => {
    if (!(await workshop(t))) return;
    await page.check('[data-wspack="my-godot-book"]');
    await hpForm('teacher');
    assert.equal(await text('label:has(#wsHpOnly)'), 'Only for this pack (My Godot book)');
    await page.fill('#wsHpUrl', 'http://spark.local:8000/v1');
    await page.fill('#wsHpModel', 'qwen4-35b-a3b');
    await page.fill('#wsHpKeyEnv', 'SPARK_API_KEY');
    await page.fill('#wsHpKey', 'sk-TEST_ONLY_never_in_a_pack');
    await page.check('#wsHpOnly');
    assert.equal(await page.$('#wsHpKey'), null, 'no key box for a pack: only a key variable');
    assert.ok((await text('.ws-hp-form')).includes('Keys aren’t saved in a pack'));
    assert.equal(await text('[data-ws="hpSave"]'), 'Save for My Godot book');
    const body = await hpSave(/^\/packs\/my-godot-book\/helpers$/);
    assert.deepEqual(body, { teacher: { base_url: 'http://spark.local:8000/v1', model: 'qwen4-35b-a3b', api_key_env: 'SPARK_API_KEY' } });
    assert.ok(!('api_key' in body.teacher));
    assert.deepEqual(sentWith('never_in_a_pack'), [], 'the key typed before ticking the box went nowhere');
    assert.equal(posts(/^\/teacher$/).length, 0, 'Periscope’s helper is left alone');
    assert.deepEqual(engine.state.packs[1].meta.teacher, { base_url: 'http://spark.local:8000/v1', model: 'qwen4-35b-a3b', api_key_env: 'SPARK_API_KEY' });
    assert.ok(await shows('#ws-helpers', 'This pack (My Godot book) uses its own helper: qwen4-35b-a3b at spark.local:8000'));
    assert.ok((await hpLine()).startsWith('Helper: gemma3:27b · on this computer'), 'the Periscope-wide helper is unchanged');
    // its own reader, a Vision route
    await hpForm('reader');
    await page.check('input[name="wsHpSrc"][value="vision"]');
    await hpListed();
    await page.selectOption('#wsHpRoute', 'qwen4-35b-a3b');
    await page.check('#wsHpOnly');
    assert.deepEqual(await hpSave(/^\/packs\/my-godot-book\/helpers$/), { reader: { base_url: VISION, model: 'qwen4-35b-a3b' } });
    assert.ok(await shows('#ws-helpers', 'This pack (My Godot book) uses its own reader: qwen4-35b-a3b through Vision'));
    // back to Periscope's, one at a time
    await page.click('#ws-helpers [data-ws="hpPackClear"][data-for="teacher"]');
    assert.ok(await until(() => posts(/^\/packs\/my-godot-book\/helpers$/).length === 3));
    assert.deepEqual(lastBody(/^\/packs\/my-godot-book\/helpers$/), { teacher: null });
    await page.waitForFunction(() => !document.querySelector('#ws-helpers [data-ws="hpPackClear"][data-for="teacher"]'));
    assert.equal(engine.state.packs[1].meta.teacher, undefined);
    assert.ok(await shows('#ws-helpers', 'uses its own reader'), 'its reader stays');
    await page.click('#ws-helpers [data-ws="hpPackClear"][data-for="reader"]');
    assert.ok(await until(() => posts(/^\/packs\/my-godot-book\/helpers$/).length === 4));
    assert.deepEqual(lastBody(/^\/packs\/my-godot-book\/helpers$/), { reader: null });
    await page.waitForFunction(() => !document.querySelector('#ws-helpers .ws-hp-pack'));
  });

  test('the book-import note names Periscope’s saved reader when there is one, ahead of a hosted helper', async (t) => {
    engine.state.teacher = { base_url: VISION, model: 'kimi-for-coding' };   // a cloud route set up in Vision
    if (!(await workshop(t))) return;
    await bookForm();
    assert.equal(await page.$eval('#wsBookTarget', (e) => e.value), 'my-godot-book');
    assert.ok(await hasBox(), 'with no reader, the hosted helper would read the pages');
    assert.ok((await text('.ws-form .ws-priv.hosted')).includes('kimi-for-coding at 127.0.0.1:8337 (your helper)'));
    await hpForm('reader');
    await page.fill('#wsHpModel', 'qwen2.5vl:7b');
    await hpSave(/^\/reader$/);
    await page.waitForFunction(() => S.ws.helpers.reader.saved && !document.querySelector('#wsAllowHosted'));
    assert.equal(await text('.ws-form .ws-priv'), 'Pages are read by qwen2.5vl:7b at 127.0.0.1:11434 (your reader), on this computer.');
    await page.selectOption('#wsBookTarget', '__new');
    assert.ok((await text('.ws-form .ws-priv')).startsWith('Pages are read by qwen2.5vl:7b at 127.0.0.1:11434 (your reader)'), 'a new pack too');
    await page.selectOption('#wsBookTarget', 'my-godot-book');
    await importBook('/home/me/books/a.epub');
    await page.waitForFunction(() => S.ws.last && /Read into/.test(S.ws.last.title));
    assert.equal(bookPosts().at(-1).body.allow_hosted, false);
    // the pack's own reader comes first
    engine.state.packs[1].meta.reader = { base_url: 'http://spark.local:8000/v1', model: 'qwen2.5vl:72b' };
    await hpRefresh(() => S.ws.loaded && S.ws.hpack['my-godot-book'].reader);
    await bookForm();
    assert.equal(await text('.ws-form .ws-priv'), 'Pages are read by qwen2.5vl:72b at spark.local:8000 (this pack’s reader), on your own network.');
  });

  test('an engine without the helper routes: the helper is still shown, and the book note still works', async (t) => {
    engine.state.helpersRoute = false;
    engine.state.packs[1].meta.teacher = { base_url: 'https://hosted.example.com/v1', model: 'big' };
    if (!(await workshop(t))) return;
    const line = await hpLine();
    assert.ok(line.startsWith('Helper: gemma3:27b · on this computer') && line.includes('To change it here, update Periscope’s engine.'), line);
    assert.ok(!line.includes('/helpers') && !line.includes('Try again'), 'no route path, nothing to try again: the engine is older');
    assert.equal(await page.$('[data-ws="hpToggle"]'), null);
    assert.ok(!(await toasts()).some((x) => x.includes('/helpers')), 'no error toast on every load');
    assert.equal(await page.evaluate(() => wsHpAsk({ base_url: 'http://spark.local:8000/v1' }).then(() => '', (e) => e.message)), 'This Periscope engine can’t list a server’s models yet. Update the engine, then try again.', 'no route path');
    await bookForm();
    assert.ok(await hasBox());
    assert.ok((await text('.ws-form .ws-priv.hosted')).includes('big at hosted.example.com (this pack’s helper)'));
    await page.selectOption('#wsBookTarget', '__new');
    assert.ok((await text('.ws-form .ws-priv')).startsWith('Pages are read by gemma3:27b at 127.0.0.1:11434 (your helper)'));
  });

  /* ---- the Helpers panel: regressions from the review */
  test('a pack’s own helper left on “Vision’s main model” would use Periscope’s named route: the form says so and won’t save it', async (t) => {
    engine.state.teacher = { base_url: VISION, model: 'kimi-for-coding' };
    if (!(await workshop(t))) return;
    await page.check('[data-wspack="my-godot-book"]');
    await hpForm('teacher');
    await hpListed();   // the helper is a Vision route: the form starts there, and asks Vision
    await page.selectOption('#wsHpRoute', '');
    await page.check('#wsHpOnly');
    const clash = 'Periscope’s helper uses the Vision route kimi-for-coding, so this pack would use kimi-for-coding too, not Vision’s main model. Pick the route by name (Vision’s main model is qwen4-35b-a3b now).';
    assert.equal(await text('#wsHpPriv'), clash, 'said before Save');
    await page.click('[data-ws="hpSave"]');
    await page.waitForFunction((c) => window.__toasts.includes(c), clash);
    assert.equal(posts(/^\/packs\/my-godot-book\/helpers$/).length, 0, 'nothing saved');
    // Periscope-wide, Vision's main model is what it says
    await page.uncheck('#wsHpOnly');
    assert.ok((await text('#wsHpPriv')).includes('A Vision route: book pages go there only if Vision says the route is private.'));
    // for the pack, the route picked by name; the toast says what the engine will run, from its answer
    await page.check('#wsHpOnly');
    await page.selectOption('#wsHpRoute', 'qwen4-35b-a3b');
    assert.deepEqual(await hpSave(/^\/packs\/my-godot-book\/helpers$/), { teacher: { base_url: VISION, model: 'qwen4-35b-a3b' } });
    assert.ok((await toasts()).includes('My Godot book now uses its own helper: qwen4-35b-a3b through Vision'));
    assert.ok(await shows('#ws-helpers', 'This pack (My Godot book) uses its own helper: qwen4-35b-a3b through Vision · a Vision route'));
    assert.equal(await page.evaluate(() => wsHpSaidWhere(wsHpSavedAs({ teacher: { base_url: 'http://127.0.0.1:8337/v1', model: '', effective: { base_url: 'http://127.0.0.1:8337/v1', model: 'kimi-for-coding' } } }, 'teacher', 'p'))),
      'kimi-for-coding through Vision', 'a pack helper’s “effective” model, not what was sent');
  });

  test('while a save is on its way nothing in the panel can change, and its answer closes only its own form', async (t) => {
    if (!(await workshop(t))) return;
    engine.state.helperDelayMs = 800;
    await hpForm('teacher');
    await page.fill('#wsHpModel', 'gemma3:4b');
    await page.click('[data-ws="hpSave"]');
    await page.waitForFunction(() => S.ws.hp.form && S.ws.hp.form.saving && document.querySelector('.ws-hp-fs[disabled]'));
    assert.equal(await text('[data-ws="hpSave"]'), 'Saving…');
    for (const sel of ['#wsHpUrl', '#wsHpModel', '#wsHpKeyEnv', '#wsHpKey', '#wsHpSrc-vision', '#wsHpCancel', '[data-ws="hpList"]']) assert.ok(await page.$eval(sel, (e) => e.matches(':disabled')), `${sel} is held`);
    assert.ok(await page.$eval('#wsHpChange-reader', (e) => e.disabled), 'no other form can be opened');
    assert.ok(await page.$eval('#wsHpToggle', (e) => e.disabled));
    await page.click('#wsHpChange-reader', { force: true });
    assert.equal(await page.evaluate(() => S.ws.hp.form.role), 'teacher', 'the click did nothing');
    // a form open when the answer arrives (had one been opened some other way) stays open, with what was typed in it
    await page.evaluate(() => { S.ws.hp.form = { ...S.ws.hp.form, role: 'reader', saving: false }; wsHpTyped = 'typed-while-saving'; });
    await page.waitForFunction(() => !S.ws.hp.busy && S.ws.loaded && S.ws.helpers.teacher.model === 'gemma3:4b');
    assert.equal(await page.evaluate(() => S.ws.hp.form && S.ws.hp.form.role), 'reader');
    assert.equal(await page.evaluate(() => wsHpTyped), 'typed-while-saving');
    assert.equal(posts(/^\/teacher$/).length, 1);
    await page.click('[data-ws="hpCancel"]');
    assert.equal(await page.evaluate(() => wsHpTyped), '', 'Cancel drops it');
  });

  test('a passing failure to read the helpers keeps the last answer on screen, with Try again', async (t) => {
    if (!(await workshop(t))) return;
    engine.state.helpersFail = 500;
    await hpForm('teacher');
    await page.fill('#wsHpModel', 'gemma3:4b');
    await page.click('[data-ws="hpSave"]');
    assert.ok(await shows('#ws-helpers .ws-hp-stale', 'Couldn’t read the helpers again (the engine answered HTTP 500 Internal Server Error), so this is what they were last time.'));
    assert.ok((await toasts()).includes('The helper is now gemma3:4b at 127.0.0.1:11434'));
    assert.ok((await hpLine()).startsWith('Helper: gemma3:27b · on this computer'), 'the last good answer');
    assert.ok(!(await text('#ws-helpers')).includes('update Periscope’s engine'), 'not taken for an older engine');
    assert.ok(await page.$('#wsHpToggle'), 'the panel can still be opened and closed');
    engine.state.helpersFail = 0;
    await page.click('#ws-helpers [data-ws="hpRetry"]');
    assert.ok(await shows('#ws-helpers .ws-hp-line', 'Helper: gemma3:4b · on this computer'));
    assert.equal(await page.$('#ws-helpers .ws-hp-stale'), null);
    // failing from the start: said plainly, with Try again
    engine.state.helpersFail = 500;
    await ctx.close(); ctx = null;
    if (!(await workshop(t))) return;
    const line = await hpLine();
    assert.ok(line.includes('Couldn’t read the helpers: the engine answered HTTP 500 Internal Server Error') && line.includes('Try again') && !line.includes('update'), line);
    engine.state.helpersFail = 0;
    await page.click('#ws-helpers [data-ws="hpRetry"]');
    assert.ok(await shows('#ws-helpers .ws-hp-line', 'Reader: uses the helper'));
  });

  test('a slow listing is shown for its own server only, and switching to Vision meanwhile still asks Vision', async (t) => {
    if (!(await workshop(t))) return;
    await hpForm('teacher');
    await page.fill('#wsHpUrl', 'http://slow.local:8000/v1');
    await page.click('[data-ws="hpList"]');
    assert.ok(await shows('#wsHpListOut', 'Asking slow.local:8000 for its models…'));
    // another URL typed meanwhile: nothing is said to be on its way for it, and it can be listed
    await page.fill('#wsHpUrl', 'http://spark.local:8000/v1');
    assert.equal(await text('#wsHpListOut'), '');
    assert.equal(await page.$eval('[data-ws="hpList"]', (e) => e.disabled), false);
    await page.fill('#wsHpUrl', 'http://slow.local:8000/v1');
    // Vision, while the slow one is still on its way: Vision is asked at once
    await page.check('#wsHpSrc-vision');
    await hpListed();
    assert.ok((await text('#wsHpListOut')).includes('Vision answers: 4 routes'));
    assert.equal((await page.$$('#wsHpRoute option')).length, 5);
    // back to the slow server: its answer is shown for it when it comes
    await page.check('#wsHpSrc-other');
    assert.ok(await shows('#wsHpListOut', 'slow.local:8000 answers: 1 model'));
    assert.deepEqual(engine.state.listed.map((x) => x.base_url).sort(), [VISION, 'http://slow.local:8000/v1'].sort());
  });

  test('pointing the helper elsewhere says first that the saved key will be forgotten, for another server and for Vision', async (t) => {
    if (!(await workshop(t))) return;
    await hpForm('teacher');
    await page.fill('#wsHpUrl', 'https://api.moonshot.ai/v1');
    await page.fill('#wsHpModel', 'kimi-k2.5');
    await page.fill('#wsHpKey', 'sk-TEST_ONLY_note_wxyz');
    await hpSave(/^\/teacher$/);
    await hpForm('teacher');
    assert.ok((await text('#wsHpKeyNote')).startsWith('Forget the saved key ••••••••wxyz'), 'the same server keeps it unless you say');
    const note = 'Saving this forgets the key ••••••••wxyz saved for api.moonshot.ai: a key is only ever sent to the server it was saved for.';
    await page.fill('#wsHpUrl', 'http://spark.local:8000/v1');
    assert.equal(await text('#wsHpKeyNote'), note);
    await page.check('#wsHpSrc-vision');
    await hpListed();
    assert.equal(await text('#wsHpKeyNote'), note, 'a Vision route too');
    await hpSave(/^\/teacher$/);
    assert.equal(engine.state.teacher.api_key, '', 'and it was forgotten');
  });

  test('a key variable saved for one server isn’t carried to another: the form says so, for a pack and for Periscope’s helper', async (t) => {
    engine.state.teacher = { base_url: 'https://api.moonshot.ai/v1', model: 'kimi-k2.5', api_key_env: 'MOONSHOT_API_KEY' };
    if (!(await workshop(t))) return;
    await page.check('[data-wspack="my-godot-book"]');
    await hpForm('teacher');
    assert.equal(await page.$eval('#wsHpKeyEnv', (e) => e.value), 'MOONSHOT_API_KEY', 'filled from Periscope’s helper');
    await page.check('#wsHpOnly');
    await page.fill('#wsHpUrl', 'http://spark.local:8000/v1');
    await page.fill('#wsHpModel', 'qwen4-35b-a3b');
    const carried = 'The key variable MOONSHOT_API_KEY is the one saved for Periscope’s helper at api.moonshot.ai, so Periscope won’t send its key to this server. Name the variable that holds this server’s key, or leave it empty.';
    assert.equal(await text('#wsHpKeyNote'), carried, 'said before Save');
    await page.click('[data-ws="hpSave"]');
    await page.waitForFunction((c) => window.__toasts.includes(c), carried);
    assert.equal(posts(/^\/packs\/my-godot-book\/helpers$/).length, 0, 'nothing sent: the engine would refuse it');
    await page.fill('#wsHpKeyEnv', '');
    assert.equal(await text('#wsHpKeyNote'), '');
    assert.deepEqual(await hpSave(/^\/packs\/my-godot-book\/helpers$/), { teacher: { base_url: 'http://spark.local:8000/v1', model: 'qwen4-35b-a3b', api_key_env: '' } });
    // Periscope's own helper on another server: the variable is forgotten even when the form still holds it
    await hpForm('teacher');
    await page.fill('#wsHpUrl', 'http://spark.local:8000/v1');
    assert.equal(await text('#wsHpKeyNote'), 'Saving this forgets the key variable MOONSHOT_API_KEY saved for api.moonshot.ai: a key is only ever sent to the server it was saved for. To use MOONSHOT_API_KEY with this server too, give it again after saving.');
    await page.fill('#wsHpKeyEnv', 'SPARK_API_KEY');
    assert.equal(await text('#wsHpKeyNote'), '', 'another variable: nothing saved is lost that isn’t replaced');
    await page.fill('#wsHpKeyEnv', 'MOONSHOT_API_KEY');
    await page.fill('#wsHpModel', 'qwen4-35b-a3b');
    await hpSave(/^\/teacher$/);
    assert.equal(engine.state.teacher.api_key_env, '', 'forgotten, as the form said');
  });

  test('where each runs: a pack’s own helper and reader, a server on this computer, a Vision route Vision calls hosted', async (t) => {
    engine.state.packs[1].meta.teacher = { base_url: VISION, model: 'kimi-for-coding' };
    engine.state.packs[1].meta.reader = { base_url: 'http://spark.local:8000/v1', model: 'qwen2.5vl:72b' };
    engine.state.teacher = { base_url: 'http://127.0.0.1:4000/v1', model: 'openrouter/auto' };
    engine.state.visionExtra = [{ id: 'my-cloud-route', name: 'my-cloud-route', main: false, private: false }];
    if (!(await workshop(t))) return;
    await page.check('[data-wspack="my-godot-book"]');
    assert.ok(await shows('#ws-helpers', 'This pack (My Godot book) uses its own helper: kimi-for-coding through Vision · hosted'));
    assert.ok(await shows('#ws-helpers', 'This pack (My Godot book) uses its own reader: qwen2.5vl:72b at spark.local:8000 · on your own network'));
    assert.deepEqual(await page.$$eval('#ws-helpers .ws-hp-pack .ws-hp-where', (es) => es.map((e) => [e.textContent, e.classList.contains('hosted')])), [['hosted', true], ['on your own network', false]]);
    // a server on this computer is named, without claiming nothing leaves it
    await page.click('#wsHpToggle');
    const card = await hpCard(0);
    assert.ok(card.includes('Runs on this computer (127.0.0.1:4000).') && !card.includes('nothing leaves'), card);
    // a Vision route with an ordinary name that Vision's own list calls hosted
    await hpForm('teacher');
    await page.check('#wsHpSrc-vision');
    await hpListed();
    await page.selectOption('#wsHpRoute', 'my-cloud-route');
    assert.equal(await text('#wsHpPriv'), 'If you save this, it runs: A hosted model (my-cloud-route) through Vision (Vision lists it as hosted): packs made from your books won’t send it pages or questions unless you allow it.');
    await hpSave(/^\/teacher$/);
    assert.ok(await shows('#ws-helpers .ws-hp-line', 'Helper: my-cloud-route · hosted, through Vision'));
  });

  test('the key variable is checked when it is used or left, not while it is typed; a model must be named', async (t) => {
    if (!(await workshop(t))) return;
    await hpForm('teacher');
    await page.fill('#wsHpUrl', 'https://api.moonshot.ai/v1');
    await page.fill('#wsHpKeyEnv', 'MOONSHOT-AP');
    await page.evaluate(() => wsRefresh());   // a redraw (a job's progress, a ticked pack) while it is typed
    assert.equal(await page.$eval('#wsHpKeyEnv', (e) => e.value), 'MOONSHOT-AP', 'a half-typed name survives a redraw');
    assert.equal(await text('#wsHpEnvWhy'), '');
    await page.press('#wsHpKeyEnv', 'Tab');   // left: checked, and cleared
    assert.equal(await page.$eval('#wsHpKeyEnv', (e) => e.value), '');
    assert.equal(await page.evaluate(() => S.ws.hp.form.keyEnv), '');
    const n = engine.state.log.length, why = 'A variable’s name uses only letters, digits and _ (like MOONSHOT_API_KEY). What was typed there was cleared.';
    await page.click('[data-ws="hpSave"]');
    assert.ok(await shows('#wsHpEnvWhy', why));
    assert.ok((await toasts()).includes(why));
    assert.equal(engine.state.log.length, n, 'Save stopped to say why, and sent nothing');
    // a key pasted there and used at once (Enter lists the models): cleared from the field and the state at once
    await page.fill('#wsHpKeyEnv', 'sk-TEST_ONLY_pasted_in_the_wrong_box');
    await page.press('#wsHpKeyEnv', 'Enter');
    assert.equal(await page.$eval('#wsHpKeyEnv', (e) => e.value), '');
    assert.ok(!(await page.evaluate(() => JSON.stringify(S.ws, (k, v) => (v instanceof Set ? [...v] : v)))).includes('pasted_in_the_wrong_box'));
    assert.ok(await shows('#wsHpEnvWhy', 'a key goes in the Key box'));
    assert.equal(engine.state.log.length, n, 'nothing listed');
    // no model: refused, nothing sent
    await page.fill('#wsHpModel', '');
    await page.click('[data-ws="hpSave"]');
    await page.waitForFunction(() => window.__toasts.some((x) => x.startsWith('Name the model to use on that server')));
    assert.equal(engine.state.log.length, n, 'nothing sent');
  });

  test('the form works from the keyboard: labels, focus, Enter and Escape', async (t) => {
    if (!(await workshop(t))) return;
    await page.focus('#wsHpToggle');
    await page.keyboard.press('Enter');
    await page.waitForSelector('#wsHpChange-teacher');
    assert.equal(await page.evaluate(() => document.activeElement.id), 'wsHpToggle', 'focus stays on Change / Done');
    await page.focus('#wsHpChange-teacher');
    await page.keyboard.press('Enter');
    await page.waitForSelector('.ws-hp-form[data-role="teacher"]');
    assert.equal(await page.evaluate(() => document.activeElement.id), 'wsHpUrl', 'the first field has focus');
    const form = page.locator('.ws-hp-form');
    for (const [label, id] of [['Server URL', 'wsHpUrl'], ['Model', 'wsHpModel'], ['Key’s variable name', 'wsHpKeyEnv'], ['Key', 'wsHpKey']]) assert.equal(await form.getByLabel(label, { exact: true }).getAttribute('id'), id, label);
    assert.equal(await form.getByRole('group', { name: 'Source' }).count(), 1);
    assert.equal(await form.getByRole('radio', { name: 'A Vision route' }).getAttribute('id'), 'wsHpSrc-vision');
    // arrow keys switch the source and keep focus on it
    await page.focus('#wsHpSrc-other');
    await page.keyboard.press('ArrowLeft');
    await page.waitForFunction(() => S.ws.hp.form.src === 'vision');
    assert.equal(await page.evaluate(() => document.activeElement.id), 'wsHpSrc-vision');
    assert.equal(await form.getByLabel('Route', { exact: true }).getAttribute('id'), 'wsHpRoute');
    await hpListed();
    await page.keyboard.press('ArrowRight');
    await page.waitForFunction(() => S.ws.hp.form.src === 'other');
    assert.equal(await page.evaluate(() => document.activeElement.id), 'wsHpSrc-other');
    // Enter in the URL lists the models; Enter in Model saves; focus goes back to the button that opened the form
    await page.fill('#wsHpUrl', 'http://spark.local:8000/v1');
    await page.press('#wsHpUrl', 'Enter');
    await hpListed();
    assert.ok((await text('#wsHpListOut')).includes('spark.local:8000 answers: 2 models'));
    await page.fill('#wsHpModel', 'qwen4-35b-a3b');
    await page.press('#wsHpModel', 'Enter');
    await page.waitForFunction(() => !S.ws.hp.form && S.ws.helpers.teacher.model === 'qwen4-35b-a3b' && document.activeElement.id === 'wsHpChange-teacher');
    assert.deepEqual(lastBody(/^\/teacher$/), { base_url: 'http://spark.local:8000/v1', model: 'qwen4-35b-a3b', api_key_env: '' });
    // Escape cancels
    await page.keyboard.press('Enter');
    await page.waitForSelector('.ws-hp-form');
    await page.keyboard.press('Escape');
    await page.waitForFunction(() => !S.ws.hp.form);
    assert.equal(await page.evaluate(() => document.activeElement.id), 'wsHpChange-teacher');
    assert.equal(posts(/^\/teacher$/).length, 1);
  });

  test('a double click on “Use the helper” or “Use Periscope’s for this pack” sends one request', async (t) => {
    engine.state.reader = { base_url: 'http://127.0.0.1:11434/v1', model: 'qwen2.5vl:7b' };
    engine.state.packs[1].meta.teacher = { base_url: 'http://spark.local:8000/v1', model: 'qwen4-35b-a3b', api_key_env: '' };
    engine.state.helperDelayMs = 300;
    if (!(await workshop(t))) return;
    await page.check('[data-wspack="my-godot-book"]');
    await page.click('#wsHpToggle');
    await page.dblclick('#ws-helpers .ws-hp-card [data-ws="hpUseHelper"]');
    assert.ok(await shows('#ws-helpers .ws-hp-line', 'Reader: uses the helper'));
    assert.equal(posts(/^\/reader$/).length, 1);
    assert.equal((await toasts()).filter((x) => x === 'Books now use the helper to read pages').length, 1);
    await page.dblclick('#ws-helpers [data-ws="hpPackClear"][data-for="teacher"]');
    await page.waitForFunction(() => !document.querySelector('#ws-helpers .ws-hp-pack'));
    assert.equal(posts(/^\/packs\/my-godot-book\/helpers$/).length, 1);
    assert.equal((await toasts()).filter((x) => x === 'My Godot book now uses Periscope’s helper').length, 1);
  });

  test('“Only for this pack” shows that pack’s own helper, and goes with the pack', async (t) => {
    engine.state.packs[1].meta.teacher = { base_url: 'http://spark.local:8000/v1', model: 'qwen4-35b-a3b', api_key_env: 'SPARK_API_KEY' };
    if (!(await workshop(t))) return;
    await page.check('[data-wspack="my-godot-book"]');
    await hpForm('teacher');
    const fields = () => page.evaluate(() => ['#wsHpUrl', '#wsHpModel', '#wsHpKeyEnv'].map((s) => document.querySelector(s).value));
    assert.deepEqual(await fields(), ['http://127.0.0.1:11434/v1', 'gemma3:27b', ''], 'Periscope’s own helper first');
    await page.check('#wsHpOnly');
    assert.deepEqual(await fields(), ['http://spark.local:8000/v1', 'qwen4-35b-a3b', 'SPARK_API_KEY'], 'the pack’s own');
    await page.uncheck('#wsHpOnly');
    assert.deepEqual(await fields(), ['http://127.0.0.1:11434/v1', 'gemma3:27b', ''], 'unticked: Periscope’s again');
    // ticked, then the pack unticked: the box goes, and doesn't come back ticked with the pack
    await page.check('#wsHpOnly');
    await page.uncheck('[data-wspack="my-godot-book"]');
    assert.equal(await page.$('#wsHpOnly'), null);
    assert.ok(await page.$('#wsHpKey'), 'Periscope’s own again: the key box is back');
    assert.deepEqual(await fields(), ['http://127.0.0.1:11434/v1', 'gemma3:27b', '']);
    await page.check('[data-wspack="my-godot-book"]');
    assert.equal(await page.$eval('#wsHpOnly', (e) => e.checked), false);
    assert.ok(await page.$('#wsHpKey'));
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
      // books._shown_url: no user:password@, ?query or #fragment in what is shown (a key can hide there)
      ['http://user:sk-hidden-123456@10.0.0.2:8000/v1?key=sk-abc#frag', ''], ['https://api.example.com/v1?api_key=sk-x', 'gpt-5'], ['HTTP://Spark:8000/v1#x', ''],
    ];
    let want;
    try {
      const src = 'import json, sys\nsys.path.insert(0, sys.argv[1])\nfrom periscope.packs.books import reader_privacy, is_local_url\n'
        + 'print(json.dumps([{"is_local": is_local_url(u), **{k: v for k, v in reader_privacy({"base_url": u, "model": m}).items() if k in ("local", "host", "warning", "url")}} for u, m in json.load(sys.stdin)]))';
      want = JSON.parse(execFileSync(py, ['-I', '-c', src, ENGINE_DIR], { input: JSON.stringify(cases), encoding: 'utf8', timeout: 60000 }));
    } catch (e) { t.skip(`the engine's Python isn't usable here (${py}: ${String(e.message).split('\n')[0]}); set PERISCOPE_PY`); return; }
    if (!(await open(t))) return;
    const got = await page.evaluate((cases) => cases.map(([u, m]) => { const p = wsReaderPrivacy({ base_url: u, model: m }); return { is_local: wsIsLocalUrl(u), local: p.local, host: p.host, url: p.url, warning: p.warning != null }; }), cases);
    const norm = (x) => ({ is_local: x.is_local, local: x.local, host: x.host, url: x.url, warning: x.warning != null && x.warning !== false });
    const diff = cases.map((c, i) => ({ c, got: norm(got[i]), want: norm(want[i]) }))
      .filter((x) => JSON.stringify(x.got) !== JSON.stringify(x.want));
    assert.deepEqual(diff, [], JSON.stringify(diff, null, 1));
  });
});

/* ------------------------------------------------------------------ the stub's helper routes against the engine's */
// The same requests to the stub and to the real engine (FastAPI's TestClient in scratch folders, $PERISCOPE_PY, else
// python3; skipped, saying why, when that Python can't run the engine): every answer must match, status and body,
// so the screen tests above drive the shapes and error texts the engine really sends. Vision's own listing is left
// out (a Vision running on this computer would answer it); the 404's folder differs by machine, so only its start
// is compared.
describe('stub engine', () => {
  test('the helper routes answer as the engine’s do: statuses, shapes, values and error texts', async (t) => {
    const py = process.env.PERISCOPE_PY || 'python3';
    const steps = [
      ['POST', '/teacher', { base_url: 'http://127.0.0.1:11434/v1', model: 'gemma3:27b' }],
      ['GET', '/helpers'], ['GET', '/helpers?pack=my-godot-book'], ['GET', '/helpers?pack=nope'],
      ['POST', '/teacher', { base_url: 'https://api.moonshot.ai/v1', model: 'kimi-k2.5', api_key: 'sk-secret-1234abcd' }], ['GET', '/teacher'],
      ['POST', '/teacher', { model: 'kimi-k2-thinking', api_key: '••••••••abcd' }], ['POST', '/teacher', { api_key_env: 'sk-pasted-key-123456' }],
      ['POST', '/teacher', { base_url: 'ftp://x/v1' }], ['GET', '/helpers'],
      ['POST', '/reader', {}], ['POST', '/reader', { base_url: 'http://127.0.0.1:11434/v1', model: 'qwen2.5vl:7b' }], ['POST', '/reader', { api_key_env: 'sk-pasted key' }],
      ['POST', '/reader', { base_url: 'ftp://x' }], ['POST', '/reader', { model: 5 }], ['POST', '/reader', { base_url: 'http://127.0.0.1:8337/v1', model: 'gemma3:27b' }],
      ['GET', '/helpers?pack=my-godot-book'], ['POST', '/reader', { clear: true }],
      ['POST', '/helpers/models', { base_url: 'ftp://x' }], ['POST', '/helpers/models', {}], ['POST', '/helpers/models', { base_url: 'http://127.0.0.1:9/v1', for: 'bogus' }],
      ['POST', '/helpers/models', { base_url: 'http://127.0.0.1:9/v1', api_key_env: 'sk-abc def' }], ['POST', '/helpers/models', { base_url: 'http://127.0.0.1:9/v1', for: 'reader' }],
      ['POST', '/packs/my-godot-book/helpers', { teacher: { base_url: 'http://spark.local:8000/v1', model: 'x', api_key: 'sk-nope-12345678' } }],
      ['POST', '/packs/my-godot-book/helpers', {}], ['POST', '/packs/my-godot-book/helpers', { teacher: { model: 'x' } }],
      ['POST', '/packs/my-godot-book/helpers', { teacher: { base_url: 'ftp://x', model: 'x' } }],
      ['POST', '/packs/my-godot-book/helpers', { reader: { base_url: 'http://spark.local:8000/v1', api_key_env: 'a b' } }],
      ['POST', '/packs/my-godot-book/helpers', { teacher: { base_url: 'http://spark.local:8000/v1', model: 'qwen4-35b-a3b', api_key_env: 'SPARK_KEY' } }],
      ['POST', '/packs/my-godot-book/helpers', { reader: { base_url: 'http://127.0.0.1:11434/v1', model: 'qwen2.5vl:7b', api_key_env: '' } }],
      ['POST', '/packs/my-godot-book/helpers', { teacher: { base_url: 'http://127.0.0.1:8337/v1', model: '' } }], ['GET', '/helpers?pack=my-godot-book'],
      ['POST', '/packs/my-godot-book/helpers', { teacher: null }], ['POST', '/packs/my-godot-book/helpers', { teacher: null, reader: null }],
      ['POST', '/packs/nope/helpers', { teacher: null }], ['POST', '/teacher', { base_url: 'http://127.0.0.1:8337/v1', model: 'kimi-for-coding' }],
      ['GET', '/helpers?pack=my-godot-book'],
      // a key variable saved for one server isn't carried to another; nothing that may hold a key is quoted back
      ['POST', '/teacher', { base_url: 'https://api.moonshot.ai/v1', model: 'kimi-k2.5', api_key_env: 'MOONSHOT_API_KEY' }],
      ['POST', '/packs/my-godot-book/helpers', { teacher: { base_url: 'http://spark.local:8000/v1', model: 'x', api_key_env: 'MOONSHOT_API_KEY' } }],
      ['POST', '/teacher', { base_url: 'http://spark.local:8000/v1', api_key_env: 'MOONSHOT_API_KEY' }],
      ['POST', '/reader', { base_url: 'http://me:sk-secret-123456@10.0.0.2:8000/v1' }], ['POST', '/helpers/models', { base_url: 'http://10.0.0.2:8000/v1?key=sk-x' }],
      ['POST', '/teacher', { base_url: 'http://a b/v1' }], ['POST', '/teacher', { model: 'two\nlines' }], ['POST', '/teacher', { api_key: 'has a space' }], ['GET', '/teacher'],
    ];
    const src = `import json, os, sys, tempfile, shutil
from pathlib import Path
sys.path.insert(0, sys.argv[1])
tmp = Path(tempfile.mkdtemp(prefix="periscope-stub-parity-"))
os.environ.update(KNOWLEDGE_PACKS=str(tmp / "packs"), PERISCOPE_DATA=str(tmp / "data"), PERISCOPE_CACHE=str(tmp / "cache"))
(tmp / "packs").mkdir()
try:
    from fastapi.testclient import TestClient
    from periscope import server
    from periscope.engine import Engine
    server.E = Engine(str(tmp / "data"))
    c = TestClient(server.app, raise_server_exceptions=False)
    slug = c.post("/packs", json={"name": "My Godot book"}).json()["slug"]
    server._pack(slug).set_meta(license="personal-copy", contains_personal_copies=True)   # as the stub's pack
    out = []
    for method, path, *body in json.load(sys.stdin):
        r = c.get(path) if method == "GET" else c.post(path, json=body[0])
        out.append([r.status_code, r.json()])
    print(json.dumps(out))
finally:
    shutil.rmtree(tmp, True)`;
    let want;
    try { want = JSON.parse(execFileSync(py, ['-I', '-c', src, ENGINE_DIR], { input: JSON.stringify(steps), encoding: 'utf8', timeout: 120000, env: { ...process.env, PYTHONWARNINGS: 'ignore' } })); }
    catch (e) { t.skip(`the engine's Python can't run the engine here (${py}: ${String(e.message).split('\n').filter(Boolean).pop()}); set PERISCOPE_PY`); return; }
    const engine = await startEngine();
    try {
      const got = [];
      for (const [method, p, body] of steps) {
        const r = await fetch(engine.url + p, method === 'POST' ? { method, headers: { 'content-type': 'application/json' }, body: JSON.stringify(body) } : {});
        got.push([r.status, await r.json()]);
      }
      const where = /^(No knowledge pack '[^']*' under ).*$/;
      const norm = ([status, body]) => [status, status === 404 && body && typeof body.error === 'string' ? { error: body.error.replace(where, '$1…') } : body];
      const diff = steps.map((s, i) => ({ step: `${s[0]} ${s[1]} ${s[2] ? JSON.stringify(s[2]) : ''}`, engine: norm(want[i]), stub: norm(got[i]) }))
        .filter((x) => JSON.stringify(x.engine) !== JSON.stringify(x.stub));
      assert.deepEqual(diff, [], JSON.stringify(diff, null, 1));
    } finally { await engine.close(); }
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

// The screens with the two big models have their own file; it runs from here, so one command (and CI's) covers both.
require('./big-screens');
// And so have the ones with any other model.
require('./general-screens');
// Getting a model and fine-tuning one: renderer/get.js and renderer/tune.js
require('./get-screens');
require('./tune-screens');
// The stand-in engine these screens talk to answers in the real engine's shapes.
require('./engine-shapes');
