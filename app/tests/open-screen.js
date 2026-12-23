// A window with an engine of its own, for the tests of "Get a model" and "Fine-tune" (get-screens.js, tune-screens.js): several of
// these can run at the same time. The engine is the stand-in (stub-engine.js, stub-tune.js); what a test wants to go wrong it sets in
// `engine.state.tune`.
'use strict';
const { describe, before, after } = require('node:test');
const assert = require('node:assert/strict');
const path = require('path');
const { execFileSync } = require('child_process');
const { startEngine } = require('./stub-engine');
const { look } = require('./look');

function loadPlaywright() {
  const tries = ['playwright', process.env.PLAYWRIGHT_PATH, '/opt/node-tools/node_modules/playwright'];
  try { tries.push(path.join(execFileSync('npm', ['root', '-g'], { encoding: 'utf8', timeout: 10000 }).trim(), 'playwright')); } catch (_) { /* no npm */ }
  for (const t of tries.filter(Boolean)) { try { return require(t); } catch (_) { /* next */ } }
  return null;
}
const pw = loadPlaywright();
const OLD = ['start', 'atlas', 'trace', 'debug', 'skills', 'transplant', 'strands', 'weights', 'workshop'];
const SIZES = [[1280, 800], [1512, 982]];            // the two windows people have: a small laptop's and a MacBook Pro's

// describe(), with a browser. `tests` gets open(t, {…}) -> what a test does things with (null: there is no browser here).
function screens(title, tests) {
  describe(title, { skip: pw ? false : 'Playwright is not installed (npm i -D playwright)', concurrency: 2 }, () => {
    let browser;
    before(async () => { try { browser = await pw.chromium.launch(); } catch (e) { browser = null; console.log(`# skipping: ${title}: Chromium won't start (${e.message.split('\n')[0]})`); } });
    after(async () => { if (browser) await browser.close(); });
    tests(async (t, { model = 'qwen35', view, native = true, picks = ['/home/me/faq.csv'], width = 1280, height = 800, storage = {}, setup } = {}) => {
      if (!browser) { t.skip('Chromium is not available'); return null; }
      const engine = await startEngine(), errors = []; engine.general(); Object.assign(engine.state, { slowMs: 40, loadMs: 200, wordMs: 1, firstWordMs: 5 }); engine.state.tune.dlMs = 300; engine.state.tune.trainMs = 700;
      if (model) engine.open(model, true); if (setup) setup(engine.state, engine);
      const ctx = await browser.newContext({ viewport: { width, height } }), page = await ctx.newPage(); page.setDefaultTimeout(12000);
      page.on('pageerror', (e) => errors.push(`threw: ${e.message}`)); page.on('console', (m) => { if (m.type() === 'error' && !/Failed to load resource/.test(m.text())) errors.push(`console: ${m.text()}`); });      // (a refusal is a 400: Chromium notes it)
      t.after(async () => { await ctx.close(); await engine.close(); assert.deepEqual(errors, [], 'nothing in the console'); });
      await page.addInitScript(({ port, native, picks, storage, OLD }) => {
        for (const v of OLD) localStorage.setItem(`periscope.guide.${v}`, 'hidden'); for (const [k, v] of Object.entries(storage)) if (localStorage.getItem(k) == null) localStorage.setItem(k, v);
        window.__toasts = []; new MutationObserver((ms) => ms.forEach((m) => m.addedNodes.forEach((n) => { if (n.classList && n.classList.contains('toast')) window.__toasts.push(n.textContent); }))).observe(document, { childList: true, subtree: true });
        // what preload.js gives the page in the app
        if (native) window.periscope = { port, platform: 'darwin', pickDataFiles: async () => picks, pickDataFolder: async () => '/mnt/big/models', pathForFile: (f) => `/home/me/${f.name}`, revealPath: (p) => { window.__shown = p; }, pickModelFile: async () => null, pickModelFolder: async () => null };
      }, { port: engine.port, native, picks, storage, OLD });
      const url = `${engine.url}/__app/index.html?port=${engine.port}`; await page.goto(url); await page.waitForFunction((m) => (m ? S.struct && S.struct.labels : document.querySelector('.picker')), model, { timeout: 20000 });
      const o = { engine, page, st: engine.state, T: engine.state.tune, url, errors,
        text: (sel) => page.$eval(sel, (e) => e.innerText.replace(/\s+/g, ' ').trim()),
        has: async (sel, words) => { await page.waitForFunction(([s, w]) => { const e = document.querySelector(s); return !!e && e.innerText.replace(/\s+/g, ' ').toLowerCase().includes(w.toLowerCase()); }, [sel, words]).catch(async () => assert.fail(`${sel} never said “${words}”. It says: ${await o.text(sel).catch(() => '(not there)')}`)); },
        until: (f, a) => page.waitForFunction(f, a),
        go: async (v) => { await page.click(`#rail button[data-v="${v}"]`); },
        toasts: () => page.evaluate(() => window.__toasts),
        posts: (re) => engine.posts(re), last: (re) => { const x = engine.posts(re); return x.length ? x[x.length - 1].body : null; },
        // the way a person looks at it: nothing cut off, nothing on top of anything else, nothing half-said
        fine: async (where) => { await page.waitForTimeout(30); assert.deepEqual(await page.evaluate(look, {}), [], `${where}, ${width} × ${height}`); },
        drop: (names, words = 'x') => page.evaluate(([ns, w]) => { const d = new DataTransfer(); for (const n of ns) d.items.add(new File([w], n)); for (const k of ['dragenter', 'dragover', 'drop']) document.body.dispatchEvent(new DragEvent(k, { dataTransfer: d, bubbles: true, cancelable: true })); }, [names, words]),
        focus: () => page.evaluate(() => { const e = document.activeElement; return e.id ? `#${e.id}` : e.dataset && (e.dataset.tn || e.dataset.gm) ? `[${e.dataset.tn ? `tn=${e.dataset.tn}` : `gm=${e.dataset.gm}`}]` : e.tagName; }) };
      if (view) await o.go(view); return o;
    });
  });
}
module.exports = { screens, SIZES };
