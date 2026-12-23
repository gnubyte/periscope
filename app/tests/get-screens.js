// Tests for "Get a model" (renderer/get.js): from a search to an open model, and everything that can go wrong on the way. The
// engine is the stand-in (stub-tune.js); nothing is downloaded. Loaded from the end of workshop.test.js; on its own:
// node --test app/tests/get-screens.js
'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { screens, SIZES } = require('./open-screen');

screens('Get a model', (open) => {
  const search = async (o, q) => { await o.page.fill('#gmQ', q); await o.page.press('#gmQ', 'Enter'); };
  const model = async (o, q, repo) => { await search(o, q); await o.page.click(`.gm-row[data-repo="${repo}"]`); await o.page.waitForSelector('#gmBody .gm-c'); };
  const QWEN = 'ggml-org/Qwen4-4B-Instruct-GGUF', dl = (o, st) => o.until((s) => S.gm.downloads[0] && S.gm.downloads[0].state === s, st);

  for (const [width, height] of SIZES) {
    test(`from nothing to an open model, at ${width} × ${height}`, async (t) => {
      const o = await open(t, { model: null, width, height, setup: (st) => { st.tune.dlMs = 1500; } }); if (!o) return; const { page } = o;
      await o.fine('no model yet: the picker');
      await page.fill('#pkQ', 'qwen4'); await page.press('#pkQ', 'Enter'); await page.waitForSelector('.gm-row');
      assert.equal(await page.$('.picker'), null, 'the list of files makes way'); assert.equal(await page.inputValue('#gmQ'), 'qwen4');
      await o.fine('what was found'); assert.match(await o.text('.gm-row'), /^Qwen4 4B Instruct by ggml-org · 1\.2 million downloads · 812 likes · updated 3 weeks ago|^Qwen4 4B Instruct by ggml-org/);
      await page.click('.gm-row'); await page.waitForSelector('.gm-top'); await o.fine('its sizes');
      // the one to take, why, and what each of the others would be like here
      assert.match(await o.text('.gm-top'), /^BEST FOR THIS COMPUTER .*Q8_0 8 bits a number: as good as the original Fits in memory The largest that fits in memory with room left to train it\. About 7 to 14 words a second \(an estimate\)\. .*Download 4\.4 GB/i);
      const rest = await page.$$eval('.panel:not(.gm-top) .gm-c b', (l) => l.map((e) => e.textContent)); assert.deepEqual(rest, ['F16', 'Q6_K', 'Q5_K_M', 'Q5_K_S', 'Q4_K_M', 'Q4_K_S'], 'the best first, six of them'); await page.click('[data-gm="more"]'); assert.equal((await page.$$('.panel:not(.gm-top) .gm-c')).length, 8);
      assert.equal(await page.$('#dlChip:not([hidden])'), null, 'nothing is on its way');
      await page.click('.gm-top [data-gm="get"]'); await o.has('#dlChip', 'Qwen4 4B Instruct ·'); assert.deepEqual(o.last(/^\/hub\/download$/), { source: 'hf', repo: QWEN, choice: 'Q8_0', open: true, revision: 'c0ffee' });
      await o.has('.gm-top', 'Pause'); await o.fine('downloading');
      // it goes on while something else is on the screen
      await o.go('start'); assert.ok(await page.isVisible('#dlChip')); const a = parseInt((await o.text('#dlChip')).match(/(\d+)%/)[1], 10); await o.until((p) => { const m = /(\d+)%/.exec(document.querySelector('#dlChip').innerText); return !m || +m[1] > p; }, a);
      await page.click('#dlChip'); await page.waitForSelector('.gm-top'); assert.equal(await page.inputValue('#gmQ'), 'qwen4', 'the screen is as it was left');
      await o.until(() => S.struct && document.querySelector('#gmOpening [data-gm="tune"]')); await o.has('#gmOpening', 'is open. What now?'); await o.fine('open'); assert.equal(await page.$('#dlChip:not([hidden])'), null, 'nothing on its way any more');
      assert.ok((await o.toasts()).some((x) => /Qwen4 4B Instruct \(Q8_0\) is here/.test(x)));
      await page.click('[data-gm="tune"]'); await page.waitForSelector('#tn1'); await o.fine('on to Fine-tune');
    });
  }

  test('with the keyboard alone', async (t) => {
    const o = await open(t, { setup: (st) => { st.tune.dlMs = 4000; } }); if (!o) return; const { page } = o, key = (k) => page.keyboard.press(k);
    await key('g'); await page.waitForSelector('.gm-row'); assert.equal(await o.focus(), '#gmQ');
    await page.keyboard.type('smol'); await key('Enter'); await o.has('.gm-list .panel-h', '1 found'); assert.equal(await o.focus(), '#gmQ', 'you can go on typing');
    for (let i = 0; i < 5; i++) await key('Tab'); assert.equal(await o.focus(), '[gm=pick]'); await key('Enter'); await page.waitForSelector('.gm-top'); assert.equal(await o.focus(), '[gm=back]', 'the pressed row is gone; the keyboard goes on from the top of the page');
    for (let i = 0; i < 4 && (await o.focus()) !== '[gm=get]'; i++) await key('Tab'); await key('Space'); await o.has('.gm-top', '%'); await o.until(() => document.activeElement !== document.body);
    for (let i = 0; i < 6 && !(await page.evaluate(() => document.activeElement.dataset.do === 'pause')); i++) await key('Tab'); await key('Enter'); await o.has('#dlChip', 'is paused');
    await page.focus('[data-gm="back"]'); await key('Enter'); assert.equal(await o.focus(), '[gm=pick]', 'back on the row you came from');
  });

  test('pause, go on, one after the other, cancel, and delete', async (t) => {
    const o = await open(t, { view: 'get', setup: (st) => { st.tune.dlMs = 1200; } }); if (!o) return; const { page } = o;
    await model(o, 'qwen4', QWEN); await page.click('.gm-top [data-gm="get"]'); await dl(o, 'running'); await page.click('.panel:not(.gm-top) [data-gm="get"][data-id="Q4_K_M"]');
    await o.has('#gmAside', 'Waiting for the one before'); await o.has('#dlChip', '2 downloads'); await o.fine('two at once');
    const first = () => page.evaluate(() => S.gm.downloads.find((d) => d.choice === 'Q8_0'));
    await page.click('.gm-top [data-do="pause"]'); await o.until(() => S.gm.downloads.find((d) => d.choice === 'Q8_0').state === 'paused'); const at = (await first()).done; assert.ok(at > 0); await o.has('.gm-top', 'paused at'); await o.fine('one paused');
    await o.until(() => S.gm.downloads.find((d) => d.choice === 'Q4_K_M').state !== 'waiting'); await o.until(() => S.gm.downloads.find((d) => d.choice === 'Q4_K_M').state === 'done'); await o.has('#dlChip', 'is paused');
    await page.click('.gm-top [data-do="resume"]'); await o.until(() => ['running', 'checking', 'done'].includes(S.gm.downloads.find((d) => d.choice === 'Q8_0').state)); assert.ok((await first()).done >= at, 'from where it was, not from the start');
    const row = '.gm-dl[data-key="dl:d1"]'; if (await page.$(`${row} [data-do="remove"]`)) { await page.click(`${row} [data-do="remove"]`); await o.until(() => !S.gm.downloads.some((d) => d.choice === 'Q8_0')); }
    // one that is here: off the list, or off the drive
    const two = '.gm-dl[data-key="dl:d2"]'; await page.click(`${two} [data-gm="reveal"]`); assert.match(await page.evaluate(() => window.__shown), /Qwen4-4B-Instruct-Q4_K_M\.gguf$/);
    await page.click(`${two} [data-gm="dl-ask"]`); await o.fine('really delete?'); await page.click(`${two} [data-gm="dl-x"]`); await o.has('#gmAside', 'What you download shows up here'); assert.deepEqual(o.last(/\/remove$/), { files: true });
  });

  test('a download that breaks off says why, keeps what it has, and goes on', async (t) => {
    const why = 'The connection was lost, and 5 more tries didn’t get it back. What is here so far is kept.';
    const o = await open(t, { view: 'get', setup: (st) => { Object.assign(st.tune, { dlMs: 600, dlFail: why, dlNote: 'The connection was lost. Trying again in 4 seconds.' }); } }); if (!o) return; const { page } = o;
    await model(o, 'smol', 'bartowski/SmolLM3-3B-GGUF'); await page.click('.gm-top [data-gm="get"]'); await dl(o, 'failed');
    await o.has('#gmAside', why); await o.has('#dlChip', 'download stopped'); assert.ok(await page.$('#dlChip.bad')); await o.has('.gm-top', 'stopped at 40%'); await o.fine('it broke off'); assert.ok((await o.toasts()).some((x) => x.includes(why)));
    await page.click('#gmAside [data-do="resume"]'); await dl(o, 'done'); await o.until(() => document.querySelector('#dlChip').hidden); await o.has('.gm-top', 'on this computer');
    await page.click('.gm-top [data-gm="open"]'); await o.has('#gmOpening', 'is open. What now?'); assert.match(o.last(/^\/load$/).path, /SmolLM3-3B-Q8_0|SmolLM3-3B-F16/); await o.has('.gm-top', 'open now');
  });

  test('without the internet, and when nothing goes by that name', async (t) => {
    const o = await open(t, { view: 'get', setup: (st) => { st.tune.offline = true; } }); if (!o) return; const { page } = o;
    await o.has('.gm-list', 'There is no connection to huggingface.co'); await o.fine('offline'); o.T.offline = false; await page.click('[data-gm="again"]'); await page.waitForSelector('.gm-row');
    await search(o, 'zebra'); await o.has('.gm-list', 'No model here goes by that'); await o.fine('nothing found'); await page.click('.gm-list a[data-gm="other"]'); await o.has('.gm-list', 'Docker Hub'); assert.equal(await page.getAttribute('[data-gm="source"][data-src="docker"]', 'aria-pressed'), 'true');
    await model(o, 'smollm2', 'ai/smollm2'); assert.match(await o.text('.gm-facts'), /by Docker/); await page.click('.gm-top [data-gm="get"]'); await dl(o, 'done'); assert.equal(o.last(/^\/hub\/download$/).source, 'docker');
    await search(o, 'https://huggingface.co/ggml-org/Qwen4-4B-Instruct-GGUF'); await o.has('.gm-h', QWEN);
    await search(o, 'https://huggingface.co/nobody/nothing'); await o.has('.gm-list', 'Hugging Face has no model'); await o.fine('a link to nothing');
  });

  test('a model whose maker wants a licence accepted', async (t) => {
    const o = await open(t, { view: 'get' }); if (!o) return; const { page } = o, key = 'hf_abcdefSECRET';
    await search(o, 'google/gemma-4-12b-it-qat-q4_0-gguf:Q4_K_M'); await page.waitForSelector('.gm-gate'); await o.fine('gated');
    assert.match(await o.text('.gm-gate'), /ITS MAKER ASKS FOR TWO THINGS FIRST .*Accept the licence.*Give Periscope a token/i); await o.has('.gm-top', 'first the two steps above'); assert.equal(await page.$('[data-gm="get"]'), null); await o.has('.gm-top', 'Q4_K_M', 'the size the link names');
    assert.equal(await page.getAttribute('#gmToken', 'type'), 'password');
    await page.fill('#gmToken', 'nonsense'); await page.press('#gmToken', 'Enter'); await o.until(() => window.__toasts.some((x) => /doesn’t know this token/.test(x))); assert.equal(await page.inputValue('#gmToken'), 'nonsense', 'what you typed stays, to be put right');
    await page.fill('#gmToken', key); await page.click('#gmTok .btn.primary'); await o.has('.gm-gate', 'a token is saved'); await o.has('.gm-gate', 'still waiting for a yes'); await o.fine('a token, but no licence yet');
    o.T.accepted = true; await page.click('.gm-gate [data-gm="retry"]'); await page.waitForSelector('.gm-top [data-gm="get"]'); assert.equal(await page.$('.gm-gate'), null); assert.match(await o.text('#gmBody'), /also understands pictures/);
    assert.ok(!(await page.content()).includes('SECRET') && !(await page.evaluate(() => JSON.stringify(localStorage))).includes('SECRET'), 'the token is on the screen or in the browser’s store nowhere');
  });

  test('no room on the drive: another folder', async (t) => {
    const o = await open(t, { view: 'get', native: false, setup: (st) => { st.tune.noDisk = 2.6e9; } }); if (!o) return; const { page } = o;
    await model(o, 'qwen4', QWEN); await o.has('.gm-top', 'Q3_K_M', 'the best one there is room for'); await o.has('#gmBody', 'The drive has 2.6 GB free, and this needs 4.4 GB: 2.0 GB too little.'); await o.fine('little room');
    await page.click('[data-gm="folder"]'); assert.equal(await o.focus(), '#gmFolder'); await page.fill('#gmFolder', '/nowhere'); await page.press('#gmFolder', 'Enter'); await o.has('#gmAside', 'There is no folder /nowhere'); await o.fine('no such folder');
    o.T.noDisk = null; await page.fill('#gmFolder', '/mnt/big/models'); await page.press('#gmFolder', 'Enter'); await o.has('#gmAside', '212.0 GB free there'); await o.has('.gm-top', 'Q8_0');
    await page.click('[data-gm="folder-back"]'); await o.has('#gmAside', '.periscope/models'); assert.deepEqual(o.last(/^\/hub\/folder$/), { folder: null });
  });

  test('a kind of model Periscope can’t open', async (t) => {
    const o = await open(t, { view: 'get' }); if (!o) return;
    await search(o, 'strange'); await o.page.click('.gm-row'); await o.has('#gmBody .banner.err', 'Periscope can’t open this kind of model yet'); assert.equal(await o.page.$('[data-gm="get"]'), null, 'and nothing to download'); await o.fine('unsupported');
  });

  test('a model that needs converting: downloaded, made ready and opened by itself', async (t) => {
    const o = await open(t, { model: null, setup: (st) => { st.tune.convertMs = 900; } }); if (!o) return; const { page } = o;
    await page.click('#pkGood'); await page.waitForSelector('.gm-row'); await search(o, 'sage'); await o.has('.gm-list .panel-h', '1 found'); await page.check('#gmAny'); await o.has('.gm-list .panel-h', '2 found'); await o.has('.gm-list', 'needs converting'); await o.fine('the list');
    await page.click('.gm-row[data-repo="tiny-lab/Sage-1.7B"]'); await o.has('#gmBody', 'others have made these from it already'); await o.has('.gm-top', 'The original files'); await o.fine('only the original');
    await page.click('.gm-top [data-gm="get"]'); await dl(o, 'done'); await o.has('#dlChip', 'Making Sage-1.7B ready'); await o.has('#gmAside', 'Making a file ready'); await o.fine('being made ready');
    await o.until(() => S.struct && document.querySelector('#gmOpening [data-gm="tune"]')); assert.deepEqual(o.last(/^\/convert$/), { path: '/home/me/.periscope/models/tiny-lab/Sage-1.7B', quant: 'auto' }); assert.match(o.last(/^\/load$/).path, /Sage-1\.7B-Q8_0\.gguf$/); await o.has('#gmAside', 'Make another size…');
  });

  test('making a file ready yourself, in the size you want', async (t) => {
    const o = await open(t, { view: 'get' }); if (!o) return; const { page } = o, at = '/home/me/.periscope/models/tiny-lab/Sage-1.7B';
    await page.evaluate((p) => getGo({ convert: p }), at); await page.waitForSelector('[name="gmQuant"]'); await o.has('.gm-c.on', 'Q8_0 8 bits a number: as good as the original best for this computer'); await o.fine('sizes');
    await page.focus('[name="gmQuant"]:checked'); await page.keyboard.press('ArrowDown'); await o.has('.gm-c.on', 'Q6_K'); await page.fill('#gmConvName', ''); await page.click('[data-gm="convert"]'); await o.until(() => window.__toasts.includes('Give the file a name')); await page.fill('#gmConvName', 'My Sage');
    await page.click('[data-gm="convert"]'); await o.has('#gmAside', 'Ready to open'); assert.deepEqual(o.last(/^\/convert$/), { path: at, quant: 'Q6_K', name: 'My Sage' }); assert.equal(o.posts(/^\/load$/).length, 0, 'a model is open: the new one doesn’t push it aside');
    await o.fine('done'); await page.click('#gmAside [data-gm="open"]'); await o.has('#gmOpening', 'What now?');
    // what can't be: programs in the folder, and a folder that is gone
    await page.evaluate(() => getGo({ convert: '/home/me/models/custom' })); await o.has('#gmBody .banner.err', 'Periscope never runs those'); await o.fine('refused'); assert.equal(await page.$('[data-gm="convert"]'), null);
    await page.evaluate(() => getGo({ convert: '/home/me/gone' })); await o.has('#gmBody .banner.err', 'Was it moved, or is its drive not connected?');
  });

  test('leaving, coming back and loading the page again lose nothing', async (t) => {
    const o = await open(t, { view: 'get', height: 560, setup: (st) => { st.tune.dlMs = 6000; } }); if (!o) return; const { page } = o;
    await search(o, ''); await page.waitForSelector('.gm-row'); await page.evaluate(() => { document.querySelector('#main').scrollTop = 90; }); const y = await page.evaluate(() => document.querySelector('#main').scrollTop);
    await page.click('.gm-row >> nth=1'); await page.waitForSelector('.gm-top'); assert.equal(await page.evaluate(() => document.querySelector('#main').scrollTop), 0); await page.click('[data-gm="back"]'); assert.equal(await page.evaluate(() => document.querySelector('#main').scrollTop), y, 'the list is where it was');
    await page.fill('#gmQ', 'half a tho'); await o.go('atlas'); await o.go('get'); assert.equal(await page.inputValue('#gmQ'), 'half a tho'); assert.ok(await page.$('.gm-row'));
    await model(o, 'qwen4', QWEN); await page.uncheck('#gmOpenIt'); await page.click('.gm-top [data-gm="get"]'); assert.equal(o.last(/^\/hub\/download$/).open, false); await dl(o, 'running');
    // a picture of the page that ticks doesn't move what you are reading, and keeps what you were typing
    await page.fill('#gmQ', 'some'); const top = await page.$eval('.panel:not(.gm-top) .gm-c', (e) => e.getBoundingClientRect().top), n = await page.evaluate(() => S.gm.downloads[0].done); await o.until((v) => S.gm.downloads[0].done > v, n); assert.equal(await page.$eval('.panel:not(.gm-top) .gm-c', (e) => e.getBoundingClientRect().top), top); assert.equal(await page.inputValue('#gmQ'), 'some'); assert.equal(await o.focus(), '#gmQ');
    await page.reload(); await o.has('#dlChip', 'Qwen4 4B Instruct ·'); await page.click('#dlChip'); await page.waitForSelector('.gm-dl'); assert.equal(await page.evaluate(() => S.gm.open), false, 'your choice is remembered');
  });

  test('files dropped on the window', async (t) => {
    const o = await open(t, { view: 'atlas' }); if (!o) return; const { page } = o;
    await page.evaluate(() => { const d = new DataTransfer(); d.items.add(new File(['x'], 'a.gguf')); document.body.dispatchEvent(new DragEvent('dragenter', { dataTransfer: d, bubbles: true })); }); assert.ok(await page.$('body.dropping')); await page.evaluate(() => { const d = new DataTransfer(); d.items.add(new File(['x'], 'a.gguf')); document.body.dispatchEvent(new DragEvent('dragleave', { dataTransfer: d, bubbles: true })); }); assert.equal(await page.$('body.dropping'), null);
    await o.drop(['Sage.safetensors']); await o.has('#gmBody', 'It can’t be made ready.'); assert.match(await o.text('#gmBody .gm-facts'), /home\/me$/);
    await o.drop(['notes.exe']); await o.until(() => window.__toasts.some((x) => /can’t use notes\.exe/.test(x)));
    await o.drop(['faq.csv']); await page.waitForSelector('#tnDraft'); assert.deepEqual(o.last(/^\/data\/read$/), { paths: ['/home/me/faq.csv'] });
    o.st.models.push({ name: 'mine', source: 'file', path: '/home/me/mine.gguf', opens: 'qwen35', supported: true }); await o.drop(['mine.gguf']); await o.until(() => window.__toasts.some((x) => /Opening mine\.gguf/.test(x))); assert.equal(o.last(/^\/load$/).path, '/home/me/mine.gguf');
  });
});
