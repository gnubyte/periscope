// Tests for "Fine-tune" (renderer/tune.js): each of its four steps, with what a person can do there and what can go wrong: the data
// (files, typed, pasted, a dataset, chats, saved sets), how much, the training as it runs, is stopped, interrupted and gone on with,
// and the result beside the original, used, saved and undone. The engine is the stand-in (stub-tune.js); nothing is trained.
// Loaded from the end of workshop.test.js; on its own: node --test app/tests/tune-screens.js
'use strict';
const { test } = require('node:test');
const assert = require('node:assert/strict');
const { screens, SIZES } = require('./open-screen');

screens('Fine-tune', (open) => {
  const read = async (o, from) => { await o.page.evaluate((f) => { tnRead(f); }, from); await o.until(() => S.tn.draft && !S.tn.draft.busy); };
  const example = async (o) => { await o.page.click('[data-tn="example"]'); await o.page.click('[data-tn="use"]'); await o.has('#tn1', '12 examples to learn from'); };
  const planned = (o) => o.page.waitForSelector('[data-tn="start"]:not([disabled])');
  const taught = async (o) => { await example(o); await planned(o); await o.page.click('[data-tn="start"]'); await o.page.waitForSelector('#tnAsk'); await o.until(() => S.tn.hints && S.tn.hints.list.length); };
  const builds = (o) => o.posts(/^\/strands\/build$/);

  for (const [width, height] of SIZES) {
    test(`the whole path with the example, at ${width} × ${height}`, async (t) => {
      const o = await open(t, { view: 'tune', width, height, setup: (st) => { st.tune.trainMs = 2500; } }); if (!o) return; const { page } = o, step = (i) => page.evaluate((x) => { document.querySelector(`#tn${x}`).scrollIntoView(); }, i);
      const strip = () => page.$$eval('.tn-strip .hstep', (l) => l.map((e) => (e.classList.contains('cur') ? 'now' : e.classList.contains('done') ? 'done' : '-')).join(' '));
      await o.has('#tn1', 'Drop your files here'); await o.fine('step 1, empty'); assert.equal(await strip(), 'now - - -'); await o.has('#tn2', 'after your data');
      await page.click('[data-tn="example"]'); await o.has('#tnDraft', '12 examples'); await o.has('#tnDraft', 'What it learns to answer'); await o.fine('what was read');
      await page.click('[data-tn="use"]'); await o.has('#tn1', '12 examples to learn from'); await planned(o); assert.equal(await strip(), 'done now - -'); await o.fine('step 1, filled'); await step(2); await o.fine('step 2');
      assert.match(await o.text('.tn-ps'), /Quick \d+ to \d+ s .* Balanced 1 to 2 min .* Thorough \d+ to \d+ min/); await o.has('.tn-plan', 'It ends by itself when it has learned them. It takes about 6.1 GB of memory while it runs.'); await o.has('[data-tn="start"]', 'Start teaching · 1 to 2 min');
      await page.click('[data-tn="start"]'); assert.equal(await strip(), 'done done now -'); await o.has('#tn3', 'First Periscope finds out where in the model this belongs'); await o.fine('step 3, beginning');
      const b = builds(o)[0].body; assert.equal(b.name, 'The Blue Heron café'); assert.equal(b.preset, 'balanced'); assert.equal(b.sources.length, 1); assert.deepEqual(b.captures, []);
      // the chart: grows, both lines, a scale that can be read, said in words
      await o.until(() => document.querySelectorAll('#tnChart path').length >= 2 && S.tn.run.data.curve.length > 12); assert.ok(await page.evaluate(() => document.querySelector('#tn3').getBoundingClientRect().bottom <= document.querySelector('#main').getBoundingClientRect().bottom + 90), 'the training is on the screen without scrolling'); await o.fine('step 3, going');
      assert.match(await o.text('#tn3 .tn-big'), /left step \d+ of at most 60 · reads 212 tokens a second/); assert.match(await o.text('.tn-lg'), /mistakes on your examples on examples held back lower is better/); await o.has('.tn-say', 'Its mistakes went from'); assert.match(await page.getAttribute('#tnChart svg', 'aria-label'), /^Its mistakes went from/); assert.ok((await page.$$eval('#tnChart text', (l) => l.map((e) => e.textContent))).includes('steps'));
      const n = await page.evaluate(() => S.tn.run.data.curve.length); await o.until((x) => !S.tn.run.data || S.tn.run.data.curve.length > x, n);
      await page.waitForSelector('#tnAsk'); assert.equal(await strip(), 'done done done now'); await o.fine('finished'); await o.has('#tn4', '7 of 8 It remembers what you taught it.'); await o.has('#tn4', 'Of the ones held back, which it had never seen: 1 of 1.');
      await step(4); await o.fine('step 4'); await page.click('#tn4 summary'); await o.has('#tn4', 'you taught it:'); await o.fine('what it was asked'); await page.click('#tn4 summary');
      // the same question to both
      await o.until(() => S.tn.hints && S.tn.hints.list.length); await page.click('[data-tn="hint"]'); await o.has('.tn-qa', 'The new one The Blue Heron is a small café in Port Ellery'); assert.match(await o.text('.tn-qa'), /^What is the Blue Heron\? THE ORIGINAL I don’t have any information about that place\. THE NEW ONE .* You taught it: The Blue Heron is a small café/i); await o.fine('both answers');
      // kept as an adapter, with the line that serves it
      await page.click('[data-tn="save"]'); await page.waitForSelector('.tn-saved'); assert.match(await o.text('.tn-saved'), /adapter · 21 MB .*\.lora\.gguf Copy Serve it with llama\.cpp llama-server -m .* --lora .* --jinja Copy$/); await page.evaluate(() => { document.querySelector('#main').scrollTop = 1e6; }); await o.fine('saved');
      assert.match(await o.text('#tnAside'), /YOUR FINE-TUNES The Blue Heron café on qwen3\.5-4b 12 examples · remembers 7 of 8 · just now/i);
    });
  }

  test('typing examples with the keyboard alone, and nothing is lost on the way', async (t) => {
    const o = await open(t); if (!o) return; const { page } = o, key = (k) => page.keyboard.press(k), type = (s) => page.keyboard.type(s);
    await key('f'); await page.waitForSelector('#tn1'); await page.focus('#tnTab-files'); await key('ArrowRight'); assert.equal(await o.focus(), '#tnTab-type'); assert.ok(await page.isDisabled('[data-tn="use-typed"]'));
    await key('Tab'); assert.equal(await o.focus(), '#tnQ0'); await type('When do you open?'); await key('Enter'); assert.equal(await o.focus(), '#tnA0'); await type('At 7.'); await key('Shift+Enter'); await type('Not on Mondays.'); await key('Enter'); assert.equal(await o.focus(), '#tnQ1', 'a new line is there already');
    await type('Are dogs'); await o.has('.tn-foot', '1 line still needs its other half'); await o.fine('typing');
    await page.click('.tn-how summary'); await page.fill('#tnSys', 'You are a café.');
    // away, back, and the page loaded again
    await o.go('atlas'); await o.go('tune'); assert.equal(await page.inputValue('#tnQ1'), 'Are dogs'); await page.reload(); await page.waitForFunction(() => S.struct); await o.go('tune'); assert.equal(await page.inputValue('#tnA0'), 'At 7.\nNot on Mondays.'); assert.equal(await page.inputValue('#tnSys'), 'You are a café.');
    await page.focus('#tnQ1'); await key('End'); await type(' allowed?'); await key('Enter'); await type('Yes.'); await page.focus('[data-tn="use-typed"]'); await key('Enter'); await o.has('#tn1', '2 examples to learn from'); assert.equal(await o.focus(), '#tn1', 'the keyboard goes on from the step');
    assert.deepEqual(o.last(/^\/data$/), { rows: [{ question: 'When do you open?', answer: 'At 7.\nNot on Mondays.', system: 'You are a café.' }, { question: 'Are dogs allowed?', answer: 'Yes.', system: 'You are a café.' }], name: 'What I typed' });
    await o.has('.tn-plan', 'With 2 examples it may only learn the sentences by heart'); await page.click('#tnTab-type'); assert.equal(await page.inputValue('#tnQ0'), '', 'used: the boxes are empty again');
    // the settings and the start, still without a mouse
    await planned(o); await page.focus('[name="tnPreset"]:checked'); await key('ArrowLeft'); assert.equal(await page.isChecked('[name="tnPreset"][value="quick"]'), true); await planned(o); await page.focus('[data-tn="start"]'); await key('Enter'); await page.waitForSelector('#tnAsk'); assert.equal(builds(o)[0].body.preset, 'quick');
    // the chart reads itself out step by step
    await page.focus('#tnChart'); await key('Home'); await o.has('.tn-tip', 'your examples'); const a = await o.text('.tn-tip'); await key('ArrowRight'); await key('ArrowRight'); await key('ArrowRight'); assert.notEqual(await o.text('.tn-tip'), a); await key('Escape'); assert.equal(await page.$('.tn-tip'), null);
    await page.focus('#tnAsk'); await type('When do you open?'); await key('Enter'); await o.has('.tn-qa', 'The new one'); assert.equal(await o.focus(), '#tnAsk');
  });

  test('files: what was read, line by line what wasn’t, and what the columns mean', async (t) => {
    const o = await open(t, { view: 'tune' }); if (!o) return; const { page } = o;
    await page.click('[data-tn="pick-files"]'); await page.waitForSelector('#tnDraft'); assert.deepEqual(o.last(/^\/data\/read$/), { paths: ['/home/me/faq.csv'] });
    assert.match(await o.text('.tn-dh'), /^4 examples ?Questions and answers · 6 rows read · 1 left out · 1 twice · the longest is \d+ tokens$/); assert.match(await o.text('.tn-prob'), /1 row couldn’t be used faq\.csv line 7 The answer is empty\./); await o.fine('a table');
    assert.equal(await page.inputValue('[data-col="question"]'), 'question'); assert.equal(await page.inputValue('[data-col="id"]'), ''); assert.equal(await page.inputValue('#tnDraftName'), 'faq');
    await page.click('[data-tn="pv"][data-id="1"]'); await o.has('.tn-pv', 'Where are you?'); await page.check('#tnMarks'); await o.has('.tn-raw', '<|im_start|>assistant'); assert.equal(await o.text('.tn-raw mark'), '14 Quay Street in Port Ellery.<|im_end|>', 'exactly what it is taught'); await o.fine('as the model reads it');
    // columns with other names: a guess, said, and put right
    await read(o, { paths: ['/home/me/odd.csv'] }); await o.has('#tnDraft', 'it took “Betreff” as the question'); await page.selectOption('[data-col="nr"]', 'question'); await o.until(() => !S.tn.draft.busy && S.tn.draft.read.mapping.answer === 'Text'); assert.deepEqual(o.last(/^\/data\/read$/).mapping, { question: ['nr', 'Betreff'], answer: 'Text' });
    await page.selectOption('[data-col="Betreff"]', ''); await o.until(() => !S.tn.draft.busy && S.tn.draft.read.preview[0].turns[0][1] === '1'); await o.fine('columns changed'); await page.click('[data-tn="use"]'); await page.waitForSelector('.tn-src'); assert.deepEqual(o.last(/^\/data$/), { paths: ['/home/me/odd.csv'], name: 'odd', mapping: { question: 'nr', answer: 'Text' } });
    // conversations, a better and a worse answer, documents
    await read(o, { paths: ['/home/me/chats.jsonl'] }); await o.has('.tn-prob', 'chats.jsonl line 2 It isn’t complete JSON'); await o.has('.tn-ex', 'How to behave'); await page.click('[data-tn="pv"][data-id="1"]'); await o.has('.tn-ex', 'Its answer before'); await o.fine('chats');
    await read(o, { paths: ['/home/me/better.jsonl'] }); await o.has('.tn-ex', 'And not Great question!'); await o.fine('pairs');
    await read(o, { paths: ['/home/me/handbook.pdf'] }); await o.has('.tn-ex', 'Text it learns as it is'); await o.fine('a document');
    await read(o, { paths: ['/home/me/none.csv'] }); await o.has('.tn-draft .banner.err', 'There is no file at'); await o.fine('no such file'); await page.click('[data-tn="draft-no"]'); await o.has('#tn1', '2 examples to learn from', 'what was picked before is still there');
  });

  test('pasting, and a plain browser without the app’s own dialogs', async (t) => {
    const o = await open(t, { view: 'tune', native: false }); if (!o) return; const { page } = o, words = 'Q: When do you open?\nA: At 7.\n\nQ: Where are you?\nA: 14 Quay Street.';
    await page.setInputFiles('#tnFile', { name: 'mine.csv', mimeType: 'text/csv', buffer: Buffer.from('question,answer\nWho runs it?,Marta runs it.\n') }); await o.has('#tnDraft', '1 example'); assert.equal(o.last(/^\/data\/read$/).name, 'mine'); await page.click('[data-tn="draft-no"]');
    await page.fill('#tnPath', '/home/me/faq.csv'); await page.press('#tnPath', 'Enter'); await o.has('#tnDraft', '4 examples'); await page.click('[data-tn="draft-no"]');
    await page.click('#tnTab-paste'); await page.fill('#tnPaste', words); await o.go('start'); await o.go('tune'); assert.equal(await page.inputValue('#tnPaste'), words); await o.fine('pasted'); await page.click('[data-tn="read-paste"]'); await o.has('#tnDraft', '2 examples'); assert.equal(await page.inputValue('#tnDraftName'), 'Pasted text'); await page.fill('#tnDraftName', 'Opening hours'); await page.click('[data-tn="use"]'); await o.has('.tn-src', 'Opening hours 2 answers');
    await page.click('#tnTab-paste'); assert.equal(await page.inputValue('#tnPaste'), '');
  });

  test('a dataset from Hugging Face', async (t) => {
    const o = await open(t, { view: 'tune' }); if (!o) return; const { page } = o, get = async (name) => { await page.click('#tnTab-hub'); await page.fill('#tnHubRepo', name); await page.press('#tnHubRepo', 'Enter'); };
    await get('someone/missing'); await o.has('.tn-tab', 'Hugging Face has no dataset “someone/missing” that Periscope may read'); await o.fine('no such dataset');
    // it may be a private one: the token can be given right here
    assert.equal(await page.getAttribute('#tnToken', 'type'), 'password'); await page.fill('#tnToken', 'hf_abcdefSECRET'); await page.press('#tnToken', 'Enter'); await o.until(() => !S.tn.hubJob && S.tn.hubErr && !document.querySelector('#tnToken').value); assert.equal(o.posts(/^\/hub\/token$/).length, 1); assert.equal(o.posts(/^\/data\/hub$/).length, 2); assert.ok(!(await page.evaluate(() => JSON.stringify(localStorage))).includes('SECRET'));
    await page.fill('#tnHubN', '300'); await page.fill('#tnHubRepo', 'https://huggingface.co/datasets/someone/sums'); await page.press('#tnHubRepo', 'Enter'); await o.has('.tn-tab', 'Asking'); await o.fine('on its way'); await o.has('.tn-src', 'someone/sums 200 answers'); assert.deepEqual(o.last(/^\/data\/hub$/), { repo: 'https://huggingface.co/datasets/someone/sums', limit: 300 });
    await o.has('.tn-view', 'These are the first 300 of 8,000 rows'); await o.has('.tn-view', '1 to 20 of 200 rows'); await page.click('[data-tn="page"][data-id="1"]'); await o.has('.tn-view', 'What is 21 plus 22?'); await o.fine('looking through it');
    // rows Periscope can't make sense of by itself: you say what is what
    await get('someone/odd'); await o.has('#tnDraft', 'Say which one is the question'); assert.equal(await page.$('[data-tn="use"]'), null); await o.fine('which column is what?'); await page.selectOption('[data-col="Betreff"]', 'question'); await page.selectOption('[data-col="Text"]', 'answer'); await o.until(() => !S.tn.draft.busy && S.tn.draft.read.examples === 2); await page.click('[data-tn="use"]'); await o.has('#tn1', '202 examples to learn from'); assert.match(o.last(/^\/data$/).paths[0], /someone-odd\.jsonl$/);
  });

  test('looking through the data and changing it', async (t) => {
    const o = await open(t, { view: 'tune' }); if (!o) return; const { page } = o; await example(o);
    await page.click('[data-tn="view"]'); await o.has('.tn-view', '12 rows'); await page.click('[data-tn="edit"][data-id="1"]'); assert.equal(await o.focus(), '#tnEQ'); await o.fine('changing a row'); await page.fill('#tnEA', 'Marta does.'); await page.click('.tn-r.edit .btn.primary'); await o.has('.tn-view', 'Marta does.'); assert.deepEqual(o.last(/\/rows$/), { change: { 1: { question: 'Who runs the Blue Heron café?', answer: 'Marta does.' } } });
    await page.fill('#tnFind', 'dog'); await o.until(() => document.querySelectorAll('.tn-view .tn-r').length === 2); assert.equal(await o.focus(), '#tnFind'); await page.click('[data-tn="row-x"]'); await o.has('.tn-view', '1 row'); assert.deepEqual(o.last(/\/rows$/), { remove: [await page.evaluate(() => TN_EXAMPLE.findIndex((x) => /dog/i.test(x.join(' '))))] }, 'by its place in the whole set'); await o.has('#tn1', '11 examples to learn from');
    await page.fill('#tnFind', 'zebra'); await o.has('.tn-view', 'No row has “zebra” in it.'); await page.fill('#tnFind', ''); await o.has('.tn-view', '11 rows'); await page.click('[data-tn="view"]'); assert.equal(await page.$('.tn-view'), null);
    // left out, used again, deleted
    await page.click('[data-tn="unpick"]'); await o.has('#tn2', 'after your data'); await page.click('#tnTab-saved'); await o.has('.tn-pick', 'The Blue Heron café 11 answers'); await page.check('[data-set]'); await o.has('#tn1', '11 examples to learn from'); await o.fine('used before'); await page.click('[data-tn="set-x"]'); await o.has('[data-tn="set-x"]', 'Really delete it?'); assert.equal(o.posts(/\/delete$/).length, 0); await page.click('[data-tn="set-x"]'); await o.has('#tn1', 'what it should learn'); assert.equal(o.posts(/^\/data\/[^/]+\/delete$/).length, 1);
  });

  test('chats from Vision', async (t) => {
    const o = await open(t, { view: 'tune' }); if (!o) return; const { page } = o;
    await page.click('#tnTab-chats'); await o.has('.tn-pick', 'Movement for my platformer'); await page.check('[data-cap]'); await o.has('#tn1', '11 examples to learn from'); await o.fine('chats'); await planned(o); await page.click('[data-tn="start"]'); await page.waitForSelector('#tnAsk'); assert.equal(builds(o)[0].body.captures.length, 1); assert.deepEqual(builds(o)[0].body.sources, []);
  });

  test('PDFs on the Strands page: a reader elsewhere gets them only after a yes', async (t) => {
    const o = await open(t, { view: 'strands' }); if (!o) return; const { page } = o, sent = () => o.posts(/^\/strands\/documents\/pdf$/);
    o.T.reader = { base_url: 'https://api.example.com/v1', model: 'big-reader', api_key: '', saved: true };
    await page.evaluate(() => { window.periscope = { ...(window.periscope || {}), pickPdfs: async () => ['/home/me/Notes 2024.pdf'] }; return loadStrands(); });
    await page.click('#addPdfs'); await o.has('.ws-modal', 'would be read by big-reader at api.example.com, which is not on this computer'); await o.has('.ws-modal', '“Notes 2024.pdf”');
    await page.click('.ws-modal [data-ask="0"]'); await page.waitForTimeout(80); assert.equal(sent().length, 0, 'nothing was sent');
    await page.click('#addPdfs'); await page.click('.ws-modal [data-ask="1"]'); await o.until(() => !document.querySelector('.ws-modal')); await page.waitForTimeout(150);
    assert.deepEqual(sent().map((x) => (x.body || x.b || x[1]).allow_hosted), [true]);
  });

  test('questions written from documents: by whom, and only with a yes when that is somewhere else', async (t) => {
    const far = { base_url: 'https://api.example.com/v1', model: 'big-reader', api_key: '', saved: true }, near = { ...far, base_url: 'http://127.0.0.1:11434/v1', model: 'qwen3-vl:8b' };
    const o = await open(t, { view: 'tune' }); if (!o) return; const { page } = o, again = async (r) => { o.T.reader = r; await page.evaluate(() => tnLoad()); };
    await read(o, { paths: ['/home/me/scan.pdf'] }); await o.has('.tn-prob', 'There is no text on pages 1, 2, 3'); assert.equal(await page.$('[data-tn="use"]'), null); await o.fine('a scan'); await page.click('[data-tn="pages"]'); await o.until(() => window.__toasts.some((x) => /No model is set to read pictures yet/.test(x)));
    await again(near); await page.click('[data-tn="pages"]'); await o.has('.tn-src', 'scan 1 piece of text'); assert.deepEqual(o.last(/^\/data\/pages$/), { paths: ['/home/me/scan.pdf'], name: 'scan' });
    await again(far); await page.click('[data-tn="questions"]'); await o.has('.ws-modal', 'would be written by big-reader at api.example.com, which is not on this computer'); await o.fine('may it be sent?'); await page.keyboard.press('Escape'); await page.waitForTimeout(80); assert.equal(o.posts(/\/questions$/).length, 0, 'nothing was sent'); assert.equal(await o.focus(), '[tn=questions]');
    await page.click('[data-tn="questions"]'); await page.click('[data-ask="1"]'); await o.has('.tn-view', '2 questions written. One says something that isn’t in the text'); assert.deepEqual(o.last(/\/questions$/), { per_page: 3, allow_hosted: true }); await o.has('.tn-view', 'look at this one: 12 isn\'t in the text'); await o.fine('look through them'); await page.click('[data-tn="all"]'); await o.has('.tn-view', '3 rows');
  });

  test('how much: your own settings, and what doesn’t fit', async (t) => {
    const o = await open(t, { view: 'tune' }); if (!o) return; const { page } = o; await example(o); await planned(o); assert.deepEqual(o.posts(/^\/strands\/plan$/).map((x) => x.body.preset), ['balanced', 'quick', 'thorough'], 'each is asked once');
    await page.click('.tn-adv summary'); assert.equal(await page.getAttribute('#tnA-rank', 'placeholder'), '16', 'what would be used is in the box'); await page.fill('#tnA-batch', '64'); await o.has('.tn-w', 'This may not fit in this computer\'s memory: about 41.0 GB are needed'); assert.ok(await page.isEnabled('[data-tn="start"]'), 'it goes on more slowly then: yours to decide'); await page.fill('#tnA-rank', '999'); await o.has('.tn-why', 'A rank is a number from 1 to 256.'); assert.ok(await page.isDisabled('[data-tn="start"]')); await page.fill('#tnA-rank', ''); await page.evaluate(() => document.querySelector('#tn2').scrollIntoView()); await o.fine('too much');
    assert.equal(await page.$('[name="tnPreset"]:checked'), null); assert.equal(await page.evaluate(() => document.querySelector('#tnAdv').open), true, 'it stays unfolded');
    await page.fill('#tnA-batch', '2'); await page.fill('#tnA-lr', '2e-4'); await page.fill('#tnA-hold_out', '20'); await page.fill('#tnA-rounds', '5'); assert.ok(await page.isChecked('[name="tnHow"][value="rounds"]')); await page.selectOption('#tnA-targets', 'mixer'); await o.until(() => tnPlanOf('custom') && tnPlanOf('custom').r); await planned(o);
    await o.go('start'); await o.go('tune'); await page.click('.tn-adv summary'); assert.equal(await page.inputValue('#tnA-lr'), '2e-4'); await page.click('[data-tn="start"]'); await page.waitForSelector('#tnAsk'); const b = builds(o)[0].body; delete b.sources; assert.deepEqual(b, { captures: [], lr: 0.0002, batch: 2, hold_out: 0.2, rounds: 5, targets: 'mixer', name: 'The Blue Heron café' });
    await page.click('#tn2 [data-tn="change"]'); await page.click('[data-tn="preset-back"]'); assert.ok(await page.isChecked('[name="tnPreset"][value="balanced"]'));
  });

  test('leaving while it trains, and loading the page again', async (t) => {
    const o = await open(t, { view: 'tune', setup: (st) => { st.tune.trainMs = 5000; } }); if (!o) return; const { page } = o; await example(o); await planned(o); await page.click('[data-tn="start"]'); await o.until(() => S.tn.run && S.tn.run.data);
    await o.go('atlas'); await page.waitForTimeout(300); await o.go('tune'); await o.has('#tn3', 'left'); assert.ok(await page.$('#tnChart path'), 'the chart is there at once'); assert.equal(builds(o).length, 1);
    await page.reload(); await page.waitForFunction(() => S.struct); await o.go('tune'); await o.has('#tn3', 'step'); assert.match(await o.text('#tn3 .panel-h'), /The Blue Heron café/); await o.fine('picked up again');
    await page.waitForSelector('#tnAsk'); await o.has('#tn4', '7 of 8'); assert.equal(builds(o).length, 1);
    await page.reload(); await page.waitForFunction(() => S.struct); await o.go('tune'); await page.waitForSelector('#tnAsk'); assert.ok(await page.$('#tnChart path'), 'a finished one keeps its chart');
  });

  test('another model isn’t opened over one that is being taught', async (t) => {
    const o = await open(t, { view: 'tune', native: true, setup: (st) => { st.tune.trainMs = 6000; } }); if (!o) return; const { page } = o; await example(o); await planned(o); await page.click('[data-tn="start"]'); await o.until(() => S.tn.run && S.tn.run.data);
    await page.click('#modelPill'); await page.waitForSelector('.picker [data-load]:enabled'); await page.click('.picker [data-load]:enabled >> nth=-1'); await o.until(() => window.__toasts.some((x) => /is being taught/.test(x) && /then open the other model/.test(x))); assert.equal(o.posts(/^\/load$/).length, 0); assert.ok(await page.evaluate(() => !!S.struct && tnRunning()));
    await page.keyboard.press('Escape'); assert.equal(await page.$('.picker'), null, 'Escape closes the picker'); assert.equal(await o.focus(), '#modelPill'); await o.go('tune'); await page.waitForSelector('#tnAsk'); await page.click('#modelPill'); await page.waitForSelector('.picker [data-load]:enabled'); await page.click('.picker [data-load]:enabled >> nth=-1'); for (let i = 0; i < 40 && !o.posts(/^\/load$/).length; i++) await page.waitForTimeout(100); assert.equal(o.posts(/^\/load$/).length, 1, 'when it is finished it opens');
    await page.keyboard.press('Escape'); await page.waitForFunction(() => S.struct && !document.querySelector('.picker')); await page.focus('#modelPill'); await page.keyboard.press('Enter'); await page.waitForSelector('.picker'); await o.until(() => document.activeElement.id === 'pkQ'); await o.fine('the list of models, with the keyboard');
  });

  test('stop and keep it; go on later', async (t) => {
    const o = await open(t, { model: 'llama', view: 'tune', setup: (st) => { st.tune.trainMs = 6000; } }); if (!o) return; const { page } = o, going = () => o.until(() => S.tn.run && S.tn.run.data && S.tn.run.data.step > 6); await example(o); await planned(o); await page.click('[data-tn="start"]'); await going();
    await page.click('[data-tn="later"]'); await o.has('#tn3', 'stopped after'); assert.equal(await page.$('#tnAsk'), null); assert.match(await o.text('#tn3'), /The Blue Heron café stopped after \d+ of 60 steps, just now\. What it had learned by then is kept\. Go on from there/); await o.has('#tnAside', 'Not finished'); await o.fine('for later');
    // the app was closed in between
    await page.reload(); await page.waitForFunction(() => S.struct); await o.go('tune'); await o.has('#tn3', 'stopped after'); const n = +/stopped after (\d+)/.exec(await o.text('#tn3'))[1]; await page.click('#tn3 [data-tn="goon"]'); await going(); assert.ok(await page.evaluate(() => S.tn.run.data.step) >= n, 'from where it was'); assert.equal(o.posts(/^\/strands\/resume$/).length, 1);
    await page.click('[data-tn="stop"]'); await page.waitForSelector('#tnAsk'); await o.has('#tn3', 'Stopped after'); await o.has('#tn4', 'of at most 60 steps'); assert.equal(await page.$('.tn-rep'), null, 'it wasn’t asked anything, so nothing is claimed'); await o.fine('stopped and kept'); assert.ok((await o.toasts()).some((x) => /stopped, and what it learned is kept/.test(x)));
  });

  test('a model whose training the engine can’t go on with later: stopping keeps what there is', async (t) => {
    const o = await open(t, { view: 'tune', setup: (st) => { st.tune.trainMs = 6000; } }); if (!o) return; const { page } = o; await example(o); await planned(o); await page.click('[data-tn="start"]'); await o.until(() => S.tn.run && S.tn.run.data && S.tn.run.data.step > 12);
    assert.equal(await page.$('[data-tn="later"]'), null, 'not offered'); await page.click('[data-tn="stop"]'); await page.waitForSelector('#tnAsk'); await o.has('#tn3', 'Stopped after'); await o.has('#tnAside', 'The Blue Heron café');
  });

  test('a training that fails, and one that didn’t learn enough', async (t) => {
    const why = 'The model ran out of memory, even with one example at a time.', o = await open(t, { view: 'tune', setup: (st) => { Object.assign(st.tune, { trainError: why, remembers: '2 of 8' }); } }); if (!o) return; const { page } = o; await example(o); await planned(o); await page.click('[data-tn="start"]');
    await o.has('#tn3 .banner.err', why); await o.has('#tn3', 'Nothing was changed.'); await o.fine('it failed'); await page.click('#tn3 [data-tn="change"]'); await o.has('#tn1', '12 examples to learn from', 'everything is still there'); await page.waitForSelector('.tn-adv'); o.T.trainError = null;
    await planned(o); await page.click('[data-tn="start"]'); await page.waitForSelector('#tnAsk'); await o.has('.tn-rep', '2 of 8 It hasn’t learned it yet.'); await o.has('#tn4', 'more examples, with the same things asked in other words'); await page.evaluate(() => document.querySelector('#tn4').scrollIntoView()); await o.fine('it learned little');
    await page.click('#tn4 [data-tn="again"]'); await o.has('#tn1', '12 examples to learn from'); assert.equal(await page.inputValue('#tnName'), 'The Blue Heron café 2'); await page.click('#tnTab-type'); await page.fill('#tnQ0', 'Who bakes?'); await page.fill('#tnA0', 'Marta bakes.'); await page.click('[data-tn="use-typed"]'); await o.has('#tn1', '13 examples to learn from'); await planned(o); await page.click('[data-tn="start"]'); await o.until(() => S.tn.all.strands.length === 2); assert.equal(builds(o)[2].body.sources.length, 2);
  });

  test('how strongly, on and off', async (t) => {
    const o = await open(t, { view: 'tune' }); if (!o) return; const { page } = o, slide = (v) => page.$eval('#tnK', (e, x) => { e.value = x; e.dispatchEvent(new Event('input', { bubbles: true })); e.dispatchEvent(new Event('change', { bubbles: true })); }, String(v)); await taught(o);
    await o.has('.tn-use', 'On. Everything in Periscope now runs with it.'); await slide(0.5); await o.has('.tn-k', '0.5 a hint of it'); await o.has('.tn-use', 'at strength 0.5'); assert.deepEqual(o.last(/\/apply$/), { mode: 'live', k: 0.5 });
    await slide(0); await o.has('.tn-k', 'the original'); await page.fill('#tnAsk', 'When does the Blue Heron open?'); await page.press('#tnAsk', 'Enter'); await o.has('.tn-qa', 'strength 0.0'); await o.until(() => !S.tn.asking); assert.equal(o.last(/\/try$/).k, 0); assert.ok(await page.$eval('[data-tn="save"]', (e) => e.disabled)); await o.has('#tn4', 'there is nothing to save');
    await page.click('[data-tn="undo"]'); await o.has('.tn-use', 'Off. The model answers as it did before.'); assert.equal(o.last(/\/apply$/).mode, 'off'); await slide(1.5); await o.has('.tn-k', 'may get odd'); assert.equal(o.posts(/\/apply$/).filter((x) => x.body.mode === 'live').length, 2, 'the slider turns nothing on by itself'); await page.click('[data-tn="on"]'); await o.has('.tn-use', 'at strength 1.5'); await o.fine('on again');
  });

  test('the slider moved faster than the engine answers', async (t) => {
    const o = await open(t, { view: 'tune' }); if (!o) return; const { page } = o; await taught(o); let n = 0, at = 0, most = 0;
    await page.route(/\/apply$/, async (r) => { at++; most = Math.max(most, at); const wait = n++ ? 20 : 700; await new Promise((ok) => setTimeout(ok, wait)); await r.continue().catch(() => {}); at--; });
    await page.focus('#tnK'); for (let i = 0; i < 6; i++) await page.keyboard.press('ArrowLeft'); await o.has('.tn-k', '0.4'); await o.until(() => !S.tn.applying); await o.has('.tn-use', 'at strength 0.4'); assert.equal(o.last(/\/apply$/).k, 0.4); assert.equal(most, 1, 'one at a time'); assert.ok(n < 4, `${n} requests for six presses`); assert.equal(await o.focus(), '#tnK'); await o.fine('moved quickly');
  });

  test('a slow model: how long asking both takes is said once, not before every question', async (t) => {
    const o = await open(t, { view: 'tune', model: 'k3' }); if (!o) return; const { page } = o; await taught(o);
    await page.fill('#tnAsk', 'When does the Blue Heron open?'); await page.press('#tnAsk', 'Enter'); await page.waitForSelector('#askTime'); await o.fine('how long'); await page.click('#askTime [data-ask="0"]'); assert.equal(await page.$('.tn-q'), null, 'not now is not at all'); assert.equal(o.posts(/\/try$/).length, 0);
    await page.press('#tnAsk', 'Enter'); await page.waitForSelector('#askTime'); await page.keyboard.press('Enter'); await o.has('.tn-qa', 'The new one'); await o.until(() => !S.tn.asking); await page.press('#tnAsk', 'Enter'); await o.until(() => document.querySelectorAll('.tn-q').length === 2 && !S.tn.asking); assert.equal(await page.$('#askTime'), null); assert.equal(o.posts(/\/try$/).length, 2);
  });

  test('keeping it: a full copy in the size you want, and Ollama', async (t) => {
    const o = await open(t, { view: 'tune', setup: (st) => { st.noOllama = true; } }); if (!o) return; const { page } = o; await taught(o);
    await page.check('[name="tnSave"][value="full"]'); await o.until(() => document.querySelectorAll('#tnQuant option').length > 1); assert.deepEqual(await page.$$eval('#tnQuant option', (l) => l.map((e) => e.textContent)), ['the same as now (Q4_K_M, 2.7 GB)', 'Q3_K_M, about 2.1 GB']); await page.selectOption('#tnQuant', 'Q3_K_M'); await o.has('#tn4', 'loses more than making it from the original'); await o.fine('a size');
    await page.fill('#tnSaveName', ''); await page.click('[data-tn="save"]'); await o.until(() => window.__toasts.includes('Give it a name first')); assert.equal(await o.focus(), '#tnSaveName'); await page.fill('#tnSaveName', 'heron'); await page.click('[data-tn="save"]'); await o.has('#tn4', 'Saving…'); await o.fine('saving'); await o.has('.tn-saved', 'heron-Q3_K_M.gguf'); assert.deepEqual(o.last(/\/adapter$/), { form: 'full', name: 'heron', k: 1, quant: 'Q3_K_M' });
    await page.click('.tn-saved [data-tn="reveal"]'); assert.match(await page.evaluate(() => window.__shown), /heron-Q3_K_M\.gguf$/);
    await page.check('[name="tnSave"][value="ollama"]'); await page.selectOption('#tnQuant', 'same'); await page.click('[data-tn="save"]'); await o.has('.tn-saved', 'Ollama isn’t installed here'); assert.ok(!(await o.text('.tn-saved')).includes('ollama run'), 'nothing is said to be where it isn’t'); await o.fine('no Ollama'); o.st.noOllama = false; await page.click('[data-tn="save"]'); await o.has('.tn-saved', 'ollama run heron'); assert.deepEqual(o.last(/\/adapter$/), { form: 'full', name: 'heron', k: 1, register: true }); await page.evaluate(() => { document.querySelector('#main').scrollTop = 1e6; }); await o.fine('two copies');
    // stopped half-way
    o.T.saveMs = 5000; await page.click('[data-tn="save"]'); await page.click('#tn4 .tn-jl [data-jobstop]'); await o.has('#tn4 p.err', 'Stopped. Nothing was saved.');
    // an engine that can’t do either: the page says what really came out
    o.T.plainSave = true; await page.selectOption('#tnQuant', 'Q3_K_M'); await page.fill('#tnSaveName', 'plain'); await page.click('[data-tn="save"]'); await o.has('.tn-saved', 'can’t save a fine-tune as Q3_K_M yet'); await o.has('.tn-saved', 'Ollama hasn’t got it'); assert.ok(!(await o.text('.tn-saved')).includes('ollama run')); await o.fine('what really came out');
  });

  test('earlier ones: opened again, taught more, deleted, and started afresh', async (t) => {
    const o = await open(t, { view: 'tune' }); if (!o) return; const { page } = o; await taught(o); await page.click('[data-tn="new"]'); await o.has('#tn1', 'Drop your files here'); assert.equal(await page.$('#tnAsk'), null); await o.has('#tnAside', 'remembers 7 of 8'); await o.fine('a new one');
    await page.click('#tnAside [data-tn="open"]'); await page.waitForSelector('#tnAsk'); await o.has('#tn1', '12 examples'); assert.ok(await page.$('#tnChart path')); await page.click('#tnAside [data-tn="again"]'); await o.has('#tn1', '12 examples to learn from');
    await page.click('#tnAside [data-tn="delete"]'); await o.has('#tnAside [data-tn="delete"]', 'Really?'); await o.fine('really?'); await page.click('#tnAside [data-tn="delete"]'); await o.has('#tnAside', 'What you teach shows up here'); assert.equal(o.posts(/^\/strands\/[^/]+\/delete$/).length, 1); await o.has('#tn1', '12 examples to learn from', 'its data stays');
  });

  test('without a model: the data first, then which model', async (t) => {
    const o = await open(t, { model: null }); if (!o) return; const { page } = o; await page.click('#goWorkshop'); await o.go('tune'); await example(o); await o.has('#tn2', 'Which model should learn this?'); await o.fine('which model?'); await page.click('[data-tn="get-model"]'); await page.waitForSelector('#gmQ'); await o.go('tune');
    await page.click('[data-tn="open-model"]'); await page.waitForSelector('.picker'); o.engine.open('qwen35', true); await page.waitForFunction(() => S.struct && !document.querySelector('.picker'), null, { timeout: 20000 }); await planned(o); await o.has('#tn2', 'on qwen3.5-4b'); await o.has('#tn1', '12 examples to learn from'); await o.fine('ready');
  });

  test('every other kind of model can be taught here', async (t) => {
    for (const kind of ['k3', 'mamba']) { const o = await open(t, { model: kind, view: 'tune' }); if (!o) return; await example(o); await planned(o); await o.fine(`${kind}, step 2`); await o.page.click('[data-tn="start"]'); await o.page.waitForSelector('#tnAsk'); await o.fine(`${kind}, step 4`); }
  });
});
