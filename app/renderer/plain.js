/* Plain-English layer: glossary, per-screen guides and component summaries.
   Loaded before app.js; exposes window.PLAIN. */
'use strict';
(function () {
  // Every term: what it means in plain words, plus an analogy for programmers.
  const GLOSSARY = {
    layer: { name: 'Layer (block)', plain: 'One processing step. The model runs every token through all {L} layers in order, from the bottom (L0) to the top (L{Lm1}). Each layer reads a running "scratchpad" and adds its own notes to it.', code: 'A stage in a {L}-stage pipeline; every stage gets the same mutable state object.' },
    residual: { name: 'Residual stream', plain: 'The shared scratchpad that flows up through the layers: {D} numbers per token. Layers never overwrite it; they each add to it. At the end it gets turned into the next-word prediction.', code: 'A global state vector passed through a middleware chain, where each middleware does state += f(state).' },
    mixer: { name: 'Context reader (attention head)', plain: 'The part of a layer that looks back at earlier words to gather context (for example, linking "it" to the noun it refers to). Each layer has {H} of them working in parallel.', code: 'A function that reads from the history buffer: a learned lookup over previous tokens.' },
    attn: { name: 'Full attention (A)', plain: 'A layer type that can look directly at any earlier word. It is precise but expensive. {ATTN_NOTE}', code: 'Random access into the whole history: O(n) lookups per token.' },
    deltanet: { name: 'Gated DeltaNet (Δ)', plain: 'A cheaper layer type that keeps a compressed running memory instead of re-reading every earlier word. {DN_NOTE}', code: 'Streaming state: a fixed-size accumulator updated per token, instead of re-scanning the array.' },
    kda: { name: 'KDA memory layer (K)', plain: 'A layer that keeps a running memory instead of re-reading the text. Each of its {H} heads has a small grid of numbers it updates with every word, and every number in it fades at its own speed: some remember for a few words, some for thousands. Its cost doesn\'t grow with the length of the text. KDA is short for Kimi Delta Attention.', code: 'Streaming state: a fixed-size accumulator per head, where every cell has its own decay rate.' },
    mla: { name: 'MLA look-back layer (M)', plain: 'A layer that looks back at the earlier words themselves, but keeps a compressed copy of them, so a long text takes far less memory. It is as precise as full attention. MLA is short for multi-head latent attention.', code: 'Random access into the history, with every entry stored compressed and unpacked per head when it is read.' },
    indexer: { name: 'Indexer (for long texts)', plain: 'Once a text is longer than about {BUDGET} tokens, a look-back layer no longer compares a word with every earlier one. A small extra network scores the earlier text in blocks, and only the best blocks are really read.', code: 'An index in front of a full table scan: score the pages, then read only the top ones.' },
    streams: { name: 'Hyper-connection streams', plain: 'This model carries {HC} scratchpads side by side where most models carry one. Before each step they are blended into one for the layer to read; afterwards each gets its own share of what the layer adds. Periscope shows their average, unless it says otherwise.', code: '{HC} state objects per token, with learned merge weights before each stage and learned split weights after it.' },
    engram: { name: 'Engram (a table of short phrases)', plain: 'A huge lookup table the model reads in one layer only (marked ◆). The last few tokens together pick a handful of its rows, which are added to the scratchpad: a quick way to know common phrases and names without working them out. The table stays on your drive, and only the rows needed are read.', code: 'A hash map keyed by the last few tokens, on disk: O(1) reads instead of computing the answer.' },
    streamed: { name: 'Weights read from your drive', plain: 'This model\'s weights needn\'t all fit in this computer\'s memory. Periscope keeps the parts every word needs in memory, and reads the experts a word is sent to from the model file as they are needed, keeping the most recent ones. That is why it is slower than a small model, and why the first words take longest. A fast built-in drive helps; an external one is slower.', code: 'Memory-mapping with your own cache: hot pages stay in RAM, cold ones are paged in from the SSD on demand.' },
    dense_layers: { name: 'Dense layers', plain: 'Layers without experts. In this model it is {DENSE_L}: there every word goes through all the neurons, which Periscope shows as {DN} knowledge groups. The experts start after them.', code: 'Stages with a single handler that runs for every request, before the ones with a dispatcher.' },
    ffn_dense: { name: 'Knowledge group (dense layer)', plain: 'In a layer without experts, every word goes through all of its neurons. Periscope splits them into {DN} equal groups, so you can inspect, label and switch off each one like an expert.', code: 'One big handler that always runs, split into {DN} slices for profiling.' },
    ffn: { name: '{FFN_NAME}', plain: '{FFN_PLAIN}', code: '{FFN_CODE}' },
    neuron: { name: 'Neuron', plain: 'A single pattern detector. It outputs a number that is high when its pattern is present (say, "inside Python code" or "a country name").', code: 'One boolean-ish feature flag, but continuous.' },
    activation: { name: 'Activation', plain: 'How strongly a part of the model responded to the current word. Higher means more involved.', code: 'The return value or "heat" of a function for this input: a profiler sample.' },
    token: { name: 'Token', plain: 'A chunk of text the model reads or writes at once: often a word, part of a word, or a symbol. "is_prime" might be 3 tokens.', code: 'A lexer token.' },
    logit_lens: { name: 'Logit lens', plain: 'Peeks at what the model would answer if it stopped early at each layer. You can watch the right answer "form" as you go up the layers.', code: 'Printing the intermediate result after each pipeline stage, as if it were the final output.' },
    label: { name: 'Function label', plain: 'Periscope\'s best guess at what a part does, found by running sample text (code, math, facts, other languages…) and seeing what it responds to most. Confidence says how clear-cut that was.', code: 'An inferred docstring, written by profiling the function on categorized inputs.' },
    zscore: { name: 'Selectivity (z-score)', plain: 'How much more a part responds to one category than to the others. 0 means no preference; 2+ means strongly specialised.', code: 'How many standard deviations above its normal baseline the function runs for this input type.' },
    confidence: { name: 'Confidence', plain: 'How sure the label is. Under ~40% means "leans this way"; over ~70% means it is clearly specialised. Unlabeled parts respond to everything about equally.', code: 'Signal-to-noise of the profiling result.' },
    induction: { name: 'Induction head', plain: 'A head that spots repeated patterns: if it saw "Harry Potter" earlier and now sees "Harry", it predicts "Potter". This is a key copy/continue mechanism.', code: 'A lookup that finds the last occurrence of the current token and returns what came after it.' },
    freeze: { name: 'Freeze', plain: 'Change how one part behaves while the model runs (turn it off, turn it down, force it on…), without touching the saved model. Undo is instant.', code: 'Monkey-patching or stubbing a function at runtime. The binary on disk is unchanged.' },
    ablate: { name: 'Ablate (turn off)', plain: 'Switch a part off completely to see what breaks. If code answers get worse when you turn off a part, that part matters for code.', code: 'Commenting out a function call to see which tests fail.' },
    mean_ablate: { name: 'Set to average', plain: 'Replace a part\'s output with its typical average output. It is gentler than turning it off, because the rest of the model still gets the "normal" signal.', code: 'Stubbing a function to return its most common value instead of null.' },
    clamp: { name: 'Force on (clamp)', plain: 'Make a part act as if it is strongly triggered on every word. Useful to see what it "pushes" the model towards.', code: 'Hard-coding a feature flag to true.' },
    breakpoint: { name: 'Breakpoint', plain: 'Stop when a condition is true, e.g. "when the code-detector part is above 0.8". Use a name you gave a part (a symbol) in the condition.', code: 'Exactly a conditional breakpoint, evaluated over a recorded run (time-travel debugging).' },
    symbol: { name: 'Symbol', plain: 'A name you give to a part, like "python-detector", so you can find it and use it in breakpoints.', code: 'A debug symbol: a human name for an address.' },
    kl: { name: 'KL divergence', plain: 'One number for how different the model\'s predictions became after your change. 0 = identical; 0.01 = slight; above 1 = very different.', code: 'A diff score between two probability tables.' },
    top1: { name: 'Top-1 agreement', plain: 'How often the changed model still picks the same most-likely next word as the original.', code: 'The percentage of positions where argmax is unchanged.' },
    probe: { name: 'Probe / skill test', plain: 'A small multiple-choice quiz. Periscope checks which answer the model finds most likely, so no grading by hand is needed.', code: 'A unit test suite, scored by which option the model assigns the highest probability.' },
    margin: { name: 'Margin', plain: 'How much more confident the model is in the right answer than in the best wrong one. Bigger = more robust. A drop after a change shows that change hurt the skill, even if accuracy didn\'t move yet.', code: 'The gap between the winning and runner-up scores (in log-probability).' },
    sweep: { name: 'Layer sweep', plain: 'Skips each layer one at a time and re-runs the quiz. Layers whose removal hurts the score most are where the skill lives.', code: 'Bisecting by disabling one pipeline stage at a time.' },
    module: { name: 'Module', plain: 'A saved group of parts that together seem to carry a skill (e.g. the top code parts), so you can boost it, remove it, or try copying it into another model.', code: 'A named set of functions you can export, patch elsewhere, or feature-flag.' },
    steer: { name: 'Steering vector', plain: 'A nudge added to the scratchpad at one layer that pushes the model\'s "mood" toward a topic or style (e.g. more code-like) while it writes. No weights change.', code: 'Injecting a constant bias into the state object at a given pipeline stage.' },
    patch: { name: 'Weight patch', plain: 'Copy the exact numbers for a module\'s parts from this model into another model with the same shape, such as a fine-tune of the same base.', code: 'Cherry-picking a function\'s compiled bytes into another build of the same codebase.' },
    distill: { name: 'Distillation', plain: 'Teaching a different model the skill by example (this model as the teacher). It is the only reliable way across different architectures. Not built yet.', code: 'Re-implementing a feature from its observed behaviour instead of copying code.' },
    tensor: { name: 'Tensor (weight matrix)', plain: 'A grid of learned numbers. Every part of the model is a few of these. Editing them permanently changes the model.', code: 'The compiled binary for a function: a 2-D array of floats.' },
    quant: { name: 'Quantization (Q4_K, Q6_K…)', plain: 'How the numbers are compressed on disk. Q4 is about 4 bits per number. Periscope decompresses them to show and edit them, and saves edited ones uncompressed (F16) so the edit is exact.{QUANT_NOTE}', code: 'A lossy compression format for the weight arrays.' },
    prune: { name: 'Prune', plain: 'Set the smallest numbers in the selection to zero. The model usually barely notices, which shows how much is redundant.', code: 'Dead-code elimination on tiny values.' },
    export: { name: 'Export', plain: '{EXPORT_PLAIN}', code: 'Building a new release artifact from a patched branch.' },
    heatmap: { name: 'Activity heatmap', plain: 'Each row is a layer and each column is a word. Bright = that layer was working hard on that word.', code: 'A flame graph: layers × time.' },
    dense: { name: 'Dense vs mixture of experts', plain: '{DENSE_PLAIN}', code: 'Dense = every handler runs on every request; MoE = a router dispatches each request to a few of many handlers.' },
    expert: { name: 'Expert', plain: 'One small specialist network inside a mixture-of-experts layer. Each layer here has {E} of them, and each word only uses {K}, picked by the router. Periscope treats every expert as one part you can inspect, label and switch off.', code: 'One handler in a pool; only a few handle any given request.' },
    router: { name: 'Router', plain: 'A tiny scorer at the start of each mixture-of-experts layer. It looks at the current word, gives every expert a score, and sends the word to the top {K} of {E}, with more weight to the higher scores.', code: 'A dispatcher that scores every handler and routes the request to the top-k.' },
    sliding: { name: 'Sliding-window attention (S)', plain: 'A cheaper look-back layer that only sees the most recent {W} tokens. Gemma uses five of these for every one full look-back layer (G).', code: 'A ring buffer of the last N items instead of the whole history.' },
    vocab: { name: 'Vocabulary', plain: 'Every token the model knows: {V} of them. At each step it gives every one a probability and writes the most likely one.', code: 'The enum of every possible output symbol.' },
    embedding: { name: 'Embedding', plain: 'The list of {D} numbers a token is turned into before layer 0: its starting "meaning". Layers then add to it.', code: 'A lookup table from token id to a vector.' },
    probability: { name: 'Confidence (probability)', plain: 'How likely the model thinks a word is, from 0% to 100%. All of its options for the next word add up to 100%.', code: 'softmax(logits): a normalised score table.' },
  };

  // Per-screen guide: what it is, an analogy, and things to try.
  const GUIDES = {
    atlas: { title: 'This is a map of the whole model', what: 'Each column is one of the {L} layers (processing steps, bottom to top = left to right). Each small square is one part inside a layer. {ATLAS_TOP} <b>context readers</b> (they look back at earlier words). {ATLAS_ROWS} {ATLAS_NOTE}Colour = what Periscope thinks that part specialises in; grey = no clear specialty.', code: 'Think of it as a module map of a {L}-stage pipeline, with every function tagged by profiling.', steps: ['Click any coloured square: the right panel explains it in plain English.', 'Click a legend chip (e.g. Code) to show only those parts. Notice where they cluster.', 'Switch the colouring to "Activity" after running a trace to see what lit up for a word.'] },
    trace: { title: 'Watch the model think, word by word', what: 'Type a prompt and run it. Periscope records how busy every part was for every word. Click any word in the answer to see which parts were most active for it, and what the model was "planning" to say next at each layer.{TRACE_NOTE}', code: 'A profiler plus a tracer: one recorded execution you can inspect at any point.', steps: ['Run the default prompt, then click a word like "def" in the answer.', 'In "What it was thinking", watch the guess change from noise in early layers to the real next word near the top.', 'Hit ❄ on an active part to turn it off, then rerun and compare the answers.'] },
    debug: { title: 'Debug the model like code', what: 'Set breakpoints on parts ("stop when the code part is very active"), step through the recorded run one layer or one word at a time, and turn parts off to see what changes. The diff at the bottom shows the answer with and without your changes, side by side.', code: 'Time-travel debugging over a recorded run, with stubbing (freezes) and output snapshot diffs.', steps: ['Click "Continue to next hit" to jump to where a breakpoint fires.', 'Use "Step layer" to walk up the stack and watch the guess on the right column form.', 'Freeze a part, then "Run diff" to see exactly which words change.'] },
    skills: { title: 'What is this model good at, and where does that live?', what: 'Short quizzes measure each skill (code, math, facts…). The map shows which layers matter for each one. The list shows the specific parts most tied to the selected skill. "Verify" turns those parts off and re-runs the quizzes to prove they matter.', code: 'A test suite, plus coverage that shows which functions each test depends on.', steps: ['Run the profile once ({PROFILE_TIME}) to get baseline scores.', 'Pick a skill, then "Verify by ablation": that skill\'s margin should drop more than the others.', '"Isolate as module" saves those parts so you can boost or copy them.'] },
    transplant: { title: 'Reuse a skill: boost it, nudge toward it, or copy it', what: 'A module is a saved group of parts behind a skill. You can write a copy of this model with that group turned up or down (amplify), nudge the model toward that skill while it writes (steering, no weights change), or copy the group\'s exact weights into another model of the same shape (patch).', code: 'Feature flags (steer), recompiling with a constant changed (amplify), and cherry-picking into a sibling build (patch).', steps: ['Try Steering → Code at layer {STEER_L}, strength 4, then "Try in Trace" with a non-code prompt.', '{AMP_STEP}', 'Re-run Skills on the result to check that it actually helped.'] },
    strands: { title: 'Teach the model what you liked, and keep the lesson', what: 'Vision records your chats with open models and the moment you accepted an answer (or corrected one). Periscope replays those moments with its hooks on to find which layers the accepted behaviour depends on, then learns a small change to the weights right there. That change is a <b>strand</b>: switch it on, merge it into the weights and export {EXPORT_AS}, or re-fit it onto a different model. PDFs can be added too: each page is read by a vision model and turned into lessons.', code: 'Profile-guided optimisation: run with the profiler on, find the hot paths, recompile just those — and keep the patch as a portable diff.', steps: ['Tick a capture from Vision (and/or add PDFs), name it, and click “Analyse & train”.', 'Open the strand, “Run it live”, and compare answers with and without it.', 'Happy? “Merge into the weights”, then export it from Weights as {EXPORT_AS}. On another model, “Re-fit”.'] },
    workshop: { title: 'Build your own version of a model', what: 'Start from a model file on your disk (a <b>.gguf</b>) and choose what it should know: the official Godot 4.8 docs, books you own, and answers you marked as good in Vision. Periscope writes a plan, then builds your <b>variant</b>. Qwen 3.5, Gemma 3 and Granite MoE get the knowledge written into a copy of their weights. The two big ones, Qwen4 35B-A3B and GLM-5.3-Flash, get a small <b>adapter</b> trained on this computer, a file llama.cpp loads next to the model; that can take hours or days, and the plan says how long first. Both are tested before and after, and kept only if they improved. Any model can also look its answers up in your packs in every chat, and for the two big ones Periscope can write a recipe to train on your DGX Spark or rented GPUs instead. The original file is never changed.', code: 'A build system for models: the model file is the base image, packs are the source, the plan is the Makefile, the scorecard is CI, and the variant is the release artefact, with its recipe kept so you can rebuild on a newer base.', steps: ['Pick your model file in step 1. It tells you straight away how it can be trained here, and for a big one how long that takes.', 'Tick the packs it should know. No packs yet? “Add Godot 4.8 docs”, “More Godot knowledge…” or “Add a book…” first, then “Teach Godot” for game code that Godot itself has checked.', 'Read the plan (or click “Explain with AI”), name your variant and click Build. When a newer model comes out, use “Rebuild on a new model file…”.', 'Run the Godot benchmark before and after, and compare the two reports to see what your variant or LoRA changed.'] },
    weights: { title: 'Edit the actual numbers', what: 'Every part of the model is stored as grids of numbers (tensors). Pick one on the left, select a region or a whole {GROUP}, and turn it off, turn it down, or add noise. The change applies to the running model immediately, so traces and quizzes see it. {EXPORT_GUIDE}', code: 'A hex editor for the model binary, with live reload and a "build release" button.', steps: ['{PICK_STEP}', 'Click "Zero", then go to Skills and run the profile to see the effect.', 'Undo from the edit log at any time.'] },
  };

  // Plain names for headings / controls (technical → plain).
  const NAMES = {
    'Mixer heads': 'Context readers', 'FFN clusters': 'Knowledge groups',
    'Logit lens': 'What it was thinking at each layer', 'Fired on': 'Most active parts for',
    'Activity heatmap · layer × token': 'How busy each layer was, per word', 'Layer stack': 'Layer-by-layer replay',
    'Frozen components': 'Parts you changed', 'Watch': 'Watch values',
    'Capability radar': 'Skill scores', 'Probe suites': 'Skill quizzes',
    'Tensors': 'Weight grids', 'Value distribution': 'Spread of values',
  };
  const MODES_PLAIN = { zero: 'Turn off', mean: 'Set to average', clamp: 'Force on', scale: 'Turn down ×k', amplify: 'Turn up ×k' };

  const CAT_PLAIN = { syntax: 'grammar and sentence structure', lang: 'non-English languages', fact: 'facts about the world (names, places, dates)', code: 'programming code', math: 'numbers and math', reason: 'step-by-step reasoning words ("because", "therefore")', format: 'formatting (lists, headings, JSON)', safety: 'harmful or sensitive requests', circuit: 'tracking patterns in the text itself' };

  function depth(l, L) { const f = l / (L - 1); return f < 0.25 ? 'early (close to the raw words, which usually handle spelling, grammar and simple patterns)' : f < 0.6 ? 'in the middle (where meaning and topic usually get worked out)' : 'late (close to the output, where it usually shapes which word comes next)'; }

  // One-paragraph explanation of a component for the inspector.
  function summary(id, c, lb, ctx) {
    const L = ctx.layers, place = depth(c.l, L);
    const what = c.kind === 'mixer'
      ? ctx.type === 'kda' ? `a <b>context reader</b> in layer ${c.l} of ${L}: it keeps its own small running memory of the text, updated with every word, and reads from that`
        : ctx.type === 'deltanet' ? `a <b>context reader</b> in layer ${c.l} of ${L}: it keeps a running memory of the text and reads from that, instead of looking back at the words`
        : ctx.type === 'mla' ? `a <b>context reader</b> in layer ${c.l} of ${L}: it looks back at the earlier words themselves, through a compressed copy of them`
        : `a <b>context reader</b> in layer ${c.l} of ${L}: it looks back at earlier words to pull in context`
      : ctx.moe ? `an <b>expert</b> in layer ${c.l} of ${L}: one of ${ctx.experts} small specialist networks in that layer. The router only sends a word here when it looks relevant (each word goes to ${ctx.topk} of the ${ctx.experts})`
      : `a <b>knowledge group</b> of ${ctx.groupSize} neurons in layer ${c.l} of ${L}: it recognises patterns and adds information to the model's scratchpad`;
    let s = `This is ${what}. It sits ${place}. `;
    if (lb && lb.expert) s += `In Periscope's test texts it handled about ${Math.round(lb.expert.usage * 100)}% of words. `;
    if (!lb) return s + 'It hasn\'t been labeled yet. Run labeling on the Atlas screen to find out what it responds to.';
    if (lb.circuit && lb.cat === 'circuit') {
      s += lb.circuit.induction > 0.5 ? `It behaves like an <b>induction head</b>: when a phrase repeats, it helps the model continue it the same way as last time (score ${lb.circuit.induction}). ` : `It mostly looks at the word just before the current one (a "previous-word" head, score ${lb.circuit.prev}). `;
    } else if (lb.cat) {
      const conf = lb.conf >= 0.7 ? 'clearly' : lb.conf >= 0.4 ? 'fairly reliably' : 'weakly';
      s += `It ${conf} responds most to <b>${CAT_PLAIN[lb.cat]}</b>. `;
      const ex = (lb.examples || []).filter((x) => x.cat === lb.cat).slice(0, 3).map((x) => `"${String(x.tok).trim() || x.tok}"`);
      if (ex.length) s += `For example, it fired strongly on ${ex.join(', ')}. `;
    } else {
      s += 'It doesn\'t specialise in any of the test categories. It responds to everything about equally, so it is probably general plumbing. ';
    }
    // Direct output effects are only meaningful near the top; earlier layers act through later ones.
    if (lb.promotes && lb.promotes.length && c.l >= 0.75 * (L - 1)) s += `Rough estimate: when it is active it nudges the next word toward ${lb.promotes.slice(0, 3).map((t) => `"${t}"`).join(', ')}. `;
    return s;
  }
  function tryNext(c, lb) {
    if (!lb || !lb.cat) return 'Turn it off (❄ Freeze) and run the diff in Debug. If the answer barely changes, it is not important for that prompt.';
    if (lb.cat === 'circuit') return 'Turn it off and ask the model to repeat a list or continue a pattern. Copying usually gets worse.';
    return `Turn it off (❄ Freeze), then run the Skills profile: the <b>${CAT_PLAIN[lb.cat].split(' (')[0]}</b> score should drop more than the others if this label is right.`;
  }

  // x (big models only): {ffn: {n, kind}, engram, indexer} of this layer.
  function layerBlurb(type, l, L, x) {
    const K = {
      kda: 'a <b>memory</b> layer (KDA): each of its context readers keeps a small running memory, updated with every word, instead of re-reading the text',
      mla: 'a <b>look-back</b> layer (MLA): its context readers look at the earlier words themselves, through a compressed copy of them',
      attn: 'a <b>full look-back</b> layer: its context readers can look directly at any earlier word',
      deltanet: 'a <b>memory-style</b> layer: its context readers keep a compressed running memory instead of re-reading every word (cheaper, and 3 of every 4 layers are like this)',
      local: `a <b>short look-back</b> layer: its context readers only see the last ${ctx.W || 512} tokens (cheaper; 5 of every 6 layers are like this)`,
      global: 'a <b>full look-back</b> layer: its context readers can see the whole conversation (every 6th layer)',
      moe: `a <b>mixture-of-experts</b> layer: after looking back at earlier words, a router sends each word to ${ctx.K} of its ${ctx.E} experts`,
    };
    if (x && x.ffn) {
      const long = x.indexer ? ` In a text of more than about ${ctx.BUDGET} tokens, an indexer first picks which earlier blocks are worth reading.` : '';
      const ex = x.ffn.kind === 'expert', then = ex ? `a router sends the word to ${ctx.K} of its ${x.ffn.n} experts, plus one shared expert that every word uses (the green boxes)` : `the word goes through all of its neurons (the green boxes): this layer is dense, so it has no experts and no router`;
      const eng = x.engram ? ' Before anything else, this layer looks up the last few tokens in the <b>engram</b>, a huge table of short phrases, and adds what it finds to the scratchpads.' : '';
      return `Layer ${l} is ${K[type] || K.attn}.${eng} It pulls in context from earlier words (the blue boxes).${long} Then ${then}. Each step adds its result to the ${ctx.HC > 1 ? `${ctx.HC} scratchpads` : 'shared scratchpad'}. It sits ${depth(l, L)}. Click a box to see or edit that weight grid.`;
    }
    const second = type === 'moe' ? 'routes the word to a few of its experts (the green boxes)' : 'runs its knowledge groups (the green boxes)';
    return `Layer ${l} is ${K[type] || K.attn}. Like every layer, it does two things in order. First it pulls in context from earlier words (the blue boxes), then it ${second}. Each step adds its result to the shared scratchpad. It sits ${depth(l, L)}. Click a box to see or edit that weight grid.`;
  }

  // Model-specific numbers for the text above; app.js calls setModel() when a model loads.
  let ctx = { L: 32, Lm1: 31, D: '2,560', H: 16, FF: '9,216', NF: 24, G: 384, E: 0, K: 0, W: 512, V: '248,320' };
  function setModel(st) {
    const hp = st.hp, f = (n) => Number(n).toLocaleString('en-US'), moe = !!st.moe;
    const types = new Set(st.layers.map((x) => x.type)), big = !!st.big;
    const dense = moe ? st.layers.filter((x) => x.ffn && x.ffn.kind !== 'expert') : [], dn = dense.length ? dense[0].ffn.n : 0;
    const ffnRows = moe ? `experts (only ${st.top_k} of the ${st.experts} in a layer run for any given word)` : 'knowledge groups (they recognise patterns and add facts)';
    const denseL = !dense.length ? '' : dense.length === 1 ? `layer ${dense[0].l}` : `layers ${dense[0].l} to ${dense[dense.length - 1].l}`;
    ctx = {
      L: hp.layers, Lm1: hp.layers - 1, D: f(hp.d_model), H: st.n_mix, FF: f(hp.ffn), NF: st.n_ffn_groups, G: st.ffn_group_size,
      E: st.experts || 0, K: st.top_k || 0, W: hp.sliding_window || 512, V: f(hp.vocab), moe,
      HC: hp.streams || 1, BUDGET: f(hp.sparse_attention_budget || hp.attention_budget || 2048), DENSE_L: denseL, DN: dn || 24,
      DN_NOTE: '3 out of 4 layers in this model are this kind.',
      QUANT_NOTE: big ? ' This model is too large to unpack at once, so it runs in its own compressed form and only what you look at is unpacked.' : '',
      ATLAS_TOP: big ? `At the top are its ${st.n_mix}` : `The top ${st.n_mix} rows are`,
      ATLAS_ROWS: big ? `Below them come the <b>${st.experts} experts</b> of each layer (only ${st.top_k} of them run for any given word), folded into a few columns so that they fit on the screen.` : `The bottom ${st.n_ffn_groups} rows are <b>${ffnRows}</b>.`,
      ATLAS_NOTE: big ? `${denseL ? `In ${denseL} the lower part is ${dn} knowledge groups instead: those layers have no experts. ` : ''}${st.layers.some((x) => x.engram) ? 'The layer marked ◆ also reads a huge table of short phrases, the engram. ' : ''}` : '',
      TRACE_NOTE: big ? ' This model is big enough that every word takes a moment: words arrive one at a time, and you can stop whenever you have seen enough.' : '',
      PROFILE_TIME: big ? 'the time it takes is shown first' : '~25 s', STEER_L: big ? Math.round(0.45 * hp.layers) : 14,
      AMP_STEP: big ? 'Amplify ×1.5 writes a whole copy of this model with the skill turned up.' : 'Amplify ×1.5 builds a new Ollama model you can chat with.',
      EXPORT_AS: big ? 'an adapter for llama.cpp' : 'a new Ollama model',
      EXPORT_PLAIN: big ? 'Save what you changed. What a strand learned becomes an adapter: a small file that llama.cpp loads next to the model file. Weights changed by hand need a full copy of the model. The original is never changed.' : 'Save your edited model as a new Ollama model you can chat with normally (ollama run …). The original is never changed.',
      EXPORT_GUIDE: big ? 'Experts are shown one at a time. Export saves a small adapter (what a strand learned) or a full copy (any change); the original stays untouched.' : 'Export saves a new Ollama model; the original stays untouched.',
      PICK_STEP: big ? 'Pick a tensor whose name ends in _exps and choose the expert by its number (its label says what it does).' : `Pick a ${moe ? 'expert' : 'knowledge group'} from the dropdown (its label says what it does).`,
      ATTN_NOTE: big && types.has('attn') ? 'Every 4th layer in this model is one; on a long text an indexer picks which blocks are worth reading.' : types.has('deltanet') ? 'Every 4th layer in this model is one.' : types.has('local') ? 'In this model every 6th layer is one; the others only look back a limited distance.' : 'Every layer in this model is one.',
      GROUP: moe ? 'expert' : 'knowledge group',
      FFN_NAME: moe ? 'Experts (mixture of experts)' : 'FFN / knowledge group',
      FFN_PLAIN: moe ? `The "knowledge" part of each layer. In this model it is a team of ${st.experts} small expert networks, and a router sends each word to ${st.top_k} of them.${big ? ` One more, the shared expert, works on every word.${denseL ? ` In ${denseL} there are no experts: every word goes through all the neurons.` : ''}` : ''} Each expert is one part you can inspect.`
        : `The "knowledge" part of each layer: ${f(hp.ffn)} neurons that recognise patterns and add facts or features to the scratchpad. Periscope groups them into ${st.n_ffn_groups} groups of ${st.ffn_group_size} neurons that tend to respond to similar things.`,
      FFN_CODE: moe ? 'A pool of handlers behind a dispatcher: each request only runs a few of them.' : 'A big lookup table / pattern matcher: if the input looks like X, write Y into the state.',
      DENSE_PLAIN: moe ? `This model is a mixture of experts: each layer has ${st.experts} specialist sub-networks and a router sends each word to ${st.top_k} of them.${denseL ? ` Only ${denseL} ${dense.length === 1 ? 'is' : 'are'} dense: no experts there, every neuron works on every word.` : ''} Periscope shows which experts every word used.`
        : 'This model is "dense": every word goes through every part. Mixture-of-experts (MoE) models instead route each word to a few specialist sub-networks; open a MoE model (such as Granite MoE, Qwen4 35B-A3B or GLM-5.3-Flash) to see that routing.',
    };
  }
  const fill = (s) => String(s).replace(/\{([A-Za-z0-9_]+)\}/g, (m, k) => (ctx[k] != null ? ctx[k] : m));
  function term(k) { const g = GLOSSARY[k]; return g && { name: fill(g.name), plain: fill(g.plain), code: fill(g.code) }; }
  function guide(v) { const g = GUIDES[v]; return g && { title: fill(g.title), what: fill(g.what), code: fill(g.code), steps: g.steps.map(fill) }; }
  window.PLAIN = { layerBlurb, GLOSSARY, GUIDES, NAMES, MODES_PLAIN, CAT_PLAIN, summary, tryNext, setModel, fill, term, guide, depth };
})();
