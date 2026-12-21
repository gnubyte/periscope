# Periscope

A desktop app (macOS and Windows) for opening up a local LLM. You can map its structure, label what its parts do, trace a chat through it, freeze parts like debug symbols, measure its skills, edit weights, and move a skill's components into another model.

It reads GGUF weights straight from disk and runs them in a hookable PyTorch reimplementation, so every head, neuron cluster and expert can be watched and changed. Three model families run today, each checked against Ollama's own output:

| Family | Example | Kind | What you can see |
|---|---|---|---|
| Qwen 3.5 | `qwen3.5:4b` | hybrid: DeltaNet "running summary" layers + full attention every 4th layer | heads, 24 neuron clusters per layer |
| Gemma 3 | `gemma3:1b` | dense: sliding-window layers + a global layer every 6th | heads, 24 neuron clusters per layer |
| Granite MoE | `granite3.1-moe:1b` | mixture of experts: 32 experts per layer, the router picks 8 per word | heads, every expert, which experts each word was routed to |

### Where models come from

The picker lists:
- **Ollama:** every model you've pulled.
- **Other apps' downloads:** GGUF files that other apps have downloaded, found automatically in the Hugging Face cache, Atomic Chat, Jan, LM Studio, GPT4All and llama.cpp's cache.
- **Your own files and folders:** use **Open a model file…** to open any `.gguf` from anywhere, or **Add a folder of models…** to keep a folder in the list.

Files converted by llama.cpp (what you get from Hugging Face) and by Ollama both work, and any size in a supported family runs. For example, a Hugging Face `Qwen3.5-2B-Q4_K_M.gguf` works alongside Ollama's `qwen3.5:4b`. Models that can't run here are still listed, with the reason in plain words:
- an unsupported family
- too big for this machine's memory
- split into several files
- a Hugging Face download that is only in `.safetensors` format

Greedy output matches Ollama token for token on the test prompts. On Granite, where a near-tie can flip, Periscope's full-precision log-probabilities equal the ones Ollama reports (0.6259 vs 0.3739 at the divergence point); the int8 weights it runs with can flip such near-ties.

```
app/      Electron shell + UI (renderer/)
engine/   Python engine: GGUF loader, hookable model, labeling, skills, edits, export (FastAPI on 127.0.0.1)
mockup/   the approved GUI mockup (simulated data)
```

## What works today

| Screen | What it does |
|---|---|
| **Start** | The default screen, a guided walkthrough for people who have never looked inside an LLM. A 60-second explainer uses the open model's real numbers. You ask a question (or pick a suggestion), then click any word of the answer to see **how it chose that word**: its confidence after every layer, the layer where it made up its mind, what it was guessing along the way, the busiest parts (with names once the model is mapped), and on MoE models the expert that did the most work in each layer. One-click experiments re-ask the question with one change (turn off the busiest part, skip the decision layer, block an expert, nudge toward a topic) and show both answers side by side with the differences marked and a plain verdict. |
| **Atlas** | Every block as a grid of context readers (heads) plus 24 neuron clusters, or one cell per expert on MoE models. Colour shows the function label, the activation on the selected token, or freezes. Click a layer to see its real tensors. Layers can be bypassed. |
| **Labeling** | Runs a built-in 8-category corpus through the model (6–45 s on an M4, see below). The Start screen calls this **Map the model**. It scores every neuron's selectivity, regroups each layer's FFN neurons into 24 functional clusters (on MoE models each expert is labeled as a unit instead), detects induction and previous-token heads, and computes output effects with direct logit attribution. The model can also name a component itself. Labels carry confidence; unlabeled components are shown as unlabeled, not guessed. |
| **Trace** | Generates with hooks on: tokens, a layer × token activity heatmap, the top components that fired per token, and a logit lens. On MoE models it adds a routing panel (which 8 of 32 experts each layer used for the selected word, sized by share of the work) and an expert-usage chart for the whole run. |
| **Debug** | Breakpoints such as `act(L15.H13) > 0.8 && layer >= 10`, `token == " def"`, `cat(code) > 0.5`, using named symbols. Step by token or layer through a recorded pass, with a layer stack and watch expressions. Freeze modes are zero, mean, clamp ("pin on"), scale and amplify. A baseline-vs-patched output diff reports KL and changed tokens. |
| **Skills** | Multiple-choice probe suites scored by log-probability: code, math, reasoning, facts, multilingual, instruction following, safety, grammar. Shows a radar with and without freezes, where each skill lives (selectivity, or a causal layer-bypass sweep), the components most responsible, verify-by-ablation, and "isolate as module". |
| **Transplant** | Modules (lists of components) can be applied in three ways: a weight patch into a same-shape model, amplify ×k into a copy of this model, or a runtime steering vector. Builds are registered with Ollama. |
| **Weights** | A browser for every tensor (expert tensors are shown one band per expert), with original/edited/diff views and a histogram. Select a region or a functional neuron cluster, then zero, scale, prune, add noise or mean-fill. Edits apply live and are saved with the project. Export writes a new GGUF (edited tensors as F16, everything else copied byte for byte) and runs `ollama create`. The original model is never modified. |

| **Strands** | Weights learned from what a person actually accepted. Pick conversations [Vision](https://github.com/gnubyte/vision) recorded (each answer, and the point the person accepted or corrected it) and PDFs (each page read by a vision model, which also writes questions from it). Periscope replays the evidence with its hooks on: a gradient probe finds the projections the accepted behaviour pulls on, the recorder finds the heads and neuron clusters the accepted answers use, and corrected→accepted pairs give a steering direction. It then trains a low-rank delta (LoRA) on just those projections — next-token loss on accepted answers and document text, DPO on the pairs — with the base weights frozen. A strand runs live (on/off, any strength), merges into the weights as an edit (Export then writes the GGUF and Ollama model), applies as-is to a model of the same shape, and re-fits from its own evidence on any other model. Strands export and import as `.strand` files. |

Project state (symbols, freezes, breakpoints, edits, modules, labels, skill results) is saved per model under the app's data folder.

## Knowledge packs: teaching your private models

A **knowledge pack** is what you want your own models to know (facts) and how you want them to answer
(behaviours), kept as plain JSON files in `~/KnowledgePacks/<pack>/` ([format](docs/knowledge-packs.md)).
[Vision](https://github.com/gnubyte/vision) writes to the same folder: an answer you mark right, `/teach <fact>`, or
the chat's model proposing what to keep. Periscope turns packs into tested, permanent changes to a model:

1. **Evidence → pack.** Import Vision captures, PDFs (read page by page by a vision model) or notes; a **teacher**
   model proposes facts, each tied to a verbatim quote, and you confirm them. The teacher is any OpenAI-compatible
   endpoint — usually Vision's local API server, which reaches every model you've set up in Vision by name, so a
   big hosted model does the reading and writing while the pack goes into a small private one.
2. **Tests.** Held-out questions per fact (direct, paraphrase, reverse, cloze, two-hop, locality, abstain), written
   with a different recipe than the training text, plus a regression set.
3. **Scorecards.** Any model behind an OpenAI-style endpoint (llama.cpp on the Spark, Ollama, a hosted API,
   Periscope itself) is asked every question closed-book and with the pack's facts in front of it.
4. **Compile.** On a model Periscope can open, the pack becomes a strand trained on the parts the accepted answers
   depend on; it's scored again (closed-book, retrieval, compiled, compiled + retrieval) through Periscope's own
   OpenAI-style endpoint (`/v1/chat/completions`, `<model>` vs `<model>@compiled`), and a verdict says whether it
   helped without breaking what must not change.
5. **Promote.** The strand is merged into the weights and exported as a new GGUF registered with Ollama. The
   exported file alone carries the change (`engine/tests/compile_lora_test.py` reloads it fresh and checks).

Fingerprints (`packs/fingerprint.py`) decide when a compiled artefact can be reused: identical checkpoint or another
quantization of the same base, yes; anything else, re-compile from the pack. For Qwen4 35B-A3B,
`packs/engram_addr.py` maps every token position to the rows of its n-gram "engram" table exactly as llama.cpp does —
the groundwork for compiling knowledge into that table on the Spark (next phase).

A walkthrough for doing all of this from Vision, the command line (`python -m periscope.packs …`) or Python is in
[docs/teach-your-models.md](docs/teach-your-models.md).

### Strands in detail

- **Evidence from Vision.** In Vision, turn on *Settings ▸ General ▸ Periscope ▸ Record open-model chats* (or `/periscope on`). Each chat becomes `~/Library/Application Support/Vision/periscope-captures/<chat>.jsonl`, one `periscope.trace/1` object per turn: `messages`, `steps`, `response`, `verdict` (accepted / corrected / unrated), `signal` (explicit / followup / moved_on / goal_complete), `feedback`, `accepted_at`, `correction_of`. Periscope also scans `~/.periscope/inbox`, folders listed in `$PERISCOPE_CAPTURES`, and folders added in the Strands screen; `POST /strands/captures/import` takes a capture directly. Accepted answers become targets (an explicit accept weighs 1.5, a weak "moved on" 0.5); an answer the person corrected plus the one they then accepted becomes a preference pair.
- **Evidence from PDFs.** *Add PDFs…* renders every page (PDFium), sends it as an image to the reader model — any OpenAI-compatible server, Ollama by default (`gemma3:4b` reads images) — and keeps its Markdown reading; with no reader, or if a page fails, the PDF's text layer is used. The reader also writes question-and-answer pairs per page. Pages train as documents (next-token loss), the pairs as chat answers.
- **Where it goes.** The analysis screen shows the gradient probe per projection (the strand is trained on roughly the top two thirds of layers by pull, or a number you set), the most active parts on accepted-answer tokens (with their labels once the model is mapped), and the loss curve.
- **Across models.** A strand keeps its evidence and one delta per model it was fitted on (keyed by model, checked by tensor shapes). Same family and shapes: the delta applies as it is. Anything else: *Re-fit* trains a new delta on the loaded model from the same evidence. Raw weights don't carry across architectures; the evidence does.
- **Cost.** Training runs locally through a dequantised copy of each weight per step (the int8 kernel has no backward), so it is slower than inference: minutes for a 1–4B model with the default 60 steps, rank 8, 384-token examples.

Tested end to end on tiny random GGUF models (`engine/tests/strands_test.py`, which needs no download): capture → analysis → training → live → merged → exported GGUF → re-fit on a model of another shape → `.strand` round trip, and PDFs read through a stand-in vision server.

**Plain English mode** (the default; switch it in the titlebar):
- Every screen opens with a short "what am I looking at" card: what the screen shows, a programmer analogy, and three things to try. "Got it" collapses the card.
- Jargon terms are underlined. Hover one for a plain explanation plus an "in code terms" analogy (about 40 terms, in `app/renderer/plain.js`). The explanations fill in the open model's real numbers (layer count, heads, experts, window size).
- Selecting a part gives a plain-English paragraph first: where it sits, what it responds to with real examples, and what to try to check the label.
- Headings and freeze modes use everyday wording ("Turn off", "Force on").

Switch to **Technical** for the original terminology.

## Honest limits

- **Architectures:** running a model needs a hookable implementation of its architecture: `qwen35`, `gemma3` and `granitemoe` today (`engine/periscope/qwen35.py`, `transformer.py`). Other Ollama models appear in the picker, but disabled. DeepSeek (MLA attention + shared experts) and GLM need their own blocks. They are also far too large for a 16 GB machine: even the smallest DeepSeek-V3/GLM-4.5-class MoE needs well over 100 GB. Granite MoE shows the same mixture-of-experts mechanics (router, top-k experts, per-expert freezing and editing) at a size that runs locally.
- **Ollama listing:** Periscope also scans Ollama's model folders directly (`~/.ollama/models`, `$OLLAMA_MODELS`, the folder in Ollama's server log, or `$PERISCOPE_MODEL_DIRS`). So models stored on an external drive still open if Ollama started before the drive was mounted. Exporting an edited model back into Ollama (`ollama create`) needs Ollama to see that folder: quit and reopen Ollama.
- **Model files:** Periscope needs about 1 byte of memory per weight (it keeps weights as int8 so every one can be read and edited), so a 27B model needs about 30 GB. It can't open split GGUFs (`-00001-of-0000N.gguf`; merge them with `llama-gguf-split --merge`) or `.safetensors`-only models yet. For Qwen 3.5 files from llama.cpp that have more value heads than key heads (the 4B and larger), the head order follows Hugging Face's layout. That path is implemented but has only been tested on Ollama's files and on a llama.cpp 2B file.
- **Steering strength:** k = 4 is about one typical "topic shift" at that layer. Small models drift fast: at k = 4, Gemma 3 1B answers in Chinese when nudged toward Multilingual.
- **Cross-architecture transplant:** module weight patches need identical shapes, such as two fine-tunes of the same base. Strands go further: across architectures they re-fit a delta from the evidence they carry, which is retraining, not copying weights.
- **Strands learn from little data.** A few dozen accepted answers move a model's style and habits; they don't teach it new skills reliably. Check the result with *Compare with and without* and the Skills profile before merging it.
- **Labels are evidence, not ground truth.** They come from a small built-in corpus. Re-run labeling, or name components with the model, and confirm with ablation in Skills.
- **Windows:** the code paths are cross-platform (CUDA or CPU instead of MPS), but only macOS (Apple M4) has been tested. The Windows zip has **not been run on Windows**. It ships the engine as Python source, and on first launch it creates a virtualenv and installs PyTorch, which needs Python 3.10+ on PATH and a few minutes.

## Run it (development)

Requirements: [Ollama](https://ollama.com) with at least one supported model pulled (`ollama pull gemma3:1b`, `ollama pull granite3.1-moe:1b` or `ollama pull qwen3.5:4b`), Python 3.11+ and Node 20+.

```bash
cd engine
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt      # Windows: .venv\Scripts\pip install -r requirements.txt
cd ../app
npm install
npm start
```

The app starts the engine from `engine/.venv` automatically. The engine also runs on its own:

```bash
engine/.venv/bin/python -m periscope --port 8977 --load qwen3.5:4b
```

You can then open `app/renderer/index.html?port=8977` from any static server.

Memory and speed on an M4 (weights held as int8 on the GPU):

| Model | Memory | Decode | Mapping (labeling) |
|---|---|---|---|
| `gemma3:1b` | 1.0 GB | ~33 tok/s | ~6 s |
| `granite3.1-moe:1b` | 1.3 GB | ~27 tok/s | ~45 s |
| `qwen3.5:4b` | 4.2 GB | ~15 tok/s | ~30 s+ |

## Package it

PyInstaller does not cross-compile, so build on each OS:

```bash
cd app
npm run dist:mac       # → app/dist/Periscope-<version>-arm64.dmg (engine frozen with PyInstaller)
npm run dist:win:zip   # → app/dist/Periscope-<version>-win.zip (builds on macOS; engine as source, venv on first run)
npm run dist:win       # NSIS installer + zip; build it on Windows (on a Mac it needs Rosetta/wine)
```

`npm run build:engine` freezes the Python engine into `engine/dist/periscope-engine/`. electron-builder ships that folder inside the app, and the packaged app runs it instead of the virtualenv. The macOS build is unsigned; sign and notarize it before distributing.

## Tests

```bash
cd engine
.venv/bin/python tests/api_smoke.py        # needs a running engine on :8977
```

This runs labeling, trace, breakpoints, compare, skills, and weight edit and undo. Strands have their own test, which builds tiny random models itself and needs no running engine:

```bash
.venv/bin/python -m unittest tests/strands_test.py -v
```

 Add `export` to the step list to also test exporting to Ollama (this writes a full GGUF copy, about 5 GB, which you should remove afterwards):

```bash
.venv/bin/python tests/api_smoke.py wait labels trace debug skills weights export
```

## License

Public domain, under the [Unlicense](LICENSE). Use, copy, modify, sell or redistribute it for any purpose, with no attribution required. Third-party components keep their own licenses: Electron, PyTorch, FastAPI and the other dependencies bundled in the release builds, and the model weights you load, which follow their publishers' terms.
