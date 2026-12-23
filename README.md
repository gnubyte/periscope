# Periscope

A desktop app (macOS and Windows) for opening up a language model that runs on your own computer. You can see how it is
built, find out what its parts do, follow a chat through it word by word, switch parts off, measure its skills, change its
weights, and teach it what you know.

**New here? Three buttons are the whole path, and none of it needs a terminal:** *Get* a model, *Fine-tune* it on your own
questions and answers, then try it next to the original and save it. [docs/fine-tune.md](docs/fine-tune.md) goes through it
with one example.

**It opens any text model that llama.cpp opens**, in the `.gguf` format that Ollama, LM Studio, Jan and llama.cpp use. A
model doesn't have to fit in your computer's memory: what doesn't fit is read from the drive while it runs, which is
slower. Nothing leaves your computer unless you ask for it.

## Which models, how big, and how fast

### Which models

| Kind of model | For example | What you can look at |
|---|---|---|
| **Dense**: every word goes through every part | Llama, Qwen 3, Gemma, Mistral, Phi, Command R | the *heads* of each layer (the parts that look back at earlier words) and 24 *knowledge groups* (neighbouring neurons) |
| **Mixture of experts**: each word is sent to a few of many small networks | gpt-oss, Qwen3 MoE, DeepSeek, GLM, MiniMax, Kimi K3 | the heads, every expert (up to about a thousand in a layer), and which experts each word was sent to |
| **Running memory**: the model keeps a summary of the text and never rereads it | Mamba, Falcon Mamba, RWKV | heads or groups of *channels* (numbers that work side by side). There is no telling which word looked at which, because nothing looks back. Mamba has no knowledge groups either |
| **Hybrid**: different layers work in different ways | Nemotron-H, Jamba, LFM2, Falcon-H1, Kimi Linear | what each layer has. Where a layer lacks a part, the screen says so |

Everything works on all of them: follow a chat, freeze parts, map what they do, measure skills, edit weights, train on your
own answers and books, and save the result ([every screen](#what-works-today)). What a model doesn't have can't be shown,
and says so in one sentence instead of an empty chart.

What doesn't open:

- **Models that don't write text**: embedding and reranking models, speech models, and models that read with one network and
  write with another (T5, for example). A model that also sees pictures opens, for its text part only.
- **Models newer than the llama.cpp inside Periscope.** The message names the kind of model; a later Periscope may open it.
- **A maker's original files (`.safetensors`) as they are.** Periscope makes a `.gguf` from them first; the page **Get a
  model** offers it, or somebody else's ready-made one.
- **Incomplete downloads.** If a part of a split file is missing, Periscope names it.

### How big, and how fast

A model file is about as big as its number of weights (its "B", for billions) times 0.6 GB at 4 bits. Periscope works with
the file as it is, and of a Mac's memory about three quarters can hold weights, less 2 GB to work in: about **36 GB on a
48 GB MacBook Pro and 100 GB on a 128 GB one**. There are three cases, and the list of models says which one yours is:

- **Fits in memory.** After the first words nothing is read from the drive any more.
- **Read from the drive, mixture of experts.** Slower but usable, because each word needs only a few of the experts.
- **Read from the drive, dense.** Every word needs all the weights, so all that didn't fit is read again for every word.
  That takes seconds to minutes a word: enough to look at how it answers a short question, not to chat.

| 4-bit file | Its size | 48 GB MacBook Pro | 128 GB MacBook Pro |
|---|---|---|---|
| 8B dense | 5 GB | in memory, 2 to 9 tokens a second | in memory, 3 to 10 |
| 32B dense | 20 GB | in memory, 0.8 to 4 | in memory, 1 to 4 |
| 70B dense | 42 GB | nearly all in memory: a token every 1 to 5 seconds | in memory, 0.7 to 3 |
| 120B dense | 74 GB | from the drive: a token every 6 to 22 seconds | in memory, 0.4 to 2 |
| 405B dense | 243 GB | from the drive: a token every 0.5 to 2 minutes | from the drive: a token every 24 to 80 seconds |
| 30B mixture of experts, 3B at work | 19 GB | in memory, 2 to 8 | in memory, 2 to 8 |
| 120B mixture of experts, 5B at work | 65 to 70 GB | from the drive, 0.7 to 5 | in memory, 3 to 10 |
| 235B mixture of experts, 22B at work | 143 GB | from the drive, 0.2 to 0.9 | from the drive, 0.2 to 2 |
| 670B mixture of experts, 37B at work | 408 GB | from the drive: a token every 2 to 8 seconds | from the drive: a token every 2 to 7 seconds |

A token is about three quarters of a word. **These are estimates, not measurements**, made like those for
[Qwen4 and GLM-5.3-Flash](#how-fast-and-what-it-takes): from typical sizes of such models, what a small M1 Mac was
measured to do, and a drive that reads 2 to 6 GB a second. When a model is open, the app measures its real speed and uses that. llama.cpp and
Ollama are much faster for chatting, because Periscope watches every part as it goes: use them to talk to a model, and
Periscope to see inside it.

- **Put the file on the Mac's own drive.** When it doesn't fit in memory the drive sets the speed, and an external one is
  several times slower.
- **Look into short texts.** Watching a text costs much more memory and time than answering it, and the cost grows faster
  than its length: twice the text takes up to four times as much. A few hundred words are fine; the screens say when a
  text is too long for your computer.
- **Reading a question costs once through the model.** With a file that doesn't fit, that is the wait before the first
  word: 6 to 35 seconds for a 70 GB file on a 48 GB Mac.

### What has been checked, and what hasn't

- **Checked:** llama.cpp makes tiny models with random weights, one or two for each of 150 kinds of model it knows.
  Periscope gives llama.cpp's own numbers for all of them, whole, word by word and in different quantizations, on a
  processor and on the GPU of a small Mac. RWKV and a few others were checked on small files of our own, because llama.cpp
  makes none.
- **Checked on real downloads**, on a Mac with an M1 and 7 GB of memory (GitHub's) and on Linux: Gemma 3 1B, Qwen3 0.6B, Llama 3.2 1B,
  Qwen 3.5 0.8B, SmolLM2 360M, Qwen4 35B-A3B (35 GB) and GLM-5.3-Flash (93 GB) open, answer and can be looked into. Twelve examples about
  an invented robot were taught to them. The first four answered every question about it right afterwards, also as a copy in Q4_K_M
  saved from it, after two to four minutes of teaching. SmolLM2 got half of them right, and Qwen4, stopped after 12 steps (an hour and
  a half), two of three.
- **Not checked:** a MacBook Pro, most other real downloads, and how good training makes a model at more than a few facts. If the first
  answer of a model looks wrong and llama.cpp's doesn't, that is worth an issue.

### Families with their own code

Qwen4 and GLM-5.3 run on code written for each of them. Qwen 3.5, Gemma 3 and Granite MoE have such code too, which is older than the
general engine. They run on the general engine now: on a small Mac it teaches them more than ten times faster and takes less memory.
The older code writes answers a little faster on a Mac. It still opens a model when the graph helper isn't built, when groups of
neurons are named, frozen or saved in a project that was made with it, and with `PERISCOPE_ENGINE=own`.

| Family | Example | Kind | What you can see |
|---|---|---|---|
| Qwen 3.5 | `qwen3.5:4b` | hybrid: DeltaNet "running summary" layers + full attention every 4th layer | heads, groups of neurons |
| Gemma 3 | `gemma3:1b` | dense: sliding-window layers + a global layer every 6th | heads, groups of neurons |
| Granite MoE | `granite3.1-moe:1b` | mixture of experts: 32 experts per layer, the router picks 8 per word | heads, every expert, which experts each word was routed to |
| Qwen4 | `Qwen4-35B-A3B` GGUF | mixture of experts, with DeltaNet summary layers and full attention every 4th | heads, every expert, routing |
| GLM-5.3 | `GLM-5.3-Flash` GGUF | mixture of experts (320B weights, 288 experts per layer), with summary layers and attention every 4th | heads, every expert, routing |

The two big ones have [a section of their own](#qwen4-and-glm-53-flash-on-a-macbook-pro).

### Where models come from

**Get a model** (the button *Get* at the left, or `G`) searches Hugging Face and Docker Hub's `ai` folder, or takes a pasted
link. It shows each size of a model with how it would run on this computer (in memory, from the drive, or not at all) and marks
the one to take. Downloads can be paused and gone on with later, are checked for damage, and open when they are done. Models whose
maker asks you to accept terms first say what to do.

What you have already is in the picker at the top of the window:
- **Ollama:** every model you've pulled.
- **Other apps' downloads:** GGUF files that other apps have downloaded, found automatically in the Hugging Face cache, Atomic Chat, Jan, LM Studio, GPT4All and llama.cpp's cache.
- **Your own files and folders:** use **Open a model file…** to open any `.gguf` from anywhere, or **Add a folder of models…** to keep a folder in the list.

Each one says how it will run on this computer (in memory, or read from the drive, and how slow that is) before you open
it. A split file opens from any of its parts. A file that can't be opened stays in the list, with the reason in plain words.

### How it works

Periscope asks llama.cpp what the model computes, step by step, without loading its weights, and then does those steps
itself in PyTorch with the weights from the file. That is why it needs no code of its own for each kind of model, and why
every head, neuron and expert can be watched and changed on the way.

The code written for the first three families was checked against Ollama: greedy output matches it token for token on the test prompts. On Granite, where a near-tie can flip, full-precision log-probabilities equal the ones Ollama reports (0.6259 vs 0.3739 at the divergence point); the int8 weights that code runs with can flip such near-ties.

```
app/      Electron shell + UI (renderer/)
engine/   Python engine: GGUF loader, hookable models, labeling, skills, edits, export (FastAPI on 127.0.0.1),
          and native/, the small llama.cpp program it asks what a model computes
mockup/   the approved GUI mockup (simulated data)
```

## What works today

| Screen | What it does |
|---|---|
| **Start** | The default screen, a guided walkthrough for people who have never looked inside an LLM. A 60-second explainer uses the open model's real numbers. You ask a question (or pick a suggestion), then click any word of the answer to see **how it chose that word**: its confidence after every layer, the layer where it made up its mind, what it was guessing along the way, the busiest parts (with names once the model is mapped), and on MoE models the expert that did the most work in each layer. One-click experiments re-ask the question with one change (turn off the busiest part, skip the decision layer, block an expert, nudge toward a topic) and show both answers side by side with the differences marked and a plain verdict. |
| **Get a model** | Finds models on Hugging Face and Docker Hub, says which size suits this computer, downloads it and opens it. A maker's original `.safetensors` files are made into a `.gguf` first. |
| **Fine-tune** | Teaches the open model something of yours, on one page in four steps: *your data* (files, typed or pasted questions and answers, a dataset from Hugging Face, chats from Vision), *how much* (Quick, Balanced or Thorough, each with its time and memory on this computer), *training* (how many mistakes it still makes, also on examples held back; stop and keep it, or go on later), and *try and keep* (the same question to the original and the new one, how strongly, then save it as an adapter, a full copy or into Ollama). The whole path with an example: [docs/fine-tune.md](docs/fine-tune.md). A fine-tune is a *strand*; the Strands screen shows where in the model it sits. |
| **Atlas** | Every layer as a column: its context readers (heads, or groups of channels) on top, then its 24 neuron clusters, or one cell per expert on MoE models. Models with over a hundred layers or hundreds of experts are drawn as one map you can zoom into; when several experts share a cell, it says so. Colour shows the function label, the activation on the selected token, or freezes. Click a layer to see its real weights in the order they work. Layers can be bypassed. |
| **Labeling** | Runs a built-in 8-category corpus through the model (6–45 s on an M4 for the small models below; a model read from the drive says how long first). The Start screen calls this **Map the model**. It scores every neuron's selectivity, regroups each layer's FFN neurons into 24 functional clusters (on MoE models each expert is labeled as a unit instead), detects induction and previous-token heads, and computes output effects with direct logit attribution. The model can also name a component itself. Labels carry confidence; unlabeled components are shown as unlabeled, not guessed. |
| **Trace** | Generates with hooks on: tokens, a layer × token activity heatmap, the top components that fired per token, and a logit lens. On MoE models it adds a routing panel (which of its experts each layer used for the selected word, sized by share of the work) and an expert-usage chart for the whole run. |
| **Debug** | Breakpoints such as `act(L15.H13) > 0.8 && layer >= 10`, `token == " def"`, `cat(code) > 0.5`, using named symbols. Step by token or layer through a recorded pass, with a layer stack and watch expressions. Freeze modes are zero, mean, clamp ("pin on"), scale and amplify. A baseline-vs-patched output diff reports KL and changed tokens. |
| **Skills** | Multiple-choice probe suites scored by log-probability: code, math, reasoning, facts, multilingual, instruction following, safety, grammar. Shows a radar with and without freezes, where each skill lives (selectivity, or a causal layer-bypass sweep), the components most responsible, verify-by-ablation, and "isolate as module". |
| **Transplant** | Modules (lists of components) can be applied in three ways: a weight patch into a same-shape model, amplify ×k into a copy of this model, or a runtime steering vector. Builds are registered with Ollama. |
| **Weights** | A browser for every tensor (expert tensors are shown one band per expert), with original/edited/diff views and a histogram. Select a region or a functional neuron cluster, then zero, scale, prune, add noise or mean-fill. Edits apply live and are saved with the project. Export writes a new GGUF (edited tensors as F16, everything else copied byte for byte) and runs `ollama create`. The original model is never modified. |
| **Strands** | Weights learned from what a person actually accepted. Pick conversations [Vision](https://github.com/gnubyte/vision) recorded (each answer, and the point the person accepted or corrected it) and PDFs (each page read by a vision model, which also writes questions from it). Periscope replays the evidence with its hooks on: a gradient probe finds the projections the accepted behaviour pulls on, the recorder finds the heads and neuron clusters the accepted answers use, and corrected→accepted pairs give a steering direction. It then trains a low-rank delta (LoRA) on just those projections — next-token loss on accepted answers and document text, DPO on the pairs — with the base weights frozen. A strand runs live (on/off, any strength), merges into the weights as an edit (Export then writes the GGUF and Ollama model), applies as-is to a model of the same shape, and re-fits from its own evidence on any other model. Strands export and import as `.strand` files. |
| **Workshop** | Make your own variant of a model file: pick the file, tick knowledge packs (the official Godot 4.8 docs and manual, Godot's demo projects, books you own, game-feel notes, Godot-checked answers), read the plan with each command, build it (trained, tested and kept only if it helped: a new model file for small Qwen 3.5, Gemma 3 and Granite MoE models, and for every other model an adapter, a small file that llama.cpp loads next to it; or a retrieval recipe, which trains nothing), and rebuild it on a newer model file later. A real Godot 4.8 binary checks code (typed if you like, plus a static lint) and runs 21 behaviour tests; the Godot benchmark measures any model closed-book, with the rules and with your packs. Everything trains on this computer, with the time it takes said first; for Qwen4 and GLM-5.3-Flash it can also write a LoRA recipe for a DGX Spark or rented GPUs and judge the adapter that comes back (KEEP or DON'T KEEP). |

Project state (symbols, freezes, breakpoints, edits, modules, labels, skill results) is saved per model under the app's data folder.

## Qwen4 and GLM-5.3-Flash on a MacBook Pro

Both open from the GGUF you download, as it is: any quantization, one file or many, larger than your Mac's memory or
not. Periscope runs them **piece by piece**. It reads a layer's weights from the file, expands them on the GPU, uses them
and lets them go; what fits in memory stays there for the next word, and the experts a word isn't sent to are never read.
Every screen works on them (chat, trace, freeze, map, edit weights, train, export), and so does making your own private
version. No other computer is needed, and nothing leaves yours.

### Which file

| Model | Download | On your drive |
|---|---|---|
| Qwen4 35B-A3B | a 4-bit GGUF such as `UD-Q4_K_XL` or `Q4_K_M` (from `unsloth/Qwen4-35B-A3B-GGUF` or `ggml-org/Qwen4-35B-A3B-GGUF`) | about 25 GB, plus an 11.5 GB n-gram table the model looks words up in, which is never loaded whole |
| GLM-5.3-Flash | a 2-bit GGUF such as `UD-IQ2_XXS` | about 85 GB; a 4-bit one is about 180 GB, opens too, and reads twice as much for each word |

- Keep all parts of a split file (`-00001-of-0000N.gguf`) in one folder and open any of them. Nothing has to be merged; if
  a part is missing, Periscope names it.
- Put the file on the Mac's own drive. When it doesn't fit in memory, the drive sets the speed, and an external one is
  several times slower.
- Qwen4's n-gram table must be in the GGUF (or its parts). A GGUF made without it, with the table in a file of its own,
  isn't read yet. (`.safetensors` downloads are made into a `.gguf` first, for the kinds of models llama.cpp's converter knows.)
- The names above are what publishers called these files when this was written. Qwen4's sizes are those of Unsloth's
  `UD-Q4_K_XL`; GLM-5.3-Flash's are worked out from its number of weights, not read off a download.

### How fast, and what it takes

**These are estimates, not measurements**: Periscope works them out from the shapes in the file, what a small M1 Mac was
measured to do (the low ends) scaled up to a MacBook Pro's chip (the high ends), and a drive that reads 2 to 6 GB a second.
No MacBook Pro has run either model yet; a small Mac has ([below](#what-is-tested-and-what-isnt)). When a model is open, the app measures its real speed and uses that instead.

<!-- speeds: engine/tests/docs_test.py --write -->
| Qwen4 35B-A3B at 4 bits: memory | of its 24 GB, in memory | tokens a second | one pass | training an adapter | and testing it |
|---|---|---|---|---|---|
| 16 GB | about 8 GB | 1.3 to 8.2 | 3 to 18 seconds | 9.5 minutes to 1.5 hours | 20 minutes to 5.3 hours |
| 24 GB | about 14 GB | 1.3 to 8.2 | 2 to 18 seconds | 7.2 minutes to 1.5 hours | 14 minutes to 5.3 hours |
| 32 GB | about 20 GB | 1.4 to 9.0 | 1 to 16 seconds | 4.9 to 88 minutes | 7.9 minutes to 5 hours |
| 48 GB | all of it | 2.6 to 9.0 | 1 to 4 seconds | 4.9 to 59 minutes | 7.9 minutes to 2 hours |
| 64 to 128 GB | all of it | 2.8 to 9.3 | 1 to 3 seconds | 4.6 to 55 minutes | 7.2 minutes to 1.7 hours |

| GLM-5.3-Flash at 2 bits: memory | of its 84 GB, in memory | tokens a second | one pass | training an adapter | and testing it |
|---|---|---|---|---|---|
| 16 GB | about 8 GB | 0.52 to 2.8 | 13 seconds to 1.6 minutes | 48 minutes to 8.1 hours | 88 minutes to 24 hours |
| 24 GB | about 14 GB | 0.52 to 3.1 | 13 seconds to 1.6 minutes | 48 minutes to 8.1 hours | 87 minutes to 24 hours |
| 32 GB | about 20 GB | 0.55 to 3.4 | 11 seconds to 1.4 minutes | 43 minutes to 7.5 hours | 78 minutes to 22 hours |
| 48 GB | about 36 GB | 0.55 to 4.4 | 8 seconds to 1.4 minutes | 37 minutes to 7.5 hours | 63 minutes to 22 hours |
| 64 GB | about 48 GB | 0.60 to 6.0 | 6 seconds to 1.1 minutes | 32 minutes to 7 hours | 51 minutes to 19 hours |
| 96 GB | about 74 GB | 0.60 to 6.5 | 5 seconds to 1.1 minutes | 30 minutes to 7 hours | 47 minutes to 19 hours |
| 128 GB | all of it | 1.8 to 6.5 | 5 to 26 seconds | 30 minutes to 5.2 hours | 47 minutes to 10 hours |
<!-- end of speeds -->

A token is about three quarters of a word. *One pass* is a trip through all of the model's weights, the unit everything
below is counted in. *Training an adapter* is for a small pack (100 examples); the last column adds the test that decides
whether it is kept: 24 held-out questions, asked four ways, and 4 Godot tasks, before and after. A big pack takes up to 6
times as much training. The ranges are wide because an Air's or base chip's bandwidth and a Max's differ by a factor of
four, and because nobody knows yet how often the next word needs an expert that isn't in memory.

| What you do | What it costs |
|---|---|
| Open the file | seconds to read its index, then two short passes and up to four words to measure the speed |
| Ask or trace | a pass for the question (less for a short one), then the tokens a second above |
| Map the model (labels) | about 1.3 passes: all the sample texts go through together |
| Skills | 1 pass, or 2 with parts frozen; the layer-by-layer sweep takes one per layer, 41 or 46 |
| Freeze, steer, edit weights | nothing by itself: the next word is simply computed with it |
| Train a strand or an adapter | the time of about 3 passes a step (there and back again), for 40 to 300 steps of 8 examples, plus about 30 |
| Test it | about one pass for every word of the longest answer, less when the model doesn't need all its experts |
| Export | an adapter: seconds. The whole model as a new file: the time and the space of copying it, asked first |

Once a model is open, anything that takes longer than about 20 seconds says how long first, shows the time left while it
runs, and can be stopped. A training run that was stopped or interrupted goes on where it was.

### Your private version, step by step

Everything below is also the **Workshop** screen (key 9). Use the names of your own files.

```bash
cd engine && source .venv/bin/activate

# 1. What the file is, whether your Mac can train it, how long that takes, and what is recommended
python -m periscope.packs variant inspect ~/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf

# 2. What it should know: Godot 4.8 (with test questions), game feel, and the books you own
python -m periscope.packs godot install
python -m periscope.packs seed-godot-docs --classes CharacterBody3D,CharacterBody2D,Camera3D,Input,Tween
python -m periscope.packs seed-game-feel --confirm
python -m periscope.packs create "My Godot books"
python -m periscope.packs import-book my-godot-books ~/Books/godot-4-recipes.epub
python -m periscope.packs facts my-godot-books --status proposed      # read them, then `confirm` the right ones

# 3. How it should answer: the answers you mark right in Vision land in "My Knowledge" by themselves.
#    Questions it is tested on and never trained on:
python -m periscope.packs build-tests my-godot-books

# 4. The plan: every step with its command, time and disk space. Nothing is changed.
python -m periscope.packs variant plan ~/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    --packs godot-4-8-official-docs,my-godot-books --name my-qwen4

# 5. Train, test, and keep it only if it helped
python -m periscope.packs variant build my-qwen4 --model ~/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    --packs godot-4-8-official-docs,my-godot-books
python -m periscope.packs variant show my-qwen4
```

The build trains one small **adapter** (a LoRA, under 200 MB) on all the packs together, next to the untouched model file.
Then the base and the trained model answer the same held-out questions, without and with the facts in front of them, and
if that went well, write Godot scripts that a real Godot 4 judges. It ends with **KEEP** or **DON'T KEEP** and the reasons. On KEEP, start it
with the `llama-server.sh` the build wrote (or paste the command it printed) and point Vision at it:

```bash
llama-server -m ~/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    --lora ~/.periscope/projects/Qwen4-35B-A3B-UD-Q4_K_XL/exports/my-qwen4/my-qwen4.lora.gguf --jinja --port 8080
```

The adapter is trained and tested with the model's thinking switched off, so KEEP says nothing about thinking on. Add
`--reasoning off` to serve it the way it was tested.

Your packs stay what you keep: `variant rebuild my-qwen4 --model NEW.gguf` makes the same version from the next release.
Leave *Use my knowledge packs in chats* on in Vision as well. An adapter is good at style and habits; exact facts are
safest in front of the model.

**Which way is recommended when.** Training here, unless the middle of the estimate is longer than a day. For Qwen4 that
is always: at most 4 hours in the middle, from 16 to 128 GB. For GLM-5.3-Flash it depends on the pack: 3 to 10 hours for a
small one, on any of these Macs; with a few thousand examples 11 to 23 hours, or more than a day for the 4-bit file with less
than 96 GB, so there retrieval alone comes first (your packs in every chat, no training, no time at all). A DGX Spark or rented GPUs
are the choice when your Mac is needed meanwhile or you want a 16-bit LoRA: [docs/private-lora.md](docs/private-lora.md).
Neither is needed.

### What is tested, and what isn't

- **The arithmetic**: tiny random models of both architectures, in every layout llama.cpp's converter writes, give the same
  logits as Hugging Face transformers and llama.cpp (within 0.0002), whole, in pieces and word by word; the 23
  number formats Periscope expands itself give the same numbers as ggml; LoRA gradients match transformers' own.
- **The size**: files with the real shapes of both and no content (181 GB for a 4-bit GLM-5.3-Flash, taking no space) are
  read and planned within seconds. That a model keeps to its share of the memory is checked on small files.
- **An Apple GPU**: CI runs both tiny models on a GitHub Mac's GPU, where logits and gradients agree with the CPU's.
- **The whole path**: inspect, plan, train, test, KEEP or DON'T KEEP, adapter and rebuild on tiny models of both, split
  files included (`engine/tests/variant_test.py`). One of them, a tiny Qwen4 in two files, was
  taught one word this way: its single test question went from wrong to right. llama-server gave the word too with the
  adapter and not without it, but only with thinking off; with thinking on it answered nonsense.
- **The real files, on a Mac with 7 GB of memory** (one of GitHub's, with an M1): Qwen4 at `Q4_K_M` (35 GB with its table) opened in a
  minute and a half, GLM-5.3-Flash at `IQ1_S` (93 GB) in two. Both answered, both could be looked into, and neither took more than
  1.3 GB of memory. What each finds likely as the next word is as near to llama.cpp as llama.cpp is to itself when it reads a text
  at once and word by word (checked on Linux). Taught twelve examples about an invented robot, in 12 steps and an hour and a half, Qwen4 then answered
  two of three questions about it.
- **Not tested**: a MacBook Pro, and so every speed in the tables above, a training of the full length on models of this size, and how good
  an adapter gets. If the first `inspect`, open or answer looks wrong, that is worth an issue.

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
4. **Compile.** The pack becomes a strand trained on the parts the accepted answers
   depend on; it's scored again (closed-book, retrieval, compiled, compiled + retrieval) through Periscope's own
   OpenAI-style endpoint (`/v1/chat/completions`, `<model>` vs `<model>@compiled`), and a verdict says whether it
   helped without breaking what must not change. That works on every model Periscope opens. It takes minutes on a small
   one, and hours on one that is read from the drive ([for Qwen4 and GLM-5.3-Flash](#qwen4-and-glm-53-flash-on-a-macbook-pro)); you
   are told how long first. (On that endpoint a model that can think first does so when the request has
   `"chat_template_kwargs": {"enable_thinking": true}`; its thoughts come apart from the answer, as `reasoning_content`.)
5. **Promote.** The strand becomes an adapter file, which llama-server loads next to the model you have, or it is merged into the
   weights and exported as a new GGUF (`--form full`), registered with Ollama where that is installed. That file alone carries the
   change (`engine/tests/compile_lora_test.py` reloads it fresh and checks).

Fingerprints (`packs/fingerprint.py`) decide when a compiled artefact can be reused: identical checkpoint or another
quantization of the same base, yes; anything else, re-compile from the pack. For Qwen4 35B-A3B,
`packs/engram_addr.py` maps every token position to the rows of its n-gram "engram" table exactly as llama.cpp does —
groundwork for compiling knowledge into that table later; today Qwen4 learns through an adapter.

A walkthrough for doing all of this from Vision, the command line (`python -m periscope.packs …`) or Python is in
[docs/teach-your-models.md](docs/teach-your-models.md); every file format is in
[docs/knowledge-packs.md](docs/knowledge-packs.md).

### Workshop: your own Godot 4 variant of a model file

The **Workshop** screen (key 9; the same steps as `python -m periscope.packs …` and Vision's `periscope` tool)
starts from a model file on your disk and makes your own variant of it that writes modern Godot 4:

1. **Knowledge.** Seeded packs that need no model: Godot 4.8's class reference and every Godot 3 → 4 rename
   (`seed-godot-docs`), the manual's best practices (`seed-godot-manual`), the code of Godot's official demo projects
   (`import-godot-demos`, each script checked by Godot in its own project), and game-feel notes such as coyote time,
   jump buffering and camera smoothing, each with a Godot 4 way to do it (`seed-game-feel`). Plus the Godot books you
   own: DRM-free EPUBs, PDFs, or photos of print pages, read by a model on your own machines. DRM is never removed
   (protected books are refused), and packs built from your copies are marked `personal-copy`: they won't export
   unless you force it, and their text isn't sent to a server outside your machines without your say-so.
2. **Godot as the judge.** A real Godot 4.8 binary, run headless, checks every code sample (`verify-code`; `godot
   check --strict typed` makes Godot insist on types), a static lint catches what Godot accepts but games get wrong
   (frame-rate dependent lerp, 2D up as +Y, Godot 3 `connect()`), and 21 behaviour tests run scripts in a real scene,
   pressing keys where it matters, and measure what they do: camera-relative WASD, 2D up being -Y, forward being -Z,
   a clamped mouse-look, coyote time and jump buffering, frame-rate independence, slopes and collision layers,
   signals up and calls down, saving without losing types.
   Scripts your own model writes that pass become confirmed behaviours, paired with the ones that failed
   (`teach-godot`), and the suite's own reference answers can join them (`seed-godot-references`).
3. **Benchmark first.** `godot bench` has any model on any OpenAI-style server write a script for every task,
   closed-book, with the Godot rules, with your packs' facts, and with both, and Godot judges each one; `score` does
   the same for the packs' questions. If retrieval and the rules close the gap, you need no new weights.
4. **The variant.** A plan with every command (and, with a teacher, step-by-step instructions written for you; a
   plan built from your books is only sent to a model on your own machines), then a build: the model is trained and
   tested here, and gets an adapter next to the file you have only if it helped (or, if you like, a whole new GGUF with
   it built in). Retrieval (the packs' facts in every chat, no
   training) works for any model as well, and is what to start with when training would take days: a dense model that is
   mostly read from the drive. The recipe is kept, so a newer model file is one rebuild away.
5. **Or a LoRA from another machine, for Qwen4 and GLM-5.3-Flash.** For when training here takes too long, or you want
   it trained on the 16-bit weights. A recipe folder (training data, a standalone training script,
   convert-and-serve commands, a README): Qwen4 trains on your DGX Spark with Unsloth on the GGUF you serve and is
   served by llama.cpp with the adapter (a 16-bit LoRA of it needs ~130 GB, so a rented H200); GLM-5.3-Flash trains
   on rented GPUs and is merged, requantized to EXL3 and served on one Spark. `lora cloud` rents the GPUs (Hugging
   Face Jobs, Together AI, Fireworks AI, or any box over SSH) only after you agree to a plan that names the provider,
   with a second yes for book text. `lora eval` scores base against base + adapter on the packs' held-out tests and
   the Godot suite, and you keep the adapter only on a KEEP.

**Status, honestly.** The pack tools and the Godot judge run for real (the 21 tests on the official Godot 4.8
binary); the benchmark and the adapter verdict ran with that Godot against stand-in model servers. Training was run
end to end only on tiny models with random weights; the outside LoRA path on a tiny model on CPU
with a real llama.cpp build, and the cloud providers against local stand-ins of each service. Nothing has run on
real downloads of big models, a MacBook Pro with one, a DGX Spark, the real Unsloth, exllamav3, TensorFold or a
real cloud service yet: each guide labels every step with where it was checked.

See [docs/fine-tune.md](docs/fine-tune.md) (your own examples, in the app), [docs/teach-your-models.md](docs/teach-your-models.md) (packs and books, the whole journey), [docs/private-lora.md](docs/private-lora.md)
(Qwen4 and GLM-5.3-Flash on a Spark or rented GPUs), [docs/cloud-training.md](docs/cloud-training.md) (renting GPUs) and the formats in
[docs/knowledge-packs.md](docs/knowledge-packs.md).

### Strands in detail

- **Evidence from Vision.** In Vision, turn on *Settings ▸ General ▸ Periscope ▸ Record open-model chats* (or `/periscope on`). Each chat becomes `~/Library/Application Support/Vision/periscope-captures/<chat>.jsonl`, one `periscope.trace/1` object per turn: `messages`, `steps`, `response`, `verdict` (accepted / corrected / unrated), `signal` (explicit / followup / moved_on / goal_complete), `feedback`, `accepted_at`, `correction_of`. Periscope also scans `~/.periscope/inbox`, folders listed in `$PERISCOPE_CAPTURES`, and folders added in the Strands screen; `POST /strands/captures/import` takes a capture directly. Accepted answers become targets (an explicit accept weighs 1.5, a weak "moved on" 0.5); an answer the person corrected plus the one they then accepted becomes a preference pair.
- **Evidence from PDFs.** *Add PDFs…* renders every page (PDFium), sends it as an image to the reader model — any OpenAI-compatible server, Ollama by default (`gemma3:4b` reads images) — and keeps its Markdown reading; with no reader, or if a page fails, the PDF's text layer is used. The reader also writes question-and-answer pairs per page. Pages train as documents (next-token loss), the pairs as chat answers.
- **Where it goes.** The analysis screen shows the gradient probe per projection (the strand is trained on roughly the top two thirds of layers by pull, or a number you set), the most active parts on accepted-answer tokens (with their labels once the model is mapped), and the loss curve.
- **Across models.** A strand keeps its evidence and one delta per model it was fitted on (keyed by model, checked by tensor shapes). Same family and shapes: the delta applies as it is. Anything else: *Re-fit* trains a new delta on the loaded model from the same evidence. Raw weights don't carry across architectures; the evidence does.
- **Cost.** Training runs locally through a dequantised copy of each weight per step (the int8 kernel has no backward), so it is slower than inference: minutes for a 1–4B model with the default 60 steps, rank 8, 384-token examples. Every other model takes a step for 8 examples at once (there and back through the file, about as long as 3 passes; rank 16, 40 to 300 steps): from minutes to a night, said before it starts, and a run that was stopped goes on later.

Tested end to end on tiny random GGUF models (`engine/tests/strands_test.py`, which needs no download): capture → analysis → training → live → merged → exported GGUF → re-fit on a model of another shape → `.strand` round trip, and PDFs read through a stand-in vision server.

**Plain English mode** (the default; switch it in the titlebar):
- Every screen opens with a short "what am I looking at" card: what the screen shows, a programmer analogy, and three things to try. "Got it" collapses the card.
- Jargon terms are underlined. Hover one for a plain explanation plus an "in code terms" analogy (about 40 terms, in `app/renderer/plain.js`). The explanations fill in the open model's real numbers (layer count, heads, experts, window size).
- Selecting a part gives a plain-English paragraph first: where it sits, what it responds to with real examples, and what to try to check the label.
- Headings and freeze modes use everyday wording ("Turn off", "Force on").

Switch to **Technical** for the original terminology.

## Honest limits

- **Which models:** text models that the llama.cpp inside Periscope opens (one fixed version for each release, named in `engine/native/build.py`). Not embedding, reranking, speech or encoder-decoder models, not the picture and sound parts of the others, and not the extra layers some models have for guessing several words at once.
- **Few real downloads checked.** A handful of real models have been run by us, from 0.3 GB to 93 GB; the other kinds only as tiny models with random weights: see [what has been checked](#what-has-been-checked-and-what-hasnt). Two kinds of models can answer slightly differently from llama.cpp: its CPU build rounds some numbers to 8 bits, so a near-tie between two words can go the other way.
- **Speed:** Periscope is for looking inside and for training, not for chatting. It is slower than llama.cpp on every model, and a dense model that doesn't fit in memory takes seconds to minutes a word.
- **Long texts:** looking inside a text takes memory for every pair of words in every head. The engine sets a limit for your computer and the screens show it.
- **Diffusion models** (Dream, LLaDA) don't write from left to right. They open, and their layers and parts can be looked at, but Periscope asks them for one next word at a time, which isn't how they were made to answer.
- **Qwen4 and GLM-5.3-Flash:** run on their real files on a small Mac with 7 GB of memory, never on a MacBook Pro; every speed given is an estimate until the model is open and measured. A model that doesn't fit in memory answers slowly (GLM-5.3-Flash on 16 GB: a few words a minute).
- **Ollama listing:** Periscope also scans Ollama's model folders directly (`~/.ollama/models`, `$OLLAMA_MODELS`, the folder in Ollama's server log, or `$PERISCOPE_MODEL_DIRS`). So models stored on an external drive still open if Ollama started before the drive was mounted. Exporting an edited model back into Ollama (`ollama create`) needs Ollama to see that folder: quit and reopen Ollama.
- **Model files:** models stay in their own quantization, and what doesn't fit in memory is read from the drive, so all of them run in 16 GB. It can't open `.safetensors` files without making a `.gguf` from them first, nor a Qwen4 GGUF whose n-gram table is in a separate file. Qwen 3.5 files from llama.cpp with more value heads than key heads (the 4B and larger) are read in the order llama.cpp's converter writes; that is tested against llama.cpp on tiny models, not on a real 4B file of its making.
- **Steering strength:** k = 4 is about one typical "topic shift" at that layer. Small models drift fast: at k = 4, Gemma 3 1B answers in Chinese when nudged toward Multilingual.
- **Cross-architecture transplant:** module weight patches need identical shapes, such as two fine-tunes of the same base. Strands go further: across architectures they re-fit a delta from the evidence they carry, which is retraining, not copying weights.
- **Fine-tuning** trains an adapter beside the weights, on text. Not possible: the picture and sound parts of a model, all weights at full 16-bit precision, a model from nothing, and learning from rewards (reinforcement learning). A better and a worse answer to the same question can be learned from. More in [docs/fine-tune.md](docs/fine-tune.md#what-isnt-possible).
- **Strands learn from little data.** A few dozen accepted answers move a model's style and habits; they don't teach it new skills reliably. Check the result with *Compare with and without* and the Skills profile before merging it.
- **Labels are evidence, not ground truth.** They come from a small built-in corpus. Re-run labeling, or name components with the model, and confirm with ablation in Skills.
- **Godot, LoRA and cloud training:** the Godot judge needs a Godot 4.3+ binary (`python -m periscope.packs godot install` fetches 4.8). A check of model-written code refuses risky calls by pattern, which is not a sandbox. The LoRA path to a Spark or rented GPUs and the cloud providers are tested on tiny models and stand-in services only (see above).
- **Mac:** the download needs macOS 14 or later on Apple Silicon (PyTorch's Mac builds do).
- **Windows:** the code paths are cross-platform (CUDA or CPU instead of MPS), but only macOS (Apple M4) has been tested. The Windows zip has **not been run on Windows**. It ships the engine as Python source, and on first launch it creates a virtualenv and installs PyTorch, which needs Python 3.10+ on PATH and a few minutes.

## Run it (development)

Requirements: a text model as a `.gguf` file from anywhere or pulled with [Ollama](https://ollama.com) (`ollama pull gemma3:1b` is a small one to start with), Python 3.10+ (the tests run on 3.12), Node 20+, and once, for the program that asks llama.cpp what a model computes: git, CMake 3.18+ and a C++ compiler (on a Mac: `xcode-select --install`).

```bash
cd engine
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt      # Windows: .venv\Scripts\pip install -r requirements.txt
.venv/bin/python native/build.py               # the graph helper, once: a few minutes; needs git, CMake (pip install cmake) and a C++ compiler
cd ../app
npm install
npm start
```

Without the graph helper only the five families that Periscope has its own code for open. The downloads contain it.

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
npm run dist:mac       # → app/dist/Periscope-<version>-arm64.dmg (compiles the graph helper, freezes the engine with
                       #   PyInstaller; needs Xcode's command line tools)
npm run dist:win:zip   # → app/dist/Periscope-<version>-win.zip (build it on Windows, after python engine/native/build.py; the
                       #   engine as source, with a virtualenv on first run)
npm run dist:win       # NSIS installer + zip; on Windows too, after python engine/native/build.py
```

A build without the graph helper stops with an error. `python app/scripts/check-engine.py <the .dmg or .zip>` tries a finished download.

`npm run build:engine` freezes the Python engine into `engine/dist/periscope-engine/`. electron-builder ships that folder inside the app, and the packaged app runs it instead of the virtualenv. The macOS build is ad-hoc signed but not notarized, so macOS asks before opening a downloaded copy the first time (the release notes say how to open it).

Releases are built and published by GitHub Actions when a version tag is pushed. [RELEASING.md](RELEASING.md) has the steps, how to re-run a failed release, and how to do it all by hand on a Mac.

## Tests

```bash
cd engine
.venv/bin/python tests/api_smoke.py        # needs a running engine on :8977
```

This runs labeling, trace, breakpoints, compare, skills, and weight edit and undo. The knowledge-pack, Godot, LoRA and cloud modules have unit tests in `engine/tests/` (`*_test.py`); the Godot ones need a Godot 4 binary (`GODOT_BIN`), and the heavier LoRA tests skip, with the reason, unless their tools are there. CI (`.github/workflows/ci.yml`) runs them on pull requests and pushes to main: the engine tests with `engine/requirements-dev.txt` and Godot 4.8, the LoRA tests with `engine/requirements-lora-dev.txt`, and the screens' tests (`node --test app/tests/workshop.test.js`, which includes `big-screens.js` for the two big models and `general-screens.js` for all others: every screen with eleven invented models at real sizes, from one layer to 126 and from one head to 896 experts, and `engine-shapes.js`, which asks the real engine and the stand-in those screens talk to the same questions and compares what comes back). It also checks that the engine compiles and starts on Python 3.10, the oldest version the app accepts. The tests of the engine for all other models (`graph_*_test.py`) compare it with llama.cpp on llama.cpp's own tiny models (`python native/build.py tests FOLDER` makes them; `$PERISCOPE_TINY` names the folder). The tests of Qwen4 and GLM-5.3-Flash (`big_*_test.py`) build tiny random models of both themselves; CI runs some of them on a Mac's GPU too, and those that compare with transformers and peft also where these are installed (the LoRA job). `docs_test.py` checks that every command in this README and the guides is one the command line accepts, and that the speeds above are what the engine works out today (`python tests/docs_test.py --write` updates them). Strands have their own test, which builds tiny random models itself and needs no running engine:

```bash
.venv/bin/python -m unittest tests/strands_test.py -v
```

 Add `export` to the step list to also test exporting to Ollama (this writes a full GGUF copy, about 5 GB, which you should remove afterwards):

```bash
.venv/bin/python tests/api_smoke.py wait labels trace debug skills weights export
```

## License

Public domain, under the [Unlicense](LICENSE). Use, copy, modify, sell or redistribute it for any purpose, with no attribution required. Third-party components keep their own licenses: Electron, PyTorch, FastAPI and the other dependencies bundled in the release builds, and the model weights you load, which follow their publishers' terms.
