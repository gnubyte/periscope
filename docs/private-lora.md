# Private versions of Qwen4 and GLM-5.3-Flash, made from your knowledge packs

> **Another model?** Llama, Mistral, DeepSeek, gpt-oss and every other text model Periscope opens is trained on this
> computer, exactly like in [On this computer](#on-this-computer) below; [teach-your-models.md](teach-your-models.md#8-every-other-model-an-adapter-trained-here)
> says how long that takes. The recipes for other machines in the rest of this guide are for these two models only.

This guide takes what your knowledge packs hold (confirmed facts, accepted answers, corrected pairs) and makes it a
permanent part of Qwen4 35B-A3B and GLM-5.3-Flash. There are two ways:

| | On this computer (`local-lora`) | On another machine (`external-lora`) |
| :--- | :--- | :--- |
| What it needs | the GGUF you downloaded and a Mac with 16 GB or more | a DGX Spark (Qwen4), or rented GPUs (GLM, or a 16-bit LoRA of Qwen4) |
| Who does the work | Periscope: `variant build` trains, tests and decides | you, with a recipe folder Periscope writes: copy, train, convert, serve, `lora eval` |
| How long | minutes to a night for Qwen4, hours to days for GLM, as estimated for your computer before it starts | often faster to train, plus the copying, converting and restarting |
| What you get | a small adapter that llama-server loads next to the same GGUF | the same for Qwen4; for GLM a merged model in EXL3 that TensorFold serves |
| Your packs' text | stays on this computer | stays on your machines with a Spark; goes to the rented box or service otherwise |
| Best when | this computer can be busy for that long: start here | it can't, or you serve GLM from a Spark with TensorFold, which doesn't load adapters |

## On this computer

```bash
python -m periscope.packs variant inspect ~/models/GLM-5.3-Flash-UD-IQ2_XXS-00001-of-00003.gguf
python -m periscope.packs variant plan ~/models/GLM-5.3-Flash-UD-IQ2_XXS-00001-of-00003.gguf --packs godot-4,game-feel \
    --name glm-godot
python -m periscope.packs variant build glm-godot --model ~/models/GLM-5.3-Flash-UD-IQ2_XXS-00001-of-00003.gguf \
    --packs godot-4,game-feel
python -m periscope.packs variant show glm-godot
```

`inspect` and `plan` say what it takes before anything runs; `build` ends with KEEP, the adapter and the llama-server
command that loads it, or DON'T KEEP and why. Each step is explained in
[teach-your-models.md](teach-your-models.md#8-every-other-model-an-adapter-trained-here), and which file to download
and how long each size of Mac takes in the [README](../README.md#qwen4-and-glm-53-flash-on-a-macbook-pro).

To shorten it: fewer steps (`--steps 40`), fewer questions (`--questions 12`), no Godot tasks (`--godot-tasks 0`), or a
smaller quantization of the model. The verdict is then based on less.

- **[verified here]** on tiny random models of both architectures: training, the gradients against transformers' own,
  the verdict, the adapter, and llama.cpp giving the same answers with it.
- **[estimate]** every time and speed, until the model is open on your computer and measured.
- **Not run anywhere yet**: the real files, a MacBook Pro.

An adapter made this way goes with the exact weights it was trained on. llama-server loads it wherever that GGUF is
served, a Spark included.

## On another machine

The rest of this guide is the second way:

- **Qwen4 35B-A3B**: trained **on the Spark itself** with Unsloth on the GGUF you already serve (route `gguf`), and
  served by llama.cpp with the adapter loaded next to that GGUF. A 16-bit LoRA (route `lora16`) needs about 130-134 GB,
  more than one Spark, so it is for a rented H200 141GB (or 2x H100 80GB).
- **GLM-5.3-Flash**: trained **on rented GPUs** (a 16-bit LoRA of it doesn't fit one Spark), merged into the weights,
  requantized to EXL3 and served **on one Spark** by your `glm-5.3-flash-1210-dgx-spark` checkout.

Both end the same way: Periscope scores the new model against the old one on the packs' held-out tests (and Godot
tasks), and you keep it only if the verdict says it helps and breaks nothing.

> **Status, read this first.** Every piece of Periscope this guide uses was run end to end **on a tiny model on CPU**
> (a 2-layer Llama with hidden size 64, and a toy Qwen4-Exp): export, recipe, training, llama.cpp conversion, fusing,
> serving with `--lora`, toggling the adapter, the verdict, the merge, merged GGUF serving. That proves the plumbing.
> **Nothing was run on Qwen4 35B-A3B, GLM-5.3-Flash, a DGX Spark, the real Unsloth, exllamav3 conversion,
> TensorFold or a real cloud service.** Each step below carries a label: **[verified here]** (on a tiny model),
> **[docs]** (from the named project's documentation or source, linked), **[check on your Spark]** / **[check on the
> GPU box]** (not run anywhere yet) or **[estimate]** (arithmetic or a third-party figure). The full list is in
> [What was checked, and what wasn't](#what-was-checked-and-what-wasnt).

> **Commands.** Every `python -m periscope.packs …` command below exists in Periscope's CLI (`--help` on any of
> them says more; options are always spelled in full, abbreviations are refused) and runs from Periscope's
> `engine/` folder. The engine's HTTP routes are named next to each step, and the Workshop screen (key 9) has the
> same steps: **Make a LoRA recipe…**, **Train in the cloud…** and **Judge an adapter…**.

Qwen4 sizes, once, since everything below depends on them: Qwen4 35B-A3B has about 35B main parameters (about 3.8B
active per token) **plus** about 20.5B Per-Layer N-gram Embedding (PLE) parameters, about 56B in all: about 112 GB in
bf16 **[docs: Hugging Face's Qwen4 blog, https://raw.githubusercontent.com/huggingface/blog/main/qwen4.md, line
21]**. "35B-A3B" counts the main weights only. A 16-bit LoRA with everything on the GPU therefore needs about
130-134 GB **[estimate: 56B x 2 bytes x 1.2]**: not one DGX Spark (128 GB, shared with the OS), not one H100 80GB.
With the frozen PLE table kept off the GPU it is about 84 GB, but `train_lora.py` doesn't do that by itself, and on
the Spark it gains nothing (the CPU and the GPU share one memory).

Contents: [On this computer](#on-this-computer) · [On another machine](#on-another-machine) ·
[The whole path](#the-whole-path) · [Step 0: benchmark first](#step-0-benchmark-first-you-may-not-need-weights) ·
[What runs where](#what-runs-where) · [Privacy](#your-data-stays-private) ·
[Step 1: export](#step-1-export-the-training-data) · [Step 2: the recipe](#step-2-make-the-recipe) ·
[Qwen4 on one Spark](#qwen4-35b-a3b-on-one-spark) · [Check parity first](#check-that-llamacpp-computes-qwen4-the-way-transformers-does) ·
[GLM-5.3-Flash](#glm-53-flash-trained-on-rented-gpus-served-on-one-spark) ·
[Step 5: the verdict](#step-5-the-verdict-keep-it-only-if-it-helps) · [As a variant](#as-a-variant-the-same-path-recorded) ·
[Memory and time](#memory-and-time) · [A newer base](#rebuilding-on-a-newer-base) · [Pitfalls](#pitfalls) ·
[What was checked](#what-was-checked-and-what-wasnt) · [Sources](#sources)

## The whole path

The one to another machine, that is; on this computer it is the commands [above](#on-this-computer).

```
 your machine (Periscope + packs)         DGX Spark                                rented GPU box (GLM only)
 ────────────────────────────────         ─────────                                ─────────────────────────
 0. score / godot bench ────────────────▶ the model you serve today
 1. export-training ─┐
 2. lora recipe ─────┴── recipe folder ─▶ Qwen4: train_lora.py --engine unsloth --gguf (route gguf)
                         (rsync)          convert_lora_to_gguf.py → lora fuse
                                          llama-server --lora adapter-fused.gguf
                                          parity_check.py (transformers vs llama-server, once)
                              ├──────────────────────────────────────────────────▶ Qwen4 lora16: train_lora.py (H200 141GB)
                              └──────────────────────────────────────────────────▶ GLM: train_lora.py (8x H200/B200)
                                          GLM: lora merge (shard by shard) ◀────── adapter/ (rsync, small)
                                               variant.sh convert → EXL3 2.5 bpw (or on the box)
                                               variant.sh use → ./start.sh restart
 5. lora eval: base vs yours ◀──────────  both sides answer the packs' held-out tests and the Godot tasks
    (GLM: --save-base-report while the stock serves, --against-report latest after the switch)
 6. KEEP → leave it in place.  DON'T KEEP → take it out (no --lora / variant.sh stock); the pack stays.
```

The rented boxes are optional for Qwen4 (only the `lora16` and `merge` routes need one) and part of this path for GLM.
`lora cloud` rents them for you, with a plan you approve: [cloud-training.md](cloud-training.md).

The pack is the asset. The adapter, the merged model and the EXL3 folder are caches built from it for one base
model: when a better base comes out, you rebuild them from the same packs
([Rebuilding on a newer base](#rebuilding-on-a-newer-base)).

A variant can record this path too ([As a variant](#as-a-variant-the-same-path-recorded)).

## Step 0: benchmark first (you may not need weights)

Retrieval (the packs' confirmed facts put in front of each chat, which Vision already does) and the Godot rules
(a short system message of the Godot 4 rules models get wrong) cost nothing, work on every model including the next
one, and are easy to correct. Training is worth its cost only where they don't close the gap. So measure the model
you serve today, first:

```bash
cd ~/code/periscope/engine

# Qwen4 (Spark Swapper's card serves it as qwen4-35b-a3b; it runs llama-server with --api-key)
export LLAMA_API_KEY=...            # the key your card uses
python -m periscope.packs score godot-4 --target-url http://SPARK:PORT/v1 --model qwen4-35b-a3b \
    --kind llama-server --target-key-env LLAMA_API_KEY
# GLM-5.3-Flash (your GLM repo serves an OpenAI API on :8888/v1 as GLM-5.3-Flash)
python -m periscope.packs score godot-4 --target-url http://SPARK:8888/v1 --model GLM-5.3-Flash --kind tensorfold

# Godot as the judge: closed-book, with the rules, with the packs' facts, and both
python -m periscope.packs godot bench --target-url http://SPARK:PORT/v1 --model qwen4-35b-a3b \
    --kind llama-server --api-key-env LLAMA_API_KEY \
    --conditions closed,rules,retrieval,rules+retrieval --packs godot-4-8-official-docs,my-books --n 3
python -m periscope.packs godot bench --target-url http://SPARK:8888/v1 --model GLM-5.3-Flash --kind tensorfold \
    --conditions closed,rules,retrieval,rules+retrieval --packs godot-4-8-official-docs,my-books --n 3
```

`score` asks every held-out test question closed-book and with the pack's facts in front of the model, and saves a
scorecard. `godot bench` has the model write a script for every task of the Godot suite (21 tasks: camera and
WASD, game feel, frame-rate independence, physics setup, architecture), `--n` times per condition, and Godot runs
each one; the report is saved under `<periscope data>/godot-bench/` and `godot bench-compare A.json B.json` shows
what changed between two of them. (In `godot bench`, `--packs` names the packs whose facts the retrieval conditions
use; the folder they live in is `--pack-root`.) Both send `"cache_prompt": false` to a `--kind llama-server` target,
so no answer depends on what the server cached before. A pack built from personal copies of books is only sent to a
server outside your machines with `--allow-hosted`. (In Python: `evaluate.score(pack, target, ...)` and
`godot_bench.run(url, model, conditions=..., packs=...)`.)

**The decision rule.** Train only when all three hold:

| Check | Where to read it | If it fails |
| :--- | :--- | :--- |
| 1. Closed-book is clearly below what you want | `score`: closed; `godot bench`: closed | Nothing to fix. |
| 2. Retrieval and the rules don't close the gap, **or** you need the knowledge without them (long agent runs where the context budget matters, clients that add no pack context) | `score`: retrieval; `godot bench`: rules, retrieval, rules+retrieval | Keep using retrieval and the rules: Vision's packs in every chat, the Godot skill's rules. A LoRA would add little you don't already have. |
| 3. The packs can judge a trained model: confirmed behaviours to learn from, and held-out tests (`build-tests`) with controls, locality and abstain questions | `python -m periscope.packs show PACK` | Add accepted answers and build tests first. The verdict needs at least 4 paired items with 2 more right answers to count a rise. |

Behaviours (accepted answers and corrected pairs) are what a LoRA learns best: habits, style, "write Godot 4, not
Godot 3". Single facts are what retrieval does best. A pack that is mostly facts often gains more from retrieval
than from training.

## What runs where

| Step | Qwen4 35B-A3B | GLM-5.3-Flash |
| :--- | :--- | :--- |
| 0, 1, 2, 5: benchmark, export, recipe, verdict | your machine (Periscope, packs), or the Spark if Periscope runs there too | the same |
| 3: train | route `gguf`: **the Spark**, Unsloth on the GGUF you serve, with the served model stopped (training needs the memory it uses). Routes `lora16` / `merge`: **a rented H200 141GB or 2x H100 80GB** (~130-134 GB for a 16-bit LoRA) | **a rented machine with 8x H200 or 8x B200** (one machine; ~640 GB of bf16 weights) |
| 4: make it servable | the Spark: `convert_lora_to_gguf.py` + `lora fuse` (adapter routes), or `lora merge` + `convert_hf_to_gguf.py` + `llama-quantize` (merge route) | `lora merge` (on the box or the Spark), EXL3 conversion with exllamav3 (easier on the box: x86_64 wheels), then only the ~95 GiB EXL3 folder comes back |
| serve | `llama-server -m BASE.gguf --lora adapter-fused.gguf` (your Spark Swapper card, with an override); `parity_check.py` once, before you trust a comparison | your GLM repo: `./scripts/variant.sh use DIR NAME`, `./start.sh restart` |

Why GLM's 16-bit LoRA can't train on one Spark: TensorFold (the engine your GLM repo serves with) has no LoRA or training path
**[docs: your GLM repo's README]**; Unsloth says bitsandbytes 4-bit QLoRA isn't supported for MoE models
**[docs: Unsloth, via search results; not re-read here]**, which leaves a 16-bit LoRA on 320B parameters, about
640 GB of bf16 weights **[estimate: 320B x 2 bytes]**, five times the Spark's 128 GB.

## Your data stays private

- **Nothing in this path uploads anything.** `export-training` writes files to the folder you name. `lora recipe`
  writes a folder. `train_lora.py` reads local files, pushes nothing to any hub and runs no trackers
  (`report_to="none"`, W&B and Hugging Face telemetry off) **[verified here: zero sockets opened during training]**.
  With `--base` a local folder and `--offline`, it makes no network calls at all. With `--base` a Hub id, the model
  itself is downloaded, which tells the Hub which model you fetched: use a local folder.
- **Books stay private.** A pack built from personal copies of books can be exported **for your private training
  only**. The export's `manifest.json` says so (`"private": true`, `personal_copy_packs`, and the note "For your own
  private training only; contains text from books you own."), `recipe.json` repeats it (`private`,
  `personal_copies` with each such pack once, `books` with the titles, `notice`), and so does the recipe's README
  (which names packs, never titles). Eval reports and their Godot reports, which hold model answers and pack text,
  are marked `"private": true` when such a pack is involved.
- **Test questions stay on your machines too.** `godot bench` and `lora eval` send a book pack's questions (and, for
  retrieval, its facts) only to servers on your machines or local network, unless you pass `--allow-hosted` for that
  run; so do `POST /godot/bench`, `POST /lora/eval` and `POST /packs/{key}/score` (`"allow_hosted": true`). That
  check belongs to those commands and routes: `score` on the command line, the Python functions (`evaluate.score`,
  `evaluate_adapter`) and `python -m periscope.packs.adapter_eval` send to whatever URL they get, so point them only
  at your own servers for such a pack.
- **You copy the folder yourself** (`rsync`/`scp`), to your own Spark, or to a box you rent. On a rented box, leave
  out `data/manifest.json`, `data/heldout.json`, `data/dropped.jsonl` and `recipe.json` (book titles, pack names,
  the held-out tests; training reads none of them: the recipe README's `rsync` line already does), delete the data,
  the merged weights and the work folders once the adapter or EXL3 folder is home, and destroy the instance.
  Periscope's cloud training (`lora cloud ...`, see [cloud-training.md](cloud-training.md)) asks for an explicit yes
  naming the provider before any upload, and a second, separate yes (`--allow-private-data`) when the data holds
  book text; it never uploads those four files.
- **Never publish** the data, an adapter, a merged model or an EXL3 folder trained on book text, and don't expose the
  endpoint that serves it to others. `adapter/adapter_config.json` also records the local base path
  (`base_model_name_or_path`), which says something about your machine; another reason not to share it.

## Step 1: export the training data

```bash
python -m periscope.packs export-training godot-4,game-feel --out ~/_lora/godot-data --prefs \
    --replay ~/general-chats.jsonl --system "You are a Godot 4 expert."
```

```python
from periscope.packs import PackStore
from periscope.packs.train_export import export_training, describe

m = export_training(["godot-4", "game-feel"], "~/_lora/godot-data", store=PackStore(),
                    replay="~/general-chats.jsonl", system="You are a Godot 4 expert.")
print(describe(m)); print(m["counts"]["rows_per_fact"], m["dropped"]["by_reason"])
```

`lora recipe` (step 2) runs this export itself into the recipe's `data/` folder (byte for byte the same train,
prefs, heldout and dropped files **[verified here]**), so run step 1 on its own only to feed another trainer
(Unsloth notebooks, axolotl, LLaMA-Factory) or to look at the data first. What lands in the folder:

| File | What it is |
| :--- | :--- |
| `train.jsonl` | one chat per line: `{"messages": [...], "source": {...}, "weight": w}`. The same examples Periscope's own `compile` trains on: confirmed behaviours (multi-turn ones keep every turn) and confirmed facts as short questions and answers. Godot-verified behaviours come first, behaviours Godot rejected last (kept, because you confirmed them, with a warning). A behaviour's weight is honoured by repeating it (at most 4 copies). |
| `prefs.jsonl` | preference pairs `{"prompt", "chosen", "rejected"}` from behaviours with a rejected answer, for a DPO stage (`--prefs`; on by default in Python) |
| `heldout.json` | everything kept out of training and why: every test probe, the regression questions, the **control facts** (never trained on, so the verdict can see whether the adapter breaks what it wasn't taught), copies of a control fact found in other packs, and every example dropped because it repeats a test. `lora eval` reads it later. |
| `dropped.jsonl` | every example left out, with the reason. Nothing is cut without a record. |
| `manifest.json` | packs and versions, counts per kind, rows per fact, drops by reason, the replay mix, token lengths, a sha256 of every file, and the privacy note |

Things worth knowing:

- **Holdout is on by default.** An example whose question repeats a test question (same text, containment, or 75%
  of its word 4-grams) is dropped, so a later score isn't the model reciting its training data. The manifest says
  how many rows that took.
- **Replay** (`--replay FILE.jsonl`, `replay_ratio=0.2`) mixes in general chats (`{"messages": [...]}` or ShareGPT
  `{"conversations": [...]}`) so the model forgets less of everything else. The file is scanned once for where its
  lines start, and only the lines it uses are parsed, so a large file is cheap **[verified here: 100,000 lines,
  0.1 s, 29 MB, 25 lines parsed]**.
- **Formats**: `fmt="messages"` (default; TRL, Unsloth and axolotl chat datasets), `"sharegpt"` or `"alpaca"`
  (earlier turns of a multi-turn behaviour go into `input` as text). Every row has the same keys and no nulls, so
  Hugging Face `datasets` reads big files without type errors **[verified here: datasets 5.2]**. That Unsloth,
  axolotl and LLaMA-Factory take the alpaca and sharegpt layouts is from their docs, not run here.
- `max_examples=N` keeps rows in priority order and lists what it cut; `tokenizer=` (a Hugging Face tokenizer
  folder, a tokenizer.json or a GGUF) makes the manifest's token lengths exact and counts rows over 1,024 tokens
  (Unsloth's Qwen4 guide starts at 1,024).

HTTP: `POST /packs/training-export {packs, out, prefs, facts, replay, system, seed, holdout, max_examples, format}`
(a job). `out` must be a new or empty folder, or an earlier training export (brought up to date), and not inside a
pack's folder; anything else is a 400 and nothing is written.

## Step 2: make the recipe

A recipe is one folder you copy to the machine that trains: the data, a standalone training script, a convert-and-
serve script, your paths, and a README filled in with your values and the same labels as this guide.

```bash
# Qwen4: the GGUF you serve, and the 16-bit Hugging Face checkpoint (folder or Hub id)
python -m periscope.packs lora recipe --model qwen4 --packs godot-4,game-feel \
    --out ~/KnowledgePacks/_lora/qwen4-godot \
    --base-gguf ~/models/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf --base-hf ~/models/Qwen4-35B-A3B
# GLM-5.3-Flash: trained in the cloud (base defaults to zai-org/GLM-5.3-Flash)
python -m periscope.packs lora recipe --model glm --packs godot-4,game-feel --out ~/KnowledgePacks/_lora/glm-godot
python -m periscope.packs lora list
```

```python
from periscope.packs import PackStore, lora_recipe
r = lora_recipe.make_recipe(["godot-4", "game-feel"], model="qwen4",
                            base_gguf="~/models/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf",
                            base_hf="~/models/Qwen4-35B-A3B", store=PackStore())
r["path"], r["route"], r["fallback_route"]      # .../_lora/qwen4-godot-4-game-feel, 'gguf', 'lora16'
lora_recipe.list_recipes(PackStore())           # every recipe, newest first
```

Without `out_dir`, the folder is `<root of the first pack>/_lora/<slug>/` (`lora_recipe.RECIPES_DIR` is `_lora`: no
pack slug can start with an underscore, so a recipe never lands inside a pack and travels with its export; recipes
made earlier under `lora/` are still listed). `out_dir` must be new, empty, or already a recipe, and not inside a
pack; anything else is refused with a `RecipeError` (a 400 over HTTP).

**Which model, which route.** `--model auto` reads `general.architecture` from the GGUF header: `qwen4exp` is
Qwen4, `glm5-next` is GLM-5.3-Flash (other GLMs aren't taken for it). Then `--route auto` picks:

| Route | Model | What it is | Chosen when |
| :--- | :--- | :--- | :--- |
| `gguf` | Qwen4 | Unsloth trains an attention-only LoRA directly on the GGUF you serve (Unsloth's GGUF-base training), loaded by llama-server with `--lora`: far less memory, no 16-bit copy, the route that fits one Spark | the default when you give `--base-gguf`; `lora16` is recorded as its fallback. **Never run with the real Unsloth.** |
| `lora16` | Qwen4 | a 16-bit attention-only LoRA on the Hugging Face checkpoint with transformers + PEFT, loaded by llama-server over the GGUF you serve; ~130-134 GB, so a rented H200 141GB (or 2x H100 80GB) | the default without a GGUF; `--route lora16` (then `gguf` is its fallback). The path run end to end here, on a tiny model |
| `merge` | Qwen4 | the 16-bit adapter merged into the weights, converted to GGUF and quantized: no adapter at run time | only with `--route merge`; also the answer when an adapter can't load in llama.cpp |
| `cloud` | GLM | a 16-bit LoRA on rented GPUs, merged and requantized to EXL3 for one Spark | always, for GLM |

The recipe's last line says where it trains: for `gguf`, copy the folder to the Spark and run `train_lora.py` there;
for `lora16` or `merge`, train it on a rented H200 141GB (or 2x H100 80GB), by hand or with `lora cloud plan SLUG
--provider PROVIDER`, then bring the adapter to the Spark for the README's last steps; for GLM, rented GPUs.

What the folder holds: `data/` (step 1's files), `train_lora.py` (standalone: imports nothing from Periscope),
`convert_and_serve.sh` (`DRY_RUN=1` prints every command), `parity_check.py` (Qwen4 recipes only, see
[Check parity first](#check-that-llamacpp-computes-qwen4-the-way-transformers-does)), `recipe.env` (your paths;
edit it when the folder runs on another machine; a remake keeps your edits), `requirements-spark.txt`, `README.md`,
and `recipe.json` (format `lora-recipe/1`: packs and versions, the books when a pack holds personal copies, the base
GGUF's fingerprint and architecture, the route, the settings, the commands, and a history of remakes, evals and cloud
submissions; the fields are in [knowledge-packs.md](knowledge-packs.md#lora-recipes-lora-recipe1)).

**Paths.** Relative paths that exist where you make the recipe are made absolute. The paths are this machine's: if
you make the recipe on your Mac and train on the Spark, either pass the Spark's absolute paths (a path that isn't on
this machine is kept as given, with a warning), or fix `recipe.env` on the Spark. The simplest set-up is a Periscope
checkout on the Spark as well, with your packs folder copied there (packs are plain files).

HTTP: `POST /lora/recipe {packs, model, base_gguf, base_hf, route, out, cfg}` (a job), `GET /lora/recipes`,
`GET /lora/recipes/{slug}`.

## Qwen4 35B-A3B on one Spark

### 3a. Put the pieces on the Spark

```bash
# the recipe folder (from your machine; nothing leaves your machines)
rsync -a ~/KnowledgePacks/_lora/qwen4-godot/ spark:~/_lora/qwen4-godot/

# on the Spark: the Hugging Face checkpoint's config and tokenizer files (train_lora.py's --tokenizer and
# convert_lora_to_gguf.py read them; no weights needed for the gguf route)
hf download Qwen/Qwen4-35B-A3B --include "*.json" "*.jinja" "*.txt" --local-dir ~/models/Qwen4-35B-A3B

# a venv for training
cd ~/_lora/qwen4-godot
python3 -m venv .venv && . .venv/bin/activate
#   install the CUDA build of torch for aarch64 + CUDA 13 first (PyTorch's or NVIDIA's instructions), then:
pip install -r requirements-spark.txt
pip install unsloth "gguf>=0.10.0"      # last: Unsloth pins its own transformers, peft and trl

# Periscope on the Spark too (for `lora fuse`/`lora merge` in convert_and_serve.sh), in its own venv
rsync -a --exclude .venv ~/code/periscope/ spark:~/periscope/          # from your machine
python3 -m venv ~/periscope/engine/.venv && ~/periscope/engine/.venv/bin/pip install -r ~/periscope/engine/requirements.txt
```

Then set `PERISCOPE` in `recipe.env` so the script can call Periscope from the recipe folder, for example
`PERISCOPE='env PYTHONPATH=/home/you/periscope/engine /home/you/periscope/engine/.venv/bin/python -m periscope.packs'`
(the script reads it with shell quoting).

- The Hub id `Qwen/Qwen4-35B-A3B` is the one Hugging Face's Qwen4 blog links (Apache-2.0); the GGUFs your Spark
  serves come from `unsloth/Qwen4-35B-A3B-GGUF` (Spark Swapper's catalog), and `ggml-org/Qwen4-35B-A3B-GGUF` exists
  too **[docs; huggingface.co itself couldn't be reached from where this was written: check there]**.
- `requirements-spark.txt` lists names, not versions. `train_lora.py` ran with torch 2.15.0, transformers 5.27.1,
  peft 0.22.0, trl 1.20.0 **[verified here]**; you need a transformers that knows Qwen4 (`qwen4_exp`), which 5.27.1
  does **[verified here: its Qwen4-Exp classes]**. Unsloth reads a GGUF through transformers, which needs the `gguf`
  package (0.10.0 or newer) **[docs: Unsloth's source]**; Unsloth's guide names its own minimum versions (GGUF-base
  training: v0.1.930-beta or newer) **[check]**.
- **Stop the served model first** (in Spark Swapper, swap it out): the GPU and the CPU share the Spark's 128 GB.

### 3b. Look before you train

```bash
python train_lora.py --base ~/models/Qwen4-35B-A3B --list-modules --offline
python train_lora.py --gguf ~/models/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf --engine unsloth \
    --tokenizer ~/models/Qwen4-35B-A3B --data data/train.jsonl --dry-run --max-seq 1024 --thinking off
```

`--list-modules` builds the model from `config.json` on the meta device (no weights, no memory) and prints every
linear layer with what happens to it: `TRAIN`, `frozen: routed experts`, `frozen: embeddings / engram table`, ...
**[verified here: transformers 5.27.1's full-size Qwen4-Exp and GLM-5.3-Flash classes on the meta device]**.
`--dry-run` loads only the tokenizer, renders every example with the chat template and reports token lengths and
what would be cut **[verified here]**; it doesn't import Unsloth or read the weights.

What trains (`--targets attention`, the default): the attention and Gated DeltaNet projections (`q_proj`, `k_proj`,
`v_proj`, `o_proj`, `in_proj_qkv`, `in_proj_z`, `out_proj`; MLA's projections for GLM). Routed experts, the router,
the vision tower, the embeddings and engram (PLE n-gram) table, the output head and the MTP head stay frozen. That is
Unsloth's advice for Qwen4 (attention-only LoRA; vision, routed experts and the engram table frozen)
**[docs: Unsloth's Qwen4 guide, https://unsloth.ai/docs/models/qwen4/train, read via search results]**, and it
matters twice over: llama.cpp can't convert expert LoRAs at all
([llama.cpp#34019](https://github.com/ggml-org/llama.cpp/issues/34019), "Unprocessed experts"), so the script
refuses expert targets unless you pass `--allow-experts`. Don't.

### 3c. Train

Run the command from the recipe's README (step 3); with the defaults, for the `gguf` route, it is:

```bash
python train_lora.py --gguf ~/models/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf --engine unsloth \
    --tokenizer ~/models/Qwen4-35B-A3B --data data/train.jsonl --out adapter --r 16 --alpha 16 --dropout 0 \
    --lr 2e-4 --epochs 2 --max-seq 1024 --batch 1 --grad-accum 4 --seed 0 --targets attention --thinking off \
    --train-on last
```

- `--gguf` is the first part of a split GGUF; the other parts sit next to it. The script calls Unsloth's
  `FastModel.from_pretrained(model_name=<the GGUF's folder>, gguf_file=<its file name>)` and `get_peft_model` with
  the selected layers' full names **[docs: Unsloth 2026.12.13's source, read; run here only against a stand-in
  Unsloth]**. Whether Unsloth finds the other parts and the engram file there is **[check on your Spark]**. Options
  for Unsloth's loader go in `--unsloth-kwargs` as JSON (e.g. `'{"gguf_packed": true}'`).
- Memory: about 8 GB of GPU memory for UD-Q4_K_XL with offloading, by Unsloth's guide **[docs: via search results;
  check on your Spark]**. The PLE table is frozen and read from the file, not trained.
- Defaults and where they come from: attention-only, 1,024 tokens, batch 1, gradient accumulation 4 from Unsloth's
  Qwen4 guide (via search results); rank 16, alpha = rank, learning rate 2e-4 from a third-party rule of thumb
  (r 16-32, alpha = r). Change them with `lora recipe --rank/--alpha/--lr/--epochs/--max-seq` or on the command line.
- The loss is on the assistant's answers only. Before training, the script prints the first example's trained
  tokens so you can see the mask fits Qwen4's template **[verified here]**.
- After PEFT (or Unsloth) has wrapped the model, the script checks that the adapter sits on exactly the selected
  layers and that no expert weight trains, and stops before training if not **[verified here]**.
- Train with the thinking setting you serve with (`--thinking off|on|template`); the manifest records what the
  template did.
- If `prefs.jsonl` has pairs, a DPO stage follows (TRL's DPOTrainer).
- `adapter/` ends up with `adapter_model.safetensors`, `adapter_config.json`, `chat_template.jinja` and
  `train_manifest.json`: loss curve, validation loss before and after (validation holds whole conversations out),
  the layers trained, library versions, data hashes, dropped rows, and a few answers with and without the adapter.

**The 16-bit route instead (`lora16`)**: if Unsloth can't load your GGUF, or you want a LoRA on the 16-bit weights,
the README's fallback command trains it with transformers + PEFT on the Hugging Face checkpoint (all its weights,
~112 GB):

```bash
python train_lora.py --base ~/models/Qwen4-35B-A3B --engine peft --data data/train.jsonl --prefs data/prefs.jsonl \
    --out adapter --r 16 --alpha 16 --dropout 0 --lr 2e-4 --epochs 2 --max-seq 1024 --batch 1 --grad-accum 4 \
    --seed 0 --targets attention --thinking off --train-on last --bf16 --offline
```

It needs ~130-134 GB with everything on the GPU **[estimate]**, so it doesn't run on one Spark: run it on a rented
H200 141GB or two 80 GB GPUs (`train_lora.py` spreads the model over every visible GPU, `device_map auto`), then copy
`adapter/` back into the recipe folder on the Spark for step 4. `lora cloud plan RECIPE --provider hf-jobs` (or
`--provider ssh --host ...`) does the renting with a plan you approve; see [cloud-training.md](cloud-training.md).
Unsloth quotes about 73 GB for its own 16-bit Qwen4 LoRA, which is about the main weights alone (35B x 2 bytes): read
it as the PLE-offloaded figure.

### 4. Convert, fuse, serve

```bash
DRY_RUN=1 ./convert_and_serve.sh qwen4      # prints every command, runs nothing
./convert_and_serve.sh qwen4                # convert -> fuse -> serve (or one step: qwen4 convert|fuse|serve)
```

What it runs:

1. **Convert**: llama.cpp's `convert_lora_to_gguf.py --base BASE_HF_DIR adapter --outtype f16 --outfile
   adapter.gguf`. It needs the base's `config.json` and tokenizer, not its weights **[docs: llama.cpp; verified here
   with llama.cpp d0a75b3]**.
2. **Fuse**: `python -m periscope.packs lora fuse adapter.gguf --base SERVED.gguf --out adapter-fused.gguf`.
   llama.cpp's Qwen4 converter stores the Gated DeltaNet's `in_proj_qkv` and `in_proj_z` as **one** fused tensor,
   `blk.N.attn_qkv_gate.weight`, but its LoRA converter writes the adapter as two separate ones (`attn_qkv`,
   `attn_gate`), so llama.cpp refuses it: "LoRA tensor 'blk.0.attn_gate.weight' does not exist in base model"
   **[verified here: a toy qwen4exp through llama.cpp d0a75b3, whose converters match b12973's]**. Whether
   Unsloth's UD GGUFs hold the fused tensor (llama.cpp skips the fusion for some pre-quantized sources) is
   **[check on your Spark]**: `--inspect` below tells you.
   `lora fuse` stacks each pair's A matrices and puts their B matrices block-diagonally, with each part's scale
   folded in: exact, not an approximation. It goes by what your GGUF actually holds (`attn_qkv_gate`,
   `ssm_beta_alpha`, the mHC `hc_*_down_inject` pairs, a `--fuse-qkv` `attn_qkv`) and copies the adapter unchanged
   when there's nothing to fuse **[verified here: the fused adapter loads in llama-server and gives exactly the
   output of the split base with the unfused adapter]**. `FUSE=0` in `recipe.env` copies the adapter unfused.
3. **Serve**: `llama-server -m SERVED.gguf --lora adapter-fused.gguf $SERVER_ARGS` (put the flags you already serve
   with into `SERVER_ARGS` in `recipe.env`).

The gate before serving: `--verify` checks the fused file reproduces every part of the adapter and that every pair
passes llama.cpp's name and shape rules on your base (exit 0 required):

```bash
python -m periscope.packs lora fuse adapter.gguf --base SERVED.gguf --inspect          # what the base fuses
python -m periscope.packs lora fuse adapter.gguf --base SERVED.gguf --verify adapter-fused.gguf
```

Whether llama-server b12973 loads the fused file on the **real** Qwen4 UD GGUF is **[check on your Spark]**: the load
check copies llama.cpp's name and shape rules, not every later runtime check.

llama-server's adapter controls **[docs: llama.cpp common/arg.cpp and tools/server, read at b12973 and master
d0a75b3; verified here on a tiny Llama]**: `--lora FILE` (scale 1), `--lora-scaled FILE:SCALE` (colon, so no `:` in
the path), `--lora-init-without-apply` (all scales start at 0); `GET /lora-adapters` lists them; `POST /lora-adapters`
with `[{"id": 0, "scale": 0.5}]` sets scales, and **any adapter you leave out of the list goes to 0**; a per-request
`"lora": [{"id": 0, "scale": 1}]` overrides them for one request. llama.cpp scales each pair by
`scale x alpha / rank`.

**With Spark Swapper**: its Qwen4 card runs llama-server b12973 in Docker with your Hugging Face cache mounted
read-only and `--api-key`. Give the card a site override in `/etc/spark-swapper/models.json` whose `docker_run` is
the card's own list (copy it from `swapper/catalog.json`: an override replaces the whole list) plus `-v`,
`/home/you/_lora/qwen4-godot:/lora:ro` before the image name and `--lora`, `/lora/adapter-fused.gguf` after the
model's arguments **[check on your Spark: read from Spark Swapper's README and swapper/config.py, not tried]**.

**The merge route instead** (`--route merge`, or `./convert_and_serve.sh qwen4-merge`): `lora merge` puts the adapter
into the 16-bit weights shard by shard, then `convert_hf_to_gguf.py --outtype bf16` and `llama-quantize ... Q4_K_M`
make a normal GGUF with no adapter at run time **[verified here on a tiny Llama: the merged GGUF without `--lora`
answered every trained question exactly like base + adapter]**. Use it for adapters llama.cpp can't load. Its costs:
the adapter is a 16-bit LoRA (trained on a rented H200 or 2x H100, as for `lora16`), you need the 16-bit
checkpoint and room for a merged copy (the merge itself streams shard by shard and runs on the Spark), and
`llama-quantize` makes a standard `Q4_K_M`, not Unsloth's UD-Q4_K_XL per-layer recipe.

### Check that llama.cpp computes Qwen4 the way transformers does

Do this once, before you trust any base-against-adapter comparison on Qwen4. An adapter is trained in transformers
(or Unsloth) and served by llama.cpp; if the two compute Qwen4 differently, a difference in `lora eval` could be the
runtime, not your adapter. On a tiny Qwen4-Exp, an early mismatch between them turned out to be the test model's own
config (no `output_gate_type`, so transformers used SiLU where llama.cpp, like the real Qwen4 config, uses sigmoid;
and a missing `add_space_prefix=false`); with that fixed, llama.cpp matched transformers to about 1e-4 **[verified
here: llama.cpp d0a75b3, a toy config]**. Your llama.cpp build, your GGUF's quantization and the full-size model
weren't checked.

Every Qwen4 recipe ships `parity_check.py` for this (copied from Periscope's `lora_templates/`; it needs only torch,
transformers and numpy). It asks your llama-server for greedy tokens and the top logprobs on about 20 fixed prompts,
starting from transformers' own token ids, with `"cache_prompt": false`, then runs the same tokens through
transformers in one teacher-forced pass and compares: the tokenizers' ids, whether both pick the same top token at
every step (near-ties allowed), how far their logprobs are apart, and how many leading tokens both would generate.
The tolerances follow the GGUF's quantization (read from the server, or `--quant`). The bf16 checkpoint (~110-115 GB)
doesn't fit next to a running llama-server in the Spark's 128 GB, so it runs in two phases:

```bash
# 0. stop the served model; start llama-server on the GGUF you serve, without an adapter, one slot, no speculative
#    decoding (with Spark Swapper: the card's own docker run with -np 1; it keeps --api-key, so add --api-key-env below)
llama-server -m ~/models/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf --host 127.0.0.1 --port 8090 -np 1
# 1. while it runs (only the tokenizer is loaded here)
python parity_check.py --phase server --server http://127.0.0.1:8090 --hf-model ~/models/Qwen4-35B-A3B     --out parity_server.json                                   # add --api-key-env LLAMA_API_KEY if the server has a key
# 2. stop llama-server (and anything else on the GPU); transformers in bf16 needs the checkpoint's weights now
python parity_check.py --phase hf --hf-model ~/models/Qwen4-35B-A3B --in parity_server.json --report parity_report.json
```

It prints one line per check and `RESULT: PASS` or `RESULT: FAIL`, and exits 0 for PASS, 1 for FAIL, 2 when it
couldn't decide (`parity_report.json` keeps every number). **PASS**: the server computes what transformers computes,
up to quantization noise, so a base-against-adapter difference is the adapter's. **FAIL** on the tokenizer only: the
GGUF tokenizes text differently (the model check still used transformers' ids). **FAIL** on the model with top-token
agreement well under ~80% and logprob errors of ~0.3 nats or more: the computation differs; don't trust the
comparison, note the llama.cpp build and the GGUF's origin, and rerun with a BF16 or Q8_0 GGUF. **FAIL** just outside
the band with a 4-bit or smaller GGUF: most likely quantization; rerun with Q8_0. llama-server returns no logprobs
for a token after which the text ends inside a multi-byte UTF-8 character (CJK, emoji); the script checks only the
top token on those steps. Phase 2 needs the full checkpoint's weights (~112 GB), which the `gguf` route otherwise
doesn't **[the script: tested here on tiny models; to check on the Spark]**.

## GLM-5.3-Flash: trained on rented GPUs, served on one Spark

### 3. Rent and train

Periscope's cloud training does the renting part for you, with a plan you approve before anything leaves your
machine: **read [cloud-training.md](cloud-training.md)**. In short:

- **Any 8x H200 or 8x B200 machine over SSH** (RunPod, Lambda, Vast.ai, ...; one machine, ~768 GB of GPU memory
  needed by Periscope's rule of total parameters x 2 bytes x 1.2): `lora cloud plan RECIPE --provider ssh --host ...`,
  then `lora cloud submit ... --i-understand-this-uploads-my-data` (plus `--allow-private-data` for book text).
- **Hugging Face Jobs** `h200x8` (1128 GB) if your account can start it.
- **Together AI**: no. It lists LoRA fine-tuning of GLM-5.3, not GLM-5.3-Flash, and an adapter trained on one won't
  load on the other, so its plan refuses (unless you pass `allow_different_base` on purpose).
- **Fireworks AI**: only if your account's tunable list offers GLM-5.3-Flash; when it lists only GLM-5.3 the plan
  refuses, and even then the weights may stay hosted at Fireworks (downloads aren't confirmed).
- 8x H100 80GB (640 GB) is too small.

By hand, on the box: copy the recipe folder over with the README's `rsync` line (it leaves the four home-only
files out), install, and run the README's train command. The official release `zai-org/GLM-5.3-Flash` is block FP8
(~306 GiB) **[docs: your GLM repo's scripts/config.sh]**; a 16-bit LoRA trains on bf16, so the recipe's command for
that base already has `--dequantize-fp8` (transformers' `FineGrainedFP8Config(dequantize=True)`, **[check on the GPU
box]**); or point `--base` at a bf16 copy. `train_lora.py` spreads the model over every visible GPU (`device_map
auto`: simple, not fast) **[check on the GPU box]**.

### 4a. Merge the adapter into the weights

```bash
python -m periscope.packs lora merge --base-hf ~/models/GLM-5.3-Flash --adapter ~/adapters/glm-godot \
    --out ~/models/GLM-5.3-Flash-mine --dtype bf16 --dry-run        # the plan: bytes to write, free space, matches
python -m periscope.packs lora merge --base-hf ~/models/GLM-5.3-Flash --adapter ~/adapters/glm-godot \
    --out ~/models/GLM-5.3-Flash-mine --dtype bf16
```

- **Low memory**: every shard is streamed; untouched tensors are copied byte for byte, adapted ones are merged a
  block of rows at a time (a few hundred MB in all), and finished shards are dropped from the page cache, which
  matters on the Spark, where the page cache shares memory with the GPU. It runs on the CPU, so it can run on the Spark or on
  the box. **[verified here: equal to PEFT's merge_and_unload within 1e-4 on tiny GLM-5.3-Flash, Qwen4 and Llama
  models built from transformers' classes; 185 MB peak on a 4096 x 8192 test tensor]**
- **FP8 base, and the merged copy's size**: Z.AI's release is block FP8 (`weight` in F8_E4M3 plus
  `weight_scale_inv`), ~306 GiB. The merge reads it as it is: no bf16 copy is needed. Tensors the adapter touches are
  dequantized with their 128 x 128 block scales, merged and written in bf16, and listed in config.json's
  `quantization_config.modules_to_not_convert`; every other tensor is copied byte for byte and stays FP8, which
  exllamav3 reads directly. They are never put back into FP8 (a LoRA delta is typically well under 1% of a weight,
  while e4m3 rounds in steps of about 6%). So the merged copy is **not** ~640 GB of bf16: it is the release's ~306 GiB
  plus one byte per weight for the tensors the adapter touched. With the recipe's attention-only targets that is
  about 306-323 GiB **[estimate: attention is part of the 18B active parameters]**; a LoRA on the routed experts
  pushes it towards a full bf16 copy (~640 GB). A merge into a bf16 copy writes ~640 GB whatever the adapter touched.
  The dry run prints the exact bytes (from the shard headers) and the free space where it writes.
- **Resumable**: an interrupted merge skips shards whose sha256 still matches the same plan.
- Read `periscope-merge.json` afterwards: every remapped module name, and `retained` (how much of the delta survived
  rounding to bf16; near 1.0 is good; if not, merge again with `--dtype fp32`).
- Refused: adapters whose tensors match nothing in the base (unless `--allow-unmatched`), DoRA and other variants
  that aren't a plain weight delta, fused 3-D routed-expert LoRA factors, and inits that rewrote the base (PiSSA,
  OLoRA, ...: convert them with PEFT first). GLM-5.3-Flash stores its routed experts one 2-D tensor per expert
  (`...mlp.experts.N.gate_proj.weight`), and a LoRA trained on those merges with no error or warning: each expert
  tensor it touches is written in bf16 (the size above) and later requantized to 2.5 bpw with the rest.

**Where to do steps 4a-4b.** The box is the easier place: the base is already there, exllamav3 publishes x86_64
CUDA wheels, and only the ~95 GiB EXL3 folder has to come home. On the Spark, exllamav3 must be built from source for
aarch64 + CUDA 13 (sm_121) **[check on your Spark]**, and the base (~306 GiB) and the merged copy (~306-323 GiB) both
need to be on its disk.

### 4b. Requantize to EXL3

Your GLM repo serves an EXL3 checkpoint: Mia-AiLab/GLM-5.3-Flash-EXL3-2.5bpw, 2.5 bpw routed experts with the `mul1`
codebook and native 5/6-bit `mul1` dense, attention and `lm_head` layers, ~100 GiB in memory **[docs: your GLM
repo's README]**. The merged model has to become the same kind of checkpoint. The recommended way is your GLM repo's
own converter, on its `claude/private-variant` branch (pushed to gnubyte/GLM-5.3-Flash-1210-DGX-Spark):

```bash
cd ~/glm-5.3-flash-1210-dgx-spark && git checkout claude/private-variant
DRY_RUN=1 ./scripts/variant.sh convert ~/models/GLM-5.3-Flash-mine ~/models/GLM-5.3-Flash-mine-exl3   # the plan
./scripts/variant.sh convert ~/models/GLM-5.3-Flash-mine ~/models/GLM-5.3-Flash-mine-exl3
EXL3_RESUME=1 ./scripts/variant.sh convert ~/models/GLM-5.3-Flash-mine ~/models/GLM-5.3-Flash-mine-exl3   # after a stop
```

It checks the merged folder, writes an exllamav3 recipe that copies the stock checkpoint's width **tensor by
tensor** (when the stock is on disk; on the box, bring it along: `./scripts/variant.sh recipe > recipe-stock.yaml`
on the Spark, then `EXL3_RECIPE=recipe-stock.yaml ./scripts/variant.sh convert ...` on the box), runs exllamav3's
`convert.py` (with the stock on disk its dry run shows `-rcp RECIPE -hb 6 -mb 4 -vb 16 -cb mul1 --out_scales
auto`), and checks the result. The set-up
commands for exllamav3 are in that README ("Convert (step 4)"). `EXL3_DEVICES=0,1,...,7` spreads the work over the
box's GPUs.

Periscope prints the plain version of the command too:

```bash
python -m periscope.packs lora exl3-command --merged ~/models/GLM-5.3-Flash-mine \
    --out ~/models/GLM-5.3-Flash-mine-exl3 --bits 2.5 --head-bits 6
# python convert.py -i .../GLM-5.3-Flash-mine -o .../GLM-5.3-Flash-mine-exl3 -w .../GLM-5.3-Flash-mine-exl3-work -b 2.5 -hb 6 -cb mul1
```

and `python -m periscope.packs.lora_merge recipe-from-reference STOCK_DIR --out recipe.yaml --merged MERGED
--exl3-out OUT --work WORK --exllamav3 ~/exllamav3 --script quantize.sh` writes a script that copies the stock's
widths, like `variant.sh` does. The plain `-b 2.5` command lets exllamav3 choose each tensor's width within the
budget, which may give experts widths TensorFold's GB10 kernels weren't written for, and quantizes the vision tower
(convert.py's default) where `variant.sh` keeps it bf16: run `./scripts/variant.sh check` on its output either way.
(`./convert_and_serve.sh glm` in the recipe runs this plain command, with `-hq`.)

**What was verified about the flags, and what was inferred.** Read in exllamav3's
[doc/convert.md](https://github.com/turboderp-org/exllamav3/blob/master/doc/convert.md) (re-read on 2026-12-21) and
its argparse in `convert_model.py` at commit 4a6d9e22: `-i/--in_dir` (unquantized HF format: `config.json`,
`tokenizer.json`, `.safetensors`), `-o/--out_dir` (created, or overwritten), `-w/--work_dir` (needs room for a whole
copy of the output; holds the checkpoints), `-b/--bits` (target average bpw), `-hb/--head_bits` (lm_head, integer
1-8, default 6), `-cb/--codebook` (`mul1` default, `mcg`, `3inst`), `-hq` (promotes attention and shared-expert
layers; +0.05-0.10 bpw on MoE models), `-rcp/--recipe` (per-tensor widths, later entries win, every quantized tensor
must be covered), `--out_scales` (`auto` default), `-d/--devices`, and `-r/--resume` with `-w`. Inferred, not
verified: that this reproduces the stock checkpoint closely enough for TensorFold to serve it at full speed (the
stock may have been made with another exllamav3 version), conversion time and memory for 320B on one GB10, and the
aarch64 build **[check on your Spark]**. Resume caveat (read in exllamav3's `prepare()`): a resume restores most
settings from the job but takes `--out_scales`, `-cb` and `-d` from the command line again, defaulting to `auto`,
`mul1` and GPU 0. Periscope's resume command (`convert.py -w WORK -r`) is right for the command it printed, which
uses those defaults; for a job started with other values use `EXL3_RESUME=1 ./scripts/variant.sh convert`, which
passes the job's own values again.

### 4c. Check, switch, restart (and switch back)

```bash
cd ~/glm-5.3-flash-1210-dgx-spark
./scripts/variant.sh check ~/models/GLM-5.3-Flash-mine-exl3      # exit 1 if the engine or one Spark would refuse it
./scripts/variant.sh use ~/models/GLM-5.3-Flash-mine-exl3 mine   # a marked block in scripts/local.sh
./start.sh restart                                               # serves it as model GLM-5.3-Flash-mine on :8888/v1
./scripts/variant.sh status                                      # what start.sh serves, and why
./scripts/variant.sh stock && ./start.sh restart                 # back to the stock (local.sh restored byte for byte)
```

`check` reads headers only and refuses what the engine or the Spark's memory would refuse (wrong model type, not
EXL3, a codebook other than `mcg`/`mul1`, `.out_scales` tensors, a size that leaves no KV pool, ...). `use` writes
`MODEL_SOURCE=local`, `MODEL_DIR=...`, `SERVED_NAME=GLM-5.3-Flash-mine` into a marked block of `scripts/local.sh`
(backing the file up first); `use DIR GLM-5.3-Flash` keeps the stock name for clients that expect it. Without the
branch, `MODEL_SOURCE=local MODEL_DIR=~/models/GLM-5.3-Flash-mine-exl3 ./start.sh` does the same for one start.
**[verified in the GLM repo's tests on planted checkpoints and a stand-in convert.py; the load on a GB10 is check on
your Spark]**. The repo's DFlash2 drafter was trained for the stock model, so draft acceptance may drop a little
**[check on your Spark]**.

`python -m periscope.packs.lora_merge spark-plan --merged ~/models/GLM-5.3-Flash-mine --glm-repo
~/glm-5.3-flash-1210-dgx-spark --adapter /path/on/box/adapter` prints steps 4a-5 as numbered shell commands with your
paths, each with where it runs and its label.

## Step 5: the verdict (keep it only if it helps)

`lora eval` scores the base model and your model on the same held-out tests (and Godot tasks), pairs the answers item
by item, and writes a plain-English KEEP or DON'T KEEP.

**Qwen4 with an adapter route (`gguf` or `lora16`)**: one llama-server holds both models: the adapter at scale 1
is yours, at scale 0 it is the base. `lora eval` switches it through `POST /lora-adapters` and puts the original
scales back afterwards, also when the eval fails:

```bash
export LLAMA_API_KEY=...            # Spark Swapper's card runs llama-server with --api-key
python -m periscope.packs lora eval --url http://SPARK:PORT/v1 --model qwen4-35b-a3b --toggle-lora \
    --packs godot-4,game-feel --godot --n 3 --recipe-dir qwen4-godot --api-key-env LLAMA_API_KEY
```

```python
from periscope.packs import adapter_eval as ae
res = ae.evaluate_adapter(["godot-4", "game-feel"],
                          base=ae.TargetSpec("http://SPARK:PORT/v1", "qwen4-35b-a3b", kind="llama-server",
                                             api_key_env="LLAMA_API_KEY"),
                          toggle_lora=True, recipe_dir="~/KnowledgePacks/_lora/qwen4-godot", godot_n=3)
print(ae.summary_text(res))
```

- **Pass the recipe** (`--recipe-dir`: its folder or its slug; `recipe_dir=` in Python): the held-out set then comes
  from the export's `data/heldout.json`, probes changed since the export go to a separate "drift" group, and the
  report is saved beside `recipe.json` with an entry in its history. Without it the pack's current tests are used,
  reports go to `--out-dir` (default `<periscope data>/lora-evals`), and a note says the held-out set couldn't be
  checked against the export.
- **API key**: `/v1` and `/lora-adapters` answer 401 without it. Name the environment variable that holds it
  (`--api-key-env VAR`; `--adapter-api-key-env` for a second endpoint, which otherwise uses the first one's). The key
  is read at run time, never written down, and printed as `***` if anything echoes it.
- **The prompt cache is off.** Every request to a `--kind llama-server` side (the default with `--toggle-lora`)
  carries `"cache_prompt": false`, so no answer depends on what the server cached from earlier requests: on Qwen4's
  hybrid layers, llama-server's default cache was seen to change greedy output (prompt A, then B, then A again gave
  different tokens from the first A, on a tiny Qwen4-Exp with llama.cpp d0a75b3; to check with b12973). Other kinds
  get the field only with `--cache-prompt on|off` (some OpenAI-compatible servers refuse fields they don't know). The
  report records per side whether it was sent and warns when the two sides differ.
- **Check parity first** ([above](#check-that-llamacpp-computes-qwen4-the-way-transformers-does)): until
  `parity_check.py` passes on your build and GGUF, a difference may be the runtime's, not the adapter's.
- The scale switch is global: other clients of that server see the adapter off while the base side runs. Toggle mode
  needs a single-model llama-server (not router mode). `adapter_scale=0` is refused (both sides would be the base).
- **[verified here: a real llama-server (llama.cpp d0a75b3) with a tiny Llama and trained LoRA; at scale 0 every
  answer was byte-identical to a base-only server]**. That b12973 behaves the same: its LoRA flags, routes, request
  parsing and converter are the same as in master, which only adds an expert-count check to the adapter loader
  **[docs: the two sources compared]**; **[check on your Spark]**.

**Qwen4 with the merge route**: serve the stock GGUF and the merged one on two ports and give both:
`lora eval --url http://SPARK:8080/v1 --model qwen4-35b-a3b --kind llama-server --adapter-url http://SPARK:8081/v1
--adapter-model qwen4-godot --packs godot-4,game-feel --godot --recipe-dir qwen4-godot`.

**GLM on one Spark**: one Spark holds one ~100 GiB checkpoint at a time, so the two sides take turns. `lora eval`
handles that with a **saved base report**: score the stock model alone while it serves and save the result; after
the switch, score your model alone against that report. The verdict is the one two live endpoints get, with the same
pairing, thresholds and damage checks.

```bash
# 1. while the stock model serves (it answers as GLM-5.3-Flash on :8888/v1)
python -m periscope.packs lora eval --url http://SPARK:8888/v1 --model GLM-5.3-Flash --kind tensorfold \
    --packs godot-4,game-feel --godot --n 3 --recipe-dir glm-godot --save-base-report
# 2. on the Spark: switch to your variant
cd ~/glm-5.3-flash-1210-dgx-spark && ./scripts/variant.sh use ~/models/GLM-5.3-Flash-mine-exl3 mine && ./start.sh restart
# 3. your model, against the saved report (packs, conditions and Godot settings come from the report)
python -m periscope.packs lora eval --url http://SPARK:8888/v1 --model GLM-5.3-Flash-mine --kind tensorfold \
    --recipe-dir glm-godot --against-report latest
```

- `--against-report` takes the report's path, its id (printed when it is saved) or `latest`: the newest base report
  in `--recipe-dir`, else `--out-dir`, else `<periscope data>/lora-evals`. Give step 3 the same `--recipe-dir` (or
  none) as step 1: with a recipe the held-out set is the training export's, without one the packs' current tests.
- The run is refused before any request when the packs' prompts or held-out sets, the regression set, the Godot
  tasks, the conditions, thinking or the limit would differ from the report's: a base report is only good for the
  pack versions it was made from. After changing a pack, put the stock back and save a new base report. With
  `--against-report`, `--adapter-url`, `--adapter-model` and `--toggle-lora` are refused (there is one endpoint).
- `--target-key-env` is `score`'s; here it is `--api-key-env VAR` if the server has a key (TensorFold's
  `TENSORFOLD_API_KEY`).
- GLM recipes print these two commands as `python -m periscope.packs lora eval ...` (in `recipe.json`'s
  `commands.eval_base_report` / `eval_against_report` and the README), with `--godot` or `--no-godot` spelled out.
  Recipes made by an earlier version print `python -m periscope.packs.adapter_eval ...`: run those as
  `python -m periscope.packs lora eval` with the same arguments (or remake the recipe), since the module form takes a
  recipe folder only (no slug), no `--pack-root` and no `--allow-hosted`, and doesn't refuse hosted servers for packs
  built from books.

Two other ways, for when they suit you better:

1. **`evaluate_adapter` with `between_sides`** (Python): both sides use the same URL, and a function you pass swaps
   the served checkpoint after the base side, so one call does both:

   ```python
   import os, subprocess, time, urllib.request
   from periscope.packs import adapter_eval as ae

   REPO = os.path.expanduser("~/glm-5.3-flash-1210-dgx-spark")      # run this on the Spark
   EXL3 = os.path.expanduser("~/models/GLM-5.3-Flash-mine-exl3")
   URL, KEY = "http://127.0.0.1:8888/v1", os.environ.get("TENSORFOLD_API_KEY", "")

   def wait_for(model, timeout=3600):
       req = urllib.request.Request(URL + "/models", headers={"Authorization": f"Bearer {KEY}"} if KEY else {})
       t0 = time.time()
       while time.time() - t0 < timeout:
           try:
               with urllib.request.urlopen(req, timeout=10) as r:
                   if model.encode() in r.read():
                       return
           except OSError:
               pass
           time.sleep(15)
       raise RuntimeError(f"{model} didn't come up on {URL}")

   def swap_to_variant():
       subprocess.run(["./scripts/variant.sh", "use", EXL3, "mine"], cwd=REPO, check=True)
       subprocess.run(["./start.sh", "restart"], cwd=REPO, check=True)
       wait_for("GLM-5.3-Flash-mine")

   key_env = "TENSORFOLD_API_KEY" if KEY else ""
   res = ae.evaluate_adapter(["godot-4", "game-feel"],
                             base=ae.TargetSpec(URL, "GLM-5.3-Flash", kind="tensorfold", api_key_env=key_env),
                             adapter=ae.TargetSpec(URL, "GLM-5.3-Flash-mine", kind="tensorfold", api_key_env=key_env),
                             between_sides=swap_to_variant,
                             recipe_dir="~/KnowledgePacks/_lora/glm-godot", godot_n=3)
   print(ae.summary_text(res))      # the Spark now serves the variant: variant.sh stock + restart to go back
   ```

   That the served model list names `GLM-5.3-Flash-mine` after the restart is **[check on your Spark]**; the report
   warns when every answer came out the same on both sides (a swap that didn't happen).
2. **Two machines** (a second Spark serving the stock): `lora eval --url http://STOCK_HOST:8888/v1 --model
   GLM-5.3-Flash --kind tensorfold --adapter-url http://SPARK:8888/v1 --adapter-model GLM-5.3-Flash-mine --packs
   godot-4,game-feel --godot` (`STOCK_HOST` is yours to fill in). `lora cloud fetch`'s next steps and `spark-plan` print the
   one-Spark pair above (a saved base report, then `--against-report latest`).

**A fairness caveat for GLM.** Against the stock checkpoint, the difference measures your adapter **and** the
difference between two quantizations made by different people with possibly different settings. For a clean
comparison, also requantize the *unmerged* base with the same settings and use that as the base side; otherwise read
the delta as "adapter + requantization". (Reasoned from how the two checkpoints are made; **[check on your Spark]**.)

### How the verdict decides

It reuses the thresholds of Periscope's own `compile`. The adapter is kept only if **all** of these hold:

1. **It helps**: closed-book accuracy on the packs' tests rises by at least **5 points**, or the Godot closed-book pass
   rate by at least **10 points**. A rise counts only on at least 4 paired items with at least 2 more right answers,
   and with no more than half of its items left out (no verdict on one side), so one changed answer can't carry the
   decision. Neither of the two may fall by more than 5 points.
2. **It breaks nothing it wasn't taught**: each part of the controls (held-out facts, locality questions, made-up
   things it must still say it doesn't know) drops by no more than **5 points**, so do all controls together (a gain
   in one part can't hide a loss in another), and so does the regression set (general questions no pack should
   change). At least one of these must include items the base model got right: if the base got all of them wrong,
   nothing could fall, the check is reported as "couldn't show damage", and the adapter isn't kept.
3. **Retrieval doesn't suffer**: with the pack's facts in front of it, it gets no worse than **2 points**.
4. **Godot with the rules** doesn't drop by more than **5 points**.

Every check compares exact counts; the rounded percentages are for reading. A check that couldn't be measured is said
so and doesn't count either way, except that a verdict with no damage check at all is never KEEP. In the tiny-model
run, an adapter that learned its two facts (closed-book 0/5 → 4/5) but also answered "What is the capital of France?"
with the vault code got **DON'T KEEP**: with a random base the controls were blind, and with a pack of locality
questions that could see the damage, "locality fell 60% → 0%" **[verified here]**.

**Then:**

- **KEEP**: leave it in place. Qwen4: keep the Spark Swapper override (or your llama-server command) with `--lora`.
  GLM: leave the `variant.sh` block in `scripts/local.sh`. Keep the recipe folder: `recipe.json`'s history now
  records the eval, the packs and versions it was made from, and whether it holds private material. If the recipe
  belongs to a variant, record the verdict there too: `python -m periscope.packs variant record-eval SLUG latest`.
- **DON'T KEEP**: take it out (drop `--lora`, or `./scripts/variant.sh stock && ./start.sh restart`). Read the
  reasons: a fall in the controls usually means too few examples, too many epochs or too high a learning rate for
  the amount of data; no rise usually means the packs teach too little that the tests ask about. Add behaviours,
  remake the recipe (same `--out`: your `recipe.env` edits survive), retrain, evaluate again.

HTTP: `POST /lora/eval` (a job) takes `{url, model}` and one of `adapter_url` / `adapter_model`, `toggle_lora: true`
(with `lora_id`, `lora_url`), `save_base_report: true` or `against_report` (an id, a path or `"latest"`); also
`packs`, `recipe` (a slug or folder), `godot`, `n`, `conditions`, `godot_conditions`, `godot_tasks`, `limit`,
`thinking`, `regression`, `kind`, `adapter_kind`, `api_key_env`, `adapter_api_key_env`, `cache_prompt`,
`extra_body`, `out_dir` and `allow_hosted`. Bad kinds, conditions or URLs are a 400 before the job starts; an
`against_report`, recipe or pack that can't be found is a 404; a recipe or `out_dir` inside a pack's folder is a 400.
One evaluation runs at a time, and not beside a Godot benchmark or a compile.

## As a variant: the same path, recorded

A variant ([teach-your-models.md](teach-your-models.md#7-variants-your-own-version-of-a-model-file)) can carry this
path for you. `variant plan` on a Qwen4 or GLM-5.3-Flash file plans the training on this computer unless you ask for
another way: `--method external-lora` (`variant plan`,
`explain`, `build`, `rebuild`; with `--base-hf` and `--lora-route`), or `"method": "external-lora"` in
`POST /variants/plan` and `POST /variants/build`:

```bash
python -m periscope.packs variant plan ~/models/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf --packs godot-4,game-feel \
    --method external-lora --name qwen4-godot --base-hf ~/models/Qwen4-35B-A3B
python -m periscope.packs variant build qwen4-godot --model ~/models/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf \
    --packs godot-4,game-feel --method external-lora --base-hf ~/models/Qwen4-35B-A3B
#   ... train, convert, serve and evaluate as above (the plan prints every step with its command), then:
python -m periscope.packs variant record-eval qwen4-godot latest     # or POST /variants/{slug}/eval {"report": "latest"}
```

(The variant module's own CLI, `python -m periscope.packs.variant`, takes the same commands, and the plan's steps
print that form.) A pack with no tests yet doesn't hold up the `lora eval` steps: `lora eval` leaves it out of the
packs' scores and says so, and the step carries that as a warning.

The build writes the LoRA recipe to `<root>/_lora/variant-<slug>/` (retrieval stays on as it is) and records it in
the variant. The plan lists every step with its command and what it waits for: export, recipe, copy to the Spark
(`rsync -a RECIPE/ spark:~/_lora/<slug>/`; for routes `lora16` and `merge` also `lora-copy-spark`, since training
happens on a rented box), train (or `lora cloud plan/submit`), convert and serve, `lora eval` (always with `--godot`
or `--no-godot` spelled out), and `record-eval`. A step that needs something only you know (your Spark's address, a
job id) holds a CAPITALISED placeholder and says so. For GLM, `lora-eval-base` waits until the recipe folder exists.
`record-eval` refuses a report made for another LoRA recipe; `variant list` then shows whether the newest build was
kept. With packs built from your books and a target server outside your machines, the eval steps carry a warning and
are blocked: `lora eval` needs `--allow-hosted` for that, which the plan never prints for you.

## Memory and time

| Step | Memory | Time | Source |
| :--- | :--- | :--- | :--- |
| Either model on this computer (`local-lora`) | what the Mac has, 16 GB or more: the rest of the file is read as it is needed | `variant inspect` works it out for your computer | **[estimate]**, see the [README](../README.md#how-fast-and-what-it-takes) |
| Qwen4 with Unsloth on the GGUF you serve (`gguf`), on the Spark | ~8 GB of GPU memory for UD-Q4_K_XL with offload | not given | **[docs: Unsloth's Qwen4 guide, via search results; check on your Spark]** |
| Qwen4 16-bit LoRA, PEFT (`lora16`), on a rented box | ~112 GB of bf16 weights (all ~56B parameters, the PLE table included) plus activations and a small optimizer state: ~130-134 GB, so one H200 141GB (tight) or two 80/96 GB GPUs; ~84 GB with the PLE table kept off the GPU (not done by `train_lora.py`) | ~0.21 GPU-hours on H100/H200 for 10M training tokens (5,000 chats of ~1,000 tokens, 2 epochs): 6 x 3.8B active x 1e7 = 2.28e17 FLOPs at 30% of 989 TFLOPS, so ~6.4 min on two GPUs | **[estimate]**: `cloud_train.estimate(recipe, gpu="h100")` (Qwen4's counts come from its model facts). MoE training often runs slower than 30% |
| Qwen4 16-bit LoRA with Unsloth | ~73 GB quoted: about the main weights alone (35B x 2 bytes), so read it as the PLE-offloaded figure | not given | **[docs: Unsloth's Qwen4 guide, via search results]** |
| Convert + fuse the adapter | the adapter's size (`lora fuse` reads only the base's header) | seconds to minutes | **[verified here]** on tiny files (3.7 s convert); real adapters are tens to hundreds of MB **[estimate]** |
| Serving Qwen4 with the adapter | the served model (UD-Q5_K_M: 27 GB in memory plus a 15 GB engram read from disk, per Spark Swapper's catalog) plus the adapter | — | Spark Swapper's `swapper/catalog.json` |
| GLM 16-bit LoRA | ~640 GB of bf16 weights; Periscope's rule 768 GB: 8x H200 (1128 GB) or 8x B200 (1440 GB) | ~1 GPU-hour of compute for 10M tokens with 18B active (~8 min on 8x H200); downloading the base and setup usually cost more | **[estimate]**, see [cloud-training.md](cloud-training.md#costs) |
| GLM merge | a few hundred MB of RAM; disk: the FP8 base (~306 GiB) plus a merged copy of ~306-323 GiB with attention-only targets | bound by disk speed; not measured on 300+ GiB | **[verified here]** on small checkpoints; **[check]** on the real one |
| EXL3 conversion | output ~95 GiB plus as much again for the work folder | hours; not measured | **[docs: exllamav3 doc/convert.md]** for the disk rule; time **[check]** |
| Serving the GLM variant | must fit where the stock did: 100.29 GiB in memory at 2.5 bpw | — | **[docs: your GLM repo's README]**; `variant.sh check` estimates the KV pool left |

Disk on the Spark for GLM, if you merge and convert there: the base (~306 GiB FP8), the merged copy (~306-323 GiB
with the recipe's attention-only targets) and the EXL3 folder plus its work folder (~2 x 95 GiB): budget about
850 GiB, more if your adapter touches the routed experts. Delete the merged copy once the EXL3 one serves well; keep
`adapter/` (small): it can be merged again.

## Rebuilding on a newer base

An adapter is tied to the exact weights it was trained on. The packs aren't, so rebuilding is mostly rerunning the
steps. One made on this computer is one command: `python -m periscope.packs variant rebuild glm-godot --model NEW.gguf`.
For the others:

| What changed | What to do |
| :--- | :--- |
| **Same weights, another quantization** (Spark Swapper switches UD-Q5_K_M to UD-Q4_K_XL; Unsloth re-uploads a quant) | An adapter trained on the 16-bit weights (`lora16`) applies to any quantization of them; one trained by Unsloth on a GGUF (`gguf`) was fitted to that file's rounding, so it usually carries over but deserves a fresh verdict (or a retrain on the new file). Run `lora fuse` against the new GGUF (it goes by what that file holds), `--verify`, `parity_check.py`, and evaluate again. `python -m periscope.packs fingerprint NEW.gguf --against OLD.gguf` tells you: `same-base` means the same weights at another quantization; `same-shape` or `different` means retrain. |
| **Same GLM weights, a new stock EXL3** | No retraining: requantize your merged copy with the new stock's widths (`./scripts/variant.sh recipe` with the new stock on disk, then `convert`), check, evaluate. Keep the merged copy (or the adapter, to merge again) for this. |
| **A new base model** (Qwen4.x, a new GLM-5.3-Flash release, GLM-5.4-Flash) | Retrain. **Benchmark first** (step 0): a newer base may already know what your packs teach. Then `lora recipe` with the new base (a new folder, or the same `--out`, which keeps your `recipe.env` edits and adds to the history), train, convert, and evaluate against the **new** base, not the old one. |
| **Your packs grew** | Remake the recipe (the export records each pack's version), retrain, evaluate. Probes added or reworded since the export are reported as drift, not counted. |

Keep each recipe folder: `recipe.json` (packs and versions, the base's fingerprint, settings, eval history),
`data/manifest.json`, `adapter/` and its `train_manifest.json` say exactly what you built and from what.

## Pitfalls

- **Routed experts**: never train them for llama.cpp (llama.cpp#34019, "Unprocessed experts"; reported open in
  December 2026: check it). The merge refuses fused 3-D expert LoRA factors. For GLM, per-expert 2-D LoRAs merge
  without a warning, but those tensors go to bf16 (a much bigger merged copy) and are requantized to 2.5 bpw, so a
  small delta may not survive (reasoning, not a measurement).
- **Converter scale traps**: `convert_lora_to_gguf.py` writes only `lora_alpha`: it drops PEFT `alpha_pattern` and
  ignores rsLoRA (`use_rslora`). Train without rsLoRA for llama.cpp. If you used `alpha_pattern` on `in_proj_qkv` /
  `in_proj_z` / `in_proj_b` / `in_proj_a`, give the real alphas to `lora fuse --alpha in_proj_z=ALPHA`
  **[verified here on a toy qwen4exp: without it the gate rows are wrong; with it the result matches PEFT's merge
  within 1e-5]**.
- **The Qwen4 converter needs the model's own config**: it asserts on the MTP layer count
  (`mtp_num_hidden_layers`) **[verified here on the toy qwen4exp]**.
- **Parity before comparisons**: run the recipe's `parity_check.py` on your llama.cpp build and GGUF before you
  trust any A/B result ([how](#check-that-llamacpp-computes-qwen4-the-way-transformers-does)). The toy mismatch seen
  earlier was the test model's config (SiLU where the real Qwen4 config, and llama.cpp, use a sigmoid output gate),
  not llama.cpp; with it fixed the two matched. `train_lora.py`'s check answers (`--check-prompt`, saved in
  `train_manifest.json`) are a quick second look with the adapter on.
- **Prompt cache on the hybrid model**: on the toy qwen4exp, llama-server's prompt cache sometimes changed a greedy
  answer (prompt A, then B, then A again gave different tokens). `lora eval`, `godot bench` and `score` send
  `"cache_prompt": false` to a target given as `--kind llama-server` (the default with `--toggle-lora`), and
  `parity_check.py` always does, so this can't skew them; your own clients still use the server's default **[check on your Spark with b12973]**.
- **Thinking**: train with the thinking setting you serve with.
- **Memory is shared**: on the Spark, stop the served model before training, merging or converting.
- **401 from the server**: llama-server with `--api-key` (Spark Swapper) and TensorFold with `TENSORFOLD_API_KEY`
  need the key on every request, `/lora-adapters` included.
- **The served name changes** with `variant.sh use DIR NAME`: clients ask for `GLM-5.3-Flash-NAME` (or pass
  `GLM-5.3-Flash` as NAME to keep the stock one).

## What was checked, and what wasn't

| Step | Verified here on a tiny model | From official docs | Check on your Spark (or GPU box) |
| :--- | :--- | :--- | :--- |
| Training on this computer (`local-lora`) | inspect, plan, build, KEEP and DON'T KEEP, adapter, rebuild, on tiny random models of both architectures in one file and in parts; gradients against transformers; the adapter in llama.cpp | — | the real files on your Mac: speed, memory, how much it helps |
| Export | schema, holdout, control leaks, replay, determinism across processes, `datasets` loads both formats, TRL SFT and DPO run on it with zero sockets | Unsloth/axolotl/LLaMA-Factory accept the alpaca and sharegpt layouts | — |
| Recipe | folder layout, routes, README, folder safety, architecture from GGUF headers, `recipe.env` survives remakes | — | the paths on your machines |
| Layer selection | full-size Qwen4-Exp and GLM-5.3-Flash classes (transformers 5.27.1) on the meta device: attention trained, experts/engram/vision/head frozen | Unsloth's Qwen4 guide: attention-only, experts/engram/vision frozen (via search results) | the real checkpoint's module names (`--list-modules`) |
| Training (`lora16`, PEFT) | end to end on CPU: loss falls, answer-only mask, attached-layers check, DPO stage, byte-identical rerun | Hugging Face's Qwen4 blog for the sizes (~56B with the PLE table, ~112 GB in bf16) | that it fits a rented H200 141GB (or 2x H100); time per step |
| Training (`gguf`, Unsloth) | only against a stand-in Unsloth (calls, kwargs, import order, refusals) | Unsloth 2026.12.13's source (read); GGUF training v0.1.930-beta+, ~8 GB (via search results) | everything: the real Unsloth never ran here |
| Convert (`convert_lora_to_gguf.py`) | llama.cpp d0a75b3 on a tiny Llama and a toy qwen4exp; writes separate `attn_qkv`/`attn_gate` adapters | b12973's converter is byte-identical to master's | your adapter from the real Qwen4 |
| `lora fuse` | fused adapter loads in llama-server and equals split base + unfused adapter (toy qwen4exp, exactly; `--fuse-qkv` Llama, 6/6 answers); `--verify` rejects the unfused file | llama.cpp's merge table, loader rules and scale (`alpha / rank`) at b12973 and d0a75b3 | that b12973 loads the fused file on the real UD GGUF |
| Serving with `--lora`, toggling | real llama-server d0a75b3: scale 0 equals the base byte for byte; per-request `lora`; scales restored | flags and routes in llama.cpp's source | Spark Swapper's override; the API key |
| Parity (`parity_check.py`) | tiny models: transformers against a real llama-server; the toy Qwen4-Exp matched to ~1e-4 once its config named the sigmoid output gate | llama-server's `/tokenize`, `/apply-template`, `/completion` and its logprobs | PASS on your build and your GGUF, on the full-size model |
| Verdict (`lora eval`) | toggle mode and two endpoints on real llama-servers; saved base reports and `--against-report` against stand-in servers; held-out set from `heldout.json`; blind controls give DON'T KEEP; Godot pairing with real Godot 4.8 | — | real numbers on your packs; against a real TensorFold server |
| Merge (Qwen4 merge route) | equal to PEFT's merge (fp32 exact, bf16 within 1e-3); merged → GGUF → Q8_0 serves the same trained answers | llama.cpp's `convert_hf_to_gguf.py`, `llama-quantize` | the real 16-bit checkpoint; UD vs standard quants |
| Merge (GLM) | parity with PEFT on tiny GLM-5.3-Flash classes; block-FP8 edge blocks vs a reference; untouched tensors copied as stored; resume; refusals | — | wall time and page cache on ~306 GiB; the merged size (reasoned from parameter counts) |
| GLM training | — | Unsloth: no 4-bit QLoRA for MoE (not re-read); transformers' `FineGrainedFP8Config` | 8x H200/B200, `--dequantize-fp8`, time; see cloud-training.md for the providers (stand-ins only) |
| EXL3 conversion | only exllamav3's `prepare()` (argument parsing, resume) on CPU, in the GLM repo's tests | flags: doc/convert.md (re-read 2026-12-21), convert_model.py at 4a6d9e22 | aarch64 build, time, memory, TensorFold serving the result |
| GLM repo `variant.sh` | check/use/stock/status/recipe/convert on planted checkpoints and a stand-in convert.py | your repo's README, prepare.sh, engine patch 0055 | the first real `./start.sh` with your EXL3 folder |

Run the tests yourself (no GPU needed):

```bash
cd ~/code/periscope/engine
python -m unittest tests.train_export_test tests.lora_recipe_test tests.lora_fuse_test tests.lora_merge_test \
    tests.adapter_eval_test tests.variant_test tests.cli_g3_test
```

The heavier tests skip, with the reason, unless their tools are there: the recipe's training tests run under the
Python `PERISCOPE_LORA_PYTHON` names (one with transformers, peft and trl), the merge's and export's PEFT, TRL and
`datasets` checks when you run the tests with such a Python, and the llama.cpp converter tests when
`PERISCOPE_LLAMA_CPP` points at a llama.cpp checkout.

## Sources

- Hugging Face's Qwen4 blog: https://raw.githubusercontent.com/huggingface/blog/main/qwen4.md (line 21: ~35B main
  parameters, ~3.8B active, ~20.5B PLE parameters, ~56B in total)
- Unsloth's Qwen4 guide: https://unsloth.ai/docs/models/qwen4/train (couldn't be fetched where this was written:
  its figures here come from search results of that page; check them there)
- llama.cpp: https://github.com/ggml-org/llama.cpp (`convert_lora_to_gguf.py`, `conversion/qwen4exp.py` and
  `qwen.py`, `src/llama-adapter.cpp`, `common/arg.cpp`, `tools/server`), read at b12973 (the Spark's) and master
  d0a75b3; issue #34019: https://github.com/ggml-org/llama.cpp/issues/34019
- exllamav3: https://github.com/turboderp-org/exllamav3, doc/convert.md:
  https://github.com/turboderp-org/exllamav3/blob/master/doc/convert.md (flags), README (supported models, wheels)
- Your GLM repo: https://github.com/gnubyte/GLM-5.3-Flash-1210-DGX-Spark (README, scripts/config.sh,
  scripts/prepare.sh; `scripts/variant.sh` on the `claude/private-variant` branch)
- Your Spark Swapper: gnubyte/dgx-spark-swapper (README, swapper/catalog.json, swapper/config.py)
- Periscope's modules, each with a plain-English docstring: `packs/train_export.py`, `packs/lora_recipe.py` (and
  `packs/lora_templates/`, `parity_check.py` included), `packs/lora_fuse.py`, `packs/lora_merge.py`,
  `packs/adapter_eval.py`, `packs/variant.py`, `packs/cloud_train.py`; renting GPUs: [cloud-training.md](cloud-training.md);
  the file formats: [knowledge-packs.md](knowledge-packs.md)
