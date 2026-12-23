# Teaching your private models (Vision + Periscope)

The goal: notice what worked, keep it, and make it a permanent part of your own models — with your biggest model
doing the heavy lifting, Godot judging every piece of game code, and nothing leaving your machines except what you
choose to send.

```
 Vision (where you work)                 ~/KnowledgePacks/<pack>/            Periscope (the engine)
 ───────────────────────                 ────────────────────────            ──────────────────────
 mark an answer right ─────────────────▶ behaviours.jsonl ◀───────────────── import captures, PDFs, notes, books
 /teach <fact>        ─────────────────▶ facts.jsonl      ◀───────────────── Godot docs, manual, demos, game feel
 /teach (model proposes) ──────────────▶ (proposed)                          Godot judges code → samples, behaviours
 Knowledge Packs ⇧⌘J: confirm ─────────▶ (confirmed)                         build tests  → tests/probes.jsonl
 every chat reads confirmed facts ◀────  facts.jsonl                         score, godot bench → scorecards, reports
 periscope tool: the chat drives ──────────────────────────────────────────▶ compile, variants, LoRA recipes, eval
 Local API server = the teacher ◀──────────────────────────────────────────  Teacher.vision("big-model")
```

This page is the whole journey, written for a Python programmer: every step is a command (`python -m periscope.packs
…`, run in Periscope's `engine/` folder with its virtualenv's Python; `--help` on any of them says more), a route
of the engine's HTTP API, a button in the app's **Workshop** screen (key 9), and a few lines of Python. The file
formats are in [knowledge-packs.md](knowledge-packs.md). It works with every model Periscope opens, which is every text
model llama.cpp opens ([which, and how big](../README.md#which-models-how-big-and-how-fast)), and all of them train on this computer
(sections 6 to 8). Training Qwen4 or GLM-5.3-Flash on a DGX Spark or rented GPUs instead is in
[private-lora.md](private-lora.md) and [cloud-training.md](cloud-training.md).

Only want to teach a model a few dozen questions and answers of your own? That is one page of the app, without packs or commands:
[fine-tune.md](fine-tune.md).

Contents:
[1. Set up once](#1-set-up-once) ·
[2. Notice what worked](#2-notice-what-worked-in-vision) ·
[3. Fill your packs](#3-fill-your-packs) ·
[4. Godot as the judge](#4-godot-as-the-judge) ·
[5. Benchmark first](#5-benchmark-first-closed-vs-rules-vs-retrieval) ·
[6. Compile](#6-make-it-part-of-the-model) ·
[7. Variants](#7-variants-your-own-version-of-a-model-file) ·
[8. An adapter](#8-every-other-model-an-adapter-trained-here) ·
[9. Cloud training](#9-renting-gpus-cloud-training) ·
[10. Keep only what the verdict keeps](#10-keep-only-what-the-verdict-keeps) ·
[11. A newer base](#11-when-a-model-ages-rebuild-on-a-newer-base) ·
[12. The app and Vision](#12-in-the-app-and-from-a-vision-chat) ·
[13. Python](#13-the-python-api) ·
[14. What has been checked](#14-what-has-been-checked-and-what-hasnt)

## 1. Set up once

1. **Vision ▸ Settings ▸ General**
   - *Local API server*: on. Periscope reaches every model you've set up in Vision through it
     (`http://127.0.0.1:8337/v1`), so your big hosted model can be the teacher.
   - *Knowledge packs*: leave *Use my knowledge packs in chats* and *Add answers I mark right* on. The default pack
     is "My Knowledge"; `/packs new Godot 4` makes another and makes it the default.
   - *Periscope*: *Record open-model chats* on, if you want every open-model turn kept as evidence.
2. **Periscope**: open the app (or `cd engine && .venv/bin/python -m periscope`). It writes
   `~/.periscope/engine.json`, which is how Vision's `periscope` tool finds it.
3. **Godot**, for everything Godot below: `python -m periscope.packs godot install` downloads the official Godot 4.8
   for this computer into `~/.periscope/godot/4.8-stable/`, once. Periscope also takes `$GODOT_BIN` or `godot` on
   PATH (4.3 or later); `python -m periscope.packs godot` says which one it uses.
4. **The teacher**: `python -m periscope.packs teacher --check` says which teacher a command would use and whether it
   answers. First match wins: `--teacher-url` / `--teacher-model`, the pack's own `teacher`, Periscope's Teacher
   setting, then Vision's local API server with its main model. In the app, the Workshop's **Helpers** panel picks
   it (the *helper*: any Vision route, or another server) and the *reader* that reads PDF pages and photos of pages;
   `python -m periscope.packs reader` shows the reader.

## 2. Notice what worked (in Vision)

- Right-click a good answer ▸ **Teach This Answer to My Models**. It goes into the default pack as a *behaviour*:
  the conversation before it, and the answer.
- `/teach Our project targets Godot 4.4 and never uses KinematicBody2D.` adds a *fact*, confirmed (you said it).
- `/teach` on its own: the chat's model goes back over the conversation and proposes the facts and accepted answers
  worth keeping. Use your biggest model for this.
- **Knowledge Packs (⇧⌘J)**: confirm or reject what was proposed. Only confirmed facts are served, tested or trained.

From the next message on, every chat — any model — gets the confirmed facts that match it. That's the permanent part
you have today, before any training.

## 3. Fill your packs

A pack holds facts (what the model should know) and behaviours (how it should answer: accepted answers, and
corrected→accepted pairs). Behaviours are what training learns best; facts are what retrieval serves best. Each
source below says where its records come from; the formats are in [knowledge-packs.md](knowledge-packs.md).

### Chat answers, PDFs and notes

```bash
python -m periscope.packs create "Godot 4"
python -m periscope.packs import-capture godot-4 chat.jsonl --teacher    # answers you accepted in Vision → behaviours
python -m periscope.packs import-pdf godot-4 godot-notes.pdf             # the teacher proposes facts, each with a checked quote
python -m periscope.packs facts godot-4 --status proposed
python -m periscope.packs confirm godot-4 f-3b9e1c0a2d f-71c0aa45e1
```

### The official Godot 4.8 documentation, manual and demo projects

The problem these fix: local models write Godot 3 code (`onready`, `KinematicBody`, `move_and_slide(velocity,
Vector3.UP)`), get the camera and controls wrong (walking relative to the body instead of the camera, treating 2D +Y
as up when it points down the screen, facing +Z when Godot's forward is -Z), and know little about 2D/3D art and
style. None of these needs a teacher or a model, and each is safe to run again (facts you rejected or edited stay as
you left them):

```bash
python -m periscope.packs seed-godot-docs          # "Godot 4.8 (official docs)": class reference + every 3 → 4 rename
python -m periscope.packs seed-godot-manual        # the manual's best practices, into the same pack
python -m periscope.packs import-godot-demos       # "Godot 4.8 (official demos)": Godot's demo projects, checked by Godot
python -m periscope.packs propose-godot-manual godot-4-8-official-docs --teacher-model big-model-1   # optional: a teacher reads for more
```

- `seed-godot-docs` downloads Godot 4.8's class reference (MIT) for the gameplay classes (bodies, cameras, input,
  vectors and transforms, animation, tweens, 2D/3D drawing, UI) and the manual's Godot 3 → 4 upgrade guides (CC BY
  3.0), plus the project upgrade tool's rename tables, and turns them into **confirmed** facts, each quoting its
  source, with test questions made by rule (fill in a signature, "what replaced X in Godot 4?", the value of
  `Vector3.FORWARD`, made-up API names a good answer says don't exist). `--classes all` takes every class;
  `--classes CharacterBody3D,Camera3D` just those.
- `seed-godot-manual` reads 52 curated pages of the manual (every best-practice page, the GDScript style guide,
  static typing, physics layers, 2D movement, 3D transforms, input, multiple resolutions, the "first 2D/3D game"
  tutorials): every note, tip and warning becomes a confirmed fact, rule sentences from the best-practice pages
  too (at most `--max-rules` per page, the rest listed), the style guide's naming table, and every GDScript sample
  goes to `samples.jsonl`, checked by Godot. A sample that uses Godot 3 calls is flagged. `--discover` also reads
  every page under best_practices/ there is now. Facts whose text left the page are withdrawn on a rerun (listed).
- `import-godot-demos` clones the code of Godot's demo projects (github.com/godotengine/godot-demo-projects, MIT;
  code only, never images, sounds, fonts or models; there is no 4.8 branch upstream yet, so the newest one at or
  below 4.8 is used and recorded). Every script and shader becomes a sample, checked by Godot inside its own
  project; each script Godot accepts becomes a confirmed behaviour. A demo for Godot 3 is refused and listed, so
  Godot 3 code never passes as Godot 4. `--demos all --jobs 4` takes every demo.

### Books you own, privately

```bash
python -m periscope.packs create "My Godot books"
python -m periscope.packs import-book my-godot-books ~/Books/godot-4-recipes.epub
python -m periscope.packs import-book my-godot-books ~/Books/3d-game-art.pdf \
    --reader-url http://127.0.0.1:11434/v1 --reader-model qwen2.5vl:7b       # a vision model on this machine
python -m periscope.packs import-book my-godot-books ~/Photos/godot-book-ch3/ \
    --reader-url http://spark.local:8080/v1 --reader-model qwen2.5-vl-32b    # photos of a print book, on the Spark
python -m periscope.packs facts my-godot-books --status proposed             # then confirm the ones you want
```

EPUBs are read directly (no model needed). PDFs are read page by page by a vision model when you name one (scans,
tables and figures included), or from their text layer (`--no-vision`). Photos or scans of print pages (a folder of
`.jpg`/`.png`, taken in page order) are transcribed by the vision model. Every code block is kept in `samples.jsonl`,
tagged with the Godot version its syntax shows: Godot 3 books are common, and Godot 3 code is what your models already
get wrong, so facts from Godot 3 sections are tagged `godot-3` for you to review.

The rules, in plain words:

- **DRM is never removed or worked around.** An EPUB with DRM, a password-protected PDF, a PDF whose permissions
  forbid copying its text, or a Kindle file is refused with a message saying so, and nothing is written. Use a
  DRM-free copy, or photograph the pages of a print copy you own. Oversized files are refused too, before they are
  read (a zip bomb, a page too big to render; the message names the setting in `periscope.packs.books`).
- **Book pages stay on your machines.** The reader and the teacher must be on this computer or your local network
  (localhost, 192.168.x.x, `*.local`, your tailnet, a bare name like `spark`). A hosted endpoint is refused, naming
  the host that would have received the pages, unless you pass `--allow-hosted` (in the app: a tick box that names
  the host). A local proxy serving a hosted model (a model named `claude…`, `gpt-5`, `gemini…`) counts as hosted.
  Vision's local API server counts as local only for a route Vision itself reports as private.
- **What you read from books you own stays yours.** The pack is marked `license: "personal-copy"`, with the books
  listed in `personal_copies`. `export` refuses such a pack unless you pass `--force`, and then only to back it up
  or move it to another machine of yours. Everything built from it is marked private: variants, training exports,
  LoRA recipes, evaluation reports. `variant explain`, `godot bench` and `lora eval` won't send its text to a server
  outside your machines without `--allow-hosted`, and cloud training needs a second, separate yes
  (`--allow-private-data`) on top of the upload consent.

With no `--reader-url` or `--teacher-*`, the first of these that is on your machines reads the pages: the pack's own
`reader`, Periscope's reader (only if you saved one, in the Workshop or the Strands screen), the pack's own
`teacher`, Periscope's teacher setting. `reader PACK` lists them in that order. A teacher picked this way also
proposes the facts. A reader is only picked to read pages: the facts come from the first teacher on your machines
(the pack's own, then Periscope's), and from the reader only when neither is. The ones skipped are named, with the
reason, in the output. With `--allow-hosted` the first one is used whatever it is (it never adds a second, hosted
model for the facts: name one with `--teacher-*` for that). With none of them local, no model at all: the book is
still stored, and running `import-book` again with a teacher later proposes the facts. `--no-teacher` really means
no teacher: no facts are proposed, and pages only go to `--reader-url`, the pack's own `reader` or Periscope's
reader. A reader named with `--reader-url` alone also proposes the facts.

### Game feel

```bash
python -m periscope.packs seed-game-feel                         # "Game feel & 3Cs", proposed for your review
python -m periscope.packs game-feel checklist --topic camera     # a yes/no review checklist
```

Periscope's own notes, in its own words, on how a game feels to play: coyote time, jump buffering, camera smoothing,
screen shake, hit-stop, readability, accessibility… Each has the number that matters, why, and a Godot 4 way to do it
(every snippet parses on Godot 4; `game-feel verify` checks it on yours). They come in proposed (you review them)
unless `--confirm`; a note whose Godot suite task's reference scripts all behave as the suite says is confirmed by
Godot, and those references go into the pack as behaviours.

## 4. Godot as the judge

A real Godot 4 binary, run headless, is the judge: a script is right when Godot accepts it and it does what the task
asks, not when it sounds right.

### Check code

```bash
python -m periscope.packs godot check player.gd                    # exit 1, with Godot's own words, if it isn't Godot 4
python -m periscope.packs godot check player.gd --strict typed --lint   # Godot insists on types; plus the static scan
python -m periscope.packs godot check snippet.gd --extends CharacterBody3D --fragment --lenient   # a book snippet
python -m periscope.packs godot lint player.gd --why               # static mistakes, no Godot: direction, delta, Godot 3 names
python -m periscope.packs verify-code my-godot-books               # every code sample and answer in a pack
python -m periscope.packs lint-pack my-godot-books                 # the static scan over a pack, recorded on each record
```

- `godot check` runs the script in a throwaway project. `--strict typed` makes Godot itself refuse untyped
  declarations and unsafe access (`var x := 5.0` is fine); `--strict all` adds most warnings. Typed is stricter than
  correct: plenty of working Godot 4 fails it, so record it, don't reject working code on it. `--extends` takes
  `auto`, a class name or a quoted `res://` path inside the project, nothing else: it is pasted into the script.
- `godot lint` finds habits Godot accepts but that make games wrong, in milliseconds: frame-rate dependent lerp,
  2D up as +Y, +Z as forward, Godot 3's `connect()`, node lookups every frame, `get_parent()` calls. Each finding says
  why it matters and how to fix it; exit 1 only on error-level findings.
- `verify-code` checks every GDScript block in a pack (samples, code in facts and behaviours) and writes the verdict
  into each record. Snippets are checked leniently (a missing `extends` is guessed, top-level statements are
  wrapped in a function, and in a snippet with no function of its own its plain `var` lines go in there too, as the
  locals they are; names from the book's own project are listed rather than failed), but Godot 3 code always fails.
  Nothing
  is demoted for you: a confirmed answer Godot rejects is listed to look at.
- Scripts that call things a gameplay script has no reason to (`OS.execute`, files, network, code built at run time)
  aren't run unless you pass `--allow-risky`. "Files" covers everything in Godot that writes a file at a path, not
  only `FileAccess`: `Image.save_png()`/`save_dds()`, `AudioStreamWAV.save_to_wav()`, `CryptoKey.save()`… A script
  with load-time code (anything `static`) plus a risky call is refused, and so is one that preloads or loads a file
  outside the project. That is a pattern check, not a sandbox: calls that only read a file at a path
  (`Image.load_from_file()`, `XMLParser.open()`…) aren't refused.
- A task can allow file access (the save/load task does). Godot doesn't keep a script's files in its own folder: it
  only points `user://` into the throwaway project, and a script can still open any path your account can. So for
  such a task Periscope reads where the script's file paths come from before Godot starts, and doesn't run a script
  with a string that is an absolute path (`"/home/me/x"`, `"C:/…"`, `"~/…"`, a lone `"/"` given to a call such as
  `DirAccess.open("/")`), has a `..` part (`"../x"`, `"user://../x"`), or starts one (`"/" + …`, `"C:" + "/…"`),
  nor one that calls something that hands it an absolute path or characters no string shows
  (`OS.get_user_data_dir()`, `OS.get_environment()`, `ProjectSettings.globalize_path()`,
  `DirAccess.get_current_dir()`, `String.chr()`, `get_string_from_utf8()` on bytes it didn't read from a file…)
  unless the value only goes to `print()`. `user://` and `res://` paths, and the path the test hands the script, are
  fine. It catches careless scripts and plain attempts, not a script built to get around it (a path assembled from
  innocent pieces at run time, or a `"/"` kept in a constant and opened later, gets through: telling those from a
  correct answer's own run-time paths takes running the script), so run code from strangers in a container or a
  VM. This applies to `godot run`, `godot bench` and
  `lora eval`'s Godot tasks alike; `godot run --allow-risky` skips it for a script you have read.

`--godot BIN` and `--timeout SECONDS` (1 to 3600) go before or after the `godot` subcommand.

### The behaviour tests (the Godot suite)

```bash
python -m periscope.packs godot tasks                               # 21 tests, by category
python -m periscope.packs godot run move3d_camera_relative player.gd   # build the scene, press keys, measure
```

Each task builds a small scene, attaches the candidate script, presses W/A/S/D or moves the mouse, steps physics
frames and measures. The categories, with their tasks (the full table, one line per task, is in
[knowledge-packs.md](knowledge-packs.md#the-godot-suite-godot_suite)):

| Category | Tasks |
| :--- | :--- |
| camera, WASD and direction | `move3d_camera_relative`, `move2d_topdown`, `platformer2d`, `mouselook_clamp`, `face_movement_3d`, `springarm_no_clip`, `camera2d_limits` |
| game feel | `coyote_time_2d`, `jump_buffer_2d`, `variable_jump_2d`, `cooldown_timer`, `camera_follow_smooth`, `screen_shake` |
| frame-rate independence | `framerate_independent_2d` |
| physics setup | `slope_3d`, `collision_layers`, `one_way_platform_2d` |
| architecture | `signal_up_call_down`, `resource_duplicate`, `save_load_roundtrip`, `state_machine_enemy` |

Every task comes with a script that passes all its checks, other correct ways to write it, and the mistakes models
usually make; the suite's own tests run them all on Godot 4.8.

**A note on camera scripts.** `camera_follow_smooth` reads the player with `get_node("../Player")` and
`camera2d_limits` reads the level with `get_node("../../Ground")`, because each task's scene puts them there. A camera
reading the node it follows at a path the scene defines is legitimate; it isn't the "signal up, call down" smell that
`signal_up_call_down` tests (a child calling into its parent). `godot lint` reports any `..` path as an *info*
finding, which never fails a script: in a camera script, read it as a hint.

### Teach with Godot judging

```bash
python -m periscope.packs teach-godot my-godot-books move3d_camera_relative --n 8 \
    --generator-url http://spark.local:8080/v1 --generator-model qwen4-35b-a3b
python -m periscope.packs seed-godot-references my-godot-books      # the suite's own reference answers
```

`teach-godot` asks a model for N scripts for one task, Godot runs each, and every passing script becomes a confirmed
behaviour, paired with a failing one as the wrong answer (its failed checks, in words, as the feedback). With your
own model as the writer (`--generator-url`), a passing script is something it can already do and a failing one is
exactly what to teach it; without it, the teacher writes them. `seed-godot-references` adds every task's reference
answers as preference pairs (the good script against the usual mistake, with what Godot found wrong as the
feedback), confirmed only when Godot judged both on your machine.

## 5. Benchmark first: closed vs rules vs retrieval

Before any training, measure the model you have. Retrieval (the packs' facts in front of each chat, which Vision
already does) and the Godot rules (a short system message of the Godot 4 rules models get wrong) cost nothing, work
on every model including the next one, and are easy to correct. Train only where they don't close the gap.

```bash
python -m periscope.packs build-tests godot-4 --teacher-model big-model-1      # held-out questions, once per pack
python -m periscope.packs score godot-4 --target-url http://spark.local:8080/v1 --model qwen4-35b-a3b --kind llama-server
python -m periscope.packs godot bench --target-url http://spark.local:8080/v1 --model qwen4-35b-a3b --kind llama-server \
    --conditions closed,rules,retrieval,rules+retrieval --packs godot-4-8-official-docs,my-godot-books --n 3
python -m periscope.packs godot bench-list
python -m periscope.packs godot bench-compare qwen4-35b-a3b-20261221T101500Z.json qwen4-godot-20261222T090000Z.json
```

- `score` asks every held-out test question twice, closed-book and with the pack's facts in front of it, and saves a
  scorecard in the pack. The difference is what the model doesn't know yet. `compare PACK previous latest` shows what
  changed between two scorecards.
- `godot bench` has the model write a script for every task in the suite, `--n` times under each condition, and Godot
  runs each one:
  - `closed`: the task prompt alone;
  - `rules`: Periscope's Godot rules (or `--rules-file`) as a system message;
  - `retrieval`: your packs' matching facts in front of it, the way Vision adds them;
  - `rules+retrieval`: both.

  A reply with no code or code that doesn't load counts as failed, and so does one Periscope refused to run (risky
  calls, or for the save/load task a file path outside the test's project: see above); a failed request, or a task
  whose own test doesn't work on this Godot, is an error and left out of the rates (counted). The report (`godot-bench/1`, every
  script kept) is saved under `<periscope data>/godot-bench/`, with rates per task, per condition and per pain point.
- Both send `"cache_prompt": false` to a `--kind llama-server` target, so no answer depends on what the server cached
  before. An API key goes in an environment variable you name (`--target-key-env` for `score`, `--api-key-env` for
  `godot bench`), and is printed as `***` if anything echoes it.
- `godot bench` won't put facts from a pack built from your books in front of a server outside your machines without
  `--allow-hosted`, and neither will `score` (its test questions and, with retrieval, its facts; the judge too), as
  `POST /packs/{key}/score` doesn't without `"allow_hosted": true`.

**Reading it.** Closed-book low, retrieval or rules high: keep using retrieval and the rules, and you're done for
this model. Closed-book low and retrieval low too: the packs don't hold what the tests ask, or the model can't use it;
add behaviours. Closed-book low, retrieval high, and you need the knowledge without the context (long agent runs,
clients that add no pack context): that is when training pays, in sections 6 to 8.

## 6. Make it part of the model

`compile` trains the pack into a model as a strand (a small LoRA delta on the parts the accepted answers depend on),
scores it again — closed-book, retrieval and compiled — and says whether it beats what you had. It takes
any model Periscope opens, of any size; how long it takes depends on the model (section 8):

```bash
python -m periscope.packs compile godot-4 --model ~/models/qwen3.5-4b.gguf
python -m periscope.packs promote godot-4 --model ~/models/qwen3.5-4b.gguf --to qwen3.5-godot
```

`promote` merges the delta into the weights and exports a new GGUF registered with Ollama (`--no-register` for the
file only). That is for Qwen 3.5, Gemma 3 and Granite MoE models that fit in memory. For every other model it writes the
strand as a llama.cpp LoRA adapter, with the llama-server command that loads it. It refuses when the compile's scorecard said it didn't help, unless `--force`. Your original model file
is never changed. For several packs at once, and to keep the recipe for the next base model, use a variant
(section 7): it trains every pack in together as one strand.

## 7. Variants: your own version of a model file

A variant is a model file on your disk plus your packs, kept as a recipe (`model-variant/1`) you can rebuild when a
newer base comes out. Start from the file:

```bash
python -m periscope.packs variant inspect ~/models/qwen3.5-4b-q8_0.gguf
python -m periscope.packs variant inspect ~/models/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf
python -m periscope.packs variant inspect ~/models/Llama-3.1-8B-Instruct-Q4_K_M.gguf
```

`inspect` reads the file's header (nothing is loaded) and says what Periscope can do with it, and why:

| Model | What a variant of it is |
|---|---|
| Qwen 3.5, Gemma 3, Granite MoE (one `.gguf` that fits in memory at 1 byte a weight) | **compile**: the packs are trained into the weights together, scored against the base, and merged into a new GGUF only if the scorecard says it helped |
| Every other text model llama.cpp opens (Llama, Mistral, Qwen 3, DeepSeek, gpt-oss, Mamba…), any quantization, any size, one file or split | **local-lora**: the packs are trained in together on this computer, tested against the base, and kept as an adapter next to the untouched file only if they helped. Also **retrieval**: no training; Vision puts the packs' confirmed facts in front of the model in every chat, and Periscope scores closed-book against retrieval |
| Qwen4 35B-A3B and GLM-5.3-Flash | the same two, and **external-lora**: trained on another machine (Qwen4 on your Spark with Unsloth, on the GGUF you serve; GLM on rented GPUs, then merged, requantized to EXL3 and served on one Spark) |
| Files Periscope can't open (it says why). `.safetensors`-only downloads: make a `.gguf` of them first, on the app's page *Get a model* | **retrieval** only, with whatever serves the model |

For everything that gets an adapter `inspect` also says what that takes here: how much of the file fits in memory, seconds per pass and
tokens per second, the time and disk space of training and testing, and which way it recommends with the reason in
numbers. These are estimates from the shapes in the file: only the app, while it has the model open, works them out from
the speed it measured, and a build says the time again once it has. **local-lora** is recommended unless the middle of
that estimate is longer than a day; then retrieval comes first and training stays on offer. A split download opens by
any of its parts, with all of them in one folder.

Then plan, have it explained, build, and rebuild later:

```bash
python -m periscope.packs variant plan ~/models/qwen3.5-4b-q8_0.gguf --packs godot-4-8-official-docs,my-godot-books
python -m periscope.packs variant explain ~/models/qwen3.5-4b-q8_0.gguf --packs godot-4-8-official-docs,my-godot-books
python -m periscope.packs variant build qwen3.5-godot --model ~/models/qwen3.5-4b-q8_0.gguf \
    --packs godot-4-8-official-docs,my-godot-books
python -m periscope.packs variant list
python -m periscope.packs variant show qwen3-5-godot
```

- `plan` changes nothing: it lists every step with its exact command, says what is missing (a pack without tests,
  facts waiting for your OK) and warns where a step would send a private pack's facts off your machines.
- `explain` is the AI help: the teacher turns the plan into numbered instructions, and any command it leaves out or
  changes is added back verbatim. A plan built from your books goes only to a teacher on your machines unless
  `--allow-hosted`.
- `build` trains every pack in together as one strand from the untouched base, scores base vs compiled on the packs'
  tests, and only if the scorecard says it helped keeps it. For a **compile** that is a new GGUF (registered with
  Ollama unless `--no-register`), with a Modelfile and a `llama-server.sh` next to the recipe; for a **local-lora** it is
  an adapter and a `llama-server.sh` that loads it next to the file you have (section 8).
- `--method retrieval` trains nothing, for any model: it records the recipe and a `HOW-TO-USE.md` (how to serve it and
  score it), and Vision serves the packs' facts.
- `--method external-lora`, for Qwen4 and GLM-5.3-Flash when another machine should do the training (`variant plan`,
  `explain`, `build` and `rebuild` take it, with `--base-hf` and `--lora-route`; the variant module's own CLI and
  `"method": "external-lora"` over HTTP do the same). The build writes a LoRA recipe folder and records it; the plan
  lists every training, serving and evaluation step with its command:

  ```bash
  python -m periscope.packs variant plan ~/models/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf --packs godot-4 \
      --method external-lora --name qwen4-godot
  python -m periscope.packs variant build qwen4-godot --model ~/models/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf \
      --packs godot-4 --method external-lora
  python -m periscope.packs variant record-eval qwen4-godot latest     # after `lora eval`, keep the verdict
  ```

  A pack with no tests yet (the suite's reference answers, say) doesn't hold up the `lora eval` steps: `lora eval`
  leaves it out of the packs' scores and says so, and the step carries that as a warning. Only nothing at all to
  score (no pack has tests and no pack is about Godot) blocks them.

Then score any of your models against the packs as in section 5, e.g. Qwen4 on the Spark (closed-book vs retrieval:
the gap is what retrieval buys it).

## 8. Every other model: an adapter trained here

Periscope runs these models piece by piece from the GGUF you downloaded, so they train on a MacBook Pro with 16 GB as well
as on one with 128; what changes is the time. Training goes there and back through all of the model's weights for every step,
so what counts is how much of the file has to be read from the drive each time:

- **The file fits in memory** (up to about 36 GB on a 48 GB Mac and 100 GB on a 128 GB one): minutes to a few hours.
- **It doesn't fit**: what didn't fit is read again on every trip through the model. Take the gigabytes that are too many,
  divide by 2 to 6 (what a Mac's drive reads in a second) for the seconds one trip takes, and count 500 to 1,000 trips for a
  small pack of 100 examples, tests included. 40 GB too many comes to 1 to 6 hours, 200 GB too many to 5 to 28 hours; a big
  pack trains up to 6 times as long. The plan has the figure for your computer, and recommends retrieval first when it is
  more than a day.

The README has [what each amount of memory means](../README.md#how-big-and-how-fast) for all models and, with times for
training, [for Qwen4 and GLM-5.3-Flash](../README.md#qwen4-and-glm-53-flash-on-a-macbook-pro), which the example below uses. A Llama or a
Mistral is made the same way, with its own file name.

```bash
python -m periscope.packs variant inspect ~/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf
python -m periscope.packs variant plan ~/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    --packs godot-4-8-official-docs,my-godot-books --name my-qwen4
python -m periscope.packs variant build my-qwen4 --model ~/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf \
    --packs godot-4-8-official-docs,my-godot-books --questions 24 --godot-tasks 4
python -m periscope.packs variant rebuild my-qwen4 --model ~/models/Qwen4.1-35B-A3B-Q4_K_M.gguf
```

What the build does, in order:

1. **Says how long it takes**, measured on this computer once the model is open, and how much disk space the adapter
   needs (under 200 MB). The model file is used as it is and never written to.
2. **Trains one adapter** (rank 16) on the accepted answers and corrections of all the packs: 40 to 300 steps of 8
   examples, each there and back through the whole model (about the time of 3 passes). Up to 8 examples are held back to
   see when more training stops helping, and only of facts that three or more examples teach. A run that was stopped or
   interrupted goes on from its last saved step when you build again.
3. **Tests it**: up to `--questions` held-out questions, which it was never trained on, asked of the base and of the
   trained model, without and with the packs' facts in front of them. If they say KEEP, a pack is about Godot and Godot 4
   is installed, both also write up to `--godot-tasks` scripts that a real Godot judges. 0 questions means all of them.
4. **KEEP or DON'T KEEP**, with the reasons. It is kept when closed-book answers got at least 5 points better, answers with
   the facts at hand and answers that must not change didn't get worse, and it didn't pass fewer Godot tasks than the base.
   KEEP writes `my-qwen4.lora.gguf` and a `llama-server.sh`; DON'T KEEP writes no adapter (`--force` does anyway).

Training and tests run with the model's thinking switched off. `llama-server.sh --reasoning off` serves the adapter the
way it was tested; with thinking on, nobody has tested it, and on a tiny stand-in the taught answer was lost. An adapter reaches only the
weights that llama.cpp can load one for, so those are the ones that are trained.

The job shows the time left, and can be stopped in the app or with `POST /jobs/{id}/stop`. The Mac must stay awake:
Periscope asks macOS not to sleep while it trains and tests, but closing the lid still puts it to sleep. With few examples and questions the
verdict is a small sample; the scorecard has every answer, so read some.

### Trained on another machine instead

When this computer is needed meanwhile, or the time is too long, an outside trainer can do it, with Periscope making the
training set, the recipe and the verdict. The whole path, with every command and where each was checked, is
[private-lora.md](private-lora.md). In short:

```bash
python -m periscope.packs lora recipe --model qwen4 --packs godot-4,game-feel \
    --base-gguf ~/models/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf --base-hf ~/models/Qwen4-35B-A3B
python -m periscope.packs lora recipe --model glm --packs godot-4,game-feel
python -m periscope.packs lora list
```

- **Qwen4 35B-A3B, on your Spark.** The recipe's default route with a GGUF is `gguf`: Unsloth trains an
  attention-only LoRA directly on the GGUF you serve, which fits one Spark (about 8 GB of GPU memory by Unsloth's
  guide). A 16-bit LoRA (`--route lora16`) needs about 130-134 GB, because Qwen4 is about 56B parameters counting its
  Per-Layer N-gram Embedding table: that means a rented H200 141GB or two 80 GB GPUs, not one Spark. Then
  `convert_and_serve.sh` converts the adapter, `lora fuse` fits it to the GGUF's fused attention tensors, and
  llama-server loads it with `--lora`. Run the recipe's `parity_check.py` once before you trust a comparison: it
  checks that your llama.cpp build computes Qwen4 the way transformers does.
- **GLM-5.3-Flash, trained on rented GPUs, served on one Spark.** It is 320B parameters (about 640 GB in bf16), so a
  16-bit LoRA trains on an 8x H200 or 8x B200 machine. `lora merge` puts the adapter into Z.AI's FP8 release shard by
  shard on the Spark (untouched tensors stay FP8, so the merged copy is about 306-323 GiB with the recipe's
  attention-only targets), `lora exl3-command` (or your GLM repo's `scripts/variant.sh convert`) requantizes it to
  EXL3, and `variant.sh use` plus `./start.sh restart` serves it.
- `export-training PACK… --out DIR` writes the same training set on its own, for another trainer (Unsloth notebooks,
  axolotl, LLaMA-Factory): `train.jsonl`, `prefs.jsonl`, `heldout.json`, `dropped.jsonl`, `manifest.json`.

## 9. Renting GPUs: cloud training

`lora cloud` trains a recipe on Hugging Face Jobs, Together AI, Fireworks AI or any GPU machine over SSH, and brings
the adapter home with the commands that put it on your Spark. Nothing is uploaded until you agree to a plan that
names the provider, and data with text from your books needs a second, separate yes. The details, per provider, are
[cloud-training.md](cloud-training.md).

```bash
python -m periscope.packs lora cloud providers
python -m periscope.packs lora cloud login hf-jobs                         # hidden prompt; saved with mode 0600
python -m periscope.packs lora cloud plan glm-godot-4-game-feel --provider ssh --host 203.0.113.7 --user root --port 22022
python -m periscope.packs lora cloud submit glm-godot-4-game-feel --provider ssh --host 203.0.113.7 --user root \
    --port 22022 --i-understand-this-uploads-my-data --allow-private-data
python -m periscope.packs lora cloud status ssh-JOBID
python -m periscope.packs lora cloud fetch ssh-JOBID                       # then the printed next steps
python -m periscope.packs lora cloud forget ssh-JOBID
```

`data/manifest.json`, `data/heldout.json`, `data/dropped.jsonl` and `recipe.json` never leave your machine, with any
provider. Every upload is recorded in the recipe's `cloud/uploads.json` before it starts. None of the providers has
been run against the real service yet.

## 10. Keep only what the verdict keeps

Every path that changes weights ends with a verdict, and only a KEEP is kept:

- **compile / variant build** (sections 6-8): base vs compiled on the packs' tests; the new GGUF, or the adapter,
  is written only when the scorecard says it helped and broke nothing (or you `--force` it).
  For an adapter the build also has Godot judge scripts from both.
- **lora eval** (sections 8-9): base vs base + adapter on the packs' held-out tests (closed-book and with retrieval),
  the controls the adapter must not break (held-out facts, locality, made-up things it must still say it doesn't
  know), a regression set, and the Godot suite. KEEP only if it helps (closed-book +5 points, or Godot closed-book
  +10, on enough paired items), breaks nothing it wasn't taught (no part of the controls or the regression set down
  more than 5 points), and doesn't hurt retrieval (2 points) or Godot with the rules (5 points).

```bash
# Qwen4: one llama-server with --lora, switched off for the base side and back on
python -m periscope.packs lora eval --url http://spark.local:8080/v1 --model qwen4-35b-a3b --toggle-lora \
    --packs godot-4,game-feel --godot --n 3 --recipe-dir qwen4-godot-4-game-feel --api-key-env LLAMA_API_KEY
# GLM on one Spark: the stock model first, saved; your model after the switch, against it
python -m periscope.packs lora eval --url http://spark.local:8888/v1 --model GLM-5.3-Flash --kind tensorfold \
    --packs godot-4,game-feel --godot --recipe-dir glm-godot-4-game-feel --save-base-report
python -m periscope.packs lora eval --url http://spark.local:8888/v1 --model GLM-5.3-Flash-mine --kind tensorfold \
    --recipe-dir glm-godot-4-game-feel --against-report latest
```

The report is saved beside the recipe and recorded in its history. For an external-lora variant, record it there too:
`python -m periscope.packs variant record-eval qwen4-godot latest` (or `POST /variants/{slug}/eval`); `variant list` then shows whether the newest build
was kept. DON'T KEEP means take it out (drop `--lora`, or `./scripts/variant.sh stock && ./start.sh restart`), read
the reasons, add behaviours or change the settings, and try again. The pack stays either way.

## 11. When a model ages: rebuild on a newer base

The pack is the asset; compiled weights and adapters are caches tied to one model's fingerprint.

```bash
python -m periscope.packs fingerprint ~/models/new-model.gguf --against ~/models/old-model.gguf
python -m periscope.packs variant rebuild qwen3-5-godot --model ~/models/qwen3.6-4b-q8_0.gguf
python -m periscope.packs godot bench --target-url http://spark.local:8080/v1 --model new-model --n 3
```

- `fingerprint --against` says how two files relate: `identical`, `same-base` (another quantization of the same
  weights), `same-shape` or `different`.
- `variant rebuild` makes the same variant on a newer base file with the packs as they are now, reusing the last
  strand only when the new file is the same checkpoint (or another quantization of it); otherwise it trains afresh.
- An adapter made here is rebuilt the same way. A LoRA made on another machine is retrained
  for a new base: benchmark the new base first (it may already know what your
  packs teach), then `lora recipe` with the new base (the same `--out` keeps your `recipe.env` edits and adds to
  the history), train, convert, and evaluate against the **new** base. Retrieval works on a new model at once.

## 12. In the app, and from a Vision chat

The **Workshop** screen (key 9) walks the same steps: pick the model file; tick the packs, with buttons for the
Godot 4.8 docs, **More Godot knowledge…** (best practices, demo projects, game-feel notes, reference answers), a book,
**Check code with Godot**, **Lint packs**, **Check a script…** and **Teach Godot**; read the plan (and have it
explained); build; rebuild your variants later. Its **Godot benchmark** panel runs `godot bench` against any server
and compares saved reports. It trains an adapter here for any model that opens, with the time it takes said first; for a LoRA
of Qwen4 or GLM trained on another machine it has three tabs:
**Make a LoRA recipe…**, **Train in the cloud…** (the plan's sentence shown as it is, a second tick box for book
text) and **Judge an adapter…** (`lora eval`, API keys named by environment variable, never typed in). Its
**Helpers** panel picks the helper (the teacher: a Vision route or any OpenAI-compatible server) and the reader, for
every pack or only the one you picked, and says where each runs.

In Vision, ask a chat to do any of it ("seed the Godot docs pack and check my book's code samples with Godot"); its
`periscope` tool calls the engine's routes:

| Route | What it does |
|---|---|
| `GET /variants`, `GET /variants/{slug}` | your variants; one recipe |
| `POST /variants/inspect {model_path}` | what a model file is, the ways to a variant of it with the recommended one and why, and what training an adapter takes here |
| `POST /variants/plan {model_path, packs, method?, judge?}` | the plan, with commands and the estimate (`method`: `compile`, `local-lora`, `retrieval` or `external-lora`; `judge`: `{"questions": 24, "godot_tasks": 4}` for `local-lora`) |
| `POST /variants/explain {plan, allow_hosted}` | `{text, source, refused, ...}`: the plan as instructions, from the teacher (a private plan only to a teacher on your machines) |
| `POST /variants/build {name, model_path, packs, register, force, method?, judge?}` | job: build the variant |
| `POST /variants/{slug}/rebuild {model_path}` | job: rebuild on a newer base file |
| `POST /variants/{slug}/eval {report}` | record a `lora eval` verdict in an external-lora variant (`report`: the report, its path, or `latest`; 400 for a report about another recipe, 404 for no such variant or file) |
| `GET /godot`, `POST /godot/install` | which Godot is used; job: download it |
| `GET /godot/tasks` | the behaviour tests, with their category (`?category=`) |
| `POST /godot/check {code, extends, fragment, lenient, strict, warn, lint}` | does Godot accept this script? (`extends`: `auto`, a class name or a quoted `res://` path, else 400; `strict`: `off`, `typed`, `all`) |
| `POST /godot/lint {code, base, rules}` | the static scan: `{findings, counts, has_errors, text}` |
| `POST /godot/run {task, code, timeout, allow_risky}` | run a behaviour test on a script (a script whose task allows file access is refused with 403 unless `allow_risky`) |
| `POST /godot/bench {target, tasks or category, n, conditions, packs, allow_hosted, ...}` | job: the Godot benchmark; `GET /godot/bench`, `GET /godot/bench/{id}`, `GET /godot/bench/compare?a=&b=` |
| `POST /packs/seed/godot-docs {version, classes}` | job: the official docs pack |
| `POST /packs/seed/godot-manual {version, pages, discover, ...}` | job: the manual's best practices into it |
| `POST /packs/seed/godot-demos {pack, version, demos, ...}` | job: the demo projects |
| `POST /packs/seed/game-feel {confirm, with_references}`, `GET /packs/game-feel/checklist?topic=` | job: the game-feel pack; the review checklist |
| `POST /packs/{key}/godot/seed-references {tasks, verify}` | job: the suite's reference answers as preference pairs |
| `POST /packs/{key}/godot-manual/propose {pages, teacher}` | job: a teacher reads the manual for more facts (proposed) |
| `POST /packs/{key}/godot/verify` | job: check every code block in a pack |
| `POST /packs/{key}/lint {write}` | job: lint a pack's code and record the findings |
| `POST /packs/{key}/godot/loop {task, n, generator: {base_url, model}}` | job: teach a behaviour, Godot judging |
| `POST /packs/{key}/import/book {paths, allow_hosted, reader, use_teacher, use_vision}` | job: read books you own into a pack |
| `GET /helpers?pack=`, `POST /helpers/models`, `POST /reader`, `POST /packs/{key}/helpers` | the helper and reader the Workshop picks: [knowledge-packs.md](knowledge-packs.md#the-teacher) |
| `POST /packs/{key}/score {target, conditions, allow_hosted, ...}` | job: score a model against a pack (403 for a book pack and a hosted model without `allow_hosted`) |
| `POST /packs/{key}/export {out, force}` | one `.kpack` file (403 for a personal-copy pack without `force`) |
| `POST /packs/{key}/delete {}` | remove a pack that is empty and just made (else 403) |
| `POST /packs/training-export {packs, out, ...}` | job: the training set for an outside trainer |
| `POST /lora/recipe {packs, model, base_gguf, base_hf, route, out}`, `GET /lora/recipes`, `GET /lora/recipes/{slug}` | job: a LoRA recipe; your recipes |
| `POST /lora/eval {url, model, toggle_lora or adapter_url or save_base_report or against_report, packs, recipe, ...}` | job: the verdict |
| `/lora/cloud/...` | providers, login, plan, submit (with the plan's consent block), jobs, fetch, cancel, forget: [cloud-training.md](cloud-training.md#the-commands) |

Jobs answer at once with an id; `GET /jobs/{id}` has the progress, the time left, the log and the result or error, and
`POST /jobs/{id}/stop` asks a job that says `"stoppable": true` to stop. Training jobs
share the one-at-a-time model lock with `compile` and `promote`; one benchmark and one adapter evaluation run at a
time, and not beside each other. These routes, like the pack routes, refuse requests from web pages from another
site and requests whose Host header names a domain (DNS rebinding; add hosts you trust to
`$PERISCOPE_ALLOWED_ORIGINS`), and so do their jobs: `GET /jobs/{id}` answers such a request with 403 for them, and
`GET /status` leaves them out. A request can't name a Godot program to run, and the only text it can add to a script
being checked is the `extends` hint above. The Godot, benchmark, LoRA and cloud routes refuse NaN and Infinity in
number fields, and a fraction where a whole number is wanted (400 naming the field).

## 13. The Python API

Everything above is plain Python over plain files:

```python
from periscope.packs import PackStore, Teacher
from periscope.packs import evaluate, tests_build

store = PackStore()                        # ~/KnowledgePacks
pack = store.get("godot-4")
for f in pack.facts():                     # confirmed, currently valid
    print(f["id"], f["statement"])

teacher = Teacher.vision(model="big-model-1")       # any route set up in Vision
probes, regression = tests_build.build_tests(pack, teacher)

target = evaluate.Target(base_url="http://spark.local:8080/v1", model="qwen4-35b-a3b", kind="llama-server")
card = evaluate.score(pack, target)        # closed-book vs retrieval, saved under scorecards/
print(evaluate.summarize(card))
```

The Godot path is the same kind of Python (`periscope.packs.jobs` holds what the command line and the routes run):

```python
from periscope.packs import (PackStore, Teacher, books, evaluate, game_feel, godot, godot_bench, godot_docs,
                             godot_lint, godot_manual, godot_strict, suite_seed, variant)
from periscope.packs.godot_demos import import_demos

store = PackStore()
docs = godot_docs.seed_pack(store)                                   # "Godot 4.8 (official docs)"
godot_manual.seed_manual(store)                                      # its best practices, into the same pack
import_demos(store)                                                  # "Godot 4.8 (official demos)"
game_feel.seed_pack(store)                                           # "Game feel & 3Cs"
mine = store.get("my-godot-books")
print(books.import_book(mine, "~/Books/godot-4-recipes.epub",
                        reader=Teacher(base_url="http://127.0.0.1:11434/v1", model="qwen2.5vl:7b")))
print(godot.verify_pack_code(mine)["counts"])                        # Godot's verdict on every code block
print(godot_strict.summary(godot_strict.check_strict(open("player.gd").read(), level="typed")))
for f in godot_lint.lint(open("player.gd").read()):
    print(f["line"], f["severity"], f["rule"], f["message"])
suite_seed.seed_reference_behaviours(mine)                           # the suite's reference answers
writer = godot.TargetGenerator(evaluate.Target(base_url="http://spark.local:8080/v1", model="qwen4-35b-a3b"))
print(godot.verified_behaviours(mine, "move3d_camera_relative", writer, n=8)["most_failed"])

rep = godot_bench.run("http://spark.local:8080/v1", "qwen4-35b-a3b", kind="llama-server",
                      conditions=("closed", "rules", "retrieval"), packs=[docs.slug, mine.slug], n=3)
print(godot_bench.summary_text(rep))

plan = variant.plan("~/models/qwen3.5-4b-q8_0.gguf", [docs.slug, mine.slug], name="qwen3.5-godot")
from periscope.packs import jobs                                     # the plan as instructions; a private plan
print(jobs.explain_variant(plan, Teacher.vision("big-model-1"))["text"])   # only goes to a route Vision calls private
print(variant.build(None, plan))                                     # train, score, keep it if it helped
big = "~/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf"
print(variant.inspect_text(variant.inspect_model(big)))              # what it takes on this computer, before anything
plan = variant.plan(big, [docs.slug], name="my-qwen4", judge={"questions": 24, "godot_tasks": 4})
print(plan["summary"])                                               # variant.build(None, plan) trains the adapter
```

And the LoRA path to another machine ([private-lora.md](private-lora.md) has each step):

```python
from periscope.packs import PackStore, adapter_eval as ae, cloud_train as ct, lora_recipe

r = lora_recipe.make_recipe(["godot-4"], model="qwen4", store=PackStore(),
                            base_gguf="~/models/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf",
                            base_hf="~/models/Qwen4-35B-A3B")          # r["route"] == "gguf"
# ... train on the Spark with the recipe's README, serve with --lora, then:
res = ae.evaluate_adapter(["godot-4"], base=ae.TargetSpec("http://spark.local:8080/v1", "qwen4-35b-a3b",
                          kind="llama-server", api_key_env="LLAMA_API_KEY"), toggle_lora=True, recipe_dir=r["path"])
print(ae.summary_text(res), res["verdict"]["keep"])
plan = ct.plan_job(r["path"], "hf-jobs", {})                         # renting instead: read plan["consent"]["text"]
```

The file formats are in [knowledge-packs.md](knowledge-packs.md).

## 14. What has been checked, and what hasn't

- **Run here, for real**: the pack tools, the Godot judge and all 21 behaviour tests on the official Godot 4.8 binary
  (headless, Linux), the docs, manual and demo seeders against the real upstream sources, books (EPUB, PDF, photos)
  with stand-in readers, compile and promote on tiny random models, the whole of section 8 on tiny random models of
  Qwen4's and GLM's architectures (split files included), reading and training steps on tiny random models of 150 more, the benchmark and the adapter evaluation against
  stand-in model servers, and the LoRA plumbing end to end on a tiny model on CPU with a real llama.cpp build
  (training, conversion, fusing, serving with `--lora`, toggling, merging).
- **Not run anywhere yet**: a real download of any model but Qwen 3.5, Gemma 3 and Granite MoE ones (so every time given
  is an estimate, and nobody knows how much an adapter helps), a MacBook Pro with one, a DGX Spark, the real Unsloth, exllamav3 conversion,
  TensorFold, and the real Hugging Face, Together and Fireworks services or a rented box. Every guide labels each step
  with where it was checked ([private-lora.md](private-lora.md#what-was-checked-and-what-wasnt),
  [cloud-training.md](cloud-training.md#what-was-checked-and-what-wasnt)).
- **Only on macOS so far**: the app itself (the Windows build hasn't been run on Windows).
