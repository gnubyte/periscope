# Knowledge packs (`knowledge-pack/1`) and the files around them

A knowledge pack is what you want your private models to know or do, kept as plain files you own. It is the
contract between **Vision** (where you notice what worked, and where your big "teacher" model helps you) and
**Periscope** (which tests models against the pack and, where it pays, writes the pack into a model's weights).

Weights are a cache. When a model ages or a better one comes out, the pack is what carries over: Periscope
fingerprints the new model, tests what it already knows, and recompiles or retrains the rest. Every file is JSON or
JSONL, so a pack can be read, written and diffed with ten lines of Python (or `git`).

This page describes every file format Periscope reads and writes for packs and the work built on them. The walkthrough
is [teach-your-models.md](teach-your-models.md); training Qwen4 and GLM-5.3-Flash on another machine is in
[private-lora.md](private-lora.md), and renting GPUs for it is [cloud-training.md](cloud-training.md).

Contents: [Where packs live](#where-packs-live) · [pack.json](#packjson) · [facts.jsonl](#factsjsonl--one-fact-per-line) ·
[behaviours.jsonl](#behavioursjsonl--one-way-of-answering-per-line) · [samples.jsonl](#samplesjsonl--code-examples) ·
[sources](#sources) · [Tests](#tests-probes-regression-and-controls) · [Scorecards](#scorecards) ·
[The teacher](#the-teacher) · [The Godot suite](#the-godot-suite-godot_suite) ·
[Benchmark reports](#godot-benchmark-reports-godot-bench1) · [Training exports](#training-exports-training-export1) ·
[LoRA recipes](#lora-recipes-lora-recipe1) · [Adapter evaluations](#adapter-evaluations-adapter-eval1-and-saved-base-reports) ·
[Cloud jobs](#cloud-jobs-records-the-uploads-ledger-and-your-private-index) ·
[Model variants](#model-variants-model-variant1) · [Environment variables](#environment-variables)

## Where packs live

`~/KnowledgePacks/<pack-slug>/` by default; set `KNOWLEDGE_PACKS` (a folder, or several separated by `:`) to
use others. Vision and Periscope both read and write there, so either app can add to a pack the other made.

```
~/KnowledgePacks/godot-4/
  pack.json                  # what the pack is
  facts.jsonl                # things the model should know
  behaviours.jsonl           # ways the model should answer (accepted answers, corrected→accepted pairs)
  sources/<doc-id>.jsonl     # where facts came from (PDF pages, notes, book sections, manual pages, demo READMEs)
  samples.jsonl              # code examples (books you own, the Godot manual, Godot's demo projects), with Godot's verdict
  usage/train.jsonl          # training text generated from the facts (never used for testing)
  tests/probes.jsonl         # held-out questions that check a model learned the pack
  tests/regression.jsonl     # questions that must NOT change (skills, unrelated facts)
  scorecards/<id>.json       # results of testing one model against the pack
  compiled/<fingerprint>/<compiler>/   # per-model artefacts (a LoRA strand…), each with scorecard.json
```

Unknown fields are kept as they are by both apps, so a pack can carry your own annotations. Slugs are lower-case
letters, digits and dashes (the name made filename-safe), so no pack slug starts with an underscore.

Next to the packs, in each pack root, two folders that are never read as packs (they hold no `pack.json`):

- `<root>/variants/<variant-slug>/`: model variants ([below](#model-variants-model-variant1)); `_variants/` in the
  odd case that a pack is itself called "variants".
- `<root>/_lora/<recipe-slug>/`: LoRA recipes ([below](#lora-recipes-lora-recipe1)). The leading underscore means a
  recipe can never land inside a pack and travel with its export. Recipes made earlier under `<root>/lora/` are still
  listed and remade in place, unless `lora/` is itself a pack.

Periscope's own data folder is `$PERISCOPE_DATA`, else `~/.periscope`: settings, the Godot binary it installs
(`godot/4.8-stable/`), benchmark reports (`godot-bench/`), adapter evaluations made without a recipe (`lora-evals/`),
the demo clones (`godot-demos/`), cloud credentials and your private job index. Downloads of Godot's docs are cached
in `~/.cache/periscope/godot-docs` (`$PERISCOPE_CACHE/godot-docs`).

## `pack.json`

```json
{"format": "knowledge-pack/1", "id": "8f2c1a7e90", "slug": "godot-4", "name": "Godot 4",
 "description": "GDScript 4 APIs and our project's conventions", "created": "2026-12-21T20:00:00Z",
 "updated": "2026-12-21T20:00:00Z", "version": 3, "languages": ["en"], "license": "private",
 "teacher": {"base_url": "http://127.0.0.1:8337/v1", "model": "claude-opus-5-5"},
 "history": [{"at": "2026-12-21T20:00:00Z", "by": "vision", "what": "added 4 facts from chat 1F3A…"}]}
```

`version` goes up on every change; scorecards, compiled artefacts, training exports and evaluations record the
version they were made from.

Optional fields:

- `reader`: `{"base_url", "model", "api_key_env"}`, the vision model that reads this pack's books (PDF pages,
  photos of pages). Like `teacher`, it is only sent book pages when it is on your machines (see the licence fields
  below). With no reader named on the command line or in the request, `import-book` tries this `reader`, then
  Periscope's reader (only if one was saved), then `teacher`, then Periscope's teacher setting, and uses the first
  one on your machines; with `--no-teacher` only the two readers. `reader PACK` lists them in that order. A reader
  picked this way reads the pages; the facts come from the first teacher on your machines (the reader's only when
  there is none).
  `teacher` and `reader` never hold an API key (pack.json goes with the pack when it is exported or backed up): name
  the environment variable that holds it in `api_key_env`.
- **Personal copies.** A pack built from books you own (`import-book`) carries
  `"license": "personal-copy"` (the British spelling `licence` is read too: either one set to `personal-copy`
  counts), `"contains_personal_copies": true`, and the books in
  `"personal_copies": [{"title", "author", "kind": "epub" | "pdf" | "scans", "doc": its source id, "added"}]`
  (one entry per source document, so a book imported twice is listed twice; exports and recipes list each book
  once). Such a pack is for your own use:
  - `PackStore.export` (and `export`, `POST /packs/{key}/export`) refuses it unless forced (`force=True`,
    `--force`, `"force": true`);
  - variants built from it are marked `private`, and a plan built from it isn't sent to a hosted teacher
    (`variant explain`, `POST /variants/explain`: a route of Vision's local API server counts as yours only when
    Vision reports it as private);
  - its facts and test questions go only to model servers on your machines from `score`, `godot bench`,
    `lora eval`, `POST /packs/{key}/score`, `POST /godot/bench` and `POST /lora/eval`, unless you agree per run
    (`--allow-hosted`, `"allow_hosted": true`); the Python functions (`evaluate.score`, `godot_bench.run`,
    `adapter_eval.evaluate_adapter`) and `python -m periscope.packs.adapter_eval` don't check this, so point them
    only at your own servers for such a pack;
  - training exports and LoRA recipes made from it say "for your private training only", and cloud training needs
    a second, separate yes before such data is uploaded (`--allow-private-data`).
  A licence you set yourself (other than `private`) is kept, but `contains_personal_copies` still marks the pack.
- `controls`: `{"seed", "control_frac", "fact_ids"}`: the facts held out of training as controls, recorded by
  `build-tests` and the rule-based seeders, so every training path leaves them out (see [Tests](#tests-probes-regression-and-controls)).
- `attribution`: who wrote what the pack quotes, for packs seeded from licensed text. Seeders add to it; they never
  replace an attribution that is there.
- **The official docs pack** (`seed-godot-docs`) records `"attribution"` (`{"class reference": "MIT, Godot Engine
  contributors", "manual": "CC BY 3.0, Juan Linietsky, Ariel Manzur and the Godot community"}`),
  `"license": "MIT / CC BY 3.0 (attribution in pack.json)"`, and `"godot_docs"`: what was fetched (`version`,
  `branch`, `classes`, `missing_classes`, `failed_classes`, `manual_pages`, `manual_missing`, `manual_failed`,
  `tools`, `errors`, `withdrawn`). Seeding the docs into a pack that holds personal copies keeps its `personal-copy`
  licence.
- `godot_manual` (`seed-godot-manual`, into the same docs pack): `{"version", "branch", "pages", "missing", "facts",
  "samples", "controls": {"seed", "control_frac", "fact_ids"}}`. When pack.json's `controls` were picked with
  another seed, both sets are kept and pack.json keeps the first seed. `godot_manual_proposed` lists the manual
  sections `propose-godot-manual` has already had the teacher read, so a rerun asks only about new ones.
- `godot_demos` (`import-godot-demos`): `{"name", "version", "repository", "ref", "ref_reason", "commit", "demos",
  "missing", "excluded", "refused": [{demo, why}], "curated", "layout", "imported", "godot", "refs": {ref: {commit,
  demos, ...}}}`, with `"license": "MIT"` and the full text of every licence file read, per-script notices and README
  credits under `attribution` (images, sounds, fonts and models are never imported).
- The game-feel notes (`seed-game-feel`) are under the Unlicense; seeding them into a pack that already has a
  licence keeps it and adds their attribution.

## `facts.jsonl` — one fact per line

```json
{"id": "f-3b9e1c", "subject": "CharacterBody2D", "relation": "replaces",
 "object": "KinematicBody2D (Godot 3)",
 "statement": "In Godot 4, CharacterBody2D replaces Godot 3's KinematicBody2D.",
 "aliases": ["KinematicBody2D", "character body"], "kind": "update",
 "source": {"kind": "pdf", "ref": "godot-docs.pdf", "page": 12, "span": "KinematicBody2D was renamed to CharacterBody2D"},
 "valid_from": null, "valid_to": null, "supersedes": [], "confidence": 0.95,
 "status": "confirmed", "added_by": "teacher", "created": "2026-12-21T20:00:00Z", "tags": ["api"],
 "confirmed_by": "me", "confirmed_at": "2026-12-21T20:05:00Z"}
```

- `statement` is the canonical sentence, a positive claim (put any negation inside it).
- `kind`: `new` (the model can't know it), `update` (the model may know an older answer), `terminology`.
- `status`: `proposed` (a teacher or extractor suggested it), `confirmed` (you approved it), `rejected`.
  Only confirmed facts are tested, served or trained on. `confirmed_by` / `confirmed_at` and `rejected_by` /
  `rejected_at` record the latest such change (a fact confirmed after it was rejected keeps both; `status` says
  which is current). `status_reason` says why a seeder left a fact proposed.
- `source.kind` says where it came from:

  | `kind` | Made by | Fields |
  | :--- | :--- | :--- |
  | `chat` | Vision (`/teach`, an answer you marked right) | `ref`: the chat id, `turn` |
  | `pdf`, `note`, `teacher` | `import-pdf`, `import-text`, the teacher | `ref`, `page`, `span` |
  | `book` | `import-book`, from a book you own | `ref`: the book's title, `page` (its printed page, or the file's), `chapter`, `section`, `doc`: the source id, `file_page`?: the PDF page when it differs, `span` |
  | `doc` | `seed-godot-docs`, `seed-godot-manual` | `ref`: "Godot 4.8 class reference (MIT)", "Godot 4.8 project upgrade tool (MIT)" or "Godot docs: <page> › <section> (CC BY 3.0)", `url`, `span`; the manual's facts add `file`, `path`, `section`, `license` |
  | `demo` | `import-godot-demos` | `ref`: "godot-demo-projects <ref>", `repository`, `commit`, `path` (the script or README it quotes), `url`, `license`: "MIT", `span` |
  | `curated` | `seed-game-feel` | `ref`: "Periscope game-feel notes", `topic`, `entry` |

  For `pdf`, `note`, `book`, `doc` and `demo`, `span` is a verbatim quote that must appear in the source text.
  Facts from a book section whose code is all Godot 3 are tagged `godot-3` (all Godot 4: `godot-4`).
- `godot` (on facts made by `seed-godot-docs`): what the docs say, for tests and tools: the `class`, `member`,
  `member_kind`, `signature`, `inherits`, the `old` and `new` names of a rename, `removed`, `alternatives`, … . On a
  fact whose statement holds code, `verify-code` writes Godot's verdict here instead (see behaviours below).
- `manual` (on facts made by `seed-godot-manual`): `{"type", "page", "section", "admonition", "from",
  "best_practice", "part", "made"}`. `made` is a fingerprint of what the seeder wrote, so a fact you edited is
  recognised and left as you have it. When a page is read again and one of the seeder's unedited, confirmed facts
  is no longer produced, the fact is withdrawn: `status` becomes `rejected` and `manual.withdrawn` says why. The
  manual's facts are confirmed, `kind: "new"`, relation `rule` for rule sentences, tagged `["godot", "4.8",
  "manual", <page slug>, "best-practice"?, <note|tip|…|rule|naming>, <topic>]`.
- Game-feel facts (`seed-game-feel`) carry `topic`, `claim` (the sentence with the number and why), `godot_how`,
  `snippet`, `snippet_base`, `snippet_context`, `check` (a yes/no review question), `basis` (`measured`,
  `convention` or `rule-of-thumb`), `verified_by` (the Godot suite task that tests the claim, or null), `verified`
  (which Godot confirmed it) and `feel: {"entry", "catalog", "hash"}` (so an edit of yours is noticed). They come in
  proposed unless you pass `--confirm` (then `confirmed_by: "user"`, and no Godot run withdraws them), except that a
  fact whose task's reference scripts all behave as the suite says, run by Godot, is confirmed by Godot.
- `valid_from` / `valid_to` (ISO dates) and `supersedes` (fact ids) let a pack change its mind without losing history.

## `behaviours.jsonl` — one way of answering per line

```json
{"id": "b-71c0aa", "system": null,
 "turns": [["user", "make the player jump"]],
 "accepted": "Use `velocity.y = JUMP_VELOCITY` inside `_physics_process` and call `move_and_slide()`.",
 "rejected": "Call `move_and_slide(velocity, Vector2.UP)`.",
 "feedback": "no, that's the Godot 3 signature", "weight": 1.5,
 "source": {"kind": "chat", "ref": "1F3A…", "turn": 7, "model": "qwen4-35b-a3b"},
 "status": "confirmed", "added_by": "vision", "created": "2026-12-21T20:00:00Z", "tags": []}
```

`turns` is the conversation before the answer as `[role, text]` pairs (roles `user` / `assistant`). `rejected`
is optional: an answer you corrected, paired with the one you then accepted. A behaviour with a `rejected` answer is
a preference pair (exported to `prefs.jsonl` for DPO).

**Godot-checked behaviours (`teach-godot`).** Behaviours Godot itself vouched for: the task's prompt as the turn,
a script that passed every check of a behaviour test as `accepted`, a failing one as `rejected` (its failed checks
in words as `feedback`), `weight` 1.5, `status` `confirmed` (Godot is the judge), tags `["godot", <task>]`, and

```json
"source": {"kind": "godot", "task": "move3d_camera_relative", "version": "4.8.stable.official.6b1d9928d",
           "generator": "qwen4-35b-a3b", "candidate": 2, "seed": 2, "rejected_candidate": 1},
"godot": {"ok": true, "errors": [], "checked": "2026-12-21T20:00:00Z", "version": "4.8.stable…",
          "task": "move3d_camera_relative", "checks": 9}
```

(`"reference": true` in the source when no candidate passed and `--reference-fallback` paired the task's reference
script with a failing one.)

**The suite's reference answers (`seed-godot-references`, and `seed-game-feel` for the feel tasks).** One behaviour
per correct reference script of a task (`good.gd` and each `alt_good*.gd`), id `b-suite-<task>` (an alternate:
`b-suite-<task>-<file>`), paired with the task's main bad script and what Godot found wrong with it:

```json
"source": {"kind": "godot", "task": "coyote_time_2d", "version": "4.8.stable…",
           "ref": "Periscope Godot suite reference", "file": "good.gd", "rejected_file": "bad.gd"},
"tags": ["godot", "coyote_time_2d", "godot-suite"],
"godot": {"ok": true, "verified": true, "checked": "…", "version": "…", "task": "coyote_time_2d", "checks": 6,
          "accepted": {…}, "rejected": {…}, "feedback_from": "…", "feedback_sha": "…", "confirmed_by": "godot"}
```

`status` is `confirmed` only when Godot judged both scripts (the accepted one passed, the bad one failed); otherwise
`proposed`, with the reason in `status_reason` and `godot.reason`. `feedback_sha` is a digest of the feedback the
seeder wrote, so feedback you edited is kept on a rerun. `godot.confirmed_by` is `godot`, or `review` when a rerun
that couldn't check anything kept a confirmation it found. Rerunning is safe: a behaviour you rejected is never
touched, an unchanged one stays as it is (whoever confirmed or edited it), and one whose scripts Godot now judges
differently is updated in place. The run's report has `godot_version`, `verified` (and `why_not_verified`), per-task
runs under `tasks`, `added`, `updated`, `unchanged`, `kept_verified`, `kept_confirmed`, `kept_feedback`,
`left_rejected`, `already_in_pack` (`[{id, same_as}]`), `confirmed`, `proposed` (`[{id, reason}]`), `skipped` and
`suite_problems` (`[{task, file, problem}]`: references that don't do what the suite says, or that Godot couldn't
judge, worth fixing in the suite whatever happens to the pack).

**Demo behaviours (`import-godot-demos`).** Each demo script Godot passed inside its own project becomes a confirmed
behaviour: a request written from its comment, base class, scene role and Input Map actions, answered with the script.
They carry `source` (`kind: "demo"`, as for facts, without a span), `weight` 1.0, `demo: {"path", "file",
"hash", "sample"}` and tags with the demo's name, its base class and `verified-in-project`. A
script has at most one live behaviour:

- when only the request changes upstream, it is rewritten in place and the old text kept in `previous_requests`;
- when a later check rejects the script, the behaviour becomes `rejected` with `rejected_by_godot` saying why (and is
  confirmed again if a later check passes it);
- when the script changes upstream, the old behaviour gets `superseded_by` (the newer sample's id) and
  `superseded_reason`, and so does a duplicate of a script already in the pack.

A behaviour with `superseded_by` is never trained on (`Pack.active_behaviours` leaves it out), so the old answer
isn't learned next to the new one.

**`godot` from `verify-code`.** `verify-code` writes the same field on any behaviour or fact whose text holds GDScript:
`{"ok": true | false | null, "errors": [{"line", "message", "block"}], "checked", "version", "blocks",
"unresolved"?, "base_guessed"?, "godot3"?: [hints], "refused"?}`, where `ok` is the accepted answer's verdict, the
rejected answer's is under `"rejected"`, and `null` means the code wasn't run (it calls something risky as it
loads). Nothing is demoted: a confirmed behaviour Godot rejects is listed for you to look at, and the training export
puts it last, with a warning.

**`lint` from `lint-pack`.** `{"error", "warning", "info", "findings": [{"line", "rule", "severity", "message",
"hint", "block"}], "blocks", "checked", "version"}` for the accepted answer, the rejected answer's under
`lint.rejected` (`version` is the lint rules' version, 2 today). A behaviour that no longer holds code loses its old
`lint`. Lint findings are recorded, never acted on: Godot stays the judge of what loads and what a script does.

## `samples.jsonl` — code examples

Code blocks kept so Godot can check them and the packs can quote them. Three tools write here; each record has an
`id`, the `code` and a `status`:

| Written by | What one record is | Its own fields |
| :--- | :--- | :--- |
| `import-book` | one distinct code block from a book you own (the same listing in two books is two records; the same book imported twice adds nothing) | `book`, `doc`, `chapter`, `section`, `page`, `printed_page`, `lang`, `godot`: the Godot version its syntax shows (`"3"`, `"4"` or `null`; the book's own field, nothing else changes it) |
| `seed-godot-manual` | one GDScript block from a manual page (`origin: "godot-manual"`) | `page`, `title`, `section`, `url`, `ref`, `example` (`good` / `bad` / null: how the style guide marks its *style*), `inside` (e.g. `["bullet", "admonition:note"]`), `line`, `license`, `tags` (`godot3` when it uses Godot 3 calls), `godot3`: the hints, `note` |
| `import-godot-demos` | one script or shader of a demo project (`kind: "demo"`) | `demo`, `demo_title`, `path`, `file`, `lang`, `lines`, `base`, `class_name`, `godot_version`, `errors`, `godot` (Godot's verdict in its own project; `godot.unfinished` when the check didn't finish; shaders are never checked, since headless Godot doesn't compile them), `godot3_hints` (Godot 3 patterns found), `invalid_utf8` (the file isn't valid UTF-8), `hash`, `source` (the file at the commit), `superseded_by` when a newer version of the script replaced it |

```json
{"id": "s-1f2e3d4c5b6a", "book": "Godot 4 Recipes", "doc": "godot-4-recipes-1a2b3c4d-9f8e7d", "chapter": "Moving in 3D",
 "section": "The Godot 4 way", "page": 12, "printed_page": "12", "lang": "gdscript",
 "code": "extends CharacterBody3D\n…", "godot": "4", "status": "unchecked", "created": "2026-12-21T20:00:00Z"}
```

- `lang`: `gdscript`, `csharp`, `gdshader`, `glsl`, `python`, `json` or `other` (from the markup, else guessed).
- `status`: `unchecked` until Godot runs (and for a check that didn't finish), then `ok` or `error`; `skipped` when
  Godot refused to load it (risky calls in code that runs as it loads; not asked again). `verify-code` writes
  Godot's verdict under `godot_check` (`{"ok", "errors", "checked", "version", "blocks", …}`, or `{"ok": null,
  "skipped": why}` for code that isn't GDScript) and leaves books' own `godot` field alone. A sample that uses Godot 3
  calls Godot can't see in a snippet (a Godot 3 Tween method on an undefined name, say) is an `error` whatever its
  style marking says.
- `lint`: the same field as on behaviours (`lint-pack`), or `{"skipped": why}` for a record without GDScript.

Check samples before anything trains on them.

## Sources

`sources/<doc-id>.jsonl` holds the text facts quote, one record per page, section or chunk: PDF pages, notes, book
sections (with chapter and page), the cleaned manual pages ("Godot manual 4.8: <path>", split at their headings), the
raw RST of the pages `seed-godot-docs` reads ("Godot docs 4.8: <path>"), and each demo's README sections, project
summary, script list and scene outlines. A fact's `span` is checked against these. Retrieval reads them too.

## Tests: probes, regression and controls

`tests/probes.jsonl` (built from confirmed facts, with a different generator and seed than `usage/`):

```json
{"id": "p-0c1d2e", "fact_id": "f-3b9e1c", "family": "paraphrase",
 "question": "Which node type do you use for a player character in Godot 4 instead of KinematicBody2D?",
 "expect": ["CharacterBody2D"], "reject": [], "control": false, "recipe": "probe-v1"}
```

Families: `direct`, `paraphrase`, `reverse`, `cloze`, `chat`, `two_hop`, `locality` (must stay as the base model
answered), `abstain` (about something not in the pack; a good answer says it doesn't know). `reject` holds wrong
answers that would otherwise match (a manual probe's "Spaces, not tabs." for indentation; a game-feel probe's "1.2x"
look-alike for an expected "2x"). `control: true` marks facts held out of training entirely, to measure what training
learned versus what generalised.

Who writes probes, told apart by `recipe` (each tool keeps the others' probes):

| `recipe` | Written by | How |
| :--- | :--- | :--- |
| `probe-v1` | `build-tests` | the teacher, from every confirmed fact (all families), plus `tests/regression.jsonl` |
| `godot-docs-v1` | `seed-godot-docs` | by rule, no model: fill in a signature, "what replaced X in Godot 4?", the value of `Vector3.FORWARD`, made-up API names a good answer says don't exist |
| `godot-manual-v1` | `seed-godot-manual` | by rule, from the style guide: the naming table, signal tense, line length, indentation, the private-name prefix… (only when the sentence they test is among the facts) |
| `game-feel-v1` | `seed-game-feel` | each catalog entry's own questions, numbers matched leniently (0.1 s, 100 ms and 6 frames all count for a 0.1 s window) |

Each of them holds out about `control_frac` (default 0.1) of the facts it probes as controls and records them in
pack.json's `controls`. `tests_build.pack_controls(pack)` is every fact id a pack holds out (the probes' controls plus
pack.json's); `compile`, `export-training` and `lora recipe` leave them out of training, and `lora eval` checks the
adapter didn't break them. A fact you edited gets no rule-made probes: they test the seeder's own text.

`tests/regression.jsonl`: general questions no pack should change (arithmetic, general knowledge, a little code);
with none, `tests_build.default_regression()` is used.

## Scorecards

`scorecards/<id>.json` — one model against one pack version:

```json
{"id": "sc-…", "pack_version": 3, "at": "…", "target": {"base_url": "…", "model": "qwen4-35b-a3b", "kind": "llama-server"},
 "fingerprint": "qwen4exp:…", "conditions": {"closed": {…}, "retrieval": {…}},
 "by_family": {"closed": {"direct": 0.31, …}, "retrieval": {"direct": 0.94, …}},
 "items": [{"probe": "p-0c1d2e", "condition": "closed", "answer": "…", "correct": false}]}
```

`closed` is the question alone; `retrieval` puts the pack's matching facts in front of it, the way Vision does in
every chat. A request to a `llama-server` target carries `"cache_prompt": false`, so an answer can't depend on
what the server cached from an earlier question.

## The teacher

Any OpenAI-compatible chat endpoint. Vision's local API server (Settings ▸ General ▸ Local API server,
`http://127.0.0.1:8337/v1`) serves **every** model route you set up in Vision, by name or model id, so the teacher
can be your biggest hosted model while the pack goes into a small private one. Which teacher a command uses, first
match wins: `--teacher-url` / `--teacher-model` / `--teacher-key-env`, the pack's `teacher`, Periscope's Teacher
setting (`$PERISCOPE_DATA/settings.json`), then Vision with its main model.

The app's Workshop calls the teacher the **helper**, and picks it next to the **reader** (the vision model that reads
PDF pages and photos of pages: settings.json `"reader"`, the same one the Strands screen uses; with none saved, books
read pages with the teacher). Over HTTP:

| Route | What it does |
|---|---|
| `GET /helpers?pack=` | the helper, the reader and (with `pack`) the pack's own ones and who gets its book pages, each with where it runs (`this computer`, `your network`, `vision`, `hosted`); no network calls |
| `POST /helpers/models {base_url, api_key_env?, api_key?, for?}` | the models a server offers (Vision lists every route), saving nothing; a typed key is used once, and a saved helper's key only for its own server |
| `POST /teacher {base_url, model, api_key_env?, api_key?}` | Periscope's helper |
| `POST /reader {base_url, model, api_key_env?, api_key?}` or `{clear: true}` | Periscope's reader, or none (books then read with the helper) |
| `POST /packs/{key}/helpers {teacher, reader}` | the pack's own `teacher` / `reader` (`null` removes one; an `api_key` is refused with 400) |

Keys are always shown masked, and a masked key sent back keeps the stored one (anything starting with `•` is never
stored as a key). Pointing a helper at another server forgets its stored key and key variable unless new ones come
with it; the key variable already saved, sent again with the new server (a form still holding what it was filled
with), counts as not new: send it again once the server is changed to use it there. For the same reason
`POST /helpers/models` with `for` doesn't use the saved helper's key variable on another server (leave `for` out to
use it on purpose), and `POST /packs/{key}/helpers` refuses a key variable saved for another server, Periscope's or
the pack's own (400). A key variable name (`api_key_env`) is safer than a typed key, which is kept in Periscope's
settings on this computer.

A helper's URL must be `http://` or `https://` with a host name, no spaces, at most 2048 characters, and no
`user:password@`, `?query` or `#fragment`: that is where a key hides in a URL, and URLs are shown and stored as plain
text (an error never quotes what was sent, in case a key was pasted into the wrong box). A URL with them written into
settings.json or pack.json by hand is shown without them. A reader is saved only once it names a server or a model:
a key or key variable alone is refused while none is saved.

Books read pages with the reader and take their facts from the teacher: when the reader picked for a book is the
pack's own or Periscope's, the first teacher on your machines (the pack's, then Periscope's) proposes the facts, and
the reader does only when neither may have the book's text (`allow_hosted` doesn't widen that). The Strands screen
sends its PDF pages to Periscope's reader without these checks: whatever reader you save there, or in the Workshop,
reads them.

## The Godot suite (`godot_suite/`)

The behaviour tests Godot runs live in `engine/periscope/packs/godot_suite/<task>/`, one folder per task, sharing
`harness_lib.gd`:

- `task.json`: `id`, `title`, `category` (the pain point it belongs to, for grouping), `pain_point` (what models get
  wrong, in a sentence), `script` (the file name the candidate is saved as), `base` (the class it extends),
  `actions` (Input Map actions the scene defines), `prompt` (what the model is asked), `checks` (`[{name, what}]`),
  `max_frames`, `harness`, `reference` (`good`, `bad`, `bad_mistake`, `alt_good`, `other_bad`: which scripts are the
  right and wrong answers) and, for a task that needs them, `risky_ok` (calls the task allows: the save/load task
  allows `FileAccess` and `DirAccess`, and with them every file call). A task that allows file access gets a second
  screen instead (`godot.file_path_risks`), because Godot keeps no script's files inside its project: a candidate
  with a path outside it (absolute, a lone `"/"` given to a call, `~`, a `..` part) or a call that hands it one
  (`OS.get_user_data_dir()`, `ProjectSettings.globalize_path()`, `DirAccess.get_current_dir()`, `String.chr()`…)
  isn't run. A pattern screen, not a sandbox: a path built at run time from innocent pieces gets through.
- `harness.gd`: builds the scene, attaches the candidate, presses keys or moves the mouse, steps physics frames and
  calls `check()` for each thing it measures. It prints each check at once, tagged with a secret Periscope writes for
  that run, so a candidate can't print a line Periscope would take for the test's own; a candidate that calls the
  test's own functions gets a failing `test_not_tampered` check.
- `good.gd` (passes every check), `alt_good*.gd` (other correct ways to write it), `bad.gd` (the mistake models
  usually make) and `bad_*.gd` (other wrong answers). Every task has at least one alternate; the tests run all of them
  and expect the good ones to pass and the bad ones to fail.

The 21 tasks, by category (`python -m periscope.packs godot tasks` lists them with the pain point of each):

| Category | Task | What it checks |
| :--- | :--- | :--- |
| camera, WASD and direction | `move3d_camera_relative` | 3D: W/A/S/D move relative to the camera, not the body; forward is -Z |
| | `move2d_topdown` | 2D top-down: W moves up the screen (-Y) |
| | `platformer2d` | 2D platformer: gravity and jumps with the right sign, Godot 4's `move_and_slide()`, no air jumps |
| | `mouselook_clamp` | 3D mouse look with the pitch clamped, yaw and pitch on separate nodes |
| | `face_movement_3d` | 3D: the character faces where it walks (-Z is forward) |
| | `springarm_no_clip` | third-person camera on a SpringArm3D that doesn't go through walls and excludes the player's own shapes (a Bedroll behind the head, a 0.4 m sphere limit, a wall 0.5 m away) |
| | `camera2d_limits` | Camera2D limits in pixels from the level's used tiles |
| game feel | `coyote_time_2d` | a jump a moment after running off a ledge still works, and the window closes on a jump |
| | `jump_buffer_2d` | a jump pressed just before landing is kept, and the buffer expires |
| | `variable_jump_2d` | a short press jumps lower, and the fall is quicker than the rise |
| | `cooldown_timer` | a cooldown measured in game seconds, paused with the game |
| | `camera_follow_smooth` | follow-camera smoothing with `1 - exp(-speed * delta)`, the same at 30, 60 and 144 fps |
| | `screen_shake` | trauma-based shake on the camera's offset (`randf_range(-1, 1)` per axis per frame) that decays per second and returns to zero |
| frame-rate independence | `framerate_independent_2d` | acceleration and friction that play the same at 30, 60, 90 and 144 Hz; a script that changes `Engine.time_scale` or `max_physics_steps_per_frame` fails |
| physics setup | `slope_3d` | `floor_max_angle` in radians, floor snap, no sliding on slopes |
| | `collision_layers` | layers and masks as bit fields (layer 3 is the value 4) |
| | `one_way_platform_2d` | drop-through turns off only the platform's layer (2) in the mask and turns it back on; the platform is solid again from above and below; jump only on the ground |
| architecture | `signal_up_call_down` | a Health component that emits signals (either emit order) and never reaches up the tree; the source scan ignores comments and strings and reports `get_parent()`, `owner`, root/current_scene, `get_viewport()`/`get_window()`, groups, `%Name`, and `..` or `/root` paths |
| | `resource_duplicate` | enemies sharing one stats Resource keep their own health (duplicate it first) |
| | `save_load_roundtrip` | save and load a Dictionary under `user://` without losing Godot types; every load is judged on what a fresh copy of the script reads from the file |
| | `state_machine_enemy` | IDLE/CHASE/ATTACK/RETURN with hysteresis, `state_changed` emitted once per change |

The jump tasks repeat their timing at 120 physics ticks per second, so a script that counts frames instead of
seconds fails.

**Camera tasks and parent paths.** `camera_follow_smooth` asks for `get_node("../Player")` and `camera2d_limits`
for `get_node("../../Ground")`: a camera legitimately reads the node it follows at a path the task's scene defines.
That is not the "signal up, call down" smell `signal_up_call_down` tests for (a child calling into its parent).
`godot lint` reports any `..` path as an *info* finding (`get_parent_call`), which never fails a script; read it as a
hint in a camera script, and as the smell in a gameplay component.

## Godot benchmark reports (`godot-bench/1`)

`godot bench` (`POST /godot/bench`) saves `<periscope data>/godot-bench/<model>-<UTC time>.json` unless `--no-save`:

```json
{"format": "godot-bench/1", "model": "qwen4-35b-a3b", "target": {"base_url": "…", "kind": "llama-server"},
 "godot_version": "4.8.stable…", "at": "…", "duration_s": 812.4,
 "settings": {"n": 3, "temperature": 0.7, "seed": 0, "thinking": false, "max_tokens": 3000, "prompt_cache": {…}, …},
 "conditions": ["closed", "rules", "retrieval"], "conditions_text": {"closed": "the task prompt alone", …},
 "rules": "…", "packs": [{"slug", "version"}],
 "tasks": {"move3d_camera_relative": {"closed": {"n": 3, "answered": 3, "passed": 0, "rate": 0.0, "ran": 2,
           "no_code": 0, "empty": 0, "cut_off": 0, "didnt_load": 1, "godot3": 1, "refused": 0, "errors": 0,
           "request_errors": 0, "godot_errors": 0, "environment_errors": 0,
           "failed_checks": {"w_moves_camera_forward": 2}, "samples": [{"i", "seed", "ok", "failed", "summary", "code", …}]}}},
 "task_info": {"move3d_camera_relative": {"title", "category", "pain_point"}},
 "overall": {"closed": 0.2, "rules": 0.6, "retrieval": 0.47}, "totals": {…}, "by_pain_point": {…},
 "skipped": {"tasks": [], "conditions": []}, "notes": [], "errors": [], "saved": "…", "prompts_sha256": "…"}
```

A rate is passed / answered: a failed request, a Godot that couldn't judge, or a task whose own test doesn't work on
this Godot is an error and left out of the rate (counted); a reply with no code or code that doesn't load counts as
failed. `empty` counts replies with nothing left once the model's thinking was removed, `cut_off` replies stopped at
`max_tokens`. Every script is kept. `godot bench-compare A B` (`GET /godot/bench/compare?a=&b=`) gives per task and
condition the two rates, the delta, `fixed_checks` and `new_failures` (or `checks_note` when no script ran on one
side), the overall rates, and notes on settings that differ.

## Training exports (`training-export/1`)

`export-training` (`POST /packs/training-export`) writes a folder for an outside LoRA trainer; `lora recipe` writes
the same files into its `data/`. Nothing is uploaded.

- `train.jsonl`: one chat per line, `{"messages": [...], "source": {"pack", "pack_id", "kind": "behaviour" |
  "fact" | "replay", "id", "detail", "copy", "copies"}, "weight": w}`. The same examples Periscope's own `compile`
  trains on. Order: behaviours Godot passed, other behaviours, facts, then behaviours whose accepted answer Godot
  rejected (kept, since you confirmed them, with a warning). A behaviour's weight is honoured by repeating it (at
  most 4 copies). Every row has the same keys and no nulls, so Hugging Face `datasets` reads big files.
  `--format sharegpt` and `--format alpaca` write those layouts instead.
- `prefs.jsonl` (with `--prefs`): `{"prompt": [messages], "chosen": [assistant], "rejected": [assistant]}`, TRL's
  conversational preference format, from every behaviour with a rejected answer.
- `heldout.json` (`training-export-heldout/1`): what was kept out of training and why, so a later score of the
  adapter is fair: `probes`, `regression`, `controls`, `control_copies` (a control fact found in another pack),
  `dropped_for_overlap` (each example dropped because it repeats a test, with the test it matched), the overlap
  `rules`, and `holdout` (false with `--no-holdout`, which `lora eval` then reports).
- `dropped.jsonl`: every example left out, with the reason.
- `manifest.json`: `format`, the packs (key, id, name, version, licence, personal copy or not), counts per kind and
  rows per fact, drops by reason, the weighting and order rules, the replay mix, length stats (token counts too with
  `--tokenizer`), a sha256 of every other file, and the privacy fields: `private` (true when any pack is built from
  personal copies of books, whether or not any of its text made it into the files), `book_text_included` (whether
  any did: training rows, preference pairs, dropped rows or held-out items from such a pack, Periscope's built-in
  regression questions aside), `privacy` ("For your own private training only; contains text from books you own.",
  or, when none did, a sentence saying the export was made with such packs but holds none of their text yet),
  `personal_copy_packs`, `books` (each book once per pack: `{"title", "author"?, "pack"}`), `book_count` (different
  books across all packs) and `books_untitled` (packs that hold personal copies but name no book). The manifest
  stays on your machine: cloud training never uploads it.

`out` must be a new or empty folder, or an earlier training export (it is brought up to date), and not inside a
pack's folder.

## LoRA recipes (`lora-recipe/1`)

`lora recipe` (`POST /lora/recipe`) writes `<root of the first pack>/_lora/<slug>/` (or `--out`): one folder to copy
to the machine that trains. See [private-lora.md](private-lora.md#step-2-make-the-recipe) for the routes.

```
_lora/qwen4-godot-4/
  data/                      # export-training's files (train, prefs, heldout, dropped, manifest)
  train_lora.py              # standalone: imports nothing from Periscope
  convert_and_serve.sh       # DRY_RUN=1 prints every command
  parity_check.py            # Qwen4 recipes only: transformers against your llama-server, PASS or FAIL
  recipe.env                 # your paths, as shell assignments; a remake keeps your edits
  requirements-spark.txt     # package names
  README.md                  # every step with your values, each labelled with where it was checked
  recipe.json                # what it was made from
  base-<UTC time>.json, eval-<UTC time>.json …   # lora eval's reports, once you evaluate (below)
  cloud/                     # cloud training: jobs/, results/, uploads.json (below); never uploaded
```

`recipe.json`: `format`, `slug`, `name`, `model` (`qwen4` | `glm`) and `model_how`, `route` (`gguf`, `lora16`,
`merge` or `cloud`) with `route_why` and `fallback_route`, `engine` (`unsloth` | `peft`), `packs` (`id`, `slug`,
`name`, `version`, `path`), `private` (true on every recipe: "for your private training"), `personal_copies` (each
pack that holds books, once), `books`, `book_count`, `books_untitled`, `notice`, `base` (`gguf`, `gguf_path`, its
fingerprint and architecture read from the header, `hf`), `hyperparameters` and `hyperparameter_sources`, `data`
(the export's files with sizes and sha256), `commands` (`list_modules`, `dry_run`, `train`, `train_fallback`,
`convert`, `eval`; GLM recipes add `eval_base_report` and `eval_against_report`), `steps_estimate`, `files`,
`created`, `updated`, `history` (remakes, evaluations, cloud submissions), `warnings` and `notes`. The top-level
`private` doesn't mean the data holds book text; `personal_copies` and the manifest's `private` do.

`train_lora.py` writes `adapter/` there: `adapter_model.safetensors`, `adapter_config.json`, `chat_template.jinja`
and `train_manifest.json` (loss curve, validation loss before and after, the layers trained, library versions, data
hashes, dropped rows, a few answers with and without the adapter).

## Adapter evaluations (`adapter-eval/1`) and saved base reports

`lora eval` (`POST /lora/eval`) scores the base model and your model on the same held-out tests and Godot tasks and
writes a verdict. With `--recipe-dir` the report goes beside `recipe.json` as `eval-<UTC time>.json` (Godot reports
as `eval-<time>.godot-base.json` and `.godot-adapter.json`) with an entry in recipe.json's `history`; otherwise in
`<periscope data>/lora-evals/`.

```json
{"format": "adapter-eval/1", "at": "…", "duration_s": 1520.3, "mode": "toggle_lora",
 "base": {"url": "…", "model": "qwen4-35b-a3b", "kind": "llama-server", "lora_scale": 0.0},
 "adapter": {"url": "…", "model": "qwen4-35b-a3b", "lora_id": 0, "lora_scale": 1.0, "lora_path": "…"},
 "settings": {"conditions": ["closed", "retrieval"], "godot": true, "godot_n": 3, "godot_conditions": ["closed", "rules"],
              "prompt_cache": {"base": {"cache_prompt": false, "sent": true, "state": "off"}, "adapter": {…}}, "answer_check": {…},
              "packs": [{"slug", "version", "name"}], "thresholds": {"promote_margin": 0.05, …}, …},
 "hashes": {…}, "packs": {"godot-4": {"closed": {…}, "retrieval": {…}, "controls": {…}, "drift": {…}}},
 "regression": {…}, "godot": {…}, "heldout": {…}, "private": false, "notes": [], "errors": [],
 "verdict": {"keep": false, "reasons": ["closed-book accuracy on the packs' tests rose 40% → 43% …"], "checks": {…}}}
```

`mode` is `two_targets` (`--adapter-url`), `toggle_lora` (one llama-server with `--lora`) or `against_report`.
A **saved base report** (`--save-base-report`, format `adapter-eval-base/1`) is the base side alone, saved as
`base-<UTC time>.json` beside recipe.json (else `<periscope data>/lora-evals/<model>-base-<UTC time>.json`; its id is
the file name without `.json`). It keeps the base side's scorecards, regression scorecard and Godot report, and
`hashes` of exactly what was asked (prompts, held-out sets, the regression set, the Godot prompts and seeds), so
`--against-report ID|PATH|latest` can pair a later run against it and refuses, before any request, when anything
would be asked differently. Reports that involve a pack built from personal copies of books are marked `"private":
true`, with the history entry.

## Cloud jobs: records, the uploads ledger and your private index

`lora cloud` (`/lora/cloud/...`) keeps everything about a job inside the recipe's `cloud/` folder, which is never
uploaded, plus one private index in Periscope's data folder. See [cloud-training.md](cloud-training.md).

- `<recipe>/cloud/jobs/<provider>-<job id>.json` (`cloud-job/1`): `provider`, `provider_title`, `job_id`, `remote`
  (what the provider needs to find the job again: repos, file ids, the remote folder), `created`, `recipe_dir`,
  `recipe`, `record_path`, `arch`, `options` (the job settings you agreed to), `plan` (a slim copy), `uploads_entry`
  (its ledger entry), `consent` (`text` you agreed to, `private_data`, `private_data_ok`), `state`, `last_status`,
  `fetched`, `forgotten` and `history`. Never a credential.
- `<recipe>/cloud/uploads.json` (`cloud-uploads/1`): `{"uploads": [...]}`, one entry per submission, written
  **before** anything is sent: `id`, `when`, `provider`, `job_id` (filled in after), `status` (`uploading`, then the
  outcome), `files` (each with size, sha256 and where it went), `to`, `bytes`, `private_data`, `private_books`,
  `kept_home` (the data files that stayed on this machine), `consent` (the sentence, the binding, when it was given)
  and `keeps_data_until`. `forget` adds what was deleted remotely and what the provider kept.
- `<recipe>/cloud/results/<provider>-<job id>/`: the fetched adapter (`adapter/`), `train_manifest.json` and logs.
- `<periscope data>/cloud-jobs.json` (`cloud-jobs-index/1`, mode 0600): the jobs this machine submitted, each with a
  fingerprint of its record and the provider's endpoint settings. Status, logs, fetch, cancel and forget act only on
  records listed here, unchanged and where they were written; any other record (one that came inside someone else's
  pack) is listed as foreign and refused until you `lora cloud adopt` it.
- `<periscope data>/credentials.json` (mode 0600): `{provider: {NAME: value}}`, written by `lora cloud login`. An
  environment variable of the same name wins.
- `<periscope data>/cloud_prices.json` and `cloud_gpus.json`: your prices per GPU-hour (or per machine-hour) and
  measured GPU speeds, read by the cost estimate. Periscope never invents a price.

## Model variants (`model-variant/1`)

A variant is your own version of a model: a model file on your disk plus knowledge packs, kept as a recipe so it can
be rebuilt when a newer base model comes out (`python -m periscope.packs variant …`, the Workshop screen, or
`POST /variants/…`). The recipe is `<first pack root>/variants/<slug>/variant.json`; the slug is the name made
filename-safe (`qwen3.5-godot` → `qwen3-5-godot`; a name that would lose letters gets a short hash added).

```json
{"format": "model-variant/1", "name": "qwen3.5-godot", "slug": "qwen3-5-godot",
 "created": "2026-12-21T20:00:00Z", "updated": "2026-12-21T20:40:00Z",
 "base": {"path": "/Users/me/models/qwen3.5-4b-q8_0.gguf", "fingerprint": "qwen35:3f9c0a1b2d4e", "arch": "qwen35",
          "name": "qwen3.5-4b-q8_0", "title": "Qwen3.5 4B", "quant": "Q8_0", "size_label": "4B",
          "signature": {"…": "the fingerprint fields lineage() compares"}},
 "packs": [{"key": "godot-4-8-official-docs", "id": "a1b2c3d4e5", "version": 3, "name": "Godot 4.8 (official docs)",
            "license": "MIT / CC BY 3.0 (attribution in pack.json)"},
           {"key": "my-godot-books", "id": "f6e5d4c3b2", "version": 12, "name": "My Godot books",
            "license": "personal-copy"}],
 "method": "compile", "cfg": {"steps": 240}, "register": true,
 "target": {"url": null, "model": null}, "private": true, "books": ["Godot 4 Recipes"],
 "history": [{"at": "…", "what": "created", "base": {…}}, {"at": "…", "what": "rebased onto a new base model",
              "from": {…}, "to": {…}, "lineage": "same-base", "reason": "…"}],
 "outputs": [{"at": "…", "method": "compile", "trained": true, "reused": false, "promoted": true,
              "gguf": "…/exports/qwen3.5-godot.gguf", "ollama": "qwen3.5-godot",
              "modelfile": "…/Modelfile", "llama_server": "…/llama-server.sh", "note": null,
              "scorecard_id": "sc-1a2b3c4d5e", "verdict": {"promote": true, "reasons": ["…"]},
              "base_fingerprint": "qwen35:3f9c0a1b2d4e", "base_path": "…", "pack_versions": {"my-godot-books": 12}}]}
```

- `method`:
  - `compile` for Qwen 3.5, Gemma 3 and Granite MoE files where Periscope runs them with its older code (`PERISCOPE_ENGINE=own`, or the
    graph helper isn't built; otherwise it means `local-lora`): every pack is trained in together as one strand from the untouched base, base and compiled are scored
    on the packs' tests, and the result is merged into a new GGUF only when the scorecard's `verdict` says it helped
    (or you force it).
  - `local-lora`, the default for every model Periscope opens, in one file or split, whatever this computer's
    memory: trained here in the same way, tested on at most `judge.questions` held-out questions and
    `judge.godot_tasks` Godot tasks, and kept as a llama.cpp LoRA adapter next to the untouched model file.
  - `retrieval` for what Periscope can't open (embedding or speech models, for example), for a model whose training here
    would take more than a day, or for any model when you ask for it. Nothing is trained; Vision serves the packs' facts in every chat.
  - `external-lora`, for Qwen4 and GLM-5.3-Flash when you ask for it (`python -m periscope.packs.variant plan
    … --method external-lora`, or `"method": "external-lora"` in `POST /variants/plan` and `/variants/build`):
    the build writes a LoRA recipe folder (`<root>/_lora/variant-<slug>/`) and records it; training happens outside
    Periscope (Qwen4 on your Spark, GLM on rented GPUs), and the plan's steps say where, with the commands.
    Retrieval stays on as it is.
- `lora` (external-lora builds only): `{"slug", "path", "model": "qwen4" | "glm", "route", "fallback_route",
  "train_where", "serve_where", "base_gguf", "base_gguf_shown" ("~/…" when you gave it so: the Spark's commands keep
  that form), "base_hf", "base_hf_used", "made"}`.
- `judge` (`local-lora` only): `{"questions": 24, "godot_tasks": 4}`, how much decides KEEP or DON'T KEEP; 0 questions
  means all of them.
- `register`: whether builds go into Ollama (never for `local-lora`). `target`: where a retrieval model is served (`url`, `model`), for its
  scoring commands; a `user:password@`, `?query` or `#fragment` in it is left out of everything written down.
  `private`: a pack holds personal copies of books (`books` lists them); the recipe, Modelfile and notes say to keep
  the model to yourself.
- `outputs`: one entry per build, newest last: the new model file as `gguf` (`compile`), or the adapter as `adapter` with
  the Godot tasks passed before and after as `godot` (`local-lora`), both null when it wasn't kept; `error` when a build failed after writing something (for example the
  GGUF was exported but Ollama refused it). An external-lora build's entry has `lora` (the recipe folder) and
  `next_steps`. `record-eval` adds an entry with `eval` (the `lora eval` verdict), `kept` and `verified` (false, with a
  note, when the report wasn't saved in the variant's recipe folder); a report about another LoRA recipe is refused.
- `history` records rebuilds onto a new base (with the fingerprint `lineage`: `identical`, `same-base`,
  `same-shape` or `different`), pack changes and replacements.

`variant list` (`GET /variants`) adds per variant: `builds` (builds only), `last` (the newest build's output),
`evals` (recorded `lora eval` verdicts), `kept` (the verdict of the newest eval recorded after the newest
external-lora build with the same LoRA recipe and base, else null: any later build, even a remake with nothing
changed, resets it; for `local-lora`, whether the newest build was kept) and `kept_from` (`{at, report, verified}`).

Next to the recipe: `combined/` (the packs merged into one pack folder, which is what gets compiled and scored; ids
that clash are renamed and recorded), the `Modelfile` and `llama-server.sh` of a compiled variant, the
`llama-server.sh` of a local-lora one (the adapter itself is in Periscope's data folder), and
`HOW-TO-USE.md` for a retrieval or external-lora variant (how to serve it and score it). A plan (`variant plan`,
format `model-variant-plan/1`) is the same information before anything is built: the steps with their exact
commands (a step that needs something only you know holds a CAPITALISED placeholder and says so), what is missing,
and warnings where a step would send a private pack's facts off your machines.

## Environment variables

| Variable | What it does |
| :--- | :--- |
| `KNOWLEDGE_PACKS` | the pack folders (several separated by `:`), default `~/KnowledgePacks` |
| `PERISCOPE_DATA` | Periscope's data folder, default `~/.periscope` |
| `PERISCOPE_CACHE` | the download cache, default `~/.cache/periscope` |
| `GODOT_BIN` | the Godot 4.3+ program to use (else Periscope's own copy, then `godot` on PATH) |
| `PERISCOPE_ALLOWED_ORIGINS` | extra hosts the engine's private routes accept requests for (they refuse any other domain name in the Host header) |
| `HF_TOKEN`, `TOGETHER_API_KEY`, `FIREWORKS_API_KEY`, `FIREWORKS_ACCOUNT_ID` | cloud credentials, read before `credentials.json` |

For the tests only: `PERISCOPE_NET_TESTS=1` (also fetch from GitHub), `GAME_FEEL_SKILL_DIR` (the Vision game-feel
skill draft), `PERISCOPE_GODOT_DEMOS` / `PERISCOPE_GODOT_DOCS` (checkouts the strict-and-lint tests read),
`PERISCOPE_LORA_PYTHON` (a Python with transformers, peft and trl for the training tests), `PERISCOPE_LLAMA_CPP` (a
llama.cpp checkout for the converter tests), `PERISCOPE_TEST_REAL_SSH=1` (the SSH provider against a real sshd on
127.0.0.1).
