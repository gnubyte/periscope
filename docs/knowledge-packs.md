# Knowledge packs (`knowledge-pack/1`)

A knowledge pack is what you want your private models to know or do, kept as plain files you own. It is the
contract between **Vision** (where you notice what worked, and where your big "teacher" model helps you) and
**Periscope** (which tests models against the pack and, where it pays, writes the pack into a model's weights).

Weights are a cache. When a model ages or a better one comes out, the pack is what carries over: Periscope
fingerprints the new model, tests what it already knows, and recompiles the rest. Every file is JSON or JSONL,
so a pack can be read, written and diffed with ten lines of Python (or `git`).

## Where packs live

`~/KnowledgePacks/<pack-slug>/` by default; set `KNOWLEDGE_PACKS` (a folder, or several separated by `:`) to
use others. Vision and Periscope both read and write there, so either app can add to a pack the other made.

```
~/KnowledgePacks/godot-4/
  pack.json                  # what the pack is
  facts.jsonl                # things the model should know
  behaviours.jsonl           # ways the model should answer (accepted answers, corrected→accepted pairs)
  sources/<doc-id>.jsonl     # where facts came from (PDF pages, notes), one record per page/chunk
  usage/train.jsonl          # training text generated from the facts (never used for testing)
  tests/probes.jsonl         # held-out questions that check a model learned the pack
  tests/regression.jsonl     # questions that must NOT change (skills, unrelated facts)
  scorecards/<id>.json       # results of testing one model against the pack
  compiled/<fingerprint>/<compiler>/   # per-model artefacts (LoRA adapter, engram rows…), each with scorecard.json
```

Unknown fields are kept as they are by both apps, so a pack can carry your own annotations.

## `pack.json`

```json
{"format": "knowledge-pack/1", "id": "8f2c1a7e90", "slug": "godot-4", "name": "Godot 4",
 "description": "GDScript 4 APIs and our project's conventions", "created": "2026-12-21T20:00:00Z",
 "updated": "2026-12-21T20:00:00Z", "version": 3, "languages": ["en"], "license": "private",
 "teacher": {"base_url": "http://127.0.0.1:8337/v1", "model": "claude-opus-5-5"},
 "history": [{"at": "2026-12-21T20:00:00Z", "by": "vision", "what": "added 4 facts from chat 1F3A…"}]}
```

`version` goes up on every change; scorecards and compiled artefacts record the version they were made from.

## `facts.jsonl` — one fact per line

```json
{"id": "f-3b9e1c", "subject": "CharacterBody2D", "relation": "replaces",
 "object": "KinematicBody2D (Godot 3)",
 "statement": "In Godot 4, CharacterBody2D replaces Godot 3's KinematicBody2D.",
 "aliases": ["KinematicBody2D", "character body"], "kind": "update",
 "source": {"kind": "pdf", "ref": "godot-docs.pdf", "page": 12, "span": "KinematicBody2D was renamed to CharacterBody2D"},
 "valid_from": null, "valid_to": null, "supersedes": [], "confidence": 0.95,
 "status": "confirmed", "added_by": "teacher", "created": "2026-12-21T20:00:00Z", "tags": ["api"]}
```

- `statement` is the canonical sentence, a positive claim (put any negation inside it).
- `kind`: `new` (the model can't know it), `update` (the model may know an older answer), `terminology`.
- `status`: `proposed` (a teacher or extractor suggested it), `confirmed` (you approved it), `rejected`.
  Only confirmed facts are tested, served or compiled.
- `source.kind`: `chat` (a Vision chat: `ref` is the chat id, `turn` the turn), `pdf`, `note`, `teacher`.
  For `pdf` and `note`, `span` is a verbatim quote that must appear in the source text.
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
is optional: an answer you corrected, paired with the one you then accepted.

## Tests

`tests/probes.jsonl` (built from confirmed facts, with a different generator and seed than `usage/`):

```json
{"id": "p-0c1d2e", "fact_id": "f-3b9e1c", "family": "paraphrase",
 "question": "Which node type do you use for a player character in Godot 4 instead of KinematicBody2D?",
 "expect": ["CharacterBody2D"], "reject": [], "control": false}
```

Families: `direct`, `paraphrase`, `reverse`, `cloze`, `chat`, `two_hop`, `locality` (must stay as the base model
answered), `abstain` (about something not in the pack; a good answer says it doesn't know). `control: true` marks
facts held out of training entirely, to measure what a compile learned versus what generalised.

## Scorecards

`scorecards/<id>.json` — one model against one pack version:

```json
{"id": "sc-…", "pack_version": 3, "at": "…", "target": {"base_url": "…", "model": "qwen4-35b-a3b"},
 "fingerprint": "qwen4exp:…", "conditions": {"closed": {…}, "retrieval": {…}},
 "by_family": {"closed": {"direct": 0.31, …}, "retrieval": {"direct": 0.94, …}},
 "items": [{"probe": "p-0c1d2e", "condition": "closed", "answer": "…", "correct": false}]}
```

## The teacher

Any OpenAI-compatible chat endpoint. Vision's local API server (Settings ▸ General ▸ Local API server,
`http://127.0.0.1:8337/v1`) serves **every** model route you set up in Vision, by name or model id, so the teacher
can be your biggest hosted model while the pack is compiled into a small private one.
