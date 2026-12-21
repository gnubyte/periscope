# Teaching your private models (Vision + Periscope)

The goal: notice what worked, keep it, and make it a permanent part of your own models — with your biggest model
doing the heavy lifting, and nothing leaving your machines except what you send to that teacher.

```
 Vision (where you work)                 ~/KnowledgePacks/<pack>/            Periscope (the engine)
 ───────────────────────                 ────────────────────────            ──────────────────────
 mark an answer right ─────────────────▶ behaviours.jsonl ◀───────────────── import captures, PDFs, notes
 /teach <fact>        ─────────────────▶ facts.jsonl      ◀───────────────── teacher proposes facts (you confirm)
 /teach (model proposes) ──────────────▶ (proposed)                          build tests  → tests/probes.jsonl
 Knowledge Packs ⇧⌘J: confirm ─────────▶ (confirmed)                         score models → scorecards/
 every chat reads confirmed facts ◀────  facts.jsonl                         compile      → compiled/<model>/…
 periscope tool: the chat drives ──────────────────────────────────────────▶ (any engine call)
 Local API server = the teacher ◀──────────────────────────────────────────  Teacher.vision("big-model")
```

## 1. Set up once

1. **Vision ▸ Settings ▸ General**
   - *Local API server*: on. Periscope reaches every model you've set up in Vision through it
     (`http://127.0.0.1:8337/v1`), so your big hosted model can be the teacher.
   - *Knowledge packs*: leave *Use my knowledge packs in chats* and *Add answers I mark right* on. The default pack
     is "My Knowledge"; `/packs new Godot 4` makes another and makes it the default.
   - *Periscope*: *Record open-model chats* on, if you want every open-model turn kept as evidence.
2. **Periscope**: open the app (or `cd engine && .venv/bin/python -m periscope`). It writes
   `~/.periscope/engine.json`, which is how Vision's `periscope` tool finds it.

## 2. Notice what worked (in Vision)

- Right-click a good answer ▸ **Teach This Answer to My Models**. It goes into the default pack as a *behaviour*:
  the conversation before it, and the answer.
- `/teach Our project targets Godot 4.4 and never uses KinematicBody2D.` adds a *fact*, confirmed (you said it).
- `/teach` on its own: the chat's model goes back over the conversation and proposes the facts and accepted answers
  worth keeping. Use your biggest model for this.
- **Knowledge Packs (⇧⌘J)**: confirm or reject what was proposed. Only confirmed facts are served, tested or trained.

From the next message on, every chat — any model — gets the confirmed facts that match it. That's the permanent part
you have today, before any training.

## 3. Test a model against the pack (in Periscope, or from a chat)

From a terminal, as a Python programmer would:

```bash
cd ~/code/periscope/engine
.venv/bin/python -m periscope.packs list
.venv/bin/python -m periscope.packs build-tests godot-4 --teacher-model big-model-1
.venv/bin/python -m periscope.packs score godot-4 --target-url http://spark.local:8443/v1 --model qwen4-35b-a3b
```

`score` asks every held-out test question twice — closed-book and with the pack's facts in front of it — and saves a
scorecard. The difference is what the model doesn't know yet.

Or ask a Vision chat: *"Build tests for my Godot 4 pack and score qwen4 on the Spark against it"* — it uses the
`periscope` tool.

## 4. Make it part of the model

Where Periscope can open the model (Qwen 3.5, Gemma 3, Granite MoE today), `compile` trains the pack into it as a
strand (a small LoRA delta on the parts the accepted answers depend on), scores it again — closed-book, retrieval
and compiled — and keeps it only if it beats what you had:

```bash
.venv/bin/python -m periscope.packs compile godot-4 --model ~/models/qwen3.5-4b.gguf
.venv/bin/python -m periscope.packs promote godot-4 --to ollama:qwen3.5-godot
```

`promote` merges the delta into the weights and exports a new GGUF registered with Ollama. Your original model
file is never changed.

Qwen4 35B-A3B's compile backend (its n-gram "engram" table plus a small adapter, on the Spark) is the next phase;
GLM-5.3-Flash can't be trained on this hardware and stays on retrieval. See `knowledge-editing-plan.md` for why.

## 5. When a model ages, or a better one comes out

The pack is the asset; compiled weights are a cache tied to one model's fingerprint. For a new model:

```bash
.venv/bin/python -m periscope.packs fingerprint ~/models/new-model.gguf
.venv/bin/python -m periscope.packs score godot-4 --target-url … --model new-model
```

Retrieval works on it at once. Compile it in when Periscope supports its architecture and the scorecard says it pays.

## The Python API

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

target = evaluate.Target(base_url="http://spark.local:8443/v1", model="qwen4-35b-a3b")
card = evaluate.score(pack, target)        # closed-book vs retrieval, saved under scorecards/
print(evaluate.summarize(card))
```

The file format is in [knowledge-packs.md](knowledge-packs.md).
