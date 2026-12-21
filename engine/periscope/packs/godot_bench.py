"""How good is my model at Godot, and does context fix it? A benchmark with Godot as the judge.

Any OpenAI-compatible model (your Qwen4 or GLM on the Spark, a model Periscope serves, a route in Vision's local API
server) writes a script for every task in the Godot suite (godot.list_tasks(): camera-relative WASD, 2D up is -Y,
mouse look, facing, platformer jumps, and whatever tasks are added later), several times, under each condition:

- `closed`: the task prompt alone. What the model can do by itself.
- `rules`: GODOT_RULES (below) as a system message, then the prompt. GODOT_RULES is the compact list of Godot 4 rules
  models get wrong (3D forward is -Z, 2D +Y is down, camera-relative input, Godot 3 → 4 renames, delta, typing,
  saving without losing types). It is meant to be the rules text Vision's Godot skill gives any model; Vision's skill
  still has to be brought in line with it (it says mouse look reads `relative` only while the mouse is captured, and
  lacks the `:=` Variant rule).
- `retrieval`: the facts from your packs that match the prompt, put in front of it exactly the way Vision puts them in
  a chat (knowledge_context: per pack the "Known facts (pack …)" block of retrieval.facts_block, under Vision's
  "[From your knowledge packs …]" line, before the user's text, within Vision's 2,400-character budget).
- `rules+retrieval`: both.

Godot runs every script (godot.run_task) and its checks decide. The result says, per task and condition, how many
scripts passed, which checks failed how often, how many replies had no code or didn't load (Godot 3 code), and
overall and per pain point ("camera, WASD and direction", "game feel", …) the pass rate under each condition:

    from periscope.packs import godot_bench

    rep = godot_bench.run("http://spark.local:8080/v1", "qwen4-35b-a3b", kind="llama-server",
                          packs=["godot-4-8-official-docs"], n=3)
    print(godot_bench.summary_text(rep))
    # qwen4-35b-a3b on 5 Godot tasks, 3 tries each, judged by Godot 4.8: closed 20% -> rules 60% -> retrieval 47%. …
    later = godot_bench.run(..., model="qwen4-godot")         # after a compile, a new pack, other rules…
    godot_bench.compare(rep, later)["tasks"]["move3d_camera_relative"]["closed"]   # {"a": 0.0, "b": 0.67, "delta": …}

The report is saved as JSON in <periscope data>/godot-bench/<model>-<UTC time>.json (godot.periscope_data(), i.e.
$PERISCOPE_DATA or ~/.periscope; `out_dir` puts it elsewhere). It holds every script the model wrote, so a failing
one can be paired with a passing one or a suite reference later.

Nothing is dropped silently. A condition that can't run (retrieval with no packs, or packs with no confirmed facts)
is listed under "skipped" with the reason, so is a task that isn't in the suite. A try that says nothing about the
model is counted as an error and left out of the rates: a request that failed, and a script Godot couldn't judge
because the task's own test doesn't work on this Godot (godot.run_task's "environment_error": the task's good
reference fails too). If every try is such an error, run() raises instead of reporting 0%. A reply with no GDScript
counts as a failed try; one that was empty once the model's thinking was removed is counted under "empty" too, and
one the server stopped at max_tokens under "cut_off", so a thinking model that ran out of tokens isn't mistaken for
one that wrote no code. Identical scripts are judged once. Long error messages are kept whole under "errors"; the
copy in each try is cut, and the cut is marked.
Each try is asked with its own seed, derived from (seed, task, condition, try), so a rerun asks the same questions
with the same seeds.
"""
from __future__ import annotations

import dataclasses
import datetime as _dt
import json
import logging
import re
import threading
import time
import zlib
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from . import evaluate as ev
from . import godot as gd
from .extract import _count, _drop, _error, _note, _report
from .pack import Pack, PackStore, _atomic_write, now_iso, slugify
from .retrieval import FactIndex, format_facts, top_facts

logger = logging.getLogger(__name__)

FORMAT = "godot-bench/1"
CONDITIONS = ("closed", "rules", "retrieval", "rules+retrieval")
DEFAULT_CONDITIONS = ("closed", "rules", "retrieval")

# How Vision puts pack facts in front of a chat message (VisionMacApp/AppTransport.swift, knowledgeContext): per
# pack, facts_block(text[:4000], k=6, pack name); a block that doesn't fit the characters left of a 2,400-character
# budget is left out; the blocks go under the header line, joined by a blank line, then a rule, then the message.
VISION_FACTS_K = 6
VISION_QUERY_CHARS = 4000
VISION_FACTS_BUDGET = 2400
VISION_HEADER = ("[From your knowledge packs — use these where they apply; they take precedence over what you "
                 "remember]\n")
VISION_SEPARATOR = "\n\n---\n\n"

REPLY_KEEP = 2000          # characters kept of a reply that had no GDScript in it (the cut is recorded)
ERROR_KEEP = 400           # characters of an error kept in each try (marked when cut; "errors" has it whole)
SUMMARY_TASKS = 2          # summary_text names this many of the weakest tasks, and this many checks of each
SUMMARY_CHANGES = 3        # … and this many tasks a condition helped (or hurt) most

GODOT_RULES = """You write Godot 4 code (GDScript 2.0). These are the rules models most often get wrong. Follow them.

# Directions
- 3D forward is -Z. A node looks along its `-basis.z` (`Vector3.FORWARD`). Right is `+basis.x`, up is `+Y`. Units are metres.
- Imported character models usually face +Z (`Vector3.MODEL_FRONT`), the opposite of a camera. If a character walks backwards, turn the Model child 180° (or use `look_at(target, Vector3.UP, true)`), never the body or the input.
- 2D +Y is DOWN the screen. Up is `Vector2(0, -1)`. A jump is a negative y velocity, and gravity adds to y. `Input.get_vector(left, right, up, down)` already returns up as -Y in 2D, so don't flip it.
- `Input.get_vector("move_left", "move_right", "move_forward", "move_back")` gives forward as NEGATIVE y. In 3D that maps straight onto -Z: `Vector3(input.x, 0, input.y)`.
- Move relative to the camera, not the body, whenever the camera can turn separately from the body (third-person, orbit and isometric cameras). Rotate the input by the camera's yaw only: `Basis(Vector3.UP, pivot.global_rotation.y) * Vector3(input.x, 0, input.y)`. Using `transform.basis` (the body's own basis) is the classic bug: W goes where the body faces, not where the camera looks.
- First-person: the body turns left/right and the head (camera parent) turns up/down only. Then `transform.basis * Vector3(input.x, 0, input.y)` is correct.
- Clamp pitch (`clampf(head.rotation.x, deg_to_rad(-89), deg_to_rad(89))`) so the view can't flip over. Mouse look reads `InputEventMouseMotion.relative` in `_unhandled_input`; capture the mouse with `Input.mouse_mode = Input.MOUSE_MODE_CAPTURED`.
- Face the movement: rotate the visual Model child, not the body, with `lerp_angle` toward `atan2(-dir.x, -dir.z)` (for a model whose front is -Z).
- Gravity: `get_gravity()` on a physics body, or `ProjectSettings.get_setting("physics/3d/default_gravity")` (`physics/2d/...` in 2D). Only add it when `not is_on_floor()`.
- `move_and_slide()` takes no arguments in Godot 4. Set the `velocity` property first. `up_direction` defaults to up (`Vector3.UP`, `Vector2.UP`).

# Time and input
- Movement goes in `_physics_process(delta)`. `velocity` is per second and `move_and_slide()` applies delta itself: never multiply velocity by delta before it. What you change by hand each frame (gravity, acceleration, countdown timers, positions moved without move_and_slide) is multiplied by delta.
- Smooth toward a target the same way at any frame rate: `x = lerpf(x, target, 1.0 - exp(-sharpness * delta))` (`pos = pos.lerp(target, ...)` for vectors), not a fixed `lerp(x, target, 0.1)` per frame.
- One-shot input: `Input.is_action_just_pressed("jump")`. Held input: `Input.is_action_pressed`, `Input.get_axis`, `Input.get_vector`. Use named Input Map actions, never raw keys.

# Godot 3 code is the other big failure
Never write the Godot 3 form (left of ->); write the Godot 4 form:
- `onready var` -> `@onready var`; `export var` -> `@export var`; `tool` -> `@tool`
- `yield(obj, "done")` -> `await obj.done`; `yield(get_tree().create_timer(1), "timeout")` -> `await get_tree().create_timer(1.0).timeout`
- `connect("hit", self, "_on_hit")` -> `hit.connect(_on_hit)`; `emit_signal("hit", 2)` -> `hit.emit(2)`
- `setget` -> a property with `set(value):` and `get:` blocks
- `KinematicBody` / `KinematicBody2D` -> `CharacterBody3D` / `CharacterBody2D`; `velocity = move_and_slide(velocity, Vector3.UP)` -> set `velocity`, then `move_and_slide()`
- `Spatial` -> `Node3D`; `translation` -> `position`; `Sprite` -> `Sprite2D`; `Position2D` -> `Marker2D`; the `Tween` node -> `create_tween()`
- `instance()` -> `instantiate()`; `change_scene()` -> `change_scene_to_file()`
- `deg2rad` / `rad2deg` -> `deg_to_rad` / `rad_to_deg`; `rand_range` -> `randf_range`; `stepify` -> `snapped`; `linear_interpolate` -> `lerp`
- `File` / `Directory` -> `FileAccess.open(path, FileAccess.READ)` / `DirAccess`; `to_json` / `parse_json` -> `JSON.stringify` / `JSON.parse_string`
- `OS.get_ticks_msec()` -> `Time.get_ticks_msec()`; `BUTTON_LEFT` -> `MOUSE_BUTTON_LEFT`; `event.scancode` -> `event.keycode`

# Typed GDScript
- Type what you declare: `var speed: float = 5.0`, `var dir := Vector3.ZERO`, `func jump(height: float) -> void:`. `@export var` for tunables; `@onready var cam: Camera3D = $Pivot/Camera3D` for nodes.
- `:=` needs a right side whose type is known. `lerp`, `clamp`, `min`, `max`, `abs`, `sign` and `snapped` return Variant, so `var t := clamp(v, 0.0, 1.0)` is an error in Godot 4: use `lerpf`, `clampf`, `minf`, `maxf`, `absf`, `signf`, `snappedf` (or `Vector3.lerp`), or write the type: `var t: float = clamp(v, 0.0, 1.0)`.
- Signals: declare `signal health_changed(value: int)`, emit with `health_changed.emit(hp)`, connect with `player.health_changed.connect(_on_health_changed)`. Children signal up; parents call down.

# Saving
- JSON turns ints into floats and Vector2/Vector3 into strings. Save game data under `user://` with `var_to_str()` / `str_to_var()`, `FileAccess.store_var()` / `get_var()` or `ConfigFile`, which keep Godot types."""

# Pain points, for by_pain_point: a task's own "category" (task.json) wins; the suite's tasks are listed; other
# tasks are placed by the first pattern that matches a whole word of their id and title.
CAMERA = "camera, WASD and direction"
PAIN_POINTS = (
    ("Godot 3 code", r"\bgodot.?3\b|\bport(s|ed|ing)?\b|\bmigrat\w*|\bconvert\w*"),
    ("game feel", r"\bcoyote\b|\bbuffer\w*|\bvariable.?jump|\bjump.?(height|cut|release)\b|\bshake\w*|\bsmooth\w*|"
                  r"\bsquash\w*|\bjuic\w*|\bfeel\b|\bknockback\b|\bhit.?stop\b|\baccel\w*|\bfriction\b|\bdash\w*"),
    ("frame-rate independence", r"\bdelta\b|\bframe.?rate\b|\bfps\b|\bframerate\b|\bframe.?independ\w*"),
    ("physics setup", r"\bslopes?\b|\blayers?\b|\bmasks?\b|\bone.?way\b|\bcollision\w*|\braycast\w*|\bphysics\b|"
                      r"\brigid\w*|\bareas?\b|\bstairs?\b|\bladders?\b"),
    ("architecture", r"\bsignals?\b|\bresources?\b|\bsav(e|es|ed|ing)\b|\bload(s|ed|ing)?\b|\bstate.?machines?\b|"
                     r"\btimers?\b|\bautoloads?\b|\bsingletons?\b|\bcomponents?\b|\bevents?\b|\binherit\w*|\bscenes?\b|"
                     r"\btree\b"),
    ("typed GDScript", r"\btyped\b|\btyping\b|\bstatic.?typ\w*|\btype.?hints?\b"),
    (CAMERA, r"\bcamera\w*|\bwasd\b|\bdirections?\b|\bmov(e|es|ed|ing|ement)\b|\bmouse\w*|\blook\w*|\bfac(e|es|ed|ing)\b|"
             r"\btop.?down\b|\baim\w*|\borbit\w*|\bwalk\w*|\bplatformer\w*|\bjump\w*"),
    ("2D/3D art and style", r"\bart\b|\bstyles?\b|\bpixel\w*|\bshaders?\b|\bmaterials?\b|\blight\w*|\benvironment\b|"
                            r"\bsprites?\b|\banimation\w*|\btiles?\b|\btilemap\w*"),
)
# The suite's own tasks, live and staged, for those whose task.json has no "category" (word patterns are a guess).
KNOWN_CATEGORIES = {"move3d_camera_relative": CAMERA, "move2d_topdown": CAMERA, "platformer2d": CAMERA,
                    "mouselook_clamp": CAMERA, "face_movement_3d": CAMERA,
                    "collision_layers": "physics setup", "one_way_platform_2d": "physics setup",
                    "slope_3d": "physics setup", "cooldown_timer": "game feel", "resource_duplicate": "architecture",
                    "save_load_roundtrip": "architecture", "signal_up_call_down": "architecture",
                    "state_machine_enemy": "architecture"}
OTHER = "other"


# ====================================================================================================== the context


def category_of(task: dict) -> str:
    """The pain point a task belongs to, for by_pain_point: its task.json "category" when it has one, else the live
    suite's own list (KNOWN_CATEGORIES), else the first of PAIN_POINTS whose pattern is in its id or title, else
    "other"."""
    own = str(task.get("category") or "").strip()
    if own:
        return own
    tid = str(task.get("id") or "")
    if tid in KNOWN_CATEGORIES:
        return KNOWN_CATEGORIES[tid]
    text = f"{tid} {task.get('title') or ''}".replace("_", " ").lower()
    for name, pattern in PAIN_POINTS:
        if re.search(pattern, text):
            return name
    return OTHER


def _pack_entry(pack: Pack) -> dict:
    """What knowledge_context needs from a pack, read once: its confirmed, current facts and their index."""
    facts = pack.facts()
    return {"slug": pack.slug, "name": pack.name, "version": pack.version, "facts": facts, "index": FactIndex(facts)}


def knowledge_context(packs, text: str, k: int = VISION_FACTS_K, budget: int = VISION_FACTS_BUDGET) -> dict:
    """The text Vision puts in front of a chat message `text` from `packs` (Pack objects, in the order given), and
    what went into it. Returns {"text": the prefix ("" when no pack has a matching fact), "blocks": [{"pack",
    "name", "facts": [ids shown], "chars", "shown": bool, "why" (when not shown)}]}.

    The same steps as Vision's knowledgeContext: for each pack with confirmed facts, retrieval.facts_block over the
    first 4,000 characters of `text` (k=6, with the pack's name); a block that is empty is skipped, and so is a block
    longer than what is left of the 2,400-character budget (later, shorter blocks can still fit). The kept blocks
    are joined by a blank line under VISION_HEADER, and VISION_SEPARATOR ends the prefix. (Swift counts characters
    as grapheme clusters, Python as code points: they differ only for text with combining marks or emoji.)"""
    entries = [p if isinstance(p, dict) and "index" in p else _pack_entry(p) for p in (packs or [])]
    query = str(text or "")[:VISION_QUERY_CHARS]
    left = int(budget)
    blocks, info = [], []
    for e in entries:
        rec = {"pack": e["slug"], "name": e["name"], "facts": [], "chars": 0, "shown": False}
        if not e["facts"]:
            rec["why"] = "the pack has no confirmed, current facts"
            info.append(rec)
            continue
        hits = top_facts(e["index"], query, k=k)
        block = format_facts(hits, pack_name=e["name"])
        rec["chars"] = len(block)
        if not block:
            rec["why"] = "no fact in the pack matches the prompt"
        elif len(block) > left:
            rec["why"] = (f"its block ({len(block)} characters) didn't fit the {left} characters left of Vision's "
                          f"{budget}-character budget")
            rec["facts"] = [f.get("id") for f in hits]
        else:
            blocks.append(block)
            left -= len(block)
            rec.update(shown=True, facts=[f.get("id") for f in hits])
        info.append(rec)
    prefix = (VISION_HEADER + "\n\n".join(blocks) + VISION_SEPARATOR) if blocks else ""
    return {"text": prefix, "blocks": info}


def build_messages(prompt: str, condition: str, rules_text: str = GODOT_RULES, context: str = "") -> list[dict]:
    """The chat messages for one try: the rules as a system message for "rules" conditions, and the knowledge
    context in front of the prompt for "retrieval" conditions."""
    parts = condition.split("+")
    msgs = [{"role": "system", "content": rules_text}] if "rules" in parts else []
    msgs.append({"role": "user", "content": (context if "retrieval" in parts else "") + prompt})
    return msgs


def risky_allowed(task: dict, code: str) -> list[str]:
    """The risky calls (godot.risky_calls: files, network, running programs) `code` makes, when the task allows every
    one of them; else []. A task allows what godot.run_task lets through for it (godot._task_allows): each call or
    group its task.json lists in "risky_ok" allows its whole group, so a save/load task that lists FileAccess allows
    ConfigFile and ResourceSaver too. run() uses it for the report only and never passes allow_risky: godot.run_task
    lets through what the task allows by itself and, for a task that allows files, screens where the script's file
    paths can come from (godot.file_path_risks), so a model's script that names a path outside the test's project is
    refused, not run; any call the task doesn't allow keeps the whole script from running. (suite_seed passes it as
    allow_risky for the suite's own reference scripts, and jobs.godot_run_task for a script a person sent again with
    "allow_risky".)"""
    allowed = gd._task_allows(task)
    calls = gd.risky_calls(code or "")
    if not allowed or not calls or not all(c["group"] in allowed for c in calls):
        return []
    return sorted({re.sub(r"\s+", "", c["call"]) for c in calls})


def seed_for(seed: int | None, task_id: str, condition: str, i: int) -> int | None:
    """The seed try `i` of `task_id` under `condition` is asked with: `seed` plus a fixed hash of the three (the same
    on every run and machine), within 0 … 2**31-1. None when `seed` is None (no seed is sent)."""
    if seed is None:
        return None
    return (int(seed) + zlib.crc32(f"{task_id}|{condition}|{i}".encode())) % (2 ** 31)


# ====================================================================================================== running


def reports_dir() -> Path:
    """Where run() saves reports by default: <periscope data>/godot-bench/."""
    return gd.periscope_data() / "godot-bench"


def _resolve_packs(packs, store) -> list[Pack]:
    if packs is None:
        return []
    if isinstance(packs, (str, Pack)):
        packs = [packs]
    out = []
    for p in packs:
        if isinstance(p, Pack):
            out.append(p)
            continue
        st = store or PackStore()
        try:
            out.append(st.get(str(p)))
        except KeyError:
            named = [q for q in st.list() if q.name.strip().lower() == str(p).strip().lower()]
            if not named:
                raise
            out.append(named[0])
    return out


def _target(target_url, model: str, kind: str, api_key_env: str | None, request_timeout: float,
            cache_prompt: bool | None = None, extra_body: dict | None = None) -> ev.Target:
    """The evaluate.Target to ask. A Target given with another `model` (or a `cache_prompt` / `extra_body` of its
    own) is copied with it, keeping the basic-auth credentials it took out of its URL (dataclasses.replace alone
    would drop them: they aren't an init field). A dict's own fields win; `kind`, `api_key_env`, `request_timeout`,
    `cache_prompt` and `extra_body` fill the ones it leaves out. A llama-server target sends "cache_prompt": false
    unless told otherwise (evaluate.Target.prompt_cache)."""
    if isinstance(target_url, ev.Target):
        t = target_url
        changes = {}
        if model and model != t.model:
            changes["model"] = model
        if cache_prompt is not None and cache_prompt != t.cache_prompt:
            changes["cache_prompt"] = cache_prompt
        if extra_body and dict(extra_body) != t.extra_body:
            changes["extra_body"] = {**t.extra_body, **dict(extra_body)}
        if not changes:
            return t
        t2 = dataclasses.replace(t, **changes)
        t2._basic = t._basic
        return t2
    if isinstance(target_url, dict):
        d = dict(target_url)
        if model:
            d["model"] = model
        d.setdefault("kind", kind)
        if api_key_env and not d.get("api_key_env"):
            d["api_key_env"] = api_key_env
        d.setdefault("timeout", request_timeout)
        if cache_prompt is not None:
            d.setdefault("cache_prompt", cache_prompt)
        if extra_body and not d.get("extra_body"):
            d["extra_body"] = dict(extra_body)
        return ev.Target.from_dict(d)
    return ev.Target(base_url=str(target_url), model=model or "", kind=kind, api_key_env=api_key_env or "",
                     timeout=request_timeout, cache_prompt=cache_prompt, extra_body=dict(extra_body or {}))


class _Generator(gd.TargetGenerator):
    """godot.TargetGenerator that also says how each reply ended. ask() sends the same request TargetGenerator.chat
    sends (a test checks the two match) and returns {"text": the reply without the model's thinking (as chat()
    returns it), "finish_reason": the server's ("length" when it stopped at max_tokens; None when it gave none),
    "thinking_chars": about how many characters of thinking were removed (<think> blocks in the reply, or a separate
    reasoning_content / reasoning field)}. chat() only drops the extra fields. (godot.TargetGenerator.chat returns
    the text alone and loses finish_reason; once it can return both, this class can go.)"""

    def ask(self, messages: list[dict], temperature: float = 0.7, extra: dict | None = None) -> dict:
        t = self.target
        body = {"model": t.model, "messages": messages, "temperature": temperature, "stream": False,
                "max_tokens": int(self.max_tokens)}
        optional = dict(extra or {})
        if t.thinking_param == "chat_template_kwargs":
            optional["chat_template_kwargs"] = {"enable_thinking": bool(self.thinking)}
        elif t.thinking_param == "reasoning_effort":
            optional["reasoning_effort"] = ev.REASONING_EFFORT[bool(self.thinking)]
        with t._lock:
            optional = {k: v for k, v in optional.items() if k not in t._unsupported}
        payload = ev._post_optional(t, body, optional)
        choices = payload.get("choices")
        if not isinstance(choices, list) or not choices or not isinstance(choices[0], dict):
            raise ev.EvalError(f"{ev.public_url(t.base_url)} answered without a usable `choices` list")
        msg = choices[0].get("message") or {}
        msg = msg if isinstance(msg, dict) else {}
        content = msg.get("content")
        if isinstance(content, list):
            content = "".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
        raw = str(content or choices[0].get("text") or "")
        text = ev.drop_thinking(raw)
        reasoning = msg.get("reasoning_content") or msg.get("reasoning") or ""
        thought = len(raw.strip()) - len(text) if ("<think>" in raw or "</think>" in raw) else 0
        finish = choices[0].get("finish_reason")
        return {"text": text, "finish_reason": str(finish) if finish else None,
                "thinking_chars": max(0, thought) + len(str(reasoning))}

    def chat(self, messages: list[dict], temperature: float = 0.7, max_tokens: int | None = None,
             extra: dict | None = None) -> str:
        if max_tokens:
            return super().chat(messages, temperature=temperature, max_tokens=max_tokens, extra=extra)
        return self.ask(messages, temperature=temperature, extra=extra)["text"]


def _cut(text, limit: int = ERROR_KEEP) -> str:
    """`text` cut to `limit` characters, the cut marked with how much was left out."""
    text = str(text)
    return text if len(text) <= limit else f"{text[:limit]}… ({len(text) - limit} more characters)"


def _task_list(tasks, rep: dict) -> tuple[list[dict], list[dict]]:
    """The full specs of the tasks asked for (all of the suite when None), and the ones skipped with why."""
    items = gd.list_tasks() if tasks is None else ([tasks] if isinstance(tasks, (str, dict)) else list(tasks))
    out, skipped, seen = [], [], set()
    for t in items:
        tid = str(t.get("id") if isinstance(t, dict) else t)
        if tid in seen:
            skipped.append({"task": tid, "why": "listed more than once; run once"})
            continue
        seen.add(tid)
        try:
            out.append(gd.load_task(tid))
        except KeyError:
            skipped.append({"task": tid, "why": f"there is no such task in {gd.SUITE}"})
    for s in skipped:
        _note(rep, f"task {s['task']} skipped: {s['why']}")
    return out, skipped


def _describe(condition: str, rules_source: str, rules_text: str, packs: list[dict]) -> str:
    names = ", ".join(f"“{p['name']}”" for p in packs) or "the packs"
    rules = (f"a system message with Periscope's Godot 4 rules (GODOT_RULES, {len(rules_text)} characters)"
             if rules_source == "GODOT_RULES" else f"a system message with your own rules ({len(rules_text)} characters)")
    facts = (f"the facts from {names} that match the prompt, in front of it as Vision puts them in a chat (see "
             f"each task's 'context')")
    return {"closed": "The task prompt alone: what the model can do by itself.",
            "rules": f"{rules[0].upper()}{rules[1:]}, then the task prompt.",
            "retrieval": f"{facts[0].upper()}{facts[1:]}.",
            "rules+retrieval": f"{rules[0].upper()}{rules[1:]}, and {facts}."}[condition]


def _prepare(tasks, conditions, packs, store, rules, rep: dict) -> dict:
    """What run() asks, worked out before any request (run() and plan() share it): the conditions that can run
    and those skipped (with why), the tasks and the skipped ones, the packs' facts, the rules text, and per (task,
    condition) the exact messages. Raises ValueError when no condition or no task can run."""
    if isinstance(conditions, str):
        conditions = (conditions,)
    wanted = list(dict.fromkeys(conditions or ()))
    unknown = [c for c in wanted if c not in CONDITIONS]
    if unknown or not wanted:
        raise ValueError(f"conditions must be some of {CONDITIONS}, not {unknown or wanted}")
    pack_objs = _resolve_packs(packs, store)
    entries = [_pack_entry(p) for p in pack_objs]
    total_facts = sum(len(e["facts"]) for e in entries)
    skipped_conds = []
    run_conds = []
    for c in wanted:
        if "retrieval" in c.split("+") and not entries:
            skipped_conds.append({"condition": c, "why": "no packs were given, so there are no facts to show "
                                                         "(pass packs=[...], e.g. the Godot docs pack)"})
        elif "retrieval" in c.split("+") and not total_facts:
            skipped_conds.append({"condition": c, "why": "the packs given have no confirmed, current facts "
                                                         f"({', '.join(e['slug'] for e in entries)})"})
        else:
            run_conds.append(c)
    for s in skipped_conds:
        _note(rep, f"condition {s['condition']} skipped: {s['why']}")
    if not run_conds:
        raise ValueError("No condition can run: " + "; ".join(f"{s['condition']}: {s['why']}" for s in skipped_conds))
    task_specs, skipped_tasks = _task_list(tasks, rep)
    if not task_specs:
        raise ValueError("No tasks to run" + (": " + "; ".join(f"{s['task']}: {s['why']}" for s in skipped_tasks)
                                              if skipped_tasks else f" (the suite in {gd.SUITE} is empty)"))
    rules_text = GODOT_RULES if rules is None else str(rules)
    rules_source = "GODOT_RULES" if rules is None else "custom"
    prepared: dict[tuple, dict] = {}
    for task in task_specs:
        ctx = knowledge_context(entries, task["prompt"]) if entries else {"text": "", "blocks": []}
        for c in run_conds:
            use_ctx = "retrieval" in c.split("+")
            prepared[(task["id"], c)] = {
                "messages": build_messages(task["prompt"], c, rules_text, ctx["text"] if use_ctx else ""),
                "context": ctx if use_ctx else None}
    return {"wanted": wanted, "entries": entries, "run_conds": run_conds, "skipped_conds": skipped_conds,
            "task_specs": task_specs, "skipped_tasks": skipped_tasks, "rules_text": rules_text,
            "rules_source": rules_source, "prepared": prepared}


def _prompts_sha256(prep: dict, n: int, seed, temperature: float, max_tokens: int, thinking: bool) -> str:
    """The hash of everything run() asks: per task and condition the exact messages and each try's seed, plus n,
    temperature, max_tokens and thinking. Two reports with the same hash asked the same questions the same way."""
    rows = [[task["id"], c, prep["prepared"][(task["id"], c)]["messages"],
             [seed_for(seed, task["id"], c, i) for i in range(int(n))]]
            for task in prep["task_specs"] for c in prep["run_conds"]]
    return ev.digest({"rows": rows, "n": int(n), "temperature": temperature, "max_tokens": int(max_tokens),
                      "thinking": bool(thinking)})


def plan(tasks=None, n: int = 3, conditions=DEFAULT_CONDITIONS, packs=(), store=None, rules: str | None = None,
         temperature: float = 0.7, seed: int | None = 0, max_tokens: int = 3000, thinking: bool = False) -> dict:
    """What run() with these arguments would ask, without asking anything or needing Godot: {"conditions" (those
    that would run), "tasks" (ids), "skipped": {"tasks", "conditions"}, "prompts_sha256"} — the same prompts_sha256
    run()'s report records when nothing changed in between (suite, packs' facts, rules, n, seed, temperature,
    max_tokens, thinking). Raises ValueError as run() does when nothing can run."""
    if int(n) < 1:
        raise ValueError("n must be at least 1")
    prep = _prepare(tasks, conditions, packs, store, rules, _report(None))
    return {"conditions": prep["run_conds"], "tasks": [t["id"] for t in prep["task_specs"]],
            "skipped": {"tasks": prep["skipped_tasks"], "conditions": prep["skipped_conds"]},
            "prompts_sha256": _prompts_sha256(prep, int(n), seed, temperature, max_tokens, thinking)}


def run(target_url, model: str = "", tasks=None, n: int = 3, conditions=DEFAULT_CONDITIONS, packs=(), store=None,
        rules: str | None = None, temperature: float = 0.7, seed: int | None = 0, godot: str | None = None,
        kind: str = "openai", api_key_env: str | None = None, thinking: bool = False, parallel: int = 2,
        timeout: float = gd.DEFAULT_TIMEOUT, report: dict | None = None, out_dir=None, max_tokens: int = 3000, *,
        save: bool = True, request_timeout: float = 300, cache_prompt: bool | None = None,
        extra_body: dict | None = None, log=None) -> dict:
    """Benchmark a model on the Godot suite: `n` tries per task under each condition, every script judged by Godot.

    - `target_url`: the model's OpenAI-compatible base URL (".../v1"), or an evaluate.Target (or a dict of its
      fields). `model`: the model or route name. `kind` ("openai", "llama-server", "tensorfold") is recorded;
      `api_key_env` names the environment variable holding the key (the key itself is never written down).
      `cache_prompt` / `extra_body` go to evaluate.Target: a llama-server target is asked with "cache_prompt": false
      unless cache_prompt says otherwise, so a try never depends on what the server cached from the one before;
      settings.prompt_cache records what was sent.
      `thinking` switches the model's thinking on (off by default); `max_tokens` caps each reply (on most servers
      thinking counts towards it, so raise it with thinking on; a reply the server stopped at max_tokens, or that
      ends inside its code block, is counted under "cut_off", and one that was all thinking under "empty").
    - `tasks`: task ids, or the list godot.list_tasks() returns (inside suite_next.staged_suite that includes staged
      tasks); None runs the whole suite. Tasks that aren't in the suite are skipped and listed.
    - `conditions`: some of CONDITIONS (see the module docstring). Retrieval conditions need `packs` (Pack objects,
      or ids/slugs/names found in `store`, default PackStore()); without packs, or when the packs have no confirmed
      facts, they are skipped and listed with the reason. `rules`: your own rules text instead of GODOT_RULES.
    - `temperature`, `seed`: each try is sampled at `temperature` with seed_for(seed, task, condition, try); None
      sends no seed. `parallel`: tries in flight at once (a request and then a Godot run each). `timeout`: seconds
      one Godot run may take; `request_timeout`: seconds one model request may take.
    - `report`: a dict filled in place with the usual counts, dropped, errors and notes. `out_dir`: where to save
      (default reports_dir()); `save=False` saves nothing. `log`: called with progress lines.

    Returns {"format": "godot-bench/1", "model", "target", "godot_version", "at", "duration_s", "settings",
    "conditions" (those run), "conditions_text" ({condition: what the model was given}), "rules" (when a rules
    condition ran), "packs", "tasks": {id: {condition: {"n", "answered", "passed", "rate", "no_code", "errors",
    "didnt_load", "refused", "cut_off", "godot3", "failed_checks": {name: count}, "samples": [{"i", "seed", "ok",
    "failed", "summary", …}], "facts"/"context" (retrieval)}}}, "task_info": {id: {"title", "category",
    "pain_point"}}, "overall": {condition: rate}, "totals", "by_pain_point", "skipped": {"tasks", "conditions"},
    "notes", "errors", "saved" (the file, or None), "prompts_sha256" (the hash of what was asked: see plan())}.
    settings.prompt_cache says whether "cache_prompt" was sent (evaluate.prompt_cache_record).

    Each row also counts "ran" (scripts whose checks ran), "empty" (replies with nothing left once the model's
    thinking was removed; part of no_code), "cut_off" (replies the server stopped at max_tokens, or that ended inside
    their code block) and splits "errors" into "request_errors", "godot_errors" and "environment_errors".

    A rate is passed / answered: errors are left out (the request failed, Godot failed, or the task's own test
    doesn't work on this Godot: godot.run_task's "environment_error"); tries with no code or code that doesn't load
    count as failed. failed_checks counts only scripts that ran (a script that doesn't load fails every check with
    "Not run"; it is counted under didnt_load instead). Raises GodotNotFound without a Godot 4, ValueError when
    nothing can run, and evaluate.EvalError when every try was an error (nothing is saved then)."""
    log = log or logger.info
    rep = _report(report)
    t0, started = time.time(), now_iso()
    if int(n) < 1:
        raise ValueError("n must be at least 1")
    n = int(n)
    if isinstance(conditions, str):
        conditions = (conditions,)
    wanted = list(dict.fromkeys(conditions or ()))
    unknown = [c for c in wanted if c not in CONDITIONS]
    if unknown or not wanted:
        raise ValueError(f"conditions must be some of {CONDITIONS}, not {unknown or wanted}")
    binary = gd._godot(godot)
    version = gd._probe(binary) or "unknown"
    target = _target(target_url, model, kind, api_key_env, request_timeout, cache_prompt, extra_body)
    gen = _Generator(target, max_tokens=max_tokens, thinking=thinking)

    # --- what each (task, condition) is asked
    prep = _prepare(tasks, wanted, packs, store, rules, rep)
    entries, run_conds, skipped_conds = prep["entries"], prep["run_conds"], prep["skipped_conds"]
    task_specs, skipped_tasks = prep["task_specs"], prep["skipped_tasks"]
    rules_text, rules_source, prepared = prep["rules_text"], prep["rules_source"], prep["prepared"]
    prompts_sha256 = _prompts_sha256(prep, n, seed, temperature, max_tokens, thinking)
    jobs = [(task, c, i) for task in task_specs for c in run_conds for i in range(n)]
    log(f"asking {target.model or 'the model'} for {len(jobs)} script(s): {len(task_specs)} task(s) × "
        f"{len(run_conds)} condition(s) × {n}")

    cache: dict[tuple, dict] = {}
    cache_lock = threading.Lock()
    progress = {"done": 0}
    step = max(1, len(jobs) // 10)

    def judge(task: dict, code: str):
        key = (task["id"], gd._norm_code(code))
        with cache_lock:
            entry = cache.get(key)
            owner = entry is None
            if owner:
                entry = cache[key] = {"done": threading.Event(), "result": None, "error": None}
        if owner:
            try:
                # never allow_risky: run_task lets through what the task allows, with its file-path screen
                entry["result"] = gd.run_task(task["id"], code, godot=binary, timeout=timeout)
            except Exception as e:  # noqa: BLE001 - Godot failing is recorded per try, never fatal
                entry["error"] = e
            finally:
                entry["done"].set()
        else:
            entry["done"].wait()
        if entry["error"] is not None:
            raise entry["error"]
        return entry["result"]

    secrets = target._secrets()

    def failed(sample: dict, kind: str, message: str, summary: str) -> dict:
        # a try that says nothing about the model: an error, left out of the rates; "errors" gets the whole message.
        # A server can echo the request back in its error (an Authorization header, a key in the URL): the key is
        # replaced here, before the message reaches the report, the log or any caller.
        message = ev._scrub(str(message), secrets)
        sample.update(ok=False, failed=[], error=_cut(message), error_kind=kind, summary=summary)
        sample["_error_full"] = message
        return _tick(sample)

    def work(job):
        task, cond, i = job
        s = seed_for(seed, task["id"], cond, i)
        sample: dict = {"i": i, "seed": s}
        try:
            ans = gen.ask(prepared[(task["id"], cond)]["messages"], temperature=temperature,
                          extra={"seed": s} if s is not None else None)
        except Exception as e:  # noqa: BLE001 - every way a request can fail is one error, not the end of the run
            return failed(sample, "request", f"the model request failed: {e}", "No answer: the request failed.")
        reply = ans["text"]
        if ans.get("finish_reason") not in (None, "stop"):
            sample["finish_reason"] = ans["finish_reason"]
        if ans.get("thinking_chars"):
            sample["thinking_chars"] = ans["thinking_chars"]
        code, how = gd.pick_code(reply, task)
        if not code:
            kept = reply[:REPLY_KEEP]
            summary = "No GDScript in the reply."
            if not reply.strip():
                sample["empty"] = True
                summary = ("The reply was empty" + (" once the model's thinking was removed" if ans.get("thinking_chars")
                                                    else "") +
                           (f" (it stopped at max_tokens={max_tokens})" if ans.get("finish_reason") == "length" else "")
                           + ".")
            sample.update(ok=False, failed=[], no_code=True, summary=summary, reply=kept)
            if len(reply) > REPLY_KEEP:
                sample["reply_chars"] = len(reply)
            return _tick(sample)
        sample.update(code_from=how, code=code)
        try:
            res = judge(task, code)
        except Exception as e:  # noqa: BLE001
            return failed(sample, "godot", f"Godot couldn't judge the script: {e}", "Not judged: Godot failed.")
        if res.get("environment_error"):
            # the task's own good reference fails on this Godot too: the run says nothing about this script
            sample.update(stage=res["stage"], environment_error=True)
            return failed(sample, "environment", f"Godot couldn't judge the script: {res['environment_error']}",
                          res["summary"])
        sample.update(ok=bool(res["ok"]), failed=list(res["failed"]), summary=res["summary"], stage=res["stage"])
        if res["stage"] != "run":
            refused = [e for e in res.get("errors", []) if e.get("kind") == "refused"]
            sample["refused" if refused else "didnt_load"] = True
            first = (res.get("errors") or [{}])[0]
            if first.get("message"):
                sample["first_error"] = (f"line {first['line']}: " if first.get("line") else "") + first["message"]
        if res.get("godot3"):
            sample["godot3"] = sorted({h["hint"] for h in res["godot3"]})
        allowed = risky_allowed(task, code)
        if allowed and res["stage"] != "refused":
            sample["allowed_calls"] = allowed
        return _tick(sample)

    def _tick(sample):
        with cache_lock:
            progress["done"] += 1
            d = progress["done"]
        if d % step == 0 or d == len(jobs):
            log(f"judged {d}/{len(jobs)}")
        return sample

    with ThreadPoolExecutor(max_workers=max(1, int(parallel or 1))) as pool:
        results = list(pool.map(work, jobs))

    env_by_task: dict[str, list[str]] = {}     # task -> the whole message of each try its test couldn't judge
    for (task, cond, i), smp in zip(jobs, results):
        full = smp.pop("_error_full", None)
        if smp.get("error"):
            _error(rep, f"{task['id']}/{cond}#{i}", RuntimeError(full or smp["error"]))
        if smp.get("environment_error"):
            env_by_task.setdefault(task["id"], []).append(full or smp["error"])
    if all(s.get("error") for s in results):
        first = rep["errors"][0]["error"] if rep["errors"] else "unknown error"
        raise ev.EvalError(f"Every try failed before Godot could judge a script (the model at "
                           f"{target.public()['base_url']} didn't answer, Godot couldn't run, or the tasks' own tests "
                           f"don't work on this Godot); first error: {ev._scrub(first, target._secrets())}")

    # --- per task and condition
    out_tasks: dict = {}
    task_info: dict = {}
    by_key = {}
    for (task, cond, i), smp in zip(jobs, results):
        by_key.setdefault((task["id"], cond), []).append(smp)
    for task in task_specs:
        tid = task["id"]
        task_info[tid] = {"title": task.get("title"), "category": category_of(task),
                          "pain_point": task.get("pain_point")}
        seen_code: dict[str, str] = {}
        out_tasks[tid] = {}
        for cond in run_conds:
            samples = by_key[(tid, cond)]
            for smp in samples:
                if smp.get("code"):
                    k = gd._norm_code(smp["code"])
                    if k in seen_code:
                        smp["same_code_as"] = seen_code[k]
                    else:
                        seen_code[k] = f"{cond}#{smp['i']}"
            stats = _stats(samples, n)
            ctx = prepared[(tid, cond)]["context"]
            if ctx is not None:
                stats["facts"] = [{"pack": b["pack"], "id": fid} for b in ctx["blocks"] if b["shown"]
                                  for fid in b["facts"]]
                stats["context"] = ctx["text"]
                left_out = [b for b in ctx["blocks"] if not b["shown"]]
                if left_out:
                    stats["packs_not_shown"] = [{"pack": b["pack"], "why": b["why"]} for b in left_out]
                if not stats["facts"]:
                    _note(rep, f"{tid}/{cond}: no fact matched the prompt, so it was asked without facts "
                               f"(as {'rules' if 'rules' in cond.split('+') else 'closed'})")
                for b in left_out:
                    if b.get("why", "").startswith("its block"):
                        _note(rep, f"{tid}/{cond}: pack {b['pack']} was left out as Vision would: {b['why']}")
            out_tasks[tid][cond] = stats

    # --- totals
    totals, overall = {}, {}
    for cond in run_conds:
        rows = [out_tasks[t["id"]][cond] for t in task_specs]
        tot = {k: sum(r[k] for r in rows) for k in ("n", "answered", "passed", "ran", "no_code", "empty", "errors",
                                                     "request_errors", "godot_errors", "environment_errors",
                                                     "didnt_load", "refused", "cut_off", "godot3")}
        tot["rate"] = _rate(tot["passed"], tot["answered"])
        tot["tasks"] = len(rows)
        tot["tasks_with_a_pass"] = sum(1 for r in rows if r["passed"])
        totals[cond] = tot
        overall[cond] = tot["rate"]
    by_pain: dict = {}
    for task in task_specs:
        cat = task_info[task["id"]]["category"]
        by_pain.setdefault(cat, {"tasks": [], "rate": {}, "passed": {}, "answered": {}})["tasks"].append(task["id"])
    for cat, row in by_pain.items():
        for cond in run_conds:
            p = sum(out_tasks[t][cond]["passed"] for t in row["tasks"])
            a = sum(out_tasks[t][cond]["answered"] for t in row["tasks"])
            row["passed"][cond], row["answered"][cond], row["rate"][cond] = p, a, _rate(p, a)

    # --- counts and notes
    _count(rep, "asked", len(jobs))
    _count(rep, "godot_runs", len(cache))
    for cond in run_conds:
        for k in ("answered", "passed", "no_code", "errors", "didnt_load", "refused", "cut_off"):
            if totals[cond][k]:
                _count(rep, k, totals[cond][k])
    for (task, cond, i), smp in zip(jobs, results):
        if smp.get("no_code"):
            _drop(rep, "no GDScript in the reply", "godot_bench", {"task": task["id"], "condition": cond, "try": i,
                                                                   "reply": smp.get("reply", "")})
    dupes = sum(1 for s in results if s.get("same_code_as"))
    if dupes:
        _note(rep, f"{dupes} script(s) were the same as an earlier one for the same task; Godot judged each distinct "
                   f"script once ({len(cache)} run(s))")
    at_limit = [s for s in results if s.get("finish_reason") == "length" and not s.get("error")]
    if at_limit:
        thought_out = sum(1 for s in at_limit if s.get("empty"))
        _note(rep, f"{len(at_limit)} reply(ies) stopped at max_tokens={max_tokens} (the server's finish_reason was "
                   f"\"length\")" + (f"; {thought_out} of them were empty once the model's thinking was removed: it "
                                     f"ran out of tokens while thinking (raise max_tokens or turn thinking off)"
                                     if thought_out else ""))
    unclosed = sum(1 for s in results if s.get("code_from") == "unclosed")
    if unclosed:
        _note(rep, f"{unclosed} reply(ies) ended inside a code block (cut off?); the code was judged as it was")
    empty_other = [s for s in results if s.get("empty") and s.get("finish_reason") != "length"]
    if empty_other:
        thought = sum(1 for s in empty_other if s.get("thinking_chars"))
        _note(rep, f"{len(empty_other)} reply(ies) were empty" +
                   (f" ({thought} once the model's thinking was removed)" if thought else "") +
                   "; they count as tries with no code")
    for tid, msgs in env_by_task.items():
        _note(rep, f"{tid}: {len(msgs)} script(s) weren't judged because the task's own test doesn't work on Godot "
                   f"{gd._short_version(version)} here, so they are left out of the rates. {msgs[0]}")
    allowed_runs = sorted({c for s in results for c in s.get("allowed_calls") or []})
    if allowed_runs:
        _note(rep, f"{sum(1 for s in results if s.get('allowed_calls'))} script(s) call {', '.join(allowed_runs)}, "
                   f"which their task allows (task.json risky_ok); they were run once their file paths passed "
                   f"Periscope's screen (none outside the test's project)")
    reply_cut = sum(1 for s in results if s.get("reply_chars"))
    if reply_cut:
        _note(rep, f"{reply_cut} reply(ies) without code were longer than {REPLY_KEEP} characters; the report keeps "
                   f"the first {REPLY_KEEP} of each (reply_chars says how long it was)")
    for t_note in target.notes:
        _note(rep, t_note)
    errors = sum(totals[c]["errors"] for c in run_conds)
    if errors:
        _note(rep, f"{errors} of {len(jobs)} tries got no answer or couldn't be judged; they are left out of the "
                   f"rates (see errors)")
    long_errors = sum(1 for s in results if s.get("error") and s["error"].endswith(" more characters)"))
    if long_errors:
        _note(rep, f"{long_errors} error message(s) were longer than {ERROR_KEEP} characters: each try keeps the "
                   f"first {ERROR_KEEP} (the cut is marked), \"errors\" has them whole")

    out = {
        "format": FORMAT, "model": target.model, "target": target.public(), "godot_version": version,
        "at": started, "duration_s": None,
        "settings": {"n": n, "temperature": temperature, "seed": seed, "thinking": bool(thinking),
                     "max_tokens": max_tokens, "parallel": parallel, "timeout": timeout,
                     "request_timeout": request_timeout, "conditions_asked": wanted, "suite": str(gd.SUITE),
                     "retrieval": {"style": "vision", "k": VISION_FACTS_K, "query_chars": VISION_QUERY_CHARS,
                                   "budget_chars": VISION_FACTS_BUDGET},
                     "prompt_cache": ev.prompt_cache_record(target)},
        "prompts_sha256": prompts_sha256,
        "conditions": run_conds,
        "conditions_text": {c: _describe(c, rules_source, rules_text, entries) for c in run_conds},
        "packs": [{"slug": e["slug"], "name": e["name"], "version": e["version"], "facts": len(e["facts"])}
                  for e in entries],
        "tasks": out_tasks, "task_info": task_info, "overall": overall, "totals": totals, "by_pain_point": by_pain,
        "skipped": {"tasks": skipped_tasks, "conditions": skipped_conds},
        "notes": list(rep["notes"]), "errors": list(rep["errors"]), "saved": None,
    }
    if any("rules" in c.split("+") for c in run_conds):
        out["rules"] = {"source": rules_source, "chars": len(rules_text), "text": rules_text}
    out["duration_s"] = round(time.time() - t0, 2)
    out = ev._scrub(out, [s for s in target._secrets() if len(s) >= 4])
    if save:
        folder = Path(out_dir).expanduser() if out_dir else reports_dir()
        out["saved"] = str(_save(out, folder, target.model))
        log(f"saved {out['saved']}")
    return out


def _rate(passed: int, answered: int):
    return round(passed / answered, 4) if answered else None


def _stats(samples: list[dict], n: int) -> dict:
    """One task and condition's counts. "answered" leaves out the errors (no answer, or Godot couldn't judge the
    script); "ran" counts the scripts whose checks ran, and failed_checks counts only those."""
    answered = [s for s in samples if not s.get("error")]
    ran = [s for s in answered if s.get("stage") == "run"]
    fails = Counter(name for s in ran for name in s.get("failed") or [])
    passed = sum(1 for s in answered if s.get("ok"))
    errs = [s for s in samples if s.get("error")]
    return {"n": n, "answered": len(answered), "passed": passed, "rate": _rate(passed, len(answered)),
            "ran": len(ran),
            "no_code": sum(1 for s in answered if s.get("no_code")),
            "empty": sum(1 for s in answered if s.get("empty")),
            "errors": len(errs),
            "request_errors": sum(1 for s in errs if s.get("error_kind", "request") == "request"),
            "godot_errors": sum(1 for s in errs if s.get("error_kind") == "godot"),
            "environment_errors": sum(1 for s in errs if s.get("error_kind") == "environment"),
            "didnt_load": sum(1 for s in answered if s.get("didnt_load")),
            "refused": sum(1 for s in answered if s.get("refused")),
            "cut_off": sum(1 for s in answered if s.get("code_from") == "unclosed" or s.get("finish_reason") == "length"),
            "godot3": sum(1 for s in answered if s.get("godot3")),
            "failed_checks": dict(sorted(fails.items(), key=lambda kv: (-kv[1], kv[0]))),
            "samples": samples}


def _save(report: dict, folder: Path, model: str) -> Path:
    folder.mkdir(parents=True, exist_ok=True)
    stamp = _dt.datetime.now(_dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    base = f"{slugify(model or 'model')}-{stamp}"
    path, k = folder / f"{base}.json", 2
    while path.exists():
        path, k = folder / f"{base}-{k}.json", k + 1
    report["saved"] = str(path)
    _atomic_write(path, json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    return path


# ====================================================================================================== reading reports


def load_report(report) -> dict:
    """A report: a dict (returned as is), a path to a saved report, or the file name of one in reports_dir()."""
    if isinstance(report, dict):
        return report
    p = Path(str(report)).expanduser()
    if not p.is_file() and (reports_dir() / p.name).is_file():
        p = reports_dir() / p.name
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{p} is not a Godot benchmark report (it holds a JSON {type(data).__name__}, not an object)")
    if not str(data.get("format", "")).startswith("godot-bench/"):
        raise ValueError(f"{p} is not a Godot benchmark report (format {data.get('format')!r})")
    return data


def list_reports(folder=None) -> list[dict]:
    """The saved reports in `folder` (default reports_dir()), newest first: [{"path", "model", "at", "overall",
    "tasks", "conditions"}]. JSON files there that can't be read as reports come last, as {"path", "error"}."""
    d = Path(folder).expanduser() if folder else reports_dir()
    good, bad = [], []
    for p in sorted(d.glob("*.json")) if d.is_dir() else []:
        try:
            r = load_report(p)
            good.append({"path": str(p), "model": r.get("model"), "at": str(r.get("at") or ""),
                         "overall": r.get("overall"), "tasks": len(r.get("tasks") or {}),
                         "conditions": r.get("conditions"), "mtime": p.stat().st_mtime_ns})
        except (ValueError, OSError, TypeError, AttributeError) as e:
            bad.append({"path": str(p), "error": _cut(e, 300)})
    good.sort(key=lambda e: (e["at"] or "", e["mtime"]), reverse=True)     # same second: the later file first
    for e in good:
        del e["mtime"]
    return good + bad


def _passed(row: dict | None) -> str:
    return f"{row['passed']}/{row['answered']}" if row else "-"


def _ran(row: dict) -> int:
    """How many scripts' checks ran in a task/condition row. Reports older than the "ran" count: counted from its
    tries, or (with no tries kept) the answered tries that had code that loaded and wasn't refused."""
    if "ran" in row:
        return int(row["ran"] or 0)
    if row.get("samples"):
        return sum(1 for s in row["samples"] if s.get("stage") == "run" and not s.get("error"))
    return max(0, int(row.get("answered") or 0) - sum(int(row.get(k) or 0) for k in ("no_code", "didnt_load", "refused")))


def _why_none_ran(row: dict) -> str:
    parts = [f"{row[k]} {what}" for k, what in (("no_code", "had no code"), ("didnt_load", "didn't load"),
                                                ("refused", "weren't run (risky calls)"),
                                                ("errors", "got no answer or couldn't be judged")) if row.get(k)]
    return ", ".join(parts) or "no tries"


def compare(a, b) -> dict:
    """What changed from report `a` to report `b` (dicts, or saved reports by path or file name): per task and
    condition the rates and b - a, the checks that stopped failing ("fixed_checks") and started failing
    ("new_failures"), the overall rates, the tasks that got better or worse (largest change first), what only one
    of them has, and notes on settings that differ (Godot version, n, rules, packs, temperature, max_tokens).

    Checks are compared only when a script ran on both sides ("checks_compared"): if every try on one side had no
    code, didn't load or got no answer, no check could fail there, so both lists stay empty and "checks_note" says
    why (e.g. "b: no script ran (3 didn't load)")."""
    a, b = load_report(a), load_report(b)
    conds = [c for c in a.get("conditions", []) if c in b.get("conditions", [])]
    ta, tb = a.get("tasks") or {}, b.get("tasks") or {}
    shared = [t for t in ta if t in tb]

    def delta(x, y):
        return None if x is None or y is None else round(y - x, 4)

    tasks, improved, worse = {}, [], []
    for t in shared:
        tasks[t] = {}
        for c in conds:
            ra, rb = ta[t].get(c), tb[t].get(c)
            if ra is None or rb is None:
                continue
            row = {"a": ra.get("rate"), "b": rb.get("rate"), "delta": delta(ra.get("rate"), rb.get("rate")),
                   "a_passed": _passed(ra), "b_passed": _passed(rb), "fixed_checks": [], "new_failures": []}
            no_run = [f"{side}: no script ran ({_why_none_ran(r)})" for side, r in (("a", ra), ("b", rb))
                      if not _ran(r)]
            if no_run:
                # failed_checks only counts scripts that ran: with none on one side, a check missing there says
                # nothing about whether it was fixed
                row["checks_compared"] = False
                row["checks_note"] = "; ".join(no_run)
            else:
                fa, fb = set(ra.get("failed_checks") or {}), set(rb.get("failed_checks") or {})
                row.update(checks_compared=True, fixed_checks=sorted(fa - fb), new_failures=sorted(fb - fa))
            tasks[t][c] = row
            if row["delta"]:
                (improved if row["delta"] > 0 else worse).append({"task": t, "condition": c, "delta": row["delta"],
                                                                   "a_passed": row["a_passed"],
                                                                   "b_passed": row["b_passed"]})
    improved.sort(key=lambda r: (-r["delta"], r["task"], r["condition"]))
    worse.sort(key=lambda r: (r["delta"], r["task"], r["condition"]))
    overall = {c: {"a": (a.get("overall") or {}).get(c), "b": (b.get("overall") or {}).get(c),
                   "delta": delta((a.get("overall") or {}).get(c), (b.get("overall") or {}).get(c))} for c in conds}
    notes = []
    if a.get("godot_version") != b.get("godot_version"):
        notes.append(f"different Godot versions judged them: {a.get('godot_version')} and {b.get('godot_version')}")
    sa, sb = a.get("settings") or {}, b.get("settings") or {}
    for key, what in (("n", "tries per task"), ("temperature", "temperature"), ("max_tokens", "max_tokens"),
                      ("thinking", "thinking")):
        if sa.get(key) != sb.get(key):
            notes.append(f"different {what}: {sa.get(key)} and {sb.get(key)}")
    if (a.get("rules") or {}).get("text") != (b.get("rules") or {}).get("text") and a.get("rules") and b.get("rules"):
        notes.append("the rules text differs between them")
    ca, cb = (sa.get("prompt_cache") or {}).get("state"), (sb.get("prompt_cache") or {}).get("state")
    if ca and cb and ca != cb:
        notes.append(f"the prompt cache was {ca} for one and {cb} for the other (cache_prompt): a cached prompt can "
                     f"change a hybrid model's greedy output")
    pa = [(p["slug"], p["version"]) for p in a.get("packs") or []]
    pb = [(p["slug"], p["version"]) for p in b.get("packs") or []]
    if pa != pb:
        notes.append(f"different packs (or pack versions) were used for retrieval: "
                     f"{', '.join(f'{s} v{v}' for s, v in pa) or 'none'} and {', '.join(f'{s} v{v}' for s, v in pb) or 'none'}")
    return {"a": {"model": a.get("model"), "at": a.get("at"), "saved": a.get("saved")},
            "b": {"model": b.get("model"), "at": b.get("at"), "saved": b.get("saved")},
            "conditions": conds, "overall": overall, "tasks": tasks, "improved": improved, "worse": worse,
            "only_in_a": {"tasks": [t for t in ta if t not in tb],
                          "conditions": [c for c in a.get("conditions", []) if c not in conds]},
            "only_in_b": {"tasks": [t for t in tb if t not in ta],
                          "conditions": [c for c in b.get("conditions", []) if c not in conds]},
            "notes": notes}


def _pct(rate) -> str:
    return "n/a" if rate is None else f"{round(rate * 100)}%"


def summary_text(report) -> str:
    """The report in plain English: one paragraph (the rate under each condition, the pain point that fails most
    and its worst checks, what each condition fixed or broke, code that was missing, didn't load or was cut off,
    what was skipped) and a table of passed/answered per task and condition."""
    r = load_report(report)
    conds = r.get("conditions") or []
    tasks = r.get("tasks") or {}
    overall = r.get("overall") or {}
    totals = r.get("totals") or {}
    n = (r.get("settings") or {}).get("n")
    v = gd._short_version(r.get("godot_version") or "")
    model = r.get("model") or "The model"
    if not conds or not tasks:
        return f"{model}: nothing was benchmarked."
    lines = [f"{model} on {len(tasks)} Godot task{'s' if len(tasks) != 1 else ''}, {n} tr{'y' if n == 1 else 'ies'} "
             f"each, judged by Godot {v}: " + " -> ".join(f"{c} {_pct(overall.get(c))}" for c in conds) + "."]
    base = conds[0]
    cats = r.get("by_pain_point") or {}
    rated = [(row["rate"].get(base), cat) for cat, row in cats.items() if row["rate"].get(base) is not None]
    if rated:
        worst_rate = min(rate for rate, _ in rated)
        tied = sorted(cat for rate, cat in rated if rate == worst_rate)
        if worst_rate < 1:
            weak = sorted((tasks[t][base]["rate"] if tasks[t][base]["rate"] is not None else 2, t)
                          for cat in tied for t in cats[cat]["tasks"])
            parts = []
            for rate, t in weak[:SUMMARY_TASKS]:
                if rate >= 1:
                    continue
                row = tasks[t][base]
                checks = ", ".join(f"{name} {cnt}/{row['answered']}" for name, cnt in
                                   list(row["failed_checks"].items())[:SUMMARY_TASKS])
                extra = []
                if row["no_code"]:
                    extra.append(f"no code {row['no_code']}/{row['answered']}")
                if row["didnt_load"]:
                    extra.append(f"didn't load {row['didnt_load']}/{row['answered']}")
                parts.append(f"{t} passed {_passed(row)}" + (f" (failed {checks})" if checks else "") +
                             (f" ({'; '.join(extra)})" if extra else ""))
            if len(rated) == 1:
                head = f"Hardest tasks ({base} {_pct(worst_rate)})"
            elif len(tied) == len(rated):
                head = f"Every pain point is at {base} {_pct(worst_rate)}, so none fails most; weakest tasks"
            else:
                names = tied[0] if len(tied) == 1 else ", ".join(tied[:-1]) + " and " + tied[-1]
                head = (f"{names[0].upper()}{names[1:]} tasks fail most" + (" (tied)" if len(tied) > 1 else "") +
                        f" ({base} {_pct(worst_rate)})")
            lines.append(f"{head}: " + "; ".join(parts) + ".")
    changes = []
    for c in conds[1:]:
        ups, downs = [], []
        for t, row in tasks.items():
            ra, rc = row[base]["rate"], row[c]["rate"]
            if ra is None or rc is None or ra == rc:
                continue
            (ups if rc > ra else downs).append((abs(rc - ra), t, _passed(row[base]), _passed(row[c])))
        ups.sort(key=lambda x: (-x[0], x[1]))
        downs.sort(key=lambda x: (-x[0], x[1]))
        bits = []
        if ups:
            bits.append("helped " + ", ".join(f"{t} ({x} -> {y})" for _, t, x, y in ups[:SUMMARY_CHANGES]) +
                        (f" and {len(ups) - SUMMARY_CHANGES} more" if len(ups) > SUMMARY_CHANGES else ""))
        if downs:
            bits.append("made worse " + ", ".join(f"{t} ({x} -> {y})" for _, t, x, y in downs[:SUMMARY_CHANGES]) +
                        (f" and {len(downs) - SUMMARY_CHANGES} more" if len(downs) > SUMMARY_CHANGES else ""))
        changes.append(f"{c} " + (" and ".join(bits) if bits else "changed no task's pass rate"))
    if changes:
        lines.append(f"Compared with {base}: " + "; ".join(changes) + ".")
    probs = []
    for c in conds:
        tot = totals.get(c) or {}
        bits, of = [], f" of {tot.get('n')}"
        if tot.get("no_code"):
            bits.append(f"{tot['no_code']}{of} had no code" +
                        (f" ({tot['empty']} empty once the model's thinking was removed)" if tot.get("empty") else ""))
        if tot.get("didnt_load"):
            bits.append(f"{tot['didnt_load']}{of} didn't load" +
                        (f" ({tot['godot3']} with Godot 3 code)" if tot.get("godot3") else ""))
        elif tot.get("godot3"):
            bits.append(f"{tot['godot3']}{of} used Godot 3 idioms")
        if tot.get("refused"):
            bits.append(f"{tot['refused']}{of} weren't run (risky calls)")
        if tot.get("cut_off"):
            mt = (r.get("settings") or {}).get("max_tokens")
            bits.append(f"{tot['cut_off']}{of} were cut off" + (f" (max_tokens {mt})" if mt else ""))
        env = tot.get("environment_errors") or 0
        godot_failed = tot.get("godot_errors") or 0
        requests = (tot.get("errors") or 0) - env - godot_failed
        if requests:
            bits.append(f"{requests}{of} requests failed (left out)")
        if godot_failed:
            bits.append(f"{godot_failed}{of} couldn't be run by Godot (left out)")
        if env:
            bits.append(f"{env}{of} weren't judged because the task's own test doesn't work on this Godot (left out)")
        if bits:
            probs.append(f"{c}: " + ", ".join(bits))
    if probs:
        lines.append("Answers with problems: " + "; ".join(probs) + ".")
    sk = r.get("skipped") or {}
    if sk.get("conditions") or sk.get("tasks"):
        lines.append("Skipped: " + "; ".join([f"{s['condition']} ({s['why']})" for s in sk.get("conditions", [])] +
                                             [f"task {s['task']} ({s['why']})" for s in sk.get("tasks", [])]) + ".")
    para = " ".join(lines)
    width = max([len(t) for t in tasks] + [len("overall")])
    cols = [max(len(c), 9) for c in conds]
    head = "task".ljust(width) + "  " + "  ".join(c.rjust(w) for c, w in zip(conds, cols))
    rows = [head, "-" * len(head)]
    for t, row in tasks.items():
        rows.append(t.ljust(width) + "  " + "  ".join(_passed(row.get(c)).rjust(w) for c, w in zip(conds, cols)))
    rows.append("overall".ljust(width) + "  " + "  ".join(_pct(overall.get(c)).rjust(w) for c, w in zip(conds, cols)))
    return para + "\n\n" + "\n".join(rows)
