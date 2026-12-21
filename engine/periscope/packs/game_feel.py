"""A "Game feel & 3Cs" knowledge pack: game-design craft for how a game feels to play, each piece with a Godot 4 way
to do it. No teacher, no model, no download.

    from periscope.packs import PackStore, game_feel

    report = {}
    pack = game_feel.seed_pack(PackStore(), report=report)    # facts, probes and the feel tasks' reference answers
    print(report["facts_added"], "new facts;", len(report["confirmed"]), "confirmed by Godot")
    print(game_feel.checklist("camera"))                      # a review checklist a model can apply to your game

The catalog (`CATALOG`) is a curated list of notes written for Periscope in its own words: general craft knowledge
that designers share (coyote time, jump buffering, camera smoothing, screen shake, hit-stop, telegraphing, …), not
text taken from any book, talk or article. The notes are grouped by topic (`TOPICS`): the 3Cs (character, camera,
controls), feedback and juice, readability, physics setup, performance feel, level and difficulty, and
accessibility. Each entry is a dict:

- `id`, `topic`, `subject` (what it is about, e.g. "Coyote time"), `aliases` (other names for it);
- `statement`: one sentence with the number or range and WHY it matters;
- `godot`: one sentence on how to do it in Godot 4 (nodes, properties, a short call in backticks; such calls are
  parse-checked too, and the Godot names it uses must exist in Godot 4, see `verify_catalog`);
- `snippet` (optional): 1-3 lines of GDScript that do it, with `base` (the class the script extends) and `context`
  (the declarations the snippet assumes, e.g. `var coyote_left := 0.0`). Every snippet parses on Godot 4: the
  tests run each one through `godot.check_script(context + snippet, extends_hint=base, fragment=True)`;
- `confidence`: "measured" (it follows from the maths, or a Godot task measures it), "convention" (what designers
  widely do; the numbers are the usual choices, not laws) or "rule-of-thumb" (a starting value to tune by playing);
- `verified_by`: the Godot suite task that checks a script really does it (coyote_time_2d, screen_shake, …) or None.
  A task is only named when its checks test this exact claim;
- `check`: a yes/no review question for `checklist()`;
- `probes`: test questions as {"family", "question", "expect", "reject"}; numbers are matched leniently (0.1 s,
  100 ms, 6 frames all count for a 0.1 s window), `reject` holds wrong answers that would otherwise match (the
  decimal look-alikes from `number_traps`: "1.2x" for an expected "2x"; answers that get a comparison backwards),
  and an answer must not be given away by its question;
- `qualitative`: True for the few entries in a numbers topic where no number is meaningful.

`seed_pack(store)` writes the catalog into a pack: one fact per entry (`statement` plus "Godot 4: …", so retrieval
shows the how-to with the why), tagged `["game-feel", <topic>]`, source `{"kind": "curated", "ref": "Periscope
game-feel notes"}`. Facts are "proposed" (you review them) unless `confirm=True` (then they are marked
`confirmed_by: "user"`), except that a fact whose `verified_by` task is in the Godot suite is "confirmed" when
`with_references` is on and Godot judged every one of that task's references as the suite says: the good script and
its alternates pass, the bad script and the other bad scripts fail (`verified` on the fact says which Godot did it).
With `with_references`, the feel tasks' reference answers also go into the pack as behaviours
(`suite_seed.seed_reference_behaviours`). It writes deterministic probes (`tests/probes.jsonl`, recipe
"game-feel-v1") and keeps probes other tools wrote. The notes' licence is the Unlicense; seeding into a pack that
already has a licence (the official docs' CC BY, your own, or personal copies of books) keeps it and adds the notes'
attribution to the attribution that is there.

Running it again is safe: nothing is written when nothing changed; a fact you rejected stays rejected; a fact you
edited stays as you have it (the report lists it) and gets no catalog probes, since they test the catalog's text;
a confirmed fact is never turned back into a proposed one by a run that couldn't check it. Two things do withdraw a
confirmation: Godot finding the task's references broken, when the confirmation rests on Godot alone (never one
made with `confirm=True`), and the catalog changing a note's text after it was confirmed ("reopened": confirm the
new text). Nothing is dropped silently: tasks that aren't in the suite yet, facts already in the pack under another
id and probes that couldn't be used are all in the report with the reason.

`checklist(topic=None)` is a plain-text review checklist built from the catalog; `render_markdown()` is the full
catalog as Markdown (the Vision "game-feel" skill's reference.md is generated from it); `verify_catalog()` runs the
snippets, the inline code in the `godot` sentences, every Godot class, member, project setting and lower-case name
the notes use, and a Godot 3 word scan through a real Godot (`catalog_problems()` checks the catalog's shape and
scans for Godot 3 names without one). A suite task proves a pattern on Godot 4 with its own numbers and scene; it
doesn't grade a game's own script (the checklist says so).
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path

from .extract import _count, _drop, _error, _note, _report
from .pack import Pack, fact_key, holds_personal_copies, now_iso

PACK_NAME = "Game feel & 3Cs"
REF = "Periscope game-feel notes"
ADDED_BY = "game-feel"
PROBE_RECIPE = "game-feel-v1"
CATALOG_VERSION = 1
LICENSE = "Unlicense (public domain), like Periscope"
ATTRIBUTION = {"notes": "Periscope game-feel notes: written for Periscope in its own words from general game-design "
                        "craft knowledge; no text taken from books, talks or articles"}
CONFIDENCE = ("measured", "convention", "rule-of-thumb")
CONFIDENCE_SCORE = {"measured": 0.9, "convention": 0.8, "rule-of-thumb": 0.7}   # the pack format's 0-1 confidence
CONFIDENCE_MEANING = {
    "measured": "follows from the maths, or a Godot task measures it",
    "convention": "what designers widely do; the numbers are the usual choices, not laws",
    "rule-of-thumb": "a starting value to tune by playing",
}
MAX_SNIPPET_LINES = 3
FPS = 60                     # frames are counted at this rate when a probe accepts "N frames" for a time

# id, title, whether its entries carry a number, what it covers. The order is the order of checklists and Markdown.
TOPICS = (
    ("character", "Character", True,
     "how the player's avatar moves: acceleration, jumps, and the forgiveness that makes them feel fair"),
    ("camera", "Camera", True, "following, framing, smoothing and shake"),
    ("controls", "Controls", False, "actions, remapping, sticks and input timing"),
    ("feedback", "Feedback and juice", True, "what the player sees, hears and feels when something happens"),
    ("readability", "Readability", False, "whether the player can tell, at a glance, what matters"),
    ("physics", "Physics setup", False, "slopes, layers and masks, one-way platforms, fast objects"),
    ("performance", "Performance feel", True, "frame pacing, frame-rate independence and smooth rendering"),
    ("level", "Level and difficulty", False, "teaching, pacing, checkpoints and retries"),
    ("accessibility", "Accessibility", False, "options that let more people play"),
)
TOPIC_IDS = tuple(t[0] for t in TOPICS)
TOPIC_TITLE = {t[0]: t[1] for t in TOPICS}
NUMBER_TOPICS = frozenset(t[0] for t in TOPICS if t[2])
WHY = re.compile(r"\b(because|so|since|otherwise|which|or else)\b", re.I)
SUITE_NEXT = Path(__file__).with_name("godot_suite_next")
FIELDS = ("id", "topic", "subject", "aliases", "statement", "godot", "snippet", "base", "context", "confidence",
          "verified_by", "check", "probes", "qualitative")


# ====================================================================================== lenient numeric answers


def _fmt(v: float) -> str:
    s = f"{v:.3f}".rstrip("0").rstrip(".")
    return s or "0"


def seconds(lo: float, hi: float, step: float = 0.01, fps: int = FPS) -> list[str]:
    """Ways an answer can say a time between `lo` and `hi` seconds, for a probe's `expect`: "0.1", "0.10", "100 ms",
    "100ms", "100 milliseconds", "6 frames" (at `fps`), and words like "a tenth of a second" when they fall in the
    range. Only values inside the range are listed, so a wrong number doesn't match, except a decimal that contains a
    listed whole number ("1 s" is also found in "0.1 s"): `number_traps` turns those into reject phrases (`_secs`
    gives both)."""
    out: list[str] = []
    n = int(round((hi - lo) / step))
    for i in range(n + 1):
        v = round(lo + i * step, 4)
        out.append(_fmt(v))
        if f"{v:.2f}" != _fmt(v) and v < 10:
            out.append(f"{v:.2f}")
        if v >= 1 and float(v).is_integer():
            k = int(v)
            out += [f"{k} s", f"{k}s", f"{k} second" + ("s" if k != 1 else ""), f"{k}.0 s"]
        ms = v * 1000
        if abs(ms - round(ms)) < 1e-6 and int(round(ms)) % 10 == 0:
            k = int(round(ms))
            out += [f"{k} ms", f"{k}ms", f"{k} milliseconds"]
    for f in range(math.ceil(lo * fps - 1e-9), math.floor(hi * fps + 1e-9) + 1):
        if f > 0:
            out.append(f"{f} frame" + ("s" if f != 1 else ""))
    words = {0.1: ["a tenth of a second", "one tenth of a second"], 0.25: ["a quarter of a second", "quarter second"],
             0.5: ["half a second", "half second"], 1.0: ["one second", "a second"]}
    for v, ws in words.items():
        if lo - 1e-9 <= v <= hi + 1e-9:
            out += ws
    return list(dict.fromkeys(out))


def frames(lo: int, hi: int, fps: int = FPS) -> list[str]:
    """Ways to say between `lo` and `hi` frames at `fps`: "3 frames" ("1 frame"), and the same span in seconds and ms
    (rounded to hundredths of a second: 2 to 6 frames at 60 fps is 0.03 to 0.1 s, 30 to 100 ms)."""
    return list(dict.fromkeys([f"{f} frame" + ("s" if f != 1 else "") for f in range(lo, hi + 1)] +
                              seconds(round(lo / fps, 2), round(hi / fps, 2), step=0.01, fps=fps)))


_INT_LED = re.compile(r"(\d{1,2})(?![\d.,])(.*)", re.S)
_OTHER_UNIT = re.compile(r"\s*(?:ms|millisecond|milliseconds|frame|frames)\b")


def number_traps(expect: list[str], ok) -> list[str]:
    """`reject` phrases that stop a probe's whole-number answers from matching a wrong decimal.

    Answers are compared word by word and "0.2" splits into "0" and "2" (see evaluate.normalize), so an expected "2x"
    also finds "1.2x" and "0.2 times", and "1 s" finds "0.1 s". For each expected phrase that starts with a whole
    number N below 100 ("2x", "3 flashes", "1 s", "60"), this lists "0.N…" and "1.N…", with the same words after the
    number, when `ok(value)` says that value is wrong. `ok` gets the number as written (seconds for "1 s"), except
    that "%" and "percent" give the fraction (8% gives 0.08).

    Only those two: a trap is matched word by word as well, so "5.2x" would also reject the right answer "1.5-2x"
    ("1 5 2x"), and "N.d" would reject the span "N-d". "1.N" does also catch the span "1-N" ("1-3x" reads as
    "1.3x"), which is accepted because such a span reaches below the right range. Phrases in ms or frames (nobody
    answers "0.5 frames") and spans or ratios ("3-5", "1 in 12") get no traps. A trap that an expected phrase itself
    would match is left out, so every expected answer still passes."""
    from .evaluate import match
    out: list[str] = []
    for x in expect:
        m = _INT_LED.fullmatch(str(x).strip())
        if not m or _OTHER_UNIT.match(m.group(2)) or re.search(r"\d", m.group(2)):
            continue        # ms and frames, and spans or ratios such as "3-5", "1 in 12", "2 to 3 times"
        n, rest = m.group(1), m.group(2)
        scale = 0.01 if re.match(r"\s*(?:%|percent\b|per cent\b)", rest) else 1.0
        for v_text in (f"0.{n}", f"1.{n}"):
            if not ok(float(v_text) * scale):
                out.append(v_text + rest)
    return [t for t in dict.fromkeys(out) if not any(match(x, [t]) for x in expect)]


def in_range(lo: float, hi: float, slack: float = 0.1):
    """`ok` for number_traps: a value counts as right between lo and hi, widened by `slack` (10%) at each end, so a
    trap never rejects an answer that is only a rounding away from the range."""
    return lambda v: lo * (1 - slack) - 1e-9 <= v <= hi * (1 + slack) + 1e-9


def _secs(lo: float, hi: float, step: float = 0.01) -> tuple[list[str], list[str]]:
    """(expect, reject) for a time probe: seconds(lo, hi, step) and its number_traps."""
    xs = seconds(lo, hi, step=step)
    return xs, number_traps(xs, in_range(lo, hi))


def _nums(expect: list[str], lo: float, hi: float) -> tuple[list[str], list[str]]:
    """(expect, reject) for a probe whose answer is a plain number, ratio or count between lo and hi."""
    return list(expect), number_traps(expect, in_range(lo, hi))


# ====================================================================================== the catalog


def _e(id, topic, subject, statement, godot, *, confidence, check, snippet=None, base=None, context=None,
       verified_by=None, probes=(), aliases=(), qualitative=False) -> dict:
    return {"id": id, "topic": topic, "subject": subject, "aliases": list(aliases), "statement": statement,
            "godot": godot, "snippet": snippet, "base": base, "context": context, "confidence": confidence,
            "verified_by": verified_by, "check": check, "probes": [_probe(p) for p in probes],
            "qualitative": qualitative}


def _probe(p: tuple) -> dict:
    """A catalog probe from (family, question, expect) or (family, question, (expect, reject)) or (family, question,
    expect, reject): `reject` lists answers that are wrong even though they contain an expected phrase."""
    if len(p) == 4:
        family, question, expect, reject = p
    else:
        family, question, expect = p
        reject = ()
        if isinstance(expect, tuple) and len(expect) == 2 and all(isinstance(x, list) for x in expect):
            expect, reject = expect
    return {"family": family, "question": question, "expect": list(expect), "reject": list(reject)}


_DELTA = "var delta := 1.0 / 60.0\n"     # snippets that use delta assume this (in a game it is the process argument)

CATALOG: tuple[dict, ...] = (
    # ------------------------------------------------------------------------------------------------ character
    _e("time_to_top_speed", "character", "Time to top speed",
       "A responsive action or platformer character reaches full speed in roughly 0.05-0.25 s (3-15 frames at 60 "
       "fps), because players read a longer ramp as lag and an instant start as stiff and twitchy.",
       "Accelerate with `move_toward` scaled by delta and pick ACCELERATION = MAX_SPEED / time_to_top_speed.",
       snippet="velocity.x = move_toward(velocity.x, input_x * MAX_SPEED, ACCELERATION * delta)",
       base="CharacterBody2D",
       context="const MAX_SPEED := 300.0\nconst ACCELERATION := 1500.0\nvar input_x := 0.0\n" + _DELTA,
       confidence="rule-of-thumb", aliases=["acceleration", "ramp-up"],
       check="From standing, how long does the character take to reach full speed? (aim for about 0.05-0.25 s)",
       probes=[("direct", "Roughly how long should a responsive platformer character take to reach top running speed "
                          "from a standstill?", _secs(0.05, 0.25))]),
    _e("stop_faster_than_start", "character", "Deceleration",
       "Let the character stop faster than it starts (deceleration about 1.5-3x the acceleration, stopping in "
       "0.03-0.15 s), because a long slide after the key is released makes small platforms feel like ice.",
       "Use a separate FRICTION constant when there is no input and move the speed toward zero with it.",
       snippet="velocity.x = move_toward(velocity.x, 0.0, FRICTION * delta)",
       base="CharacterBody2D", context="const FRICTION := 3000.0\n" + _DELTA,
       confidence="rule-of-thumb", aliases=["friction", "stopping"],
       check="When the movement key is released, does the character stop within about 0.15 s without sliding?",
       probes=[("direct", "How should a responsive platformer character's deceleration compare with its "
                          "acceleration?",
                ["stronger", "greater", "larger", "faster", "quicker", "1.5x", "2x", "3x", "1.5-3x", "2-3x",
                 "1.5 to 3 times", "twice the acceleration", "twice as strong", "twice as high",
                 "double the acceleration"],
                # an answer that gets the comparison backwards, or a wrong decimal such as 1.2x
                ["lower than", "weaker than", "slower than", "smaller than", "less than the acceleration",
                 "half the acceleration", "half as strong", "twice as long", "2x as long", "2x longer"]
                + number_traps(["2x", "3x"], in_range(1.5, 3.0)))]),
    _e("turn_around", "character", "Turning around",
       "When the input points against the current velocity, use a stronger turn-around deceleration (about 2-4x the "
       "normal acceleration, or an instant flip), so reversing direction feels snappy instead of skidding.",
       "Pick the rate by comparing the input with the velocity before calling `move_toward`.",
       snippet="var rate := TURN_ACCELERATION if input_x * velocity.x < 0.0 else ACCELERATION",
       base="CharacterBody2D",
       context="const ACCELERATION := 1500.0\nconst TURN_ACCELERATION := 4500.0\nvar input_x := 0.0\n",
       confidence="rule-of-thumb", aliases=["skid", "reversal"],
       check="Does pressing the opposite direction reverse the character quickly (well under 0.2 s)?"),
    _e("air_control", "character", "Air control",
       "Give the character less horizontal acceleration in the air than on the ground (commonly 50-80% of it), so "
       "jumps keep their arc and commitment but can still be corrected mid-air.",
       "Choose the acceleration from `is_on_floor()` each physics frame.",
       snippet="var accel := ACCELERATION if is_on_floor() else ACCELERATION * AIR_CONTROL",
       base="CharacterBody2D", context="const ACCELERATION := 1500.0\nconst AIR_CONTROL := 0.65\n",
       confidence="rule-of-thumb", aliases=["aerial control", "air steering"],
       check="Can the player steer in mid-air, but less sharply than on the ground?",
       probes=[("direct", "As a share of ground acceleration, how much horizontal acceleration do platformers commonly "
                          "allow while airborne?", ["50%", "60%", "65%", "70%", "75%", "80%", "half", "0.5", "0.6",
                                                    "0.65", "0.7", "0.75", "0.8", "two thirds", "two-thirds"])]),
    _e("coyote_time", "character", "Coyote time",
       "Coyote time lets the player still jump for about 0.08-0.15 s (5-9 frames at 60 fps; 0.1 s is typical) after "
       "running off a ledge, because players press jump from what they see, a few frames after the edge has passed.",
       "Keep a timer that refills to COYOTE_TIME while `is_on_floor()` and counts down by delta in the air, and allow "
       "the jump while it is above zero.",
       snippet="if is_on_floor(): coyote_left = COYOTE_TIME\nelse: coyote_left -= delta",
       base="CharacterBody2D", context="const COYOTE_TIME := 0.1\nvar coyote_left := 0.0\n" + _DELTA,
       confidence="convention", verified_by="coyote_time_2d", aliases=["coyote jump", "ledge grace", "late jump"],
       check="Can the player still jump for about 0.1 s after running off a ledge?",
       probes=[("direct", "About how long is a typical coyote-time window in a platformer?", _secs(0.08, 0.15)),
               ("reverse", "What do platformer designers call the short grace period that still allows a jump just "
                           "after the character has run off a ledge?", ["coyote time", "coyote jump", "coyote"])]),
    _e("coyote_consumed", "character", "Coyote time is one jump",
       "Close the coyote window the moment the player jumps (set the timer to 0), otherwise a second press inside the "
       "same 0.1 s gives a free double jump.",
       "Zero the timer in the same branch that sets the jump velocity.",
       snippet='if Input.is_action_just_pressed("jump") and coyote_left > 0.0:\n\tvelocity.y = JUMP_VELOCITY\n'
               '\tcoyote_left = 0.0',
       base="CharacterBody2D", context="const JUMP_VELOCITY := -400.0\nvar coyote_left := 0.0\n",
       confidence="measured", verified_by="coyote_time_2d", aliases=["double jump bug"],
       check="Is the coyote window closed when the player jumps, so two quick presses never give a double jump?",
       probes=[("direct", "What bug appears if a platformer's coyote-time window is not closed when the player jumps?",
                ["double jump", "double-jump", "jump twice", "second jump", "extra jump", "jump again"])]),
    _e("jump_buffer", "character", "Jump buffering",
       "Jump buffering remembers a jump press for about 0.1 s (0.08-0.15 s) and jumps on landing, because players "
       "often press a few frames before touching the ground and a dropped press feels like the game ignored them.",
       'Set a buffer timer on `Input.is_action_just_pressed("jump")`, count it down by delta, and jump when '
       "`is_on_floor()` while it is above zero.",
       snippet='if Input.is_action_just_pressed("jump"): buffer_left = JUMP_BUFFER\nbuffer_left -= delta\n'
               "if is_on_floor() and buffer_left > 0.0: velocity.y = JUMP_VELOCITY",
       base="CharacterBody2D",
       context="const JUMP_BUFFER := 0.1\nconst JUMP_VELOCITY := -400.0\nvar buffer_left := 0.0\n" + _DELTA,
       confidence="convention", verified_by="jump_buffer_2d", aliases=["input buffer", "early jump", "pre-landing jump"],
       check="Does a jump pressed up to about 0.1 s before landing still happen on landing?",
       probes=[("direct", "For about how long should a platformer remember a jump pressed just before the character "
                          "lands?", _secs(0.08, 0.15)),
               ("reverse", "What is the platformer technique called where a jump pressed a few frames before landing "
                           "is remembered and performed on touchdown?", ["buffer", "buffering", "buffered"])]),
    _e("jump_buffer_fresh_press", "character", "A buffered jump needs a fresh press",
       "Fill the jump buffer only from a new press and let it expire after its 0.1 s or so, so holding the button "
       "doesn't bunny-hop on every landing and a press from long before the landing doesn't fire a jump the player "
       "no longer wants.",
       "Fill it on `Input.is_action_just_pressed` (not `Input.is_action_pressed`) and clear it when the jump happens "
       "or the time runs out.",
       confidence="measured", verified_by="jump_buffer_2d", aliases=["bunny hop", "auto jump"],
       check="Does holding jump down stop at one jump, and is a press older than the buffer forgotten?"),
    _e("variable_jump", "character", "Variable jump height",
       "Releasing jump while still rising should cut the upward speed (halving it is common), so a quick tap gives a "
       "clearly lower hop than a held jump (under 70% of its height) and players pick the jump size by feel.",
       "Halve the upward velocity on release while it is still negative (rising in 2D).",
       snippet='if Input.is_action_just_released("jump") and velocity.y < 0.0:\n\tvelocity.y *= 0.5',
       base="CharacterBody2D", confidence="convention", verified_by="variable_jump_2d",
       aliases=["short hop", "jump cut", "jump release"],
       check="Does a quick tap of jump give a clearly lower jump than holding it?",
       probes=[("reverse", "In a platformer, what is it called when releasing the jump button early makes the jump "
                           "lower?", ["variable jump", "variable-height jump", "variable height", "jump cut",
                                      "jump cutting", "short hop"])]),
    _e("fall_faster", "character", "Faster fall",
       "Use about 1.5-3x gravity while falling, so the jump's arc is quick at the end instead of floaty, because "
       "players feel the descent more than the rise and a slow fall wastes their time.",
       "Scale gravity by a FALL_MULTIPLIER when the vertical velocity points down (+y in 2D) before adding it.",
       snippet="var g_scale := FALL_MULTIPLIER if velocity.y > 0.0 else 1.0\nvelocity += get_gravity() * g_scale * delta",
       base="CharacterBody2D", context="const FALL_MULTIPLIER := 2.0\n" + _DELTA,
       confidence="convention", verified_by="variable_jump_2d", aliases=["fall multiplier", "asymmetric gravity",
                                                                         "heavier fall"],
       check="Does the character fall noticeably faster than it rises (1.5-3x gravity on the way down)?",
       probes=[("direct", "When a platformer character is falling, how many times the normal gravity is commonly "
                          "applied to make jumps feel less floaty?",
                _nums(["1.5", "2.5", "1.5x", "2x", "2.5x", "3x", "1.5 times", "2 times", "2.5 times", "3 times",
                       "2-3x", "1.5-3x", "2 to 3 times", "1.5 to 3 times", "twice", "double", "two times",
                       "three times", "two to three times"], 1.5, 3.0))]),
    _e("jump_from_design", "character", "Jump from height and time",
       "Derive gravity and jump speed from the jump height h and the time to the apex t that you want (gravity = 2h/t², "
       "launch speed = 2h/t; t is often 0.3-0.5 s), so designers tune height and hang time directly instead of "
       "guessing two coupled numbers.",
       "Compute both once from two design constants; the launch speed is negative because up is -y in 2D.",
       snippet="var jump_gravity := 2.0 * JUMP_HEIGHT / (TIME_TO_APEX * TIME_TO_APEX)\n"
               "var jump_velocity := -2.0 * JUMP_HEIGHT / TIME_TO_APEX",
       base="CharacterBody2D", context="const JUMP_HEIGHT := 96.0\nconst TIME_TO_APEX := 0.4\n",
       confidence="measured", aliases=["jump arc", "apex time"],
       check="Are gravity and jump speed computed from a jump height and a time to apex rather than tuned blindly?",
       probes=[("direct", "If a platformer jump must rise h units in t seconds to reach its apex, what gravity does "
                          "that require?",
                ["2h/t^2", "2h/t²", "2 * h / t^2", "2*h/t^2", "2h / t^2", "2 h / t^2", "2h/(t^2)", "2h/(t*t)",
                 "2 * h / (t * t)", "2*h/(t*t)", "2h/t2", "2 * h / t²", "(2 * h) / t^2", "(2h)/t^2", "2*h/t**2",
                 "2 * h / t**2", "2h/t**2", "2 * h / pow(t, 2)"])]),
    _e("apex_hang", "character", "Apex hang",
       "Briefly lower gravity near the top of a held jump (about 0.5x while the vertical speed is within roughly 10-20% "
       "of the launch speed), so the apex hangs for a moment and the player has time to aim the landing.",
       "Scale gravity down while jump is held and the absolute vertical speed is under an APEX_BAND threshold.",
       snippet='var apex_scale := 0.5 if absf(velocity.y) < APEX_BAND and Input.is_action_pressed("jump") else 1.0',
       base="CharacterBody2D", context="const APEX_BAND := 60.0\n",
       confidence="rule-of-thumb", aliases=["hang time", "float at apex"],
       check="Does the jump linger slightly at its peak while jump is held?",
       probes=[("reverse", "What do platformer designers call briefly reducing gravity at the top of a jump?",
                ["apex hang", "hang time", "apex modifier", "apex float", "jump hang", "floaty apex"])]),
    _e("terminal_velocity", "character", "Terminal velocity",
       "Cap the fall speed (often around 1-2x the jump's launch speed), so long falls stay readable and controllable "
       "and the character can't tunnel through thin floors at high speed.",
       "Clamp the vertical speed after adding gravity (+y is down in 2D).",
       snippet="velocity.y = minf(velocity.y, MAX_FALL_SPEED)",
       base="CharacterBody2D", context="const MAX_FALL_SPEED := 700.0\n",
       confidence="rule-of-thumb", aliases=["max fall speed", "fall cap"],
       check="Is the fall speed capped, so long falls stay controllable?",
       probes=[("reverse", "What is the cap on how fast a falling game character can move usually called?",
                ["terminal velocity", "max fall speed", "maximum fall speed", "fall speed cap", "terminal speed"])]),
    _e("corner_correction", "character", "Corner correction",
       "When a rising jump clips a ceiling corner by only a few pixels (about 2-8 px, or 10-25% of the character's "
       "width), nudge the character sideways and keep the jump, because a head-bonk on an edge the player barely "
       "touched feels unfair.",
       "Probe the upward move with `test_move` and, if it hits, try it again shifted a few pixels sideways and move "
       "there when that one is free.",
       snippet="var up_move := Vector2(0, velocity.y * delta)\n"
               "if velocity.y < 0.0 and test_move(global_transform, up_move) and not test_move(global_transform"
               ".translated(Vector2(NUDGE, 0)), up_move):\n\tposition.x += NUDGE",
       base="CharacterBody2D", context="const NUDGE := 4.0\n" + _DELTA,
       confidence="rule-of-thumb", aliases=["ceiling nudge", "head bonk forgiveness"],
       check="Does a jump that grazes a ceiling corner by a few pixels slide past it instead of stopping dead?",
       probes=[("reverse", "What is the platformer assist called that nudges a jumping character sideways when its head "
                           "just clips the edge of a ceiling?", ["corner correction", "corner correcting",
                                                                 "ceiling nudge", "corner nudge", "corner forgiveness",
                                                                 "corner slide", "edge correction"])]),
    _e("ledge_forgiveness", "character", "Ledge forgiveness",
       "When the character's feet arrive just below a platform's lip (within about 4-8 px, roughly a step's height), "
       "lift it onto the ledge instead of letting it slide down the wall, because missing by a sliver feels like the "
       "game cheated.",
       "When moving into a wall while falling, `test_move` the body raised by STEP_HEIGHT and, if that move is free, "
       "shift `position.y` up by it.",
       confidence="rule-of-thumb", aliases=["ledge assist", "step up", "ledge snap"],
       check="Does landing a hair below a ledge's lip put the character on top instead of sliding down?"),
    _e("instant_response", "character", "Instant response",
       "Core actions should respond on the frame of the press or the next one (input-to-screen latency under about "
       "100 ms feels immediate; each extra frame is felt in precise games), so jumps and dodges start without a "
       "wind-up.",
       "Read the press in `_physics_process` and set the velocity before `move_and_slide()` in that same call; the "
       "animation follows the movement, not the other way round.",
       snippet='if Input.is_action_just_pressed("jump") and is_on_floor():\n\tvelocity.y = JUMP_VELOCITY\n'
               "move_and_slide()",
       base="CharacterBody2D", context="const JUMP_VELOCITY := -400.0\n",
       confidence="convention", aliases=["input latency", "responsiveness"],
       check="Does the character leave the ground on the same physics frame the jump is pressed?",
       probes=[("direct", "Below roughly what input-to-screen latency does a game's response feel immediate?",
                ["100 ms", "100ms", "100 milliseconds", "0.1 s", "0.1 seconds", "a tenth of a second", "50 ms",
                 "50ms", "80 ms", "70 ms"])]),
    _e("camera_relative_movement", "character", "Camera-relative movement",
       "In a third-person or isometric 3D game, WASD must move relative to the camera (forward is where the camera "
       "looks, flattened onto the ground), because players steer by what they see and body- or world-relative "
       "movement turns inverted as soon as the camera rotates 90-180°.",
       "Rotate the input vector by the camera pivot's yaw only.",
       snippet="var dir := Basis(Vector3.UP, pivot.global_rotation.y) * Vector3(input.x, 0, input.y)",
       base="CharacterBody3D", context="var pivot: Node3D\nvar input := Vector2.ZERO\n",
       confidence="measured", verified_by="move3d_camera_relative", aliases=["camera-relative controls", "WASD direction"],
       check="With the camera turned 90° or 180°, does W still move toward where the camera looks?",
       probes=[("direct", "In a third-person game, the WASD input direction should be rotated by which part of the "
                          "camera's rotation?", ["yaw", "y rotation", "rotation.y", "y axis", "y-axis",
                                                 "horizontal rotation", "heading"])]),
    _e("diagonal_speed", "character", "Diagonal speed",
       "Normalise or clamp the movement input so diagonals aren't about 41% faster (√2 ≈ 1.41) than straight lines, "
       "which players notice and exploit.",
       '`Input.get_vector("move_left", "move_right", "move_up", "move_down")` already limits the length to 1 and '
       "applies a round deadzone.",
       snippet='velocity = Input.get_vector("move_left", "move_right", "move_up", "move_down") * SPEED',
       base="CharacterBody2D", context="const SPEED := 200.0\n",
       confidence="measured", verified_by="move2d_topdown", aliases=["diagonal movement", "input normalisation"],
       check="Is diagonal movement the same speed as straight movement?",
       probes=[("direct", "Without normalising the input vector, how much faster does a character move diagonally than "
                          "straight?", ["41%", "41 percent", "1.41", "1.414", "√2", "sqrt(2)", "square root of 2",
                                        "square root of two", "about 40%", "40%", "1.4 times", "1.4x", "1.41x",
                                        "1.41 times", "1.414x"])]),
    _e("face_movement", "character", "Facing the movement",
       "Turn the character's visible model to face the direction it moves, finishing the turn within about 0.5 s, and "
       "keep that facing when it stops, so the player always reads where the character is heading.",
       "Rotate the Model child, not the body, to the yaw `atan2(-dir.x, -dir.z)` (a model's front is -Z in Godot), "
       "and only while there is movement input, so it keeps its facing at rest.",
       snippet="if dir.length_squared() > 0.01:\n\tmodel.rotation.y = atan2(-dir.x, -dir.z)",
       base="CharacterBody3D", context="var model: Node3D\nvar dir := Vector3.FORWARD\n",
       confidence="convention", verified_by="face_movement_3d", aliases=["character rotation", "turn to face"],
       check="Does the model face where it walks, with the camera turned too, and keep facing that way after stopping?"),
    _e("turn_smoothing", "character", "Smooth turning",
       "Ease the model's turn over roughly 0.1-0.2 s instead of snapping, with a frame-rate-independent weight "
       "(1 - exp(-k * delta), k about 15-30 per second), because a snap reads as a glitch and a fixed weight per frame "
       "turns twice as fast at 120 fps as at 60 fps.",
       "Use `lerp_angle`, which takes the short way round, with the weight `1.0 - exp(-TURN_SPEED * delta)`.",
       snippet="model.rotation.y = lerp_angle(model.rotation.y, atan2(-dir.x, -dir.z), 1.0 - exp(-TURN_SPEED * delta))",
       base="CharacterBody3D",
       context="const TURN_SPEED := 20.0\nvar model: Node3D\nvar dir := Vector3.FORWARD\n" + _DELTA,
       confidence="rule-of-thumb", aliases=["turn speed", "rotation smoothing"],
       check="Does the character turn quickly but smoothly (about 0.1-0.2 s), the same at every frame rate?"),

    # ------------------------------------------------------------------------------------------------ camera
    _e("smoothing_exp", "camera", "Frame-rate-independent smoothing",
       "Smooth a follow camera with the weight 1 - exp(-k * delta) (k about 4-10 per second), because a fixed lerp "
       "weight per frame such as 0.1 follows twice as fast at 120 fps as at 60 fps.",
       "Lerp toward the goal with that weight each frame; Camera2D's own `position_smoothing_speed` uses speed × "
       "delta, close to it at normal speeds but not exact, and Camera3D has no smoothing of its own.",
       snippet="global_position = global_position.lerp(goal, 1.0 - exp(-SMOOTH_SPEED * delta))",
       base="Camera3D", context="const SMOOTH_SPEED := 6.0\nvar goal := Vector3.ZERO\n" + _DELTA,
       confidence="measured", verified_by="camera_follow_smooth", aliases=["camera lerp", "exponential smoothing",
                                                                           "damping"],
       check="Is camera smoothing written with 1 - exp(-k * delta) (or another delta-correct form), not a fixed lerp "
             "weight?",
       probes=[("direct", "What lerp weight makes camera smoothing independent of the frame rate, given a rate k and "
                          "the frame time delta?",
                # only the "1 - exp(...)" forms: exp(-k * delta) alone is the weight of what is left, the wrong one.
                # (It can't go in reject: the right form contains it, so the right answer would be rejected too.)
                ["1 - exp(-k * delta)", "1 - exp(-k*delta)", "1 - exp(-delta * k)", "1 - exp(-delta*k)",
                 "1 - e^(-k * delta)", "1 - e^(-k*delta)", "1 - exp(-k * dt)", "1 - exp(-k*dt)",
                 "1.0 - exp(-k * delta)", "1.0 - exp(-k*delta)", "1.0 - exp(-delta * k)"])]),
    _e("camera_deadzone", "camera", "Camera deadzone",
       "Give a follow camera a deadzone (a central box, often 10-30% of the screen, where the player moves without "
       "the camera moving), so small corrections and idle animation don't jiggle the whole view.",
       "Camera2D has one built in: enable `drag_horizontal_enabled` and `drag_vertical_enabled` and set the margins "
       "(0 is the centre, 1 the screen edge).",
       snippet="drag_horizontal_enabled = true\ndrag_left_margin = 0.2\ndrag_right_margin = 0.2",
       base="Camera2D", confidence="convention", aliases=["drag margins", "camera window"],
       check="Can the player make small moves without the camera moving?",
       probes=[("direct", "Which Camera2D settings give a Godot 4 camera a central box where the player moves without "
                          "the camera following?", ["drag_horizontal_enabled", "drag_vertical_enabled",
                                                    "drag_left_margin", "drag_right_margin", "drag margin",
                                                    "drag margins", "drag_top_margin"])]),
    _e("look_ahead", "camera", "Look-ahead",
       "Lead the camera in the direction of movement (about 10-25% of the screen width), easing it over roughly "
       "0.3-1 s when the direction changes, so the player sees more of what's coming than of what's behind.",
       "Ease Camera2D's `offset.x` toward facing × LOOK_AHEAD with an exp-based weight.",
       snippet="offset.x = lerpf(offset.x, facing * LOOK_AHEAD, 1.0 - exp(-LOOK_SPEED * delta))",
       base="Camera2D", context="const LOOK_AHEAD := 160.0\nconst LOOK_SPEED := 3.0\nvar facing := 1.0\n" + _DELTA,
       confidence="rule-of-thumb", aliases=["camera lead", "forward offset"],
       check="Does the camera show more space in front of the player than behind when moving fast?",
       probes=[("reverse", "What is it called when a follow camera shifts ahead of the player in the direction they are "
                           "moving?", ["look-ahead", "lookahead", "look ahead", "camera lead", "leading", "lead room",
                                       "forward offset", "look-ahead offset"])]),
    _e("vertical_lag", "camera", "Vertical camera lag in platformers",
       "In a side-view platformer, follow closely horizontally but move the camera vertically only when the player "
       "lands on a new height or leaves a tall band (vertical drag margins of about 0.3-0.5), so every jump doesn't "
       "bob the whole screen.",
       "Update the camera's target height only while `is_on_floor()`, or use Camera2D's `drag_vertical_enabled` with "
       "large top and bottom margins.",
       snippet="if is_on_floor(): camera_target_y = global_position.y",
       base="CharacterBody2D", context="var camera_target_y := 0.0\n",
       confidence="rule-of-thumb", aliases=["platform snapping", "vertical deadzone"],
       check="Does the screen stay still vertically during an ordinary jump?"),
    _e("camera_no_clip", "camera", "The camera never clips through walls",
       "A third-person camera must never end up inside or behind level geometry: pull it in toward the player at once "
       "when something blocks the view and ease it back out over about 0.2-1 s when clear, because a wall filling the "
       "screen hides exactly what the player needs to see.",
       "Put the Camera3D under a `SpringArm3D` (`spring_length` = the full distance) and keep the player's own shapes "
       "out of its cast with `add_excluded_object(get_rid())` or its `collision_mask`.",
       snippet="spring_arm.spring_length = 4.0\nspring_arm.add_excluded_object(get_rid())",
       base="CharacterBody3D", context="var spring_arm: SpringArm3D\n",
       confidence="convention", verified_by="springarm_no_clip", aliases=["camera collision", "spring arm"],
       check="Backed against a wall or looking up from the floor, does the camera stay in front of the geometry?",
       probes=[("direct", "Which Godot 4 node keeps a third-person camera out of walls by shortening its distance when "
                          "something is in the way?", ["SpringArm3D", "spring arm", "SpringArm"])]),
    _e("camera_limits", "camera", "Camera limits",
       "Clamp a 2D camera to the level's bounds, so it never shows the empty space outside the level, which breaks "
       "the illusion and gives away where the level ends.",
       "Set Camera2D's `limit_left`, `limit_top`, `limit_right` and `limit_bottom` from the TileMapLayer's "
       "`get_used_rect()` times the tile size (the rect is in cells, the limits in pixels).",
       snippet="var used := ground.get_used_rect()\nvar cell := ground.tile_set.tile_size\n"
               "limit_left = used.position.x * cell.x",
       base="Camera2D", context="var ground: TileMapLayer\n",
       confidence="measured", verified_by="camera2d_limits", aliases=["level bounds", "camera clamp"], qualitative=True,
       check="At every edge of the level, does the camera stop before showing anything outside it?",
       probes=[("direct", "Which Camera2D properties stop a Godot 4 camera from showing the area outside a level?",
                ["limit_left", "limit_right", "limit_top", "limit_bottom", "limits"])]),
    _e("field_of_view", "camera", "Field of view",
       "Third-person games commonly use about 60-75° of vertical field of view and first-person PC games about 70-80° "
       "vertical (about 102-112° horizontal at 16:9) with a slider, because a narrow view close to the camera makes "
       "some players motion-sick and a very wide one stretches the edges.",
       "Camera3D's `fov` is vertical by default (`keep_aspect` is `Camera3D.KEEP_HEIGHT`); Godot's default of 75 is "
       "about 107° horizontal at 16:9.",
       snippet="fov = 75.0\nkeep_aspect = Camera3D.KEEP_HEIGHT",
       base="Camera3D", confidence="rule-of-thumb", aliases=["FOV"],
       check="Is the field of view suited to the camera distance, and can players change it in first person?",
       probes=[("direct", "In Godot 4, along which screen direction is Camera3D's fov measured by default?",
                ["vertical", "vertically", "KEEP_HEIGHT", "height"])]),
    _e("shake_trauma", "camera", "Trauma-based screen shake",
       "Drive screen shake from a trauma value (0 to 1) that hits add to and that decays over time, with shake "
       "strength = trauma² (or trauma³), so small hits barely shake, big ones shake hard, and every shake fades out "
       "smoothly.",
       "Decay trauma by delta each frame and set Camera2D's `offset` from trauma squared times a random or noise value.",
       snippet="trauma = maxf(trauma - DECAY * delta, 0.0)\n"
               "offset = MAX_OFFSET * trauma * trauma * Vector2(randf_range(-1.0, 1.0), randf_range(-1.0, 1.0))",
       base="Camera2D", context="const DECAY := 0.8\nconst MAX_OFFSET := Vector2(32, 24)\nvar trauma := 0.0\n" + _DELTA,
       confidence="convention", verified_by="screen_shake", aliases=["screen shake", "camera shake", "trauma"],
       check="Is screen shake driven by a decaying trauma value with strength trauma squared?",
       probes=[("direct", "In trauma-based screen shake, the shake strength is usually which function of the trauma "
                          "value?", ["squared", "square", "trauma^2", "trauma²", "trauma * trauma", "trauma*trauma",
                                     "cubed", "trauma^3", "quadratic", "trauma ** 2", "pow(trauma, 2)"],
                ["square root", "sqrt"])]),
    _e("shake_decay_per_second", "camera", "Shake decays per second",
       "Decay screen shake per second, not per frame (for example trauma -= 0.8 * delta, so a full shake lasts 1.25 s "
       "and a light hit about 0.1-0.4 s), otherwise a shake lasts half as long at 120 fps as at 60 fps.",
       "Subtract DECAY * delta from trauma in `_process(delta)` and clamp it at 0.",
       confidence="measured", verified_by="screen_shake", aliases=["shake duration"],
       check="Does a shake last the same time at 30, 60 and 144 fps?"),
    _e("shake_offset_only", "camera", "Shake the offset, not the position",
       "Shake the camera's offset (or a child pivot) and set it fresh every frame instead of adding to it, so the "
       "follow logic keeps owning the position and the view returns exactly to rest when the shake ends.",
       "Camera2D: write `offset` every frame; 3D: shake a child node of the camera rig, never the node the follow "
       "code moves.",
       confidence="measured", verified_by="screen_shake", qualitative=True, aliases=["shake drift"],
       check="After a shake, is the camera exactly back where the follow logic puts it (offset zero)?",
       probes=[("direct", "Which Camera2D property should screen shake change so the camera's follow position is left "
                          "alone?", ["offset"])]),
    _e("shake_noise_rotation", "camera", "Smooth, rotational shake",
       "Prefer smooth noise sampled along time (about 10-30 Hz) over a fresh random value every frame, and in 3D "
       "prefer a small rotational shake (1-3°) over moving the camera, because per-frame jitter looks like a glitch at "
       "high refresh rates and moving a 3D camera can push it into walls.",
       "Sample a `FastNoiseLite` with `get_noise_1d(time * SHAKE_FREQ)` for each axis and apply it to a child pivot's "
       "rotation.",
       snippet="rotation.z = deg_to_rad(2.0) * strength * noise.get_noise_1d(time * SHAKE_FREQ)",
       base="Node3D",
       context="const SHAKE_FREQ := 20.0\nvar noise := FastNoiseLite.new()\nvar time := 0.0\nvar strength := 0.0\n",
       confidence="rule-of-thumb", aliases=["noise shake", "perlin shake"],
       check="Does the shake look smooth rather than like random per-frame jitter, and is 3D shake mostly rotation?"),
    _e("no_ui_shake", "camera", "Never shake the UI",
       "Keep the HUD and menus still while the world shakes or zooms, so health, ammo and text stay readable exactly "
       "when the action gets intense.",
       "Put the HUD under a `CanvasLayer`; a Camera2D's offset, zoom and shake only move the world canvas.",
       snippet="var hud := CanvasLayer.new()\nhud.layer = 1\nadd_child(hud)",
       base="Node", confidence="convention", qualitative=True, aliases=["HUD shake"],
       check="Does the HUD stay perfectly still during screen shake and camera zoom?",
       probes=[("direct", "Which Godot node should hold the HUD so that a Camera2D's shake and zoom don't move it?",
                ["CanvasLayer", "canvas layer"])]),
    _e("see_ahead", "camera", "Room to react",
       "Frame the view so hazards appear at least about 0.5-1 s of travel before the player reaches them at top "
       "speed, otherwise reacting turns into memorising the level.",
       "Choose Camera2D's `zoom` (or the 3D camera distance) so half the visible width is at least MAX_SPEED × the "
       "reaction time in the direction of travel.",
       confidence="rule-of-thumb", aliases=["framing", "zoom level"],
       check="At top speed, does each hazard come into view at least half a second before the player reaches it?"),
    _e("pitch_clamp", "camera", "Pitch clamp and no roll",
       "Clamp a first-person camera's pitch to about ±89°, and turn yaw and pitch on separate nodes, so the view can "
       "never flip over the top or roll the horizon.",
       "Yaw the body or pivot with `rotate_y` and pitch a child head, clamping its `rotation.x` between "
       "`deg_to_rad(-89.0)` and `deg_to_rad(89.0)`.",
       snippet="head.rotation.x = clampf(head.rotation.x - event.relative.y * SENS, deg_to_rad(-89.0), deg_to_rad(89.0))",
       base="CharacterBody3D",
       context="const SENS := 0.002\nvar head: Node3D\nvar event := InputEventMouseMotion.new()\n",
       confidence="measured", verified_by="mouselook_clamp", aliases=["mouse look", "pitch limit"],
       check="However far the mouse moves up or down, does the view stop short of straight up and down without rolling?",
       probes=[("direct", "To about what angle should a first-person camera's pitch be clamped so the view can't flip "
                          "over?", _nums(["89", "89°", "89 degrees", "88", "85", "90", "80"], 80, 90))]),
    _e("third_person_pitch", "camera", "Third-person pitch range",
       "Clamp a third-person orbit camera's pitch tighter than first person, around ±70-80°, so it never swings over "
       "the character's head or under the floor, where the controls flip and the camera ends up inside the ground.",
       "Clamp the camera pivot's `rotation.x` between `deg_to_rad(-75.0)` and `deg_to_rad(75.0)` (or narrower looking "
       "up from below).",
       confidence="rule-of-thumb", aliases=["orbit camera limits"],
       check="Does the third-person camera stop well before looking straight down or straight up (about ±75°)?"),

    # ------------------------------------------------------------------------------------------------ controls
    _e("named_actions", "controls", "Named actions",
       "Gameplay code should read named Input Map actions (move_left, jump), never raw keycodes, so every device and "
       "every remapped binding works without changing code.",
       'Define actions in Project Settings > Input Map and read them with `Input.is_action_just_pressed("jump")`.',
       snippet='var jump_pressed := Input.is_action_just_pressed("jump")',
       base="Node", confidence="convention", aliases=["input map", "action mapping"],
       check="Does gameplay code read only named actions, with no raw key or button codes?",
       probes=[("direct", "Where in a Godot 4 project do you define named actions such as jump and move_left, so "
                          "gameplay code never reads raw keys?", ["Input Map", "InputMap"])]),
    _e("remapping", "controls", "Remapping",
       "Let players rebind every action (keyboard, mouse and gamepad) and save the bindings, because fixed layouts "
       "lock out left-handed players, other keyboard layouts and players with disabilities.",
       "Replace an action's events with `InputMap.action_erase_events` and `InputMap.action_add_event`, and save the "
       "events in a `ConfigFile` under user://.",
       snippet='InputMap.action_erase_events("jump")\nInputMap.action_add_event("jump", event)',
       base="Node", context="var event: InputEvent = InputEventKey.new()\n",
       confidence="convention", aliases=["rebinding", "key bindings"],
       check="Can every action be rebound, and do the bindings survive a restart?",
       probes=[("direct", "Which InputMap methods replace the events bound to an action when a player rebinds a key in "
                          "Godot 4?", ["action_erase_events", "action_add_event"])]),
    _e("physical_keys", "controls", "Physical keys",
       "Bind WASD-style movement by key position rather than by letter, so the layout lands in the same place on "
       "AZERTY, QWERTZ and Dvorak keyboards.",
       "In the Input Map choose the physical keycode, or in code set `InputEventKey.physical_keycode` instead of "
       "`InputEventKey.keycode`.",
       snippet='var ev := InputEventKey.new()\nev.physical_keycode = KEY_W\nInputMap.action_add_event("move_forward", ev)',
       base="Node", confidence="convention", aliases=["keyboard layout", "AZERTY"],
       check="Do the movement keys sit in the same place on an AZERTY keyboard?",
       probes=[("direct", "Which InputEventKey property should a Godot 4 game set so that WASD movement stays in the "
                          "same place on an AZERTY keyboard?", ["physical_keycode"])]),
    _e("radial_deadzone", "controls", "Radial stick deadzone",
       "Use a radial (circular) deadzone of about 0.1-0.25 on analogue movement sticks and rescale the rest of the "
       "range, because per-axis deadzones snap diagonals onto the axes and make slow movement feel notchy.",
       "`Input.get_vector` applies a circular deadzone and rescales (by default the average of its actions' "
       "deadzones; `InputMap.add_action` gives 0.2), while two `Input.get_axis` calls apply it per axis.",
       snippet='var stick := Input.get_vector("move_left", "move_right", "move_up", "move_down", 0.2)',
       base="Node", confidence="convention", aliases=["deadzone", "analog stick", "axial deadzone"],
       check="Does the stick move smoothly in every direction, including slow diagonals, without drifting at rest?",
       probes=[("direct", "What deadzone does Godot 4's InputMap.add_action() give a new action by default?",
                ["0.2", "0.20", "20%", "20 percent"]),
               ("direct", "Which kind of analogue stick deadzone avoids snapping diagonal input onto the axes?",
                ["radial", "circular", "round", "scaled radial"])]),
    _e("stick_vs_mouse_look", "controls", "Stick look vs mouse look",
       "Multiply analogue-stick look by delta (it is a turn rate, typically 120-300° per second at full tilt) but never "
       "multiply mouse motion by delta (it is already a distance), otherwise mouse sensitivity changes with the frame "
       "rate.",
       "Mouse: `rotate_y(-event.relative.x * MOUSE_SENS)` in `_unhandled_input`; stick: `rotate_y(-look.x * "
       "STICK_SPEED * delta)` in `_physics_process`.",
       snippet="rotate_y(-event.relative.x * MOUSE_SENS)\nrotate_y(-look.x * STICK_SPEED * delta)",
       base="CharacterBody3D",
       context="const MOUSE_SENS := 0.002\nconst STICK_SPEED := 3.0\nvar event := InputEventMouseMotion.new()\n"
               "var look := Vector2.ZERO\n" + _DELTA,
       confidence="measured", aliases=["mouse sensitivity", "look sensitivity"],
       check="Is mouse look applied without delta and stick look with delta?",
       probes=[("direct", "Mouse motion events already give the distance moved since the last event. Which kind of "
                          "look input should be scaled by the frame time instead?",
                ["stick", "joystick", "analog", "analogue", "gamepad", "controller", "thumbstick"])]),
    _e("action_buffer", "controls", "Buffering actions",
       "Buffer action presses that arrive slightly early (about 0.1-0.2 s before the current move can be cancelled) "
       "and perform them as soon as allowed, so attack chains and dodges feel responsive instead of eating inputs.",
       "Store the press with a time left (counted down by delta) and let the state machine consume it when the next "
       "action is allowed.",
       snippet='if Input.is_action_just_pressed("attack"): attack_buffer = ATTACK_BUFFER',
       base="Node", context="const ATTACK_BUFFER := 0.15\nvar attack_buffer := 0.0\n",
       confidence="convention", aliases=["input queue", "action queue"],
       check="Does an attack pressed just before the previous one finishes still come out?"),
    _e("timing_grace", "controls", "Timing windows with grace",
       "Give combo and timing windows a little grace on both ends (about 2-6 frames, 0.03-0.1 s), because human "
       "timing varies by about that much and a one-frame window feels random.",
       "Count windows in game seconds with delta or a Timer, never in frames, so they stay the same length at any "
       "frame rate.",
       snippet="combo_window_left = maxf(combo_window_left - delta, 0.0)",
       base="Node", context="var combo_window_left := 0.0\n" + _DELTA,
       confidence="rule-of-thumb", aliases=["combo window", "timing leniency"],
       check="Are timing windows a few frames long on each side, counted in seconds?"),
    _e("unhandled_input", "controls", "UI first, then gameplay",
       "Read gameplay input in `_unhandled_input` or by polling actions in `_physics_process`, so a UI control that "
       "handles a click or key first stops it from also firing a gameplay action.",
       "Controls consume events before `_unhandled_input` runs; set a flag there and act on it in the physics step.",
       snippet='func _unhandled_input(event: InputEvent) -> void:\n\tif event.is_action_pressed("jump"):\n'
               "\t\twant_jump = true",
       base="Node", context="var want_jump := false\n",
       confidence="convention", aliases=["input propagation"],
       check="Does clicking a UI button never also make the character attack or jump?"),
    _e("device_prompts", "controls", "Prompts for the device in use",
       "Show button prompts for the device the player last used (keyboard and mouse, or gamepad) and switch at once, "
       "because wrong prompts make players guess.",
       "In `_input`, set a flag from `event is InputEventJoypadButton` versus `InputEventKey` and mouse events "
       "(ignore stick motion inside the deadzone).",
       snippet="using_gamepad = event is InputEventJoypadButton or event is InputEventJoypadMotion",
       base="Node", context="var using_gamepad := false\nvar event: InputEvent = InputEventKey.new()\n",
       confidence="convention", aliases=["button prompts", "input glyphs"],
       check="Do on-screen prompts match the device the player is holding?"),
    _e("mouse_capture", "controls", "Mouse capture",
       "Capture the mouse for mouse look while playing and release it on pause, focus loss or Esc, so players can "
       "always get their cursor back.",
       "Set `Input.mouse_mode` to `Input.MOUSE_MODE_CAPTURED` in play and `Input.MOUSE_MODE_VISIBLE` in menus.",
       snippet="Input.mouse_mode = Input.MOUSE_MODE_CAPTURED",
       base="Node", confidence="convention", aliases=["cursor lock", "pointer lock"],
       check="Is the mouse captured in play and freed in menus and on Esc?",
       probes=[("direct", "Which Input.mouse_mode value hides and locks the cursor for first-person mouse look in "
                          "Godot 4?", ["MOUSE_MODE_CAPTURED", "captured"])]),

    # ------------------------------------------------------------------------------------------------ feedback
    _e("hit_stop", "feedback", "Hit-stop",
       "Freeze (or nearly freeze) the action for about 2-6 frames (0.03-0.1 s at 60 fps) when a strong hit lands, "
       "longer for heavier hits, so impacts feel weighty and the player sees the moment of contact.",
       "Set `Engine.time_scale` to 0 and wait on `get_tree().create_timer(duration, true, false, true)` (its last "
       "argument ignores the time scale) before restoring it.",
       snippet="Engine.time_scale = 0.0\nawait get_tree().create_timer(0.06, true, false, true).timeout\n"
               "Engine.time_scale = 1.0",
       base="Node", confidence="convention", aliases=["hitstop", "freeze frame", "hit pause", "hitlag"],
       check="Does a strong hit freeze the action for a few frames?",
       probes=[("direct", "How long does a typical hit-stop (the freeze on impact) last in frames at 60 fps?",
                frames(2, 6)),
               ("reverse", "What is the game-feel technique called where the action freezes for a few frames when a "
                           "hit lands?", ["hit-stop", "hitstop", "hit stop", "freeze frame", "freeze frames",
                                          "hit pause", "hitlag", "hit lag"])]),
    _e("shake_sparingly", "feedback", "Shake sparingly",
       "Keep screen shake for big, rare events (explosions, heavy hits, taking damage), short (about 0.1-0.5 s) and "
       "small, and never on every step or every shot of a rapid-fire weapon, because constant shake tires the eyes "
       "and hides the action.",
       "Call the camera's add-trauma method from the explosion or hit handler with an amount that matches the event, "
       "never from per-frame code.",
       confidence="rule-of-thumb", aliases=["shake budget"],
       check="Is shake reserved for big moments, and short?"),
    _e("squash_stretch", "feedback", "Squash and stretch",
       "Stretch the sprite on take-off (about 1.2 tall by 0.8 wide) and squash it on landing (about 1.3 wide by 0.7 "
       "tall), easing back over about 0.1-0.2 s and keeping the area roughly constant, so motion reads as weight "
       "and spring.",
       "Tween the visual child's `scale` (never the body or its collision shape), with the sprite's origin at its feet.",
       snippet='create_tween().tween_property(sprite, "scale", Vector2.ONE, 0.15).from(Vector2(1.3, 0.7))',
       base="CharacterBody2D", context="var sprite: Sprite2D\n",
       confidence="rule-of-thumb", aliases=["squash", "stretch"],
       check="Does the character squash on landing and stretch on take-off, on the sprite only?",
       probes=[("reverse", "Which classic animation principle deforms a character on take-off and landing to show "
                           "weight and elasticity?", ["squash and stretch", "squash & stretch", "squash", "stretch"])]),
    _e("particles_on_events", "feedback", "Particles on events",
       "Burst small, short-lived particles (about 0.2-0.6 s) on take-off, landing, sharp turns and hits, because they "
       "make speed and contact visible even when the sprite barely changes.",
       "Use a `GPUParticles2D` (or `CPUParticles2D` for small counts) with `one_shot` on and call `restart()` at the "
       "event.",
       snippet="dust.global_position = global_position\ndust.restart()",
       base="Node2D", context="var dust: GPUParticles2D\n",
       confidence="rule-of-thumb", aliases=["dust", "impact particles"],
       check="Do jumps, landings and hits throw out a small burst of particles?"),
    _e("sound_every_action", "feedback", "Sound on every action",
       "Give every player action and impact a sound (jump, land, hit, pick-up, UI click) with a slight random pitch "
       "change of about ±5-10%, so repeated sounds don't feel mechanical.",
       "Use an `AudioStreamRandomizer` stream (`random_pitch` above 1) or set the AudioStreamPlayer's `pitch_scale` with "
       "`randf_range` before "
       "`play()`.",
       snippet="sfx.pitch_scale = randf_range(0.93, 1.07)\nsfx.play()",
       base="Node", context="var sfx: AudioStreamPlayer\n",
       confidence="convention", aliases=["sound effects", "audio feedback", "pitch variation"],
       check="Does every action and impact make a sound, with some variation between repeats?",
       probes=[("direct", "By roughly how much is a repeated sound effect's pitch randomised so it doesn't sound "
                          "mechanical?",
                _nums(["5%", "10%", "5-10%", "0.9", "0.95", "1.05", "1.1", "7%", "8%"], 0.05, 0.1))]),
    _e("follow_through", "feedback", "Follow-through, not wind-up",
       "Put the expressive part of a player action into its follow-through, not before it: startup should be 0-3 "
       "frames for jumps and basic attacks, while long anticipation belongs on enemy attacks and deliberately heavy "
       "moves, because startup frames are felt as lag.",
       "In an AnimationPlayer, apply the gameplay effect (velocity, hitbox) on the first frame with a Call Method track "
       "and let the remaining keys be follow-through.",
       confidence="convention", aliases=["anticipation", "startup frames"],
       check="Do the player's core moves take effect within about 3 frames, with the flourish afterwards?"),
    _e("knockback", "feedback", "Knockback",
       "Push whatever takes a hit away from the source (a short impulse that settles in about 0.1-0.3 s) and briefly "
       "reduce its control, so every hit has a visible direction and force.",
       "Set the velocity away from the hit position and count a stun timer down by delta before reading input again.",
       snippet="velocity = (global_position - hit_from).normalized() * KNOCKBACK_SPEED\nstun_left = 0.2",
       base="CharacterBody2D",
       context="const KNOCKBACK_SPEED := 400.0\nvar hit_from := Vector2.ZERO\nvar stun_left := 0.0\n",
       confidence="rule-of-thumb", aliases=["hit reaction", "pushback"],
       check="Are hit characters pushed away from the hit for a moment?"),
    _e("hit_flash", "feedback", "Hit flash",
       "Flash a damaged character white or brightly tinted for about 2-6 frames (0.03-0.1 s) on each hit, so the "
       "player knows at once that a hit landed and on whom.",
       "Use a small canvas shader with a flash uniform set through `ShaderMaterial.set_shader_parameter`; `modulate` "
       "multiplies colours, so it can't turn dark pixels white.",
       snippet='(sprite.material as ShaderMaterial).set_shader_parameter("flash", 1.0)',
       base="Node2D", context="var sprite: Sprite2D\n",
       confidence="rule-of-thumb", aliases=["damage flash", "white flash"],
       check="Does a character flash briefly when it takes damage?",
       probes=[("direct", "About how many frames should a damage flash on a hit character last at 60 fps?",
                frames(2, 6))]),
    _e("invulnerability", "feedback", "Invulnerability after a hit",
       "After the player takes damage, give about 0.5-1.5 s of invulnerability with a visible blink, so one mistake "
       "doesn't turn into several hits from the same source before the player can react.",
       "Count an invulnerability timer down by delta, ignore damage while it is above zero and blink the sprite's "
       "`visible`.",
       snippet="invuln_left = maxf(invuln_left - delta, 0.0)\n"
               "sprite.visible = invuln_left == 0.0 or fmod(invuln_left, 0.1) < 0.05",
       base="CharacterBody2D", context="var invuln_left := 0.0\nvar sprite: Sprite2D\n" + _DELTA,
       confidence="convention", aliases=["i-frames", "invincibility frames", "mercy invincibility"],
       check="After a hit, is the player safe for about a second, and can they see it?",
       probes=[("direct", "How long do games usually make the player invulnerable after taking damage?",
                _secs(0.5, 1.5, step=0.1)),
               ("reverse", "What are the brief moments of invincibility after the player is hit commonly called?",
                ["i-frames", "iframes", "invincibility frames", "invulnerability frames", "mercy invincibility",
                 "invulnerability period", "invulnerability"])]),
    _e("easing", "feedback", "Ease-out motion",
       "Animate UI and anything coming to rest with ease-out curves (fast start, soft stop), usually over 0.1-0.3 s "
       "for UI, because linear motion looks mechanical and long transitions make menus feel slow.",
       "Use a Tween with `set_trans(Tween.TRANS_CUBIC)` and `set_ease(Tween.EASE_OUT)`.",
       snippet='create_tween().tween_property(panel, "position:y", 0.0, 0.2).set_trans(Tween.TRANS_CUBIC)'
               ".set_ease(Tween.EASE_OUT)",
       base="Control", context="var panel: Control\n",
       confidence="convention", aliases=["tweening", "ease out"],
       check="Do UI and moving objects ease in and out instead of moving linearly, and do menus animate in 0.3 s or "
             "less?",
       probes=[("direct", "Which Tween ease type makes a UI panel start fast and slow down as it arrives in Godot 4?",
                ["EASE_OUT", "ease out", "ease-out"])]),
    _e("proportional_feedback", "feedback", "Feedback in proportion",
       "Scale feedback to importance (a pick-up gets a small pop and sound; a boss kill gets hit-stop, shake, "
       "particles and a music sting), because if everything is loud nothing stands out and the screen becomes "
       "unreadable.",
       "Route events through one feedback function that takes a weight and scales trauma, hit-stop length and "
       "particle amount from it.",
       confidence="rule-of-thumb", qualitative=True, aliases=["juice budget"],
       check="Is the strongest feedback reserved for the most important events?"),
    _e("recoil", "feedback", "Shooting kick",
       "Combine a small camera kick (about 0.5-2° up), a muzzle flash of 1-2 frames, a punchy sound and a recoil that "
       "recovers in 0.1-0.3 s, so firing feels powerful even before the shot lands.",
       "Add the kick to a pivot's `rotation.x` and ease it back to 0 with an exp-based weight.",
       snippet="rotation.x = lerpf(rotation.x, 0.0, 1.0 - exp(-RECOVER * delta))",
       base="Node3D", context="const RECOVER := 12.0\n" + _DELTA,
       confidence="rule-of-thumb", aliases=["recoil", "gun feel", "camera kick"],
       check="Does each shot kick the view slightly and recover quickly?"),
    _e("rumble", "feedback", "Rumble",
       "Use short gamepad rumble pulses (about 0.1-0.3 s; the weak motor for small events, the strong one for heavy "
       "impacts) and let players turn rumble off, because constant vibration numbs and annoys.",
       "Call `Input.start_joy_vibration(device, weak, strong, duration)`.",
       snippet="Input.start_joy_vibration(0, 0.2, 0.6, 0.15)",
       base="Node", confidence="convention", aliases=["haptics", "vibration"],
       check="Is rumble short, matched to the event, and optional?",
       probes=[("direct", "Which Godot 4 Input method makes a gamepad rumble?", ["start_joy_vibration"])]),
    _e("landing_feedback", "feedback", "Landing feedback",
       "Mark every landing on the frame it happens with a sound, a small dust puff and a 0.1-0.2 s squash, scaled by "
       "the fall speed, because landings are where players judge whether a jump went right.",
       "Detect the landing frame by comparing `is_on_floor()` with last frame's value, and use last frame's "
       "velocity.y as the impact speed.",
       snippet="var landed := is_on_floor() and not was_on_floor\nwas_on_floor = is_on_floor()",
       base="CharacterBody2D", context="var was_on_floor := false\n",
       confidence="rule-of-thumb", aliases=["land impact"],
       check="Do landings make a sound and a small visual effect, stronger after long falls?"),
    _e("slow_motion", "feedback", "Slow motion",
       "Use slow motion (a time scale around 0.2-0.5 for 0.3-1 s) only for rare climactic moments, and ease time "
       "back to normal, because frequent slow motion loses its impact and slows the game down.",
       "Set `Engine.time_scale` and tween it back with a Tween that ignores the time scale "
       "(`Tween.set_ignore_time_scale`).",
       snippet='Engine.time_scale = 0.3\ncreate_tween().set_ignore_time_scale(true).tween_property(Engine, '
               '"time_scale", 1.0, 0.5)',
       base="Node", confidence="rule-of-thumb", aliases=["bullet time", "time scale"],
       check="Is slow motion rare, brief and eased back to normal speed?"),

    # ------------------------------------------------------------------------------------------------ readability
    _e("telegraph", "readability", "Telegraphing attacks",
       "Telegraph every enemy attack with a distinct wind-up (pose, flash, sound) that lasts well beyond reaction time, "
       "roughly 0.3-1 s (shorter on hard difficulty, longer for big attacks), so dodging is a skill rather than luck.",
       "Give the enemy a wind-up state with a one-shot Timer that plays the telegraph and only enables the hitbox on "
       "`Timer.timeout`.",
       snippet="windup.wait_time = 0.5\nwindup.one_shot = true\nwindup.start()",
       base="Node", context="var windup: Timer\n",
       confidence="convention", aliases=["wind-up", "attack tell", "anticipation"],
       check="Does every enemy attack have a visible and audible wind-up of at least about 0.3 s?",
       probes=[("direct", "About how long should an enemy attack's warning wind-up last so players can react?",
                _secs(0.3, 1.0, step=0.05)),
               ("reverse", "In action game design, what is it called when an enemy visibly winds up before an attack "
                           "so players can react?", ["telegraph", "telegraphing", "tell", "wind-up", "windup",
                                                     "anticipation"])]),
    _e("silhouettes", "readability", "Distinct silhouettes",
       "Give the player, each enemy type and each interactive object a silhouette that is recognisable as a solid black "
       "shape at gameplay size, because players identify things by outline first, at a glance and in motion.",
       "Check it by temporarily setting `modulate = Color.BLACK` on the sprites, or by looking at a screenshot as flat "
       "shapes.",
       snippet="modulate = Color.BLACK",
       base="Node2D", confidence="convention", aliases=["silhouette", "shape language"],
       check="Can you tell every enemy and object apart from its black silhouette alone?",
       probes=[("direct", "What quick test shows whether game characters can be told apart by their shape alone?",
                ["silhouette", "silhouettes", "all black", "solid black", "black", "outline"])]),
    _e("value_contrast", "readability", "Value contrast",
       "Gameplay-relevant things (player, enemies, hazards, pick-ups, platforms) need clear brightness contrast with a "
       "background that is lower in contrast and saturation, so the playable layer stands out even in greyscale or "
       "for colour-blind players.",
       "Check the screen in greyscale (a full-screen ColorRect with a luminance shader on a top CanvasLayer) and dim "
       "background layers with `modulate`.",
       snippet="modulate = Color(0.7, 0.7, 0.8)",
       base="Node2D", confidence="convention", aliases=["contrast", "foreground vs background"],
       check="In greyscale, do the player, enemies and hazards still stand out from the background?",
       probes=[("direct", "Viewing a game screen in which mode quickly shows whether gameplay objects stand out from "
                          "the background by brightness?", ["greyscale", "grayscale", "black and white", "desaturated",
                                                            "monochrome", "grey scale", "gray scale"])]),
    _e("visual_language", "readability", "Consistent visual language",
       "Keep one visual language: a colour, shape or effect always means the same thing (for example everything that "
       "hurts is red-orange and spiky, everything breakable shows the same cracks), so players learn the rules once "
       "and can trust them.",
       "Keep the shared look in one place (a Theme, shared materials or a constant such as HAZARD_COLOR) instead of "
       "per-node colours.",
       snippet="const HAZARD_COLOR := Color(1.0, 0.35, 0.1)",
       base="Node", confidence="convention", aliases=["visual consistency", "affordances"],
       check="Does each colour or shape mean the same thing everywhere in the game?"),
    _e("forgiving_hitboxes", "readability", "Forgiving hitboxes",
       "Make the player's hurtbox smaller than its sprite (often 60-80% of it) and pick-ups' hitboxes larger, so "
       "near-misses go the player's way, which feels fair rather than cheap.",
       "Use a separate Area2D hurtbox with its own smaller CollisionShape2D, apart from the body's collision shape "
       "used for walls.",
       confidence="rule-of-thumb", aliases=["hurtbox", "hitbox size"],
       check="Is the player's hurtbox smaller than the sprite, and are pick-ups easy to grab?",
       probes=[("direct", "Compared with its sprite, how big should a player character's hurtbox usually be?",
                ["smaller", "60%", "70%", "80%", "60-80%", "a bit less", "slightly less"])]),
    _e("readable_projectiles", "readability", "Readable projectiles",
       "Make enemy projectiles contrast with everything else (bright, often with a dark outline), slow enough to be "
       "seen for at least about 0.3-0.5 s before they arrive, and different from the player's own shots, because "
       "players can only dodge what they can read.",
       "Give enemy bullets their own material or `modulate`, their own collision layer, and a speed no higher than "
       "the spawn distance divided by the reaction time.",
       confidence="rule-of-thumb", aliases=["bullets", "projectile visibility"],
       check="Are enemy projectiles easy to see, slow enough to react to, and unlike the player's?"),
    _e("ai_hysteresis", "readability", "State hysteresis",
       "Give AI decisions hysteresis (for example enter attack range under 1.5 m but leave it only beyond 2.0 m), so "
       "an enemy near a threshold doesn't flicker between states, which reads as a glitch and makes it unpredictable.",
       "Use separate enter and exit distances in each state of an `enum State` machine.",
       snippet="if state == State.CHASE and dist < 1.5: state = State.ATTACK\n"
               "elif state == State.ATTACK and dist > 2.0: state = State.CHASE",
       base="CharacterBody3D",
       context="enum State { IDLE, CHASE, ATTACK, RETURN }\nvar state: State = State.IDLE\nvar dist := 0.0\n",
       confidence="measured", verified_by="state_machine_enemy", aliases=["state flicker", "AI thresholds"],
       check="Does an enemy standing near a range threshold stay in one state instead of flickering?",
       probes=[("reverse", "What is it called when an AI uses a different distance to leave a state than to enter it, so "
                           "it doesn't flicker back and forth?", ["hysteresis"])]),
    _e("offscreen_indicators", "readability", "Off-screen indicators",
       "Point to important things that are off-screen (enemies about to attack, objectives) with markers at the "
       "screen edge, because players can't react to threats they can't see.",
       "Project the target with `Camera3D.unproject_position` (check `Camera3D.is_position_behind` first) and clamp "
       "the marker to the visible rect.",
       snippet="var cam := get_viewport().get_camera_3d()\nvar screen_pos := cam.unproject_position(target_pos)",
       base="Control", context="var target_pos := Vector3.ZERO\n",
       confidence="convention", aliases=["edge markers", "threat indicators"],
       check="Are off-screen threats and goals shown at the screen edge?"),
    _e("hud_layout", "readability", "HUD that fits every screen",
       "Anchor HUD elements to screen corners and edges and test at 16:9, 16:10 and 21:9, so nothing important is "
       "cropped or stranded on other displays.",
       "Use Control anchor presets inside a CanvasLayer, and set `display/window/stretch/mode` to canvas_items and "
       "`display/window/stretch/aspect` to expand.",
       snippet="set_anchors_preset(Control.PRESET_BOTTOM_LEFT)",
       base="Control", confidence="convention", aliases=["UI anchors", "aspect ratio"],
       check="At 16:9 and 21:9, is every HUD element visible and in its corner?"),
    _e("clear_cause", "readability", "Clear cause of damage",
       "When the player takes damage or dies, make the cause obvious (what hit them and from where), because players "
       "accept deaths they understand and quit over ones they don't.",
       "Pass the source along with the damage, for example `signal damaged(amount: int, source: Node)`, so effects "
       "and the death screen can point at it.",
       snippet="signal damaged(amount: int, source: Node)",
       base="Node", confidence="convention", aliases=["death clarity", "damage direction"],
       check="After a death, can the player say what killed them?"),

    # ------------------------------------------------------------------------------------------------ physics
    _e("floor_angle_radians", "physics", "Walkable slope angle",
       "Choose the steepest walkable slope on purpose (45° is Godot's default; 30-50° is typical) and remember that "
       "floor_max_angle is in radians, because 45 there means 45 radians and makes every wall a floor.",
       "Set `floor_max_angle = deg_to_rad(45.0)` on the CharacterBody.",
       snippet="floor_max_angle = deg_to_rad(45.0)",
       base="CharacterBody3D", confidence="measured", verified_by="slope_3d", aliases=["slope limit", "max slope"],
       check="Is floor_max_angle set in radians (deg_to_rad), matching the slopes the level means to be walkable?",
       probes=[("direct", "In what unit does Godot 4's CharacterBody3D.floor_max_angle take its value?",
                ["radians", "radian", "deg_to_rad"])]),
    _e("stop_on_slope", "physics", "Standing still on slopes",
       "A character standing still on a walkable slope should not slide down it, so keep floor_stop_on_slope on "
       "(Godot 4's default) instead of carrying over the Godot 3 habit of turning stop_on_slope off.",
       "Leave `floor_stop_on_slope = true` on the CharacterBody.",
       snippet="floor_stop_on_slope = true",
       base="CharacterBody3D", confidence="measured", verified_by="slope_3d", aliases=["slope sliding"],
       check="Does the character stay put when standing still on a slope?",
       probes=[("direct", "Which CharacterBody property, on by default in Godot 4, keeps a character standing still on "
                          "a slope from sliding down it?", ["floor_stop_on_slope"])]),
    _e("floor_snap", "physics", "Floor snap",
       "Snap to the floor when walking down slopes and over bumps (a snap length of about 0.1-0.5 m in 3D), so the "
       "character stays grounded instead of launching off and bouncing, which also keeps `is_on_floor()` steady for "
       "jumping.",
       "Set `floor_snap_length`; Godot skips the snap while the body moves up, so jumps still leave the ground.",
       snippet="floor_snap_length = 0.3",
       base="CharacterBody3D", confidence="measured", verified_by="slope_3d", aliases=["snap length", "ground snap"],
       check="Walking down a ramp at full speed, does the character stay on the ground?",
       probes=[("direct", "Which CharacterBody3D property keeps a character glued to the ground when it walks down "
                          "ramps in Godot 4?", ["floor_snap_length", "snap length", "floor snap"])]),
    _e("constant_speed", "physics", "Same speed up and down slopes",
       "Keep horizontal speed the same uphill and downhill when slopes shouldn't change pace, because players read a "
       "slowdown on a gentle ramp as sticky controls.",
       "Set `floor_constant_speed = true` on the CharacterBody.",
       snippet="floor_constant_speed = true",
       base="CharacterBody2D", confidence="rule-of-thumb", aliases=["slope speed"],
       check="Does the character keep its pace on gentle ramps?"),
    _e("layer_vs_mask", "physics", "Collision layer vs mask",
       "A collision layer is what an object is and its mask is what it collides with or detects, and the Inspector "
       "numbers layers from 1 while the property stores bits, so layer 3 is the value 4 (1 << 2).",
       "Use `set_collision_layer_value(3, true)` and `set_collision_mask_value(1, true)` with Inspector numbers, or "
       "bits like `collision_layer = 1 << 2`.",
       snippet="collision_layer = 0\nset_collision_layer_value(3, true)\nset_collision_mask_value(1, true)",
       base="CharacterBody2D", confidence="measured", verified_by="collision_layers", aliases=["collision mask",
                                                                                              "physics layers"],
       check="Is every object on the right layer, with masks listing only what it should hit or detect?",
       probes=[("direct", "Which integer value of a Godot body's collision_layer puts it on Inspector layer 3 only?",
                # not a bare "4": it would also match "In Godot 4, set it to 3"
                ["it's 4", "is 4", "be 4", "to 4", "value 4", "value of 4", "equals 4", "4 because", "4 since",
                 "collision_layer = 4", "1 << 2", "0b100", "bit 2", "2^2", "2²"])]),
    _e("layer_plan", "physics", "A layer plan",
       "Plan named layers up front (world, player, enemies, pick-ups, projectiles…) and name them in Project Settings, "
       "because ad-hoc bits turn into 'why does this pass through that' bugs.",
       "Name them under `layer_names/2d_physics/layer_1` and so on in Project Settings > Layer Names, and set masks "
       "per object type in one place.",
       snippet='var layer_name: String = ProjectSettings.get_setting("layer_names/2d_physics/layer_1")',
       base="Node", confidence="convention", aliases=["layer names"],
       check="Are the physics layers named, and does every object type use them the same way?"),
    _e("one_way_drop", "physics", "One-way platforms and drop-through",
       "One-way platforms should block only from above, and dropping through one should switch off the player's mask "
       "for that layer for a moment (about 0.1-0.3 s) and switch it back on, never the platform's own layer, so the "
       "platform is solid again for everyone afterwards.",
       "Turn on `CollisionShape2D.one_way_collision` for the platform's shape; drop with "
       "`set_collision_mask_value(2, false)` and turn it back on after a short Timer.",
       snippet="set_collision_mask_value(2, false)\nawait get_tree().create_timer(0.2).timeout\n"
               "set_collision_mask_value(2, true)",
       base="CharacterBody2D", confidence="convention", verified_by="one_way_platform_2d",
       aliases=["jump-through platform", "drop through"],
       check="Can the player jump up through a one-way platform, drop down through it, and land on it again later?",
       probes=[("direct", "Which CollisionShape2D property makes a platform block bodies only from above?",
                ["one_way_collision"])]),
    _e("tunnelling", "physics", "Fast objects tunnel",
       "Anything that moves more than about half its own size per physics step needs a ray or shape cast or "
       "continuous collision detection, otherwise it can pass straight through walls and targets.",
       "Use a `RayCast2D` or `PhysicsDirectSpaceState2D.intersect_ray` for hitscan shots, or `continuous_cd` on a "
       "fast RigidBody2D.",
       snippet="continuous_cd = RigidBody2D.CCD_MODE_CAST_SHAPE",
       base="RigidBody2D", confidence="measured", aliases=["CCD", "bullet through paper"],
       check="Do fast bullets and objects always hit thin walls instead of passing through?",
       probes=[("reverse", "What is it called when a fast-moving object skips through a thin wall between two physics "
                           "steps?", ["tunnelling", "tunneling", "tunnel", "bullet through paper"])]),
    _e("character_vs_rigid", "physics", "Character body for the player",
       "Use a CharacterBody for a player you want tight control over and a RigidBody for things that should tumble and "
       "react, because a rigid-body player inherits bounce, friction and inertia that fight precise controls.",
       "Player: `CharacterBody2D`/`CharacterBody3D` with `move_and_slide()`; crates and debris: `RigidBody2D`/"
       "`RigidBody3D` moved with `RigidBody2D.apply_central_impulse`.",
       snippet="apply_central_impulse(Vector2(0, -300))",
       base="RigidBody2D", confidence="convention", aliases=["kinematic vs rigid"],
       check="Is the player a CharacterBody with its own movement code?"),
    _e("push_rigid_bodies", "physics", "Pushing crates",
       "A CharacterBody doesn't push rigid bodies by itself, so apply a small impulse to each rigid body it slides into, "
       "otherwise crates act like walls.",
       "Loop over `get_slide_collision_count()` after `move_and_slide()` and push each RigidBody2D away from the "
       "contact normal.",
       snippet="for i in get_slide_collision_count():\n\tvar c := get_slide_collision(i)\n"
               "\tif c.get_collider() is RigidBody2D: (c.get_collider() as RigidBody2D)"
               ".apply_central_impulse(-c.get_normal() * PUSH)",
       base="CharacterBody2D", context="const PUSH := 20.0\n",
       confidence="convention", aliases=["push objects"],
       check="Do crates move when the player walks into them?"),

    # ------------------------------------------------------------------------------------------------ performance
    _e("frame_pacing", "performance", "Steady frame time",
       "A steady frame time matters more than a high average: an even 60 fps feels smoother than 90 fps with spikes, "
       "because players notice a single long frame (say 50 ms) even when the average looks fine.",
       "Watch frame time, not only FPS: the debugger's Monitors tab, or `Performance.get_monitor(Performance."
       "TIME_PROCESS)` in a debug overlay.",
       snippet="var frame_ms := Performance.get_monitor(Performance.TIME_PROCESS) * 1000.0",
       base="Node", confidence="convention", aliases=["stutter", "frame time", "hitches"],
       check="Does the game run without hitches, not just at a high average FPS?"),
    _e("physics_interpolation", "performance", "Physics interpolation",
       "Turn on physics interpolation when physics runs at a fixed 60 Hz but screens refresh at 120-240 Hz, so bodies "
       "render smoothly between physics steps instead of stuttering, and reset it after a teleport.",
       "Enable `physics/common/physics_interpolation` in Project Settings and call `reset_physics_interpolation()` "
       "on a node after moving it instantly.",
       snippet="reset_physics_interpolation()",
       base="Node3D", confidence="convention", aliases=["interpolation", "jitter", "high refresh rate"],
       check="On a 144 Hz screen, does movement look smooth (interpolation on, or physics at the refresh rate)?",
       probes=[("direct", "Which Node method should be called after teleporting a node when Godot 4's physics "
                          "interpolation is on?", ["reset_physics_interpolation"])]),
    _e("delta_everywhere", "performance", "Scale changes by delta",
       "Scale every per-second change by delta (speed changes, timers, decays) and never apply a fixed amount or a "
       "fixed lerp weight per frame, so the game plays the same at 30, 60 or 144 Hz.",
       "Write `velocity = velocity.move_toward(target_velocity, ACCELERATION * delta)` in `_physics_process(delta)`.",
       snippet="velocity = velocity.move_toward(target_velocity, ACCELERATION * delta)",
       base="CharacterBody2D", context="const ACCELERATION := 1200.0\nvar target_velocity := Vector2.ZERO\n" + _DELTA,
       confidence="measured", verified_by="framerate_independent_2d", aliases=["frame-rate independence", "delta time"],
       check="Does the game speed up, cover distance and stop the same way at 30, 60 and 144 Hz?",
       probes=[("direct", "A Godot game adds a fixed amount to the player's velocity every frame. What should that "
                          "amount be multiplied by so the game plays the same at any frame rate?",
                ["delta", "frame time", "elapsed time", "time step", "timestep", "delta time"])]),
    _e("timers_game_time", "performance", "Timers in game time",
       "Count cooldowns and windows in game seconds (delta or a Timer node), never in frames or wall-clock time, so "
       "they last the same at 30, 60 or 144 ticks per second, slow down with the time scale and stop while paused.",
       "Use a one-shot Timer started on use, or count down with `maxf(cooldown_left - delta, 0.0)`; Timers stop while "
       "the tree is paused unless their `process_mode` says otherwise.",
       snippet="cooldown_left = maxf(cooldown_left - delta, 0.0)\nvar ready_to_fire := cooldown_left == 0.0",
       base="Node", context="var cooldown_left := 0.0\n" + _DELTA,
       confidence="measured", verified_by="cooldown_timer", aliases=["cooldowns", "game time"],
       check="Do cooldowns last the same at every frame rate, slow with slow motion and freeze on pause?",
       probes=[("direct", "What should a Godot game count an ability cooldown down with, so it lasts the same at any "
                          "frame rate?", ["delta", "Timer", "timer node", "game time", "seconds"])]),
    _e("camera_same_step", "performance", "Camera in step with its target",
       "Move the camera in the same loop as what it follows (both in the physics step), or rely on physics "
       "interpolation, because a camera updated at 144 Hz chasing a body moved at 60 Hz makes the body jitter.",
       "For a Camera2D following a physics body without interpolation, set `process_callback` to "
       "`Camera2D.CAMERA2D_PROCESS_PHYSICS`; a scripted camera follows in `_physics_process`.",
       snippet="process_callback = Camera2D.CAMERA2D_PROCESS_PHYSICS",
       base="Camera2D", confidence="convention", aliases=["camera jitter"],
       check="Is the followed character free of jitter against the background?"),
    _e("physics_tick_rate", "performance", "Physics tick rate",
       "For fast action games, consider a 120 Hz physics rate, because it halves the worst-case delay from input to "
       "movement (about 8 ms per step instead of 17 ms) and reduces tunnelling, at the cost of CPU time.",
       "Set `Engine.physics_ticks_per_second = 120` (or the Physics Ticks per Second project setting); code scaled by "
       "delta keeps working.",
       snippet="Engine.physics_ticks_per_second = 120",
       base="Node", confidence="measured", aliases=["tick rate", "physics fps"],
       check="Is the physics rate high enough for the fastest movement in the game?",
       probes=[("direct", "How many physics ticks per second does a new Godot 4 project run?",
                _nums(["60", "sixty"], 60, 60))]),
    _e("vsync_latency", "performance", "VSync and latency",
       "VSync removes tearing but can add one or two frames of input latency (17-33 ms at 60 Hz), so keep it on by "
       "default and offer an option and a frame-rate cap for players who prefer responsiveness.",
       "Use `DisplayServer.window_set_vsync_mode(DisplayServer.VSYNC_ADAPTIVE)` (or the vsync_mode project setting) "
       "and `Engine.max_fps`.",
       snippet="DisplayServer.window_set_vsync_mode(DisplayServer.VSYNC_ADAPTIVE)\nEngine.max_fps = 144",
       base="Node", confidence="convention", aliases=["vsync", "tearing", "frame cap"],
       check="Can players choose VSync on, adaptive or off and cap the frame rate?",
       probes=[("direct", "What does turning VSync on usually cost in exchange for removing screen tearing?",
                ["latency", "input lag", "lag", "delay", "responsiveness"])]),
    _e("no_spawn_hitch", "performance", "No hitch on first use",
       "Load scenes and effects that spawn mid-action (bullets, hit effects) ahead of time and show new effects once "
       "during loading, so the first explosion doesn't stall the game (a 50 ms hitch is easy to feel).",
       "Use `preload` for scenes spawned often, keep frequently spawned nodes in a pool instead of `queue_free()`, "
       "and play each particle effect once behind the loading screen.",
       confidence="rule-of-thumb", aliases=["pooling", "preload", "first-use stutter"],
       check="Does the first explosion or effect play without a hitch?"),

    # ------------------------------------------------------------------------------------------------ level
    _e("teach_test_twist", "level", "Teach, test, twist",
       "Introduce each mechanic in a safe space (teach), then ask the player to use it under light pressure (test), "
       "then combine it with something else or change the context (twist), so players learn by doing without text "
       "tutorials.",
       "Build levels from small scenes (one PackedScene per challenge) so teach, test and twist rooms can be reordered "
       "and playtested on their own.",
       confidence="convention", aliases=["mechanic introduction", "level pacing"],
       check="Is each new mechanic shown safely, then tested, then combined with something else?",
       probes=[("reverse", "Which three-step level design pattern introduces a mechanic safely, then challenges the "
                           "player with it, then combines it with something new?",
                ["teach, test, twist", "teach test twist", "teach-test-twist", "teach, test and twist"])]),
    _e("safe_first_encounter", "level", "Safe first encounter",
       "The first time a hazard appears, let the player see it before it can hurt them (or make the first hit cheap), "
       "so the lesson is 'that is dangerous' and not 'I died for no reason'.",
       "Place the first instance where the camera reveals it from a safe spot.",
       confidence="convention", aliases=["introducing hazards"],
       check="Is every new hazard visible from safety before it can hurt?"),
    _e("sawtooth_difficulty", "level", "Sawtooth difficulty",
       "Raise difficulty in a sawtooth (tension builds, then a rest or reward, then a slightly higher peak) rather than "
       "a straight line, because constant escalation exhausts players and flat stretches bore them.",
       "Drive it from data: an exported Curve sampled by progress with `Curve.sample` (Godot 3's `interpolate` is "
       "gone).",
       snippet="@export var difficulty: Curve\nvar level_difficulty := difficulty.sample(0.5)",
       base="Node", confidence="convention", aliases=["difficulty curve", "pacing"],
       check="Do hard stretches alternate with easier ones, each peak a little higher?",
       probes=[("direct", "Which shape of difficulty curve alternates rising tension with short rests, each peak a "
                          "little higher than the last?", ["sawtooth", "saw-tooth", "saw tooth", "zigzag", "zig-zag"])]),
    _e("checkpoints", "level", "Checkpoint spacing",
       "Space checkpoints so a death costs at most about 1-3 minutes of replay (less in hard sections), because "
       "repeating long easy stretches to retry one hard part is punishment, not challenge.",
       "Store the checkpoint position when the player passes it and respawn there; save it under user:// if it must "
       "survive quitting.",
       confidence="rule-of-thumb", aliases=["respawn points", "save points"],
       check="After a death, how much does the player replay? (aim for no more than a couple of minutes)",
       probes=[("direct", "At most roughly how much play should a death cost between checkpoints in an action game?",
                _nums(["1 minute", "2 minutes", "3 minutes", "a minute", "one minute", "two minutes", "three minutes",
                       "a couple of minutes", "1-3 minutes", "1 to 3 minutes", "a few minutes", "1-2 minutes"], 1, 3))]),
    _e("fast_retry", "level", "Fast retry",
       "Get the player from death back to control fast, under about 1 s in precision platformers and a few seconds "
       "elsewhere, with nothing unskippable, because waiting turns failure into frustration.",
       "Reset the player in place, or call `get_tree().reload_current_scene()` right after a short death effect.",
       snippet="get_tree().reload_current_scene()",
       base="Node", confidence="rule-of-thumb", aliases=["respawn time", "quick restart"],
       check="How long from death to control again? (under about 1 s for precision games)",
       probes=[("direct", "In a precision platformer, about how long should it take from dying to having control "
                          "again?",
                # anything up to about a second is right, so "0.1 s" needs no trap
                ["1 second", "1 s", "1s", "under a second", "less than a second", "within a second", "0.5 s",
                 "0.5 seconds", "half a second", "instant", "instantly", "immediately", "under 1 s", "under 1 second",
                 "a second", "one second"])]),
    _e("playtest_fresh", "level", "Playtest with fresh eyes",
       "Playtest with people who haven't seen the game, watch without explaining and note where they hesitate, die or "
       "get lost (3-5 fresh players reveal most problems), because the developer can no longer see what is unclear.",
       "Log deaths and positions to a file under user:// for heatmaps, and show `Engine.get_frames_per_second()` in "
       "a debug overlay while testing.",
       snippet="var fps := Engine.get_frames_per_second()",
       base="Node", confidence="convention", aliases=["playtesting", "user testing"],
       check="Has someone new played it while you watched without helping?",
       probes=[("direct", "About how many fresh playtesters per round usually reveal most of a game's usability "
                          "problems?",
                _nums(["3", "4", "5", "three", "four", "five", "3-5", "3 to 5", "5 players", "5 testers",
                       "five players", "five testers"], 3, 5))]),
    _e("guide_the_eye", "level", "Guide with the level",
       "Guide players with level geometry, light and colour (light leads the eye, open spaces read as safe, narrow "
       "ones as tense) rather than arrows and text, so the way forward feels discovered rather than dictated.",
       "Light the path with PointLight2D or OmniLight3D and contrasting colours, and push unimportant areas back with "
       "the WorldEnvironment's fog.",
       confidence="convention", aliases=["wayfinding", "leading lines"],
       check="Can a new player find the way forward without arrows or text?"),

    # ------------------------------------------------------------------------------------------------ accessibility
    _e("subtitles", "accessibility", "Subtitles and captions",
       "Offer subtitles for all speech and captions for important sounds, with speaker names, a background box for "
       "contrast and a size option, because many players play muted or are hard of hearing.",
       "Use a Label with `autowrap_mode` set to `TextServer.AUTOWRAP_WORD_SMART` in a PanelContainer on a top "
       "CanvasLayer, sized from a setting.",
       snippet="autowrap_mode = TextServer.AUTOWRAP_WORD_SMART",
       base="Label", confidence="convention", aliases=["captions", "closed captions"],
       check="Is every line of speech subtitled, with a readable size and background?"),
    _e("colour_not_alone", "accessibility", "Never colour alone",
       "Never use colour as the only cue (add a shape, icon, pattern or text) and avoid red/green-only distinctions, "
       "because about 1 in 12 men and 1 in 200 women have some colour-vision deficiency.",
       "Give team or state markers distinct icons or outlines as well as `modulate` colours, and test with a "
       "desaturating shader.",
       confidence="convention", aliases=["colour blindness", "color blind"],
       check="Can every colour-coded thing also be told apart by shape, icon or text?",
       probes=[("direct", "Roughly what share of men have some form of colour-vision deficiency?",
                _nums(["1 in 12", "8%", "8 percent", "one in twelve", "1 in 12 men", "7%", "8 per cent"], 0.07, 0.08))]),
    _e("hold_or_toggle", "accessibility", "Hold or toggle",
       "Offer toggle as an alternative to hold for sustained actions (sprint, aim, crouch, block), because holding a "
       "button for long periods is painful or impossible for some players.",
       "Flip a flag on each press when the toggle setting is on, otherwise follow `Input.is_action_pressed`.",
       snippet='if toggle_sprint and event.is_action_pressed("sprint"): sprinting = not sprinting\n'
               'elif not toggle_sprint: sprinting = Input.is_action_pressed("sprint")',
       base="Node",
       context="var toggle_sprint := false\nvar sprinting := false\nvar event: InputEvent = InputEventKey.new()\n",
       confidence="convention", aliases=["toggle sprint", "toggle aim"],
       check="Can every held action be switched to a toggle?",
       probes=[("direct", "For accessibility, what alternative to holding a button down should a game offer for sprint "
                          "or aim?", ["toggle", "toggling", "press once"])]),
    _e("shake_setting", "accessibility", "Reduce camera motion",
       "Provide a screen-shake strength slider (0-100%) and options to reduce camera motion (head bob, sway, motion "
       "blur), because these cause motion sickness and headaches for some players.",
       "Multiply added trauma by the saved setting before applying it.",
       snippet="trauma = minf(trauma + amount * shake_setting, 1.0)",
       base="Camera2D", context="var trauma := 0.0\nvar amount := 0.5\nvar shake_setting := 1.0\n",
       confidence="convention", aliases=["motion sickness", "screen shake toggle"],
       check="Can players turn screen shake and other camera motion down or off?"),
    _e("flashing", "accessibility", "Limit flashing",
       "Avoid full-screen flashes faster than 3 per second and large saturated red flashes, and offer a "
       "reduce-flashing option, because rapid flashing can trigger seizures in photosensitive players.",
       "Put a cooldown of at least 0.34 s between flash effects and lower their strength when the setting is on.",
       confidence="convention", aliases=["photosensitivity", "seizure safety"],
       check="Does any effect flash the whole screen more than 3 times a second?",
       probes=[("direct", "To protect photosensitive players, at most how many full-screen flashes per second should a "
                          "game show?",
                ["3", "three", "3 flashes", "three flashes", "3 per second", "three per second", "3 times"],
                # "3 per frame" is 180 a second
                number_traps(["3", "3 flashes", "3 per second", "3 times"], in_range(3, 3))
                + ["per frame", "every frame", "a frame"])]),
    _e("text_scale", "accessibility", "Scalable text",
       "Let players scale UI text and the HUD (for example 80-200%) and keep the default text readable from a couch on "
       "a TV, because small text is among the most common accessibility complaints.",
       "Change `Window.content_scale_factor` (via `get_window()`) for the whole UI, or `Theme.default_font_size` "
       "for text.",
       snippet="get_window().content_scale_factor = 1.5",
       base="Node", confidence="convention", aliases=["font size", "UI scale"],
       check="Can players make the text and HUD bigger?",
       probes=[("direct", "Which Window property scales a Godot 4 game's whole user interface?",
                ["content_scale_factor"])]),
    _e("assist_options", "accessibility", "Assist options",
       "Offer assist options (a slower game speed such as 50-90%, extra health, invincibility, skipping a section), "
       "described neutrally, so players who can't meet the default challenge can still finish the game.",
       "For game speed set `Engine.time_scale` from the setting; everything already scaled by delta slows evenly.",
       snippet="Engine.time_scale = 0.8",
       base="Node", confidence="convention", aliases=["assist mode", "difficulty options"],
       check="Are there assist options, and do they work without breaking the game?"),
    _e("settings_saved", "accessibility", "Settings that stick",
       "Save control and accessibility settings the moment they change and apply them before the first screen, so "
       "players who need them never have to play without them.",
       "Write them with a `ConfigFile` to user://settings.cfg and load it in an autoload's `_ready()`.",
       snippet='var cfg := ConfigFile.new()\ncfg.set_value("access", "shake", 0.5)\ncfg.save("user://settings.cfg")',
       base="Node", confidence="convention", aliases=["options persistence"],
       check="Do settings survive a restart and apply from the very first screen?"),
    _e("pause_anytime", "accessibility", "Pause any time",
       "Let players pause at any moment, cutscenes included, and make sure timers, cooldowns and animations stop too, "
       "because real life interrupts and some players need breaks.",
       "Set `get_tree().paused = true` and give the pause menu `process_mode = Node.PROCESS_MODE_WHEN_PAUSED`.",
       snippet="get_tree().paused = true\nprocess_mode = Node.PROCESS_MODE_WHEN_PAUSED",
       base="Node", confidence="convention", aliases=["pause menu"],
       check="Can the game be paused everywhere, with everything frozen?",
       probes=[("direct", "Which process_mode lets a Godot 4 pause menu keep working while the SceneTree is paused?",
                ["PROCESS_MODE_WHEN_PAUSED", "when paused", "PROCESS_MODE_ALWAYS", "always"])]),
)

ENTRY = {e["id"]: e for e in CATALOG}


def entries(topic: str | None = None) -> list[dict]:
    """The catalog's entries, all of them or one topic's (by id or title, any case), in catalog order."""
    if topic is None:
        return list(CATALOG)
    t = _topic_id(topic)
    return [e for e in CATALOG if e["topic"] == t]


def _topic_id(topic: str) -> str:
    key = str(topic).strip().lower()
    for tid, title, _, _ in TOPICS:
        if key in (tid, title.lower()):
            return tid
    raise ValueError(f"Unknown topic {topic!r}; the topics are: {', '.join(TOPIC_IDS)}")


def feel_task_ids() -> list[str]:
    """The Godot suite tasks the catalog points to (`verified_by`), in catalog order, each once."""
    return list(dict.fromkeys(e["verified_by"] for e in CATALOG if e["verified_by"]))


def task_status(task_ids=None) -> dict[str, str]:
    """Where each task is: "live" (in godot.SUITE, so run_task can use it), "staged" (in godot_suite_next, waiting to
    be moved into the suite) or "missing" (not built yet)."""
    from . import godot as gd
    live = {t["id"] for t in gd.list_tasks()}
    out = {}
    for t in (feel_task_ids() if task_ids is None else task_ids):
        if t in live:
            out[t] = "live"
        elif (SUITE_NEXT / t / "task.json").is_file():
            out[t] = "staged"
        else:
            out[t] = "missing"
    return out


# ====================================================================================== checking the catalog


def snippet_script(e: dict) -> str:
    """What `verify_catalog` (and the tests) give Godot for an entry's snippet: its context declarations, then the
    snippet. `godot.check_script(..., extends_hint=e["base"], fragment=True)` wraps the statements in a function."""
    return (e.get("context") or "") + (e.get("snippet") or "")


_CODE = re.compile(r"`([^`]+)`")
_MEMBER = re.compile(r"\b([A-Z][A-Za-z0-9]*)\.([A-Za-z_][A-Za-z0-9_]*)")
_CLASS_WORD = re.compile(r"\b([A-Z][A-Za-z0-9]*(?:2D|3D))\b")
_CAMEL = re.compile(r"\b([A-Z][a-z0-9]+(?:[A-Z][a-z0-9]*)+)\b")       # two humps or more: TileMapLayer, ColorRect
_CODE_CLASS = re.compile(r"(?<![\w.])([A-Z][a-z][A-Za-z0-9]*)\b")       # a capitalised name inside code: Node
_DECLARES = re.compile(r"\b(?:enum|class|class_name|signal|func|var|const)\s+([A-Za-z_]\w*)")
_IDENT = re.compile(r"([a-z_][a-z0-9_]*)(?:\.([a-z_][a-z0-9_]*))?")
_CALL = re.compile(r"(?<![\w.])([a-z_][a-z0-9_]*)\s*\(")
_ASSIGN = re.compile(r"(?<![\w.])([a-z_][a-z0-9_]*)\s*[-+*/]?=(?!=)")    # floor_max_angle = …
_DOT = re.compile(r"(\b[a-z_][a-z0-9_]*|\))\s*\.\s*([a-z_][a-z0-9_]*)")
_SETTING = re.compile(r"^[a-z0-9_]+(?:/[a-z0-9_]+)+$")
_GODOT3_CLAUSE = re.compile(r"\bGodot 3\b")
BUILTIN_TYPES = frozenset({"Vector2", "Vector2i", "Vector3", "Vector3i", "Vector4", "Color", "Basis", "Transform2D",
                           "Transform3D", "Quaternion", "Rect2", "Rect2i", "AABB", "Plane", "Callable", "Signal",
                           "String", "StringName", "NodePath", "Array", "Dictionary", "RID", "Projection"})
# Family names the notes use in prose for "the 2D or the 3D class" (a CharacterBody, a RigidBody): not looked up as
# classes, and not flagged as Godot 3 there, although RigidBody and StaticBody were Godot 3 class names (in backticks
# they are flagged).
GENERIC_WORDS = frozenset({"CharacterBody", "RigidBody", "PhysicsBody", "StaticBody"})
GDSCRIPT_WORDS = frozenset({
    "if", "elif", "else", "for", "while", "match", "when", "break", "continue", "pass", "return", "class",
    "class_name", "extends", "is", "in", "as", "self", "super", "signal", "func", "static", "const", "enum", "var",
    "await", "preload", "assert", "breakpoint", "not", "and", "or", "true", "false", "null", "int", "float", "bool",
    "void"})


def _clauses(text: str) -> list[tuple[str, list[str], bool]]:
    """`text` cut into clauses at sentence ends, semicolons and brackets (outside backticks): [(the prose, [the
    backticked pieces in it], whether the clause speaks of Godot 3)]. A clause that names Godot 3 ("Godot 3's
    `interpolate` is gone") mentions old names on purpose, so they aren't looked up or flagged."""
    pieces: list[str] = []

    def keep(m):
        pieces.append(m.group(1))
        return f"\x00{len(pieces) - 1}\x00"

    out = []
    for cl in re.split(r"[;()]|(?<=[.!?])\s+", _CODE.sub(keep, text)):
        codes = [pieces[int(i)] for i in re.findall(r"\x00(\d+)\x00", cl)]
        out.append((re.sub(r"\x00\d+\x00", " ", cl), codes, bool(_GODOT3_CLAUSE.search(cl))))
    return out


def _code_classes(code: str) -> list[str]:
    """Class names in a backticked piece: the whole piece (`GPUParticles2D`), words ending in 2D/3D, and capitalised
    names (`event is InputEventJoypadButton`); not built-in types, ALL_CAPS constants or names the piece declares
    (`enum State`)."""
    declared = set(_DECLARES.findall(code))
    c = code.strip()
    words = ([c] if re.fullmatch(r"[A-Z][A-Za-z0-9]*", c) else []) + _CLASS_WORD.findall(c) + _CODE_CLASS.findall(c)
    return [w for w in dict.fromkeys(words)
            if w not in BUILTIN_TYPES and w not in declared and not re.fullmatch(r"[A-Z0-9]+", w)]


def _bare_names(e: dict) -> list[tuple[str, str]]:
    """The lower-case Godot names an entry's sentences use, as (name, receiver): receiver "" for a bare name or call
    (`spring_length`, `is_on_floor()`, `move_toward`), the variable for a member after a dot (`position.y` gives
    ("position", "") and ("y", "position")), "()" for a member of a call's result (`get_tree().create_timer`). Names
    the piece declares, GDScript keywords and names in a Godot 3 clause are left out."""
    out: list[tuple[str, str]] = []
    for field in ("godot", "statement"):
        for _, codes, g3 in _clauses(e[field]):
            if g3:
                continue
            for c in codes:
                c = c.strip()
                if _SETTING.match(c):
                    continue
                m = _IDENT.fullmatch(c)
                if m:
                    out.append((m.group(1), ""))
                    if m.group(2):
                        out.append((m.group(2), m.group(1)))
                    continue
                if "(" not in c and "=" not in c:
                    continue                                  # "enum State", "event is InputEventJoypadButton"
                declared = set(_DECLARES.findall(c)) | set(_DECLARES.findall(e.get("context") or ""))
                for name in _CALL.findall(c) + _ASSIGN.findall(c):
                    if name not in GDSCRIPT_WORDS and name not in declared:
                        out.append((name, ""))
                for recv, name in _DOT.findall(c):
                    if not re.match(r"[A-Z]", recv):
                        out.append((name, "()" if recv == ")" else recv))
    return [x for x in dict.fromkeys(out) if x[0] not in GDSCRIPT_WORDS]


def api_names(e: dict) -> dict:
    """The Godot names an entry's `godot` and `statement` sentences rely on:

    - "members": [(class, member)] from `Class.member` inside backticks;
    - "classes": class names in backticks or in code (`event is InputEventJoypadButton`), and in the prose words
      ending in 2D/3D (CharacterBody2D) or written in CamelCase with two humps or more (TileMapLayer, ColorRect).
      A one-word class in plain prose (Timer, Label) is only looked up in backticks: as an English word it can't
      be told from the class;
    - "settings": backticked project setting paths (`physics/common/physics_interpolation`);
    - "bare": lower-case names in backticks and the functions and members inline code calls (`spring_length`,
      `is_on_floor()`, `position.y`), as (name, receiver) pairs (see `_bare_names`).

    Built-in types (Vector2, Color…) aren't in ClassDB and are left out (snippets check those), as are family words
    (CharacterBody) and anything in a clause that names Godot 3 ("Godot 3's `interpolate` is gone")."""
    members, classes, settings = [], [], []
    for field in ("godot", "statement"):
        for prose, codes, g3 in _clauses(e[field]):
            if g3:
                continue
            for code in codes:
                c = code.strip()
                if _SETTING.match(c):
                    settings.append(c)
                    continue
                for cls, mem in _MEMBER.findall(c):
                    if cls not in BUILTIN_TYPES:
                        members.append((cls, mem))
                classes += _code_classes(c)
            classes += [w for w in _CLASS_WORD.findall(prose) + _CAMEL.findall(prose)]
    classes = [c for c in classes if c not in BUILTIN_TYPES and c not in GENERIC_WORDS]
    return {"members": list(dict.fromkeys(members)), "classes": list(dict.fromkeys(classes)),
            "settings": list(dict.fromkeys(settings)), "bare": _bare_names(e)}


def godot3_text(e: dict) -> list[dict]:
    """Godot 3 names in an entry's sentences, found by text (no Godot needed): godot.godot3_idioms on each backticked
    piece, Godot 3 function and member names (`instance()`, `translation`) used in one, and in the prose the Godot 3
    names that can't be English words (KinematicBody2D, rect_size). Clauses that name Godot 3 on purpose are
    skipped. Returns [{"field", "found", "hint"}]."""
    from . import godot as gd
    hits = []
    for field in ("statement", "godot"):
        for prose, codes, g3 in _clauses(e[field]):
            if g3:
                continue
            for c in codes:
                found = {h["found"]: h["hint"] for h in gd.godot3_idioms(c)}
                whole = _IDENT.fullmatch(c.strip())
                for name in ([whole.group(1)] if whole else []) + _CALL.findall(c):
                    if name in gd.GODOT3_RENAMES and name not in found:
                        found[name] = f"{name} is Godot 3: use {gd.GODOT3_RENAMES[name]}."
                hits += [{"field": field, "found": k, "hint": v} for k, v in found.items()]
            for w in re.findall(r"\b[A-Za-z_][A-Za-z0-9_]*\b", prose):
                if w in gd.GODOT3_RENAMES and w not in GENERIC_WORDS and (
                        "_" in w or re.search(r"\d", w) or _CAMEL.fullmatch(w)):
                    hits.append({"field": field, "found": w, "hint": f"{w} is Godot 3: use {gd.GODOT3_RENAMES[w]}."})
    return hits


def catalog_problems(catalog=None) -> list[str]:
    """What is wrong with the catalog's shape (empty when nothing is): missing or unknown fields, duplicate ids,
    unknown topics or confidence labels, statements without a reason or (in a numbers topic) without a number,
    snippets longer than MAX_SNIPPET_LINES or without a base class, probes that are malformed or whose `reject`
    would refuse one of their own expected answers, and Godot 3 names in the text (`godot3_text`). Whether the
    verified_by tasks exist is `task_status`'s job (they may not be built yet); whether the names exist in Godot 4 is
    `verify_catalog`'s."""
    from .evaluate import match
    catalog = CATALOG if catalog is None else catalog
    probs, seen = [], set()
    for i, e in enumerate(catalog):
        eid = e.get("id") or f"#{i}"
        if set(e) != set(FIELDS):
            probs.append(f"{eid}: fields {sorted(set(e) ^ set(FIELDS))} missing or unknown")
        if not re.fullmatch(r"[a-z][a-z0-9_]*", str(e.get("id") or "")):
            probs.append(f"{eid}: the id must be lower_snake_case")
        if eid in seen:
            probs.append(f"{eid}: duplicate id")
        seen.add(eid)
        if e.get("topic") not in TOPIC_IDS:
            probs.append(f"{eid}: unknown topic {e.get('topic')!r}")
        if e.get("confidence") not in CONFIDENCE:
            probs.append(f"{eid}: confidence must be one of {CONFIDENCE}")
        for k in ("subject", "statement", "godot", "check"):
            if not str(e.get(k) or "").strip():
                probs.append(f"{eid}: {k} is empty")
        st = str(e.get("statement") or "")
        if not WHY.search(st):
            probs.append(f"{eid}: the statement doesn't say why (no because/so/since/otherwise/which)")
        if e.get("topic") in NUMBER_TOPICS and not e.get("qualitative") and not re.search(r"\d", st):
            probs.append(f"{eid}: a {e['topic']} statement needs its number or range (or qualitative=True)")
        if not st.rstrip().endswith("."):
            probs.append(f"{eid}: the statement should be one sentence ending with a full stop")
        if str(e.get("check") or "").strip() and "?" not in e["check"]:
            probs.append(f"{eid}: the check should be a question")
        if e.get("snippet"):
            if len(e["snippet"].strip().split("\n")) > MAX_SNIPPET_LINES:
                probs.append(f"{eid}: the snippet is longer than {MAX_SNIPPET_LINES} lines")
            if not e.get("base"):
                probs.append(f"{eid}: a snippet needs the base class it runs in")
        elif e.get("base") or e.get("context"):
            probs.append(f"{eid}: base/context without a snippet")
        for p in e.get("probes") or []:
            if not (p.get("question") or "").strip().endswith("?") or not p.get("expect"):
                probs.append(f"{eid}: probe {p.get('question')!r} needs a question and expected answers")
            if p.get("family") not in ("direct", "paraphrase", "reverse", "cloze", "chat"):
                probs.append(f"{eid}: probe family {p.get('family')!r} isn't a knowledge family")
            if not isinstance(p.get("reject", []), list):
                probs.append(f"{eid}: probe {p.get('question')!r}: reject must be a list")
            refused = [x for x in p.get("expect") or [] if not match(x, p["expect"], p.get("reject") or [])]
            if refused:
                probs.append(f"{eid}: probe {p.get('question')!r}: its reject list refuses the expected answer(s) "
                             f"{refused}")
        if all(isinstance(e.get(k), str) for k in ("statement", "godot")):
            for h in godot3_text(e):
                probs.append(f"{eid}: Godot 3 name in the {h['field']} sentence: {h['hint']}")
    return probs


def inline_code(e: dict) -> list[str]:
    """The pieces of GDScript inside backticks in an entry's `godot` sentence that are calls or assignments
    (`is_on_floor()`, `floor_max_angle = deg_to_rad(45.0)`); bare names and setting paths are left to `api_names`."""
    return [c for c in _CODE.findall(e["godot"]) if ("(" in c or "=" in c) and not _SETTING.match(c.strip())]


def _check_groups(gd, binary, items: list[tuple[dict, str, str]], timeout: float, lenient: bool) -> list:
    """check_many over (entry, code, base) items, one Godot run per base class (check_many takes one extends_hint);
    returns [(entry, code, result)] in the order given."""
    out: dict[int, tuple] = {}
    for base in dict.fromkeys(b for _, _, b in items):
        idx = [i for i, (_, _, b) in enumerate(items) if b == base]
        res = gd.check_many([items[i][1] for i in idx], godot=binary, extends_hint=base, fragment=True,
                            timeout=timeout, lenient=lenient)
        out.update({i: (items[i][0], items[i][1], r) for i, r in zip(idx, res)})
    return [out[i] for i in range(len(items))]


_BUILTIN_FOR_MEMBERS = ("Vector2", "Vector2i", "Vector3", "Vector3i", "Vector4", "Color", "Basis", "Transform2D",
                        "Transform3D", "Quaternion", "Rect2", "Rect2i", "AABB", "Plane", "Projection", "String",
                        "StringName", "NodePath", "Array", "Callable", "Signal", "float", "int",
                        "PackedStringArray", "PackedVector2Array", "PackedVector3Array")

# One Godot run answers every name lookup. A name used on its own (`spring_length`, `is_on_floor()`) counts when a
# class the note names (or its base) has it, or a script extending the base compiles with `var _v = name` (global
# functions such as move_toward); only a note that names no class at all falls back to "some ClassDB class has it"
# ("ok:Class"). A member on a variable (`dir.x`, `velocity.move_toward(...)`), whose type the sentence doesn't give,
# counts when some class or built-in type has it ("ok:Vector2"; not Dictionary, which takes any `d.key`), except that
# a variable named like a class (`tween.x`, `tile_set.x`) must be that class.
_NAMES_GD = """extends SceneTree

var LOWER := {}
var ALL := {}

func _has(cls: String, m: String) -> bool:
	if not ClassDB.class_exists(cls):
		return false
	if ClassDB.class_has_method(cls, m) or ClassDB.class_has_signal(cls, m) or ClassDB.class_has_integer_constant(cls, m) or ClassDB.class_has_enum(cls, m):
		return true
	for x in ClassDB.class_get_method_list(cls):
		if x.name == m:
			return true
	for p in ClassDB.class_get_property_list(cls):
		if p.name == m:
			return true
	return false

func _compiles(src: String) -> bool:
	var s := GDScript.new()
	s.source_code = src
	return s.reload() == OK

func _anywhere(m: String) -> String:
	if ALL.is_empty():
		for c in ClassDB.get_class_list():
			for x in ClassDB.class_get_method_list(c, true):
				if not ALL.has(x.name):
					ALL[x.name] = c
			for p in ClassDB.class_get_property_list(c, true):
				if not ALL.has(p.name):
					ALL[p.name] = c
			for s in ClassDB.class_get_signal_list(c, true):
				if not ALL.has(s.name):
					ALL[s.name] = c
			for k in ClassDB.class_get_integer_constant_list(c, true):
				if not ALL.has(k):
					ALL[k] = c
	return ALL.get(m, "")

func _bare(m: String, recv: String, cands: Array, base: String) -> String:
	var typed: String = LOWER.get(recv.replace("_", "").to_lower(), "") if recv != "" and recv != "()" else ""
	if typed != "":
		return "ok" if _has(typed, m) else "no such member of " + typed
	for c in cands:
		if _has(c, m):
			return "ok"
	var b := base if base != "" and ClassDB.class_exists(base) else "Node"
	if recv == "" and _compiles("extends %s\\nfunc _f() -> void:\\n\\tvar _v = %s\\n" % [b, m]):
		return "ok"
	if recv == "" and not cands.is_empty():
		return "not a member of %s (the classes this note names) or a global function" % ", ".join(cands)
	var owner := _anywhere(m)
	if owner != "":
		return "ok:" + owner
	for t in BUILTINS:
		if _compiles("extends RefCounted\\nfunc _f(v: %s) -> void:\\n\\tvar _v = v.%s\\n" % [t, m]):
			return "ok:" + t
	return "no such name"

func _initialize() -> void:
	for c in ClassDB.get_class_list():
		LOWER[c.to_lower()] = c
	for it in ITEMS:
		var res := "no such class"
		if it[0] == "setting":
			res = "ok" if ProjectSettings.has_setting(it[1]) else "no such setting"
		elif it[0] == "bare":
			res = _bare(it[1], it[2], it[3], it[4])
		elif ClassDB.class_exists(it[1]):
			res = "ok" if it[0] == "class" or _has(it[1], it[2]) else "no such member"
		print("FEELNAME ", res)
	quit(0)
"""


def _name_items(catalog) -> tuple[list[list], list[tuple]]:
    """(the lookups for _NAMES_GD, [(entry id, shown name, kind)] in the same order)."""
    items, owners = [], []
    for e in catalog:
        names = api_names(e)
        cands = list(dict.fromkeys(([e["base"]] if e.get("base") else []) + names["classes"]
                                   + [c for c, _ in names["members"]]))
        for cls, mem in names["members"]:
            items.append(["member", cls, mem])
            owners.append((e["id"], f"{cls}.{mem}", "member"))
        for cls in names["classes"]:
            items.append(["class", cls, ""])
            owners.append((e["id"], cls, "class"))
        for s in names["settings"]:
            items.append(["setting", s, ""])
            owners.append((e["id"], s, "setting"))
        for name, recv in names["bare"]:
            items.append(["bare", name, recv, cands, e.get("base") or ""])
            owners.append((e["id"], name if recv in ("", "()") else f"{recv}.{name}", "bare"))
    return items, owners


def verify_catalog(godot: str | None = None, report: dict | None = None, timeout: float = 120.0,
                   catalog=None) -> dict:
    """Run the catalog (default CATALOG) through a real Godot 4:

    - every snippet is parse-checked strictly: its context, then the snippet, `fragment=True`, its base class;
    - every inline piece of code in the `godot` sentences (`inline_code`) is parse-checked the same way but leniently,
      because such pieces name things from the sentence (`duration`, a method of another node): syntax errors and
      wrong argument counts still fail, a name the piece doesn't define doesn't. Untyped receivers aren't checked by
      that parse (`tween.interpolate_property(...)` passes it), so the names they call are looked up below;
    - every Godot name the sentences mention (`api_names`) is looked up, in one Godot run: `Class.member` pairs and
      class names in ClassDB, setting paths in ProjectSettings, and each lower-case name. A name used on its own
      (`spring_length`, `is_on_floor()`) must belong to the note's base class or a class it names, or be a global
      function; only a note that names no class at all accepts it on any class. A member on a variable
      (`dir.x`, `velocity.move_toward(...)`) may belong to any class or built-in type, except that a variable named
      like a class (`tween.x`, `curve.x`) must be that class. "found_on" says where a name was found when it wasn't
      on a class the note names;
    - the text is scanned for Godot 3 names (`godot3_text`) as well.

    What isn't checked: one-word class names in plain prose (Timer, Label; only in backticks), and names in a clause
    that names Godot 3 on purpose.

    Returns the report (filled in place) with "godot_version", "ok", "snippets" and "inline" ([{"id", "code", "ok",
    "errors", "godot3"}]), "names" ([{"id", "name", "kind", "ok", "why", "found_on"?}]) and "godot3_text" ([{"id",
    "field", "found", "hint"}]). Raises godot.GodotError (GodotNotFound) when there is no Godot 4 to run."""
    from . import godot as gd
    catalog = CATALOG if catalog is None else list(catalog)
    rep = _report(report)
    binary = gd._godot(godot)
    version = gd._probe(binary) or "unknown"
    short = gd._short_version(version)
    out = {"godot_version": version, "snippets": [], "inline": [], "names": [], "godot3_text": []}
    for kind, lenient, items in (
            ("snippets", False, [(e, snippet_script(e), e["base"]) for e in catalog if e["snippet"]]),
            ("inline", True, [(e, (e.get("context") or "") + c, e["base"] or "auto")
                              for e in catalog for c in inline_code(e)])):
        for e, code, r in _check_groups(gd, binary, items, timeout, lenient):
            ok = r["ok"] and not r["godot3"]
            shown = code[len(e.get("context") or ""):]
            out[kind].append({"id": e["id"], "code": shown, "ok": ok, "errors": r["errors"], "godot3": r["godot3"]})
            _count(rep, f"{kind} checked")
            if not ok:
                _note(rep, f"{e['id']}: {'the snippet' if kind == 'snippets' else repr(shown)} doesn't pass Godot "
                           f"{short}: " + "; ".join(str(x.get("message") or x.get("hint"))
                                                    for x in r["errors"] + r["godot3"]))
    items, owners = _name_items(catalog)
    script = _NAMES_GD.replace("var LOWER := {}", f"var LOWER := {{}}\nvar ITEMS: Array = {json.dumps(items)}\n"
                                                  f"var BUILTINS: Array = {json.dumps(list(_BUILTIN_FOR_MEMBERS))}", 1)
    with gd._Project() as proj:
        proj.write("names.gd", script)
        run = gd._run([binary, "--headless", "--path", str(proj.dir), "--script", "res://names.gd"], proj, timeout)
    verdicts = re.findall(r"^FEELNAME (.+?)\s*$", run["output"], re.M)
    if len(verdicts) != len(owners):
        _error(rep, "verify names", RuntimeError(f"Godot answered {len(verdicts)} of {len(owners)} name lookups "
                                                 f"({'timed out' if run['timed_out'] else 'exit ' + str(run['code'])})"))
    for (eid, name, kind), v in zip(owners, verdicts + ["not checked (Godot stopped)"] * (len(owners) - len(verdicts))):
        ok = v == "ok" or v.startswith("ok:")
        rec = {"id": eid, "name": name, "kind": kind, "ok": ok, "why": None if ok else v}
        if v.startswith("ok:"):
            rec["found_on"] = v[3:]
        out["names"].append(rec)
        if not ok:
            _note(rep, f"{eid}: {name}: {v} in Godot {short}")
    for e in catalog:
        for h in godot3_text(e):
            out["godot3_text"].append({"id": e["id"], **h})
            _note(rep, f"{e['id']}: Godot 3 name in the {h['field']} sentence: {h['hint']}")
    _count(rep, "names checked", len(owners))
    out["ok"] = all(x["ok"] for k in ("snippets", "inline", "names") for x in out[k]) and not out["godot3_text"]
    rep.update(out)
    return rep


# ====================================================================================== text for people and models


def checklist(topic: str | None = None) -> str:
    """A plain-text game-feel review checklist (the 3Cs and juice first), for a model or a person to go through
    against a game: one yes/no question per catalog entry, with the Godot task that can check it where there is one.
    `topic` limits it to one topic (by id or title)."""
    topics = [_topic_id(topic)] if topic is not None else list(TOPIC_IDS)
    lines = ["Game feel review: the 3Cs (character, camera, controls), feedback and juice, then readability, physics, "
             "performance, levels and accessibility." if topic is None else
             f"Game feel review: {TOPIC_TITLE[topics[0]]}.",
             "For each item, find the answer in the code or by playing, and write down the number you found (seconds, "
             "frames, degrees). [Godot: task] means a Periscope Godot suite task proves the pattern on Godot 4. The "
             "task fixes its own numbers, scene and names, so it won't grade this game's script: to check this game, "
             "compare its code with the pattern, or write the pattern to the task's prompt and run that. The other "
             "items need a playtest or a look at the code.", ""]
    for t in topics:
        _, title, _, blurb = next(x for x in TOPICS if x[0] == t)
        lines.append(f"{title.upper()}: {blurb}")
        for e in entries(t):
            tag = f"  [Godot: {e['verified_by']}]" if e["verified_by"] else ""
            lines.append(f"[ ] {e['check']}{tag}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def render_markdown() -> str:
    """The whole catalog as Markdown, by topic: the Vision game-feel skill's reference.md is exactly this text (the
    tests compare them), so regenerate the file from here after changing the catalog."""
    live = sum(1 for e in CATALOG if e["verified_by"])
    out = ["# Game feel and the 3Cs: reference", "",
           f"{len(CATALOG)} notes on how a game feels to play, each with the number that matters, why it matters, and "
           f"how to do it in Godot 4. Generated from Periscope's game-feel catalog (`periscope/packs/game_feel.py`); "
           f"edit the catalog, not this file.", "",
           "Confidence: " + "; ".join(f"**{k}**: {v}" for k, v in CONFIDENCE_MEANING.items()) + ".", "",
           f"{live} notes name a Godot suite task that proves the pattern on Godot 4. "
           f"`python -m periscope.packs godot run TASK FILE.gd` grades a script written to that task's prompt; the "
           f"task fixes its own numbers, scene and names, so it won't grade a game's own script. "
           f"{sum(1 for e in CATALOG if e['snippet'])} notes have a snippet; snippets assume the declarations shown "
           f"with them.", ""]
    out.append("Topics: " + ", ".join(f"[{title}](#{title.lower().replace(' ', '-')})" for _, title, _, _ in TOPICS)
               + ".")
    for t, title, _, blurb in TOPICS:
        group = entries(t)
        out += ["", f"## {title}", "", f"{blurb[0].upper() + blurb[1:]}.", ""]
        for e in group:
            meta = e["confidence"] + (f"; Godot task `{e['verified_by']}`" if e["verified_by"] else "")
            out.append(f"- **{e['subject']}** ({meta}). {e['statement']}")
            out.append(f"  Godot 4: {e['godot']}")
            if e["snippet"]:
                if e["context"]:
                    out.append("  Assumes: " + "; ".join(f"`{ln}`" for ln in e["context"].strip().split("\n")))
                out.append("  ```gdscript")
                out += [f"  {ln}" for ln in e["snippet"].split("\n")]
                out.append("  ```")
    return "\n".join(out) + "\n"


def write_reference(path: str | Path) -> Path:
    """Write `render_markdown()` to `path` (the skill's reference.md) and return the path."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(render_markdown(), encoding="utf-8")
    return p


# ====================================================================================== the pack


def fact_id(entry_id: str) -> str:
    return f"f-feel-{entry_id}"


CONTENT = ("subject", "statement", "aliases", "kind", "claim", "godot_how", "snippet", "snippet_base",
           "snippet_context", "topic", "check", "verified_by", "basis", "confidence", "tags", "source")
# What a confirmation approves: when the catalog changes one of these, a confirmation made before the change no
# longer covers the text (or the Godot task behind it), so the fact goes back to "proposed".
REVIEWED = ("subject", "statement", "claim", "godot_how", "snippet", "snippet_base", "snippet_context", "verified_by")
COMPARED = CONTENT + ("status", "status_reason", "verified", "confirmed_by", "feel")


def _hash(rec: dict) -> str:
    return hashlib.sha1(json.dumps({k: rec.get(k) for k in CONTENT}, sort_keys=True,
                                   ensure_ascii=False).encode("utf-8")).hexdigest()[:16]


def _edited(f: dict) -> bool:
    """Whether a catalog fact in a pack was edited after the catalog wrote it (its content no longer matches the hash
    it was written with)."""
    return isinstance(f.get("feel"), dict) and _hash(f) != f["feel"].get("hash")


def fact_record(e: dict) -> dict:
    """The pack fact for a catalog entry, before its status is decided: the statement followed by "Godot 4: …" (what
    retrieval shows a model), with the parts kept apart too (claim, godot_how, snippet)."""
    rec = {"id": fact_id(e["id"]), "subject": e["subject"], "relation": "", "object": "",
           "statement": f"{e['statement']} Godot 4: {e['godot']}", "aliases": list(e["aliases"]), "kind": "new",
           "source": {"kind": "curated", "ref": REF, "topic": e["topic"], "entry": e["id"]},
           "confidence": CONFIDENCE_SCORE[e["confidence"]], "basis": e["confidence"],
           "tags": ["game-feel", e["topic"]], "topic": e["topic"], "claim": e["statement"], "godot_how": e["godot"],
           "snippet": e["snippet"], "snippet_base": e["base"], "snippet_context": e["context"],
           "check": e["check"], "verified_by": e["verified_by"]}
    rec["feel"] = {"entry": e["id"], "catalog": CATALOG_VERSION, "hash": _hash(rec)}
    return rec


def _find_pack(store, name: str) -> Pack | None:
    for p in store.list():
        if p.name == name:
            return p
    return None


def _usable(question: str, expect: list[str]) -> tuple[list[str], str]:
    """(the expected answers a probe can be graded on, "" or why none is left): `evaluate.match` must be able to find
    each one, and it must not be in the question already (an answer that only repeats the question would pass)."""
    from .evaluate import match
    from .tests_build import _gradable
    gradable = [x for x in expect if x and _gradable(x)]
    if not gradable:
        return [], "no expected answer can be graded (punctuation only)"
    hidden = [x for x in gradable if not match(question, [x])]
    if not hidden:
        return [], "every expected answer is given away in the question"
    return hidden, ""


EDITED_NO_PROBES = "fact edited by you: the catalog's questions test the catalog's text, not your edit"


def probes_for(facts: list[dict], seed: int = 1, control_frac: float = 0.1, report: dict | None = None) -> list[dict]:
    """Deterministic test questions for the catalog facts given (pack records with "feel"): each entry's `probes`,
    with ids "p-feel-<entry>-<n>", recipe PROBE_RECIPE, the entry's `reject` phrases and `control` from
    tests_build.pick_controls. Expected answers a question gives away are left out; a probe with none left is dropped
    (in `report`). A fact you edited gets no catalog probes (dropped with EDITED_NO_PROBES as the reason): they would
    grade an answer that matches your text as wrong; write your own probes for it."""
    from .tests_build import pick_controls
    rep = _report(report)
    ours = [f for f in facts if isinstance(f.get("feel"), dict) and f["feel"].get("entry") in ENTRY]
    with_probes = []
    for f in ours:
        if not ENTRY[f["feel"]["entry"]]["probes"]:
            continue
        if _edited(f):
            _drop(rep, EDITED_NO_PROBES, "game-feel probes", {"fact": f["id"], "statement": f.get("statement")})
            continue
        with_probes.append(f)
    controls = pick_controls(with_probes, seed=seed, control_frac=control_frac)
    out = []
    for f in with_probes:
        e = ENTRY[f["feel"]["entry"]]
        for n, p in enumerate(e["probes"], 1):
            expect, why = _usable(p["question"], p["expect"])
            if why:
                _drop(rep, why, "game-feel probes", {"entry": e["id"], "question": p["question"]})
                continue
            if len(expect) < len(p["expect"]):
                _note(rep, f"probe {e['id']}-{n}: {len(p['expect']) - len(expect)} expected answer(s) left out "
                           f"(given away by the question or not gradable)")
            out.append({"id": f"p-feel-{e['id']}-{n}", "fact_id": f["id"], "family": p["family"],
                        "question": p["question"], "expect": expect, "reject": list(p.get("reject") or []),
                        "control": f["id"] in controls, "recipe": PROBE_RECIPE, "seed": seed, "topic": e["topic"]})
    rep["controls"] = sorted(controls)
    return out


def _reference_verdicts(refs: dict | None, unchecked: dict | None = None) -> tuple[dict, dict]:
    """From a suite_seed report: ({task: what Godot showed} for tasks whose references all behaved, {task: what went
    wrong} for tasks whose references didn't).

    A task is verified only when Godot judged every reference it has and each did what the suite says: the good
    script and every alternate passed, the bad script and every other bad script failed, and suite_seed listed no
    problem for it. A task is broken when Godot judged a reference that misbehaved (an other bad script that passes
    means the harness can't catch that mistake; an alternate that fails means it judges code shape, not behaviour),
    when suite_seed listed a problem, or when there is no bad script. A task Godot couldn't judge (its run errored,
    Periscope refused a call, or the test doesn't work on this Godot) is in neither; `unchecked`, when given, gets
    {task: why}."""
    good, broken = {}, {}
    unchecked = {} if unchecked is None else unchecked
    if not refs or not refs.get("verified"):
        return good, broken
    listed: dict[str, list[str]] = {}
    for p in refs.get("suite_problems") or []:
        if isinstance(p, dict) and p.get("task"):
            listed.setdefault(p["task"], []).append(str(p.get("problem") or "a reference didn't behave"))
    for tid, info in (refs.get("tasks") or {}).items():
        g, b = info.get("good"), info.get("bad")
        problems = list(dict.fromkeys([str(x) for x in info.get("problems") or []] + listed.get(tid, [])))
        if info.get("error"):
            unchecked[tid] = str(info["error"])
            continue
        if not isinstance(g, dict) or "ok" not in g:
            unchecked[tid] = "Godot didn't run its good reference"
            continue
        runs = ([(g, True)] + [(a, True) for a in info.get("alternates") or []] + ([(b, False)] if b else [])
                + [(o, False) for o in info.get("other_bad") or []])
        wrong, unjudged = [], []
        for r, should_pass in runs:
            name = (r or {}).get("file") or "a reference"
            if not isinstance(r, dict) or "ok" not in r:
                unjudged.append(f"{name} wasn't run")
            elif r.get("judged") is False:
                unjudged.append(f"Godot couldn't judge {name}"
                                + (f" ({r['environment_error']})" if r.get("environment_error") else ""))
            elif bool(r["ok"]) != should_pass:
                wrong.append(f"{name} should pass every check but failed" if should_pass else
                             f"{name} should fail a check but passed every one")
        if b is None:
            broken[tid] = "the task has no bad reference script, so Godot can't show the mistake is caught"
        elif wrong:
            broken[tid] = "; ".join(problems) or "; ".join(wrong)
        elif unjudged:
            unchecked[tid] = "; ".join(unjudged)
        elif problems:
            broken[tid] = "; ".join(problems)
        else:
            good[tid] = {"by": "godot", "task": tid, "version": refs.get("godot_version"), "good": g["file"],
                         "bad": b["file"], "good_summary": g.get("summary"), "bad_failed": list(b.get("failed") or []),
                         "alternates_passed": [a["file"] for a in info.get("alternates") or []],
                         "other_bad_failed": [o["file"] for o in info.get("other_bad") or []]}
    return good, broken


def _license_meta(pack, rep: dict) -> dict:
    """The pack.json changes for the notes' licence and attribution, merged the way godot_docs does it: the notes'
    attribution is added to whatever attribution is there; the licence is set only when it is blank, "private" or
    already ours. A pack holding material from personal copies of books keeps its licence (it still isn't exported
    unless forced), and so does a pack whose licence you set (the docs' CC BY, say); each case is noted."""
    meta = pack.meta
    old = meta.get("attribution")
    attribution = dict(old) if isinstance(old, dict) else ({"earlier": old} if isinstance(old, str) and old else {})
    attribution.update(ATTRIBUTION)
    want = {"attribution": attribution}
    lic_key = "licence" if "licence" in meta and "license" not in meta else "license"
    lic = str(meta.get(lic_key) or "").strip()
    if holds_personal_copies(meta):
        _note(rep, f"game feel: {pack.name!r} holds material from personal copies of books, so its licence "
                   f"({lic or 'personal-copy'}) is kept; the notes' attribution is added")
    elif lic.lower() in ("", "private", LICENSE.lower()):
        want[lic_key] = LICENSE
    else:
        _note(rep, f"game feel: {pack.name!r} keeps the licence it has ({lic}); the notes' attribution is added")
    return want


def seed_pack(store, name: str = PACK_NAME, confirm: bool = False, report: dict | None = None,
              with_references: bool = True, godot: str | None = None, *, seed: int = 1,
              control_frac: float = 0.1, timeout: float | None = None) -> Pack:
    """Create (or bring up to date) the game-feel pack in `store` and return it. See the module docstring.

    1. With `with_references`: the reference answers of the feel tasks in the Godot suite become behaviours
       (`suite_seed.seed_reference_behaviours`, Godot from `godot` or godot.find_godot()). Tasks that aren't in the
       suite yet are listed in `report["tasks_missing"]` (staged in godot_suite_next, or not built), and if suite_seed
       can't be imported that is noted and the facts carry on without it.
    2. One fact per catalog entry. Status:
       - `confirm=True`: "confirmed", marked `confirmed_by: "user"`, so no later Godot run withdraws it;
       - the entry's task is in the suite and Godot just judged all its references as the suite says
         (`_reference_verdicts`): "confirmed", with `verified` saying which Godot;
       - already confirmed: stays confirmed, except that a confirmation that rests on Godot alone is withdrawn when
         Godot just found its task's references broken, and any confirmation made before the catalog changed the
         note's text (`REVIEWED`) is withdrawn until you confirm the new text (report "reopened");
       - otherwise "proposed", with the reason in `status_reason`.
       Godot can't tell a fact you confirmed by hand from one it confirmed itself when it had confirmed it first
       (confirming an already confirmed fact changes nothing in the pack); `confirmed_by` marks the facts that
       `confirm=True` confirmed.
    3. Probes for the catalog facts in the pack (not the rejected ones, not the ones you edited), written to
       tests/probes.jsonl with the probes other tools wrote, plus tests_build's regression set if there's none yet;
       the controls go in pack.json. The licence and attribution are merged into pack.json (`_license_meta`).

    `report` gets the usual counts/dropped/errors/notes and: "facts_added", "facts_updated", "facts_unchanged"
    (counts), "added", "updated" (fact ids), "kept_your_edits", "left_rejected", "already_in_pack" ([{"entry",
    "same_as"}]), "confirmed" (fact ids), "proposed" ([{"id", "reason"}]), "reopened" (fact ids), "tasks" ({task:
    "live"|"staged"|"missing"}), "tasks_missing", "references" (suite_seed's report, or None), "probes", "controls"."""
    rep = _report(report)
    pack = _find_pack(store, name)
    if pack is None:
        pack = store.create(name, by=ADDED_BY, description="Game feel and the 3Cs (character, camera, controls): "
                            "game-design craft with a Godot 4 way to do each, plus Godot-checked reference answers.")

    # 1. reference behaviours for the feel tasks
    tasks = feel_task_ids()
    status = task_status(tasks)
    rep["tasks"] = status
    rep["tasks_missing"] = [{"task": t, "why": ("staged in godot_suite_next, not in the live Godot suite yet"
                                                if s == "staged" else "no such Godot task yet")}
                            for t, s in status.items() if s != "live"]
    for m in rep["tasks_missing"]:
        _note(rep, f"game feel: task {m['task']} isn't run: {m['why']}")
    refs, refs_why = None, None
    if not with_references:
        refs_why = "with_references=False: the Godot tasks' references weren't run"
    else:
        try:
            from . import suite_seed
        except ImportError as exc:
            refs_why = f"suite_seed isn't available ({exc}), so no reference answers were added or run"
            _note(rep, f"game feel: {refs_why}")
        else:
            live = [t for t in tasks if status[t] == "live"]
            sub: dict = {}
            kw = {} if timeout is None else {"timeout": timeout}
            try:
                refs = suite_seed.seed_reference_behaviours(pack, task_ids=live, godot=godot, report=sub, **kw)
            except Exception as exc:  # noqa: BLE001 - recorded; the facts are still written
                _error(rep, "reference behaviours", exc)
                refs, refs_why = None, f"the reference answers couldn't be added: {exc}"
            if refs is not None and not refs.get("verified"):
                refs_why = refs.get("why_not_verified") or "Godot didn't run the references"
    rep["references"] = refs
    unchecked: dict = {}
    verified, broken = _reference_verdicts(refs, unchecked)

    # 2. facts
    at = now_iso()
    allf = pack.all_facts()
    by_id = {f.get("id"): i for i, f in enumerate(allf)}
    others = {fact_key(f): f.get("id") for f in allf if not str(f.get("id", "")).startswith("f-feel-")}
    for k in ("facts_added", "facts_updated", "facts_unchanged"):
        rep[k] = 0
    rep.update({"added": [], "updated": [], "kept_your_edits": [], "left_rejected": [], "already_in_pack": [],
                "confirmed": [], "proposed": [], "reopened": []})
    changed = False
    for e in CATALOG:
        rec = fact_record(e)
        fid, task = rec["id"], e["verified_by"]
        i = by_id.get(fid)
        old = allf[i] if i is not None else None
        if old is None and fact_key(rec) in others:
            rep["already_in_pack"].append({"entry": e["id"], "same_as": others[fact_key(rec)]})
            continue
        if old is not None and old.get("status") == "rejected":
            rep["left_rejected"].append(fid)
            continue
        if old is not None and _edited(old):
            rep["kept_your_edits"].append(fid)
            (rep["confirmed"].append(fid) if old.get("status") == "confirmed"
             else rep["proposed"].append({"id": fid, "reason": old.get("status_reason") or "edited by you"}))
            continue
        old_verified = (old or {}).get("verified") if isinstance((old or {}).get("verified"), dict) else None
        was_confirmed = old is not None and old.get("status") == "confirmed"
        by_user = was_confirmed and old.get("confirmed_by") == "user"
        godot_only = was_confirmed and not by_user and (old_verified or {}).get("by") == "godot"
        text_changed = old is not None and any(old.get(k) != rec.get(k) for k in REVIEWED)
        old_ver_holds = bool(old_verified) and old_verified.get("task") == task and task not in broken
        st, ver, who, reason = "proposed", None, None, None
        if confirm:
            st, who = "confirmed", "user"
            ver = verified.get(task) or (old_verified if old_ver_holds else None)
        elif task in verified:
            st, ver = "confirmed", verified[task]
            who = "user" if by_user and not text_changed else None
        elif was_confirmed and text_changed:
            reason = (f"the catalog changed this note's text since {'Godot' if godot_only else 'you'} confirmed it"
                      + (" and Godot didn't re-check it this run" if godot_only else "")
                      + "; read the new text and confirm it again")
            rep["reopened"].append(fid)
        elif was_confirmed and not godot_only:
            st, who = "confirmed", ("user" if by_user else None)
            ver = old_verified if old_ver_holds else None
            if task in broken:
                _note(rep, f"game feel: {fid} stays confirmed because you confirmed it, although Godot found the "
                           f"{task} task's references broken this run ({broken[task]})")
        elif godot_only and old_ver_holds:
            st, ver = "confirmed", old_verified
        elif godot_only and task not in broken:
            reason = (f"Godot confirmed it by running the {old_verified.get('task')} task, which no longer checks "
                      f"this note")
        elif task in broken:
            reason = (f"Godot ran the {task} task's references and they don't behave as the suite says "
                      f"({broken[task]}), so it can't confirm this note")
        elif task and status.get(task) != "live":
            reason = (f"the Godot task {task} that checks this isn't in the suite yet "
                      f"({'staged' if status.get(task) == 'staged' else 'not built'}); review it yourself meanwhile")
        elif task and task in unchecked:
            reason = f"Godot couldn't judge the {task} task's references this time: {unchecked[task]}"
        elif task and refs_why:
            reason = f"Godot didn't run the {task} task's references this time: {refs_why}"
        elif task:
            reason = f"Godot couldn't check the {task} task's references this time"
        else:
            reason = "a curated note: read it and confirm it if it matches your game (only confirmed facts are " \
                     "tested, served or compiled)"
        rec["status"] = st
        if reason:
            rec["status_reason"] = reason
        if ver:
            rec["verified"] = ver
        if who:
            rec["confirmed_by"] = who
        if old is None:
            new = pack.normalize_fact({**rec, "created": at}, ADDED_BY)
            allf.append(new)
            by_id[fid] = len(allf) - 1
            rep["facts_added"] += 1
            rep["added"].append(fid)
            changed = True
        elif all(old.get(k) == rec.get(k) for k in COMPARED):
            rep["facts_unchanged"] += 1
        else:
            merged = {**old, **rec, "id": fid, "updated": at}
            for k in ("status_reason", "verified", "confirmed_by"):
                if k not in rec:
                    merged.pop(k, None)
            allf[i] = merged
            rep["facts_updated"] += 1
            rep["updated"].append(fid)
            changed = True
        (rep["confirmed"].append(fid) if st == "confirmed" else rep["proposed"].append({"id": fid, "reason": reason}))
    if rep["already_in_pack"]:
        _note(rep, f"game feel: {len(rep['already_in_pack'])} note(s) weren't added because the pack already has the "
                   f"same fact under another id")
    if rep["kept_your_edits"]:
        _note(rep, f"game feel: {len(rep['kept_your_edits'])} fact(s) you edited were left as you have them, and the "
                   f"catalog's probes for them were left out (they test the catalog's text, not yours)")
    if rep["reopened"]:
        _note(rep, f"game feel: {len(rep['reopened'])} confirmed note(s) went back to proposed because the catalog "
                   f"changed their text since they were confirmed: {', '.join(rep['reopened'])}")
    if changed:
        pack._write_jsonl("facts.jsonl", allf)
        pack.touch(ADDED_BY, f"game-feel notes: {rep['facts_added']} added, {rep['facts_updated']} updated; "
                             f"{len(rep['confirmed'])} confirmed, {len(rep['proposed'])} proposed")
    for k in ("facts_added", "facts_updated", "facts_unchanged"):
        if rep[k]:
            _count(rep, k, rep[k])

    # 3. pack.json and probes
    info = {"catalog_version": CATALOG_VERSION, "entries": len(CATALOG),
            "topics": {t: sum(1 for e in CATALOG if e["topic"] == t) for t in TOPIC_IDS}, "tasks": tasks}
    want = {**_license_meta(pack, rep), "game_feel": info}
    diff = {k: v for k, v in want.items() if pack.meta.get(k) != v}
    if diff:
        pack.set_meta(by=ADDED_BY, **diff)
    current = [f for f in pack.all_facts() if f.get("status") != "rejected" and str(f.get("id", "")).startswith("f-feel-")]
    probes = probes_for(current, seed=seed, control_frac=control_frac, report=rep)
    rep["probes"] = len(probes)
    ids = {p["id"] for p in probes}
    kept = [p for p in pack.probes() if p.get("recipe") != PROBE_RECIPE and p.get("id") not in ids]
    merged_probes = kept + probes
    from .tests_build import default_regression
    regression = pack.regression() or default_regression()
    prev = pack.meta.get("controls") or {}
    ours = {f["id"] for f in current}
    if prev and (prev.get("seed"), prev.get("control_frac")) != (seed, control_frac):
        _note(rep, f"game feel: pack.json's controls were picked with seed {prev.get('seed')} / control_frac "
                   f"{prev.get('control_frac')}; they're now seed {seed} / {control_frac}")
        other_controls = set()
    else:
        other_controls = {str(i) for i in prev.get("fact_ids") or []} - ours
    new_controls = {"seed": seed, "control_frac": control_frac,
                    "fact_ids": sorted(set(rep["controls"]) | other_controls)}
    if merged_probes != pack.probes() or regression != pack.regression() or prev != new_controls:
        pack.meta["controls"] = new_controls
        pack.write_tests(merged_probes, regression, by=ADDED_BY)
    return pack


def summary_line(pack: Pack) -> str:
    """One line on a seeded game-feel pack: facts by status, behaviours, probes."""
    s = pack.summary()
    return (f"{pack.name}: {s['facts']['confirmed']} confirmed / {s['facts']['proposed']} proposed facts, "
            f"{s['behaviours']['confirmed']} confirmed behaviours, {s['probes']} probes, v{pack.version}")
