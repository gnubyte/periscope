"""The "Game feel & 3Cs" pack (periscope/packs/game_feel.py): the curated catalog, its probes and checklist, the pack it
seeds, and the Vision skill draft generated from it.

The offline tests need nothing but Python: the catalog's shape (and that its numbers agree with themselves), the
lenient number matching and its decimal traps, the probes (right, wrong, decimal and backwards answers), the
checklist and Markdown, and seed_pack with no Godot (references unverified, so facts stay proposed), with stand-in
suite_seed reports (confirming, un-confirming, other bad scripts that pass, alternates that fail, runs Godot couldn't
judge, confirm=True), with your own edits and confirmations in the pack, with catalog text that changed since you
confirmed it, and into packs that already carry a licence. The rest use a real Godot 4 from $GODOT_BIN and are
skipped (with the reason) without one: every snippet and every Godot name the notes use must pass Godot 4 (and the
check must catch Godot 3 names, wrong members and untyped calls), seeding with two staged feel tasks must confirm
exactly the notes those tasks check, and a staged task whose other bad script stops failing confirms nothing.

    cd engine && GODOT_BIN=/path/to/Godot_v4.8-stable_linux.x86_64 .venv/bin/python -W ignore -m unittest tests/game_feel_test.py -v

The skill draft (SKILL.md + reference.md) is looked for in $GAME_FEEL_SKILL_DIR, then in the build's scratch folder;
its tests are skipped with the reason when neither is there.
"""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from periscope.packs import PackStore  # noqa: E402
from periscope.packs import game_feel as G  # noqa: E402
from periscope.packs import godot as g  # noqa: E402
from periscope.packs.evaluate import match  # noqa: E402
from periscope.packs.tests_build import KNOWLEDGE_FAMILIES, pack_controls  # noqa: E402
from suite_next import staged_suite  # noqa: E402

NO_GODOT = "/nonexistent/godot-for-tests"
GODOT_BIN = os.environ.get("GODOT_BIN", "")
SKILL_DIRS = [Path(p) for p in [os.environ.get("GAME_FEEL_SKILL_DIR", ""),
                                "/tmp/claude-0/s/598070380895/scratchpad/vision-skills/game-feel"] if p]


def _godot_problem() -> str | None:
    if not GODOT_BIN:
        return "set $GODOT_BIN to a Godot 4 binary to run the Godot tests"
    v = g._probe(GODOT_BIN)
    if not v:
        return f"$GODOT_BIN={GODOT_BIN} doesn't run"
    if not v.startswith("4."):
        return f"$GODOT_BIN is Godot {v}; Godot 4 is needed"
    return None


GODOT_PROBLEM = _godot_problem()


def _skill_dir() -> Path | None:
    return next((d for d in SKILL_DIRS if (d / "SKILL.md").is_file()), None)


def _files(pack) -> dict:
    return {rel: (pack.path / rel).read_text(encoding="utf-8") if (pack.path / rel).exists() else None
            for rel in ("pack.json", "facts.jsonl", "behaviours.jsonl", "tests/probes.jsonl", "tests/regression.jsonl")}


# ====================================================================================== the catalog


class CatalogTest(unittest.TestCase):
    def test_size_and_topics(self):
        self.assertGreaterEqual(len(G.CATALOG), 60)
        self.assertLessEqual(len(G.CATALOG), 120)
        for tid in G.TOPIC_IDS:
            self.assertGreaterEqual(len(G.entries(tid)), 5, f"topic {tid} has too few notes")
        self.assertEqual(sum(len(G.entries(t)) for t in G.TOPIC_IDS), len(G.CATALOG))
        self.assertEqual(G.entries("Feedback and juice"), G.entries("feedback"))

    def test_well_formed(self):
        self.assertEqual(G.catalog_problems(), [])
        ids = [e["id"] for e in G.CATALOG]
        self.assertEqual(len(ids), len(set(ids)))
        for e in G.CATALOG:
            self.assertIn(e["confidence"], G.CONFIDENCE)
            self.assertNotIn("\n", e["statement"])
            self.assertNotIn("\n", e["godot"])

    def test_numbers_and_reasons_where_the_topic_needs_them(self):
        for t in G.NUMBER_TOPICS:
            group = G.entries(t)
            qualitative = [e["id"] for e in group if e["qualitative"]]
            self.assertLessEqual(len(qualitative), len(group) // 4, f"{t}: too many notes without a number: "
                                                                     f"{qualitative}")
            for e in group:
                if not e["qualitative"]:
                    self.assertRegex(e["statement"], r"\d", e["id"])
        for e in G.CATALOG:
            self.assertRegex(e["statement"], G.WHY, e["id"])

    def test_problems_are_caught(self):
        bad = dict(G.ENTRY["coyote_time"], statement="Coyote time is 0.1 s.", snippet="a\nb\nc\nd")
        nonum = dict(G.ENTRY["hit_stop"], statement="Freeze the action on hits, so impacts feel heavy.")
        probs = "\n".join(G.catalog_problems([bad, bad, nonum, {**G.ENTRY["easing"], "topic": "vibes"}]))
        self.assertIn("doesn't say why", probs)
        self.assertIn("longer than 3 lines", probs)
        self.assertIn("duplicate id", probs)
        self.assertIn("needs its number", probs)
        self.assertIn("unknown topic", probs)

    def test_verified_by_tasks(self):
        """Each named task is live (in godot_suite) or staged (godot_suite_next); tasks not built yet are reported, not
        failed. A task that exists has a good and a bad reference, so it can confirm a note."""
        status = G.task_status()
        self.assertEqual(set(status), set(G.feel_task_ids()))
        missing = [t for t, s in status.items() if s == "missing"]
        if missing:
            print(f"\n  game feel: verified_by tasks not built yet (reported, not failed): {', '.join(missing)}")
        for t, s in status.items():
            if s == "missing":
                continue
            d = (g.SUITE if s == "live" else G.SUITE_NEXT) / t
            self.assertTrue((d / "good.gd").is_file(), f"{t} has no good.gd")
            self.assertTrue((d / "bad.gd").is_file(), f"{t} has no bad.gd")
        for live in ("move3d_camera_relative", "move2d_topdown", "face_movement_3d", "mouselook_clamp"):
            self.assertEqual(status[live], "live")

    def test_verified_by_tasks_are_about_the_note(self):
        """A task is named only when it checks that claim: its prompt uses the note's key word."""
        key = {"coyote_time_2d": "coyote", "jump_buffer_2d": "buffer", "variable_jump_2d": "falling",
               "camera_follow_smooth": "exp", "screen_shake": "trauma", "springarm_no_clip": "wall",
               "camera2d_limits": "limit", "slope_3d": "slope", "collision_layers": "layer",
               "one_way_platform_2d": "one-way", "framerate_independent_2d": "delta", "cooldown_timer": "paused",
               "state_machine_enemy": "hysteresis", "move3d_camera_relative": "camera",
               "move2d_topdown": "diagonal", "mouselook_clamp": "89", "face_movement_3d": "face"}
        for t, s in G.task_status().items():
            if s == "missing":
                continue
            d = (g.SUITE if s == "live" else G.SUITE_NEXT) / t
            task = json.loads((d / "task.json").read_text(encoding="utf-8"))
            text = (task["prompt"] + " " + " ".join(c["what"] for c in task["checks"])).lower()
            self.assertIn(key[t], text, f"{t}'s prompt and checks never mention {key[t]!r}")

    def test_api_names(self):
        names = G.api_names(G.ENTRY["hit_stop"])
        self.assertIn(("Engine", "time_scale"), names["members"])
        self.assertIn(("create_timer", "()"), names["bare"])
        names = G.api_names(G.ENTRY["physics_interpolation"])
        self.assertEqual(names["settings"], ["physics/common/physics_interpolation"])
        self.assertIn(("reset_physics_interpolation", ""), names["bare"])
        names = G.api_names(G.ENTRY["field_of_view"])
        self.assertIn(("Camera3D", "KEEP_HEIGHT"), names["members"])
        self.assertIn(("fov", ""), names["bare"])
        self.assertNotIn("Vector2", G.api_names(G.ENTRY["shake_trauma"])["classes"])
        # bare backticked names, class words in prose and in code; family words and Godot 3 clauses left out
        self.assertIn(("position_smoothing_speed", ""), G.api_names(G.ENTRY["smoothing_exp"])["bare"])
        self.assertIn("TileMapLayer", G.api_names(G.ENTRY["camera_limits"])["classes"])
        self.assertIn("InputEventJoypadButton", G.api_names(G.ENTRY["device_prompts"])["classes"])
        self.assertIn("GPUParticles2D", G.api_names(G.ENTRY["particles_on_events"])["classes"])
        self.assertNotIn("CharacterBody", G.api_names(G.ENTRY["floor_angle_radians"])["classes"])
        self.assertNotIn("State", G.api_names(G.ENTRY["ai_hysteresis"])["classes"])
        saw = G.api_names(G.ENTRY["sawtooth_difficulty"])
        self.assertIn(("Curve", "sample"), saw["members"])
        self.assertNotIn("interpolate", [n for n, _ in saw["bare"]], "named as Godot 3 on purpose")
        self.assertIn(("y", "position"), G.api_names(G.ENTRY["ledge_forgiveness"])["bare"])

    def test_godot3_names_in_the_text_are_caught(self):
        e = G.ENTRY["camera_deadzone"]
        cases = {"In prose: a KinematicBody2D follows it, so it works.": "KinematicBody2D",
                 "Call `scene.instance()` to spawn one, so it works.": "instance",
                 "Read `rect_size` from the panel, so it works.": "rect_size",
                 "Set `translation`, so it works.": "translation"}
        for text, found in cases.items():
            hits = G.godot3_text({**e, "statement": text})
            self.assertTrue(any(found in h["found"] or found in h["hint"] for h in hits), f"{text!r}: {hits}")
            self.assertTrue(any("Godot 3" in p for p in G.catalog_problems([{**e, "statement": text}])), text)
        ok = "Godot 3's `rect_size` became `size` (in Godot 3 a KinematicBody2D), so it works."
        self.assertEqual(G.godot3_text({**e, "statement": ok}), [], "a clause that names Godot 3 is on purpose")
        self.assertEqual(G.godot3_text({**e, "statement": "A RigidBody tumbles, so use one."}), [],
                         "a family word in prose")
        for x in G.CATALOG:
            self.assertEqual(G.godot3_text(x), [], x["id"])

    def test_frames_and_seconds_agree(self):
        """Every "N-M frames (x-y s)" or "x-y s (N-M frames at 60 fps)" pair in the notes says the same span: each
        end within half a frame of the other at 60 fps."""
        pairs = []
        for e in G.CATALOG:
            text = e["statement"] + " " + e["godot"]
            for m in re.finditer(r"(\d+)-(\d+) frames(?: at 60 fps)?,? \(?(\d*\.?\d+)-(\d*\.?\d+) s", text):
                pairs.append((e["id"], int(m[1]), int(m[2]), float(m[3]), float(m[4])))
            for m in re.finditer(r"(\d*\.?\d+)-(\d*\.?\d+) s \((\d+)-(\d+) frames", text):
                pairs.append((e["id"], int(m[3]), int(m[4]), float(m[1]), float(m[2])))
        self.assertGreaterEqual(len(pairs), 4, pairs)
        for eid, f_lo, f_hi, s_lo, s_hi in pairs:
            for f, sec in ((f_lo, s_lo), (f_hi, s_hi)):
                self.assertLessEqual(abs(f / G.FPS - sec), 0.5 / G.FPS + 1e-9,
                                     f"{eid}: {f} frames is {f / G.FPS:.3f} s, not {sec} s")
        bad = dict(G.ENTRY["hit_flash"], statement="Flash it for about 1-3 frames (0.03-0.1 s), so it shows.")
        m = re.search(r"(\d+)-(\d+) frames \((\d*\.?\d+)-(\d*\.?\d+) s", bad["statement"])
        self.assertGreater(abs(int(m[2]) / G.FPS - float(m[4])), 0.5 / G.FPS, "the check catches the old hit_flash")

    def test_field_of_view_numbers_agree(self):
        """The vertical and horizontal fields of view the notes give match at 16:9."""
        def horizontal(v):
            return math.degrees(2 * math.atan(math.tan(math.radians(v) / 2) * 16 / 9))
        found = 0
        for e in G.CATALOG:
            text = e["statement"] + " " + e["godot"]
            for m in re.finditer(r"(\d+)-(\d+)° vertical \(about (\d+)-(\d+)° horizontal at 16:9\)", text):
                found += 1
                self.assertAlmostEqual(horizontal(int(m[1])), int(m[3]), delta=1.0, msg=e["id"])
                self.assertAlmostEqual(horizontal(int(m[2])), int(m[4]), delta=1.0, msg=e["id"])
            for m in re.finditer(r"default of (\d+) is about (\d+)° horizontal at 16:9", text):
                found += 1
                self.assertAlmostEqual(horizontal(int(m[1])), int(m[2]), delta=1.0, msg=e["id"])
        self.assertEqual(found, 2)

    def test_task_backed_notes_claim_only_what_the_task_checks(self):
        """face_movement_3d accepts any turn finished within 0.5 s (a snap too), so its note doesn't promise a smooth
        0.1-0.2 s turn; that advice is its own note, with no task. mouselook_clamp checks first person at about 89°."""
        face = G.ENTRY["face_movement"]
        self.assertEqual(face["verified_by"], "face_movement_3d")
        self.assertIn("0.5 s", face["statement"])
        self.assertNotIn("0.1-0.2", face["statement"])
        self.assertIsNone(G.ENTRY["turn_smoothing"]["verified_by"])
        self.assertIn("0.1-0.2 s", G.ENTRY["turn_smoothing"]["statement"])
        self.assertNotIn("third person", G.ENTRY["pitch_clamp"]["statement"])
        self.assertIsNone(G.ENTRY["third_person_pitch"]["verified_by"])


class LenientNumbersTest(unittest.TestCase):
    def test_seconds_lists_only_values_in_range(self):
        xs = G.seconds(0.08, 0.15)
        for want in ("0.08", "0.1", "0.10", "0.15", "100 ms", "100ms", "80 milliseconds", "5 frames", "9 frames",
                     "a tenth of a second"):
            self.assertIn(want, xs)
        for no in ("0.2", "200 ms", "0.05", "4 frames", "10 frames", "half a second"):
            self.assertNotIn(no, xs)

    def test_answers_matched_leniently(self):
        xs = G.seconds(0.08, 0.15)
        for ok in ("Usually about 0.1 seconds.", "Around 100 ms.", "Roughly 6 frames at 60 fps.",
                   "Somewhere between 0.08 and 0.15 s, typically a tenth of a second."):
            self.assertTrue(match(ok, xs), ok)
        for wrong in ("About half a second.", "2 seconds.", "0.5 s", "There is no such thing.", "20 frames"):
            self.assertFalse(match(wrong, xs), wrong)
        hs = G.frames(2, 6)
        self.assertTrue(match("Typically 3-5 frames.", hs))
        self.assertTrue(match("About 50 ms.", hs))
        self.assertFalse(match("About 20 frames.", hs))
        self.assertTrue(match("Just 1 frame.", G.frames(1, 3)), "the singular counts")
        self.assertIn("1 frame", G.frames(1, 3))
        self.assertNotIn("1 frames", G.frames(1, 3))

    def test_number_traps(self):
        expect = ["2x", "3x", "1.5x", "2 times", "twice"]
        traps = G.number_traps(expect, G.in_range(1.5, 3.0))
        for t in ("0.2x", "1.2x", "0.3x", "1.3x", "0.2 times"):
            self.assertIn(t, traps)
        for right in ("About 2x.", "2.5x to 3x", "1.5-2x gravity", "twice the gravity", "2 times as strong"):
            self.assertTrue(match(right, expect, traps), right)
        for wrong in ("About 1.2x.", "0.2 times the gravity", "0.3x"):
            self.assertFalse(match(wrong, expect, traps), wrong)
        self.assertEqual(G.number_traps(["100 ms", "6 frames", "3-5", "1 in 12"], lambda v: False), [],
                         "ms, frames, spans and ratios get no traps")
        self.assertIn("0.8%", G.number_traps(["8%"], G.in_range(0.07, 0.08)))
        self.assertNotIn("0.1 s", G.number_traps(["1 s"], lambda v: v <= 1.1), "a value the probe allows")


# ====================================================================================== probes, checklist, Markdown


def _probe(entry: str, n: int = 1) -> dict:
    facts = [G.fact_record(e) for e in G.CATALOG]
    return next(p for p in G.probes_for(facts) if p["id"] == f"p-feel-{entry}-{n}")


class ProbesTest(unittest.TestCase):
    def test_probes_valid_and_deterministic(self):
        facts = [G.fact_record(e) for e in G.CATALOG]
        rep = {}
        probes = G.probes_for(facts, report=rep)
        self.assertEqual(rep["dropped"], [], "no probe may be dropped")
        self.assertEqual(rep["notes"], [], "no expected answer may be given away by its question")
        self.assertEqual(len(probes), sum(len(e["probes"]) for e in G.CATALOG))
        self.assertGreaterEqual(len(probes), 50)
        self.assertEqual(len({p["id"] for p in probes}), len(probes))
        ids = {f["id"] for f in facts}
        for p in probes:
            self.assertIn(p["fact_id"], ids)
            self.assertIn(p["family"], KNOWLEDGE_FAMILIES)
            self.assertTrue(p["expect"])
            self.assertFalse(match(p["question"], p["expect"]), f"{p['id']} gives its answer away")
            self.assertEqual(p["recipe"], G.PROBE_RECIPE)
        self.assertEqual(probes, G.probes_for(facts))
        self.assertTrue(any(p["control"] for p in probes) and not all(p["control"] for p in probes))
        number = [p for p in probes if re.search(r"how (long|many|much)|roughly|about", p["question"], re.I)]
        self.assertGreaterEqual(len(number), 15, "the probes include number questions")

    def test_right_and_wrong_answers(self):
        cases = {
            ("coyote_time", 1): (["It's usually around 0.1 seconds, about 6 frames."], ["About half a second."]),
            ("coyote_time", 2): (["That's coyote time."], ["That is jump buffering."]),
            ("jump_buffer", 1): (["Around 100 ms."], ["About a second."]),
            ("hit_stop", 1): (["Usually 3-5 frames."], ["About 20 frames."]),
            ("smoothing_exp", 1): (["Use weight = 1.0 - exp(-k * delta)."], ["Use a weight of 0.1 every frame."]),
            ("floor_angle_radians", 1): (["In radians, so use deg_to_rad(45)."], ["In degrees."]),
            ("fall_faster", 1): (["Use about twice the gravity."], ["The same gravity."]),
            ("diagonal_speed", 1): (["About 41% faster (sqrt(2))."], ["The same speed."]),
            ("flashing", 1): (["No more than three."], ["Ten per second is fine."]),
            ("physical_keys", 1): (["Set physical_keycode."], ["Set keycode."]),
            ("ai_hysteresis", 1): (["That's hysteresis."], ["That's a deadzone."]),
            ("hit_flash", 1): (["Up to 0.1 s.", "100 ms", "Just 2 frames.", "About 6 frames."],
                               ["About 20 frames.", "Half a second."]),
            ("layer_vs_mask", 1): (["It's 4, because layer 3 is bit 2.", "The value is 4.", "collision_layer = 4",
                                    "1 << 2"],
                                   ["Set it to 3.", "In Godot 4, set collision_layer = 3.", "Layer 3 is 8."]),
        }
        for (entry, n), (rights, wrongs) in cases.items():
            p = _probe(entry, n)
            for a in rights:
                self.assertTrue(match(a, p["expect"], p["reject"]), f"{p['id']}: {a!r} should be right")
            for a in wrongs:
                self.assertFalse(match(a, p["expect"], p["reject"]), f"{p['id']}: {a!r} should be wrong")


    def test_wrong_numbers_and_backwards_answers(self):
        """The wrong answers a review found graded as right: the wrong smoothing formula, decimals that contain an
        expected whole number, numbers that only repeat the question, and comparisons the wrong way round."""
        wrong = {
            ("smoothing_exp", 1): ["lerp(a, b, exp(-k*delta))", "Use exp(-k * delta) as the weight.",
                                   "weight = pow(0.5, delta)", "e^(-k*delta)"],
            ("fall_faster", 1): ["Use 0.2 times the normal gravity while falling, so the fall floats.", "About 1.2x.",
                                 "0.3 of normal", "About 0.5x gravity.", "The same gravity."],
            ("stop_faster_than_start", 1): [
                "Lower: deceleration should be about half the acceleration, so stopping takes twice as long.",
                "Weaker than the acceleration, so it glides.", "About 1.2x the acceleration."],
            ("colour_not_alone", 1): ["About 8 in 10 men.", "About 0.8%."],
            ("fast_retry", 1): ["Under 1 minute.", "0.5 minutes", "About 5 seconds."],
            ("apex_hang", 1): ["You lower gravity at the peak of the jump.", "That's the apex."],
            ("flashing", 1): ["About 0.3 per second.", "1.3", "Up to 3 per frame."],
            ("playtest_fresh", 1): ["0.5 of the team", "About 20."],
            ("physics_tick_rate", 1): ["0.60", "30"],
            ("pitch_clamp", 1): ["About 0.89.", "45 degrees"],
            ("invulnerability", 1): ["About 0.1 s.", "About 3 seconds."],
            ("telegraph", 1): ["About 0.1 s.", "2 seconds"],
            ("sound_every_action", 1): ["About 0.5%.", "50%"],
            ("shake_trauma", 1): ["The square root of trauma.", "sqrt(trauma)"],
            ("checkpoints", 1): ["0.2 minutes", "Ten minutes."],
        }
        right = {
            ("smoothing_exp", 1): ["1 - exp(-k*delta)", "weight = 1.0 - exp(-k * delta)"],
            ("fall_faster", 1): ["About 2x.", "Twice the gravity.", "Use 2.5 times the gravity.", "1.5-3x"],
            ("stop_faster_than_start", 1): ["Stronger: about 2-3x the acceleration.", "Faster, about 2x."],
            ("colour_not_alone", 1): ["About 1 in 12 men.", "Roughly 8%."],
            ("fast_retry", 1): ["Under a second.", "About half a second.", "Instantly."],
            ("apex_hang", 1): ["Apex hang.", "Hang time."],
            ("flashing", 1): ["Three.", "At most 3 per second."],
            ("playtest_fresh", 1): ["About five.", "3-5 players."],
            ("physics_tick_rate", 1): ["60.", "Sixty."],
            ("pitch_clamp", 1): ["About 89 degrees.", "±89°", "85"],
            ("invulnerability", 1): ["About 1 s.", "Around 1.2 seconds."],
            ("telegraph", 1): ["About 0.5 s.", "1 second for big attacks."],
            ("sound_every_action", 1): ["About 5-10%.", "Roughly 10%."],
            ("shake_trauma", 1): ["Trauma squared.", "trauma * trauma"],
            ("checkpoints", 1): ["A couple of minutes.", "2 minutes"],
        }
        for (entry, n), answers in wrong.items():
            p = _probe(entry, n)
            for a in answers:
                self.assertFalse(match(a, p["expect"], p["reject"]), f"{p['id']}: {a!r} should be wrong")
        for (entry, n), answers in right.items():
            p = _probe(entry, n)
            for a in answers:
                self.assertTrue(match(a, p["expect"], p["reject"]), f"{p['id']}: {a!r} should be right")

    def test_expected_answers_pass_their_own_reject(self):
        for e in G.CATALOG:
            for p in e["probes"]:
                for x in p["expect"]:
                    self.assertTrue(match(x, p["expect"], p["reject"]), f"{e['id']}: {x!r} is refused by reject")
        probes = G.probes_for([G.fact_record(e) for e in G.CATALOG])
        self.assertTrue(any(p["reject"] for p in probes), "reject phrases reach the written probes")


class TextTest(unittest.TestCase):
    def test_checklist(self):
        text = G.checklist()
        self.assertTrue(text.strip())
        for e in G.CATALOG:
            self.assertIn(e["check"], text)
        self.assertIn("[Godot: coyote_time_2d]", text)
        lines = text.splitlines()
        heads = [i for i, ln in enumerate(lines) if ln.startswith(("CHARACTER:", "CAMERA:", "CONTROLS:"))]
        self.assertEqual(len(heads), 3)
        self.assertLess(heads[0], heads[1])            # the 3Cs come first, in order
        self.assertIn("won't grade this game's script", text, "a suite task proves the pattern, not the user's code")
        self.assertNotIn("can be checked by running that Godot suite task on the script", text)
        cam = G.checklist("camera")
        self.assertIn(G.ENTRY["shake_trauma"]["check"], cam)
        self.assertNotIn(G.ENTRY["coyote_time"]["check"], cam)
        with self.assertRaises(ValueError):
            G.checklist("vibes")

    def test_render_markdown(self):
        md = G.render_markdown()
        self.assertEqual(md, G.render_markdown())
        self.assertTrue(md.startswith("# Game feel and the 3Cs: reference\n"))
        for _, title, _, _ in G.TOPICS:
            self.assertIn(f"\n## {title}\n", md)
        for e in G.CATALOG:
            self.assertIn(f"**{e['subject']}**", md)
            self.assertIn(e["statement"], md)
            if e["snippet"]:
                for ln in e["snippet"].split("\n"):
                    self.assertIn(f"  {ln}\n", md)
        self.assertEqual(md.count("```gdscript"), sum(1 for e in G.CATALOG if e["snippet"]))
        self.assertIn("won't grade a game's own script", md)
        self.assertIn(f"{sum(1 for e in G.CATALOG if e['snippet'])} notes have a snippet", md)

    def test_write_reference(self):
        d = Path(tempfile.mkdtemp(prefix="gf-ref-"))
        try:
            p = G.write_reference(d / "sub" / "reference.md")
            self.assertEqual(p.read_text(encoding="utf-8"), G.render_markdown())
        finally:
            shutil.rmtree(d, ignore_errors=True)


@unittest.skipIf(_skill_dir() is None, f"the game-feel skill draft isn't in {', '.join(map(str, SKILL_DIRS))} "
                                       f"(set $GAME_FEEL_SKILL_DIR)")
class SkillDraftTest(unittest.TestCase):
    def setUp(self):
        self.dir = _skill_dir()

    def test_reference_matches_the_catalog(self):
        ref = (self.dir / "reference.md").read_text(encoding="utf-8")
        self.assertEqual(ref, G.render_markdown(), "reference.md is out of date: regenerate it with "
                                                   "game_feel.write_reference()")

    def test_skill_frontmatter_and_pointers(self):
        text = (self.dir / "SKILL.md").read_text(encoding="utf-8")
        m = re.match(r"^---\n(.*?)\n---\n", text, re.S)
        self.assertIsNotNone(m, "SKILL.md starts with YAML frontmatter")
        front = m.group(1)
        self.assertRegex(front, r"(?m)^name: game-feel$")
        dm = re.search(r"(?ms)^description: >-\n((?:  .+\n?)+)", front + "\n")
        desc = " ".join(ln.strip() for ln in dm.group(1).splitlines()) if dm else \
            re.search(r"(?m)^description: (.+)$", front).group(1)
        self.assertLessEqual(len(desc), 300, f"description is {len(desc)} characters")
        self.assertIn("movement_check.gd", text)
        flat = " ".join(text.split())
        self.assertIn("most with a snippet", flat, "not every note has a snippet")
        self.assertNotIn("1-3 frames", flat, "the hit flash is 2-6 frames now")
        self.assertIn(f"about {round(len(G.CATALOG), -1)} notes", flat)
        self.assertNotIn("checks a script really does it", flat, "a task proves the pattern, not the user's script")
        self.assertIn("godot-4-gameplay", text)
        self.assertIn("reference.md", text)
        named = set(re.findall(r"`([a-z0-9_]+_(?:2d|3d)|screen_shake|camera_follow_smooth|springarm_no_clip|"
                               r"collision_layers|cooldown_timer|state_machine_enemy|mouselook_clamp)`", text))
        self.assertTrue(named, "SKILL.md names the Godot tasks that check feel")
        self.assertLessEqual(named, set(G.feel_task_ids()), f"SKILL.md names tasks the catalog doesn't: "
                                                            f"{named - set(G.feel_task_ids())}")


# ====================================================================================== the pack, offline


class SeedPackOfflineTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="gf-pack-"))
        self.store = PackStore([self.tmp])

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_seed_without_godot(self):
        rep = {}
        pack = G.seed_pack(self.store, report=rep, godot=NO_GODOT)
        self.assertEqual(pack.name, G.PACK_NAME)
        facts = pack.all_facts()
        self.assertEqual(len(facts), len(G.CATALOG))
        self.assertEqual(rep["facts_added"], len(G.CATALOG))
        self.assertEqual(rep["confirmed"], [])
        for f in facts:
            e = G.ENTRY[f["feel"]["entry"]]
            self.assertEqual(f["id"], G.fact_id(e["id"]))
            self.assertEqual(f["status"], "proposed")
            self.assertTrue(f["status_reason"])
            self.assertEqual(f["tags"], ["game-feel", e["topic"]])
            self.assertEqual(f["source"]["kind"], "curated")
            self.assertEqual(f["source"]["ref"], "Periscope game-feel notes")
            self.assertEqual(f["statement"], f"{e['statement']} Godot 4: {e['godot']}")
            self.assertEqual(f["basis"], e["confidence"])
            self.assertTrue(0 < f["confidence"] <= 1)
        coyote = pack.fact("f-feel-coyote_time")
        self.assertIn("coyote_time_2d", coyote["status_reason"])
        self.assertIn("curated note", pack.fact("f-feel-time_to_top_speed")["status_reason"])
        self.assertIn("Godot", pack.fact("f-feel-diagonal_speed")["status_reason"])   # live task, no Godot to run it
        # references: live tasks added as proposed behaviours, the reason recorded
        refs = rep["references"]
        self.assertFalse(refs["verified"])
        self.assertIn("isn't available", refs["why_not_verified"])
        behaviours = pack.all_behaviours()
        self.assertTrue(behaviours)
        self.assertTrue(all(b["status"] == "proposed" for b in behaviours))
        self.assertEqual({b["source"]["task"] for b in behaviours},
                         {t for t, s in rep["tasks"].items() if s == "live"})
        staged = {m["task"] for m in rep["tasks_missing"]}
        self.assertEqual(staged, {t for t, s in G.task_status().items() if s != "live"})
        # probes, regression, controls
        probes = pack.probes()
        self.assertEqual(len(probes), rep["probes"])
        self.assertEqual(len(probes), sum(len(e["probes"]) for e in G.CATALOG))
        self.assertTrue(all(p["recipe"] == G.PROBE_RECIPE for p in probes))
        self.assertTrue(pack.regression())
        self.assertEqual(pack.meta["controls"]["seed"], 1)
        self.assertEqual(pack_controls(pack), {p["fact_id"] for p in probes if p["control"]})
        self.assertEqual(pack.meta["game_feel"]["entries"], len(G.CATALOG))
        self.assertIn("Unlicense", pack.meta["license"])

    def test_idempotent(self):
        G.seed_pack(self.store, godot=NO_GODOT)
        pack = G._find_pack(self.store, G.PACK_NAME)
        before, version = _files(pack), pack.version
        rep = {}
        pack = G.seed_pack(self.store, report=rep, godot=NO_GODOT)
        self.assertEqual(pack.version, version, "a rerun with nothing new writes nothing")
        self.assertEqual(_files(pack), before)
        self.assertEqual(rep["facts_unchanged"], len(G.CATALOG))
        self.assertEqual(rep["added"] + rep["updated"], [])
        self.assertEqual(len(self.store.list()), 1, "the same pack is found again, not a second one made")

    def test_confirm(self):
        rep = {}
        pack = G.seed_pack(self.store, confirm=True, report=rep, with_references=False)
        self.assertEqual(len(pack.facts()), len(G.CATALOG))
        self.assertEqual(rep["proposed"], [])
        self.assertEqual(pack.all_behaviours(), [])

    def test_without_references(self):
        rep = {}
        pack = G.seed_pack(self.store, report=rep, with_references=False)
        self.assertIsNone(rep["references"])
        self.assertEqual(pack.all_behaviours(), [])
        self.assertIn("with_references=False", pack.fact("f-feel-diagonal_speed")["status_reason"])

    def test_suite_seed_missing(self):
        import periscope.packs as packs
        saved = packs.__dict__.pop("suite_seed", None)      # `from . import suite_seed` would find the attribute
        rep = {}
        try:
            with mock.patch.dict(sys.modules, {"periscope.packs.suite_seed": None}):
                pack = G.seed_pack(self.store, report=rep, godot=NO_GODOT)
        finally:
            if saved is not None:
                packs.suite_seed = saved
        self.assertIsNone(rep["references"])
        self.assertTrue(any("suite_seed isn't available" in n for n in rep["notes"]))
        self.assertEqual(len(pack.all_facts()), len(G.CATALOG))

    def test_your_changes_are_kept(self):
        pack = G.seed_pack(self.store, godot=NO_GODOT)
        pack.reject(["f-feel-apex_hang"], by="user")
        pack.confirm(["f-feel-time_to_top_speed"], by="user")
        pack.update_fact("f-feel-air_control", by="user", statement="My game uses 90% air control, so jumps steer "
                                                                    "freely.")
        foreign = {"id": "p-mine", "fact_id": None, "family": "direct", "question": "Is my game fun?",
                   "expect": ["yes"], "reject": [], "control": False}
        pack.write_tests(pack.probes() + [foreign], pack.regression(), by="user")
        rep = {}
        pack = G.seed_pack(self.store, report=rep, godot=NO_GODOT)
        self.assertEqual(pack.fact("f-feel-apex_hang")["status"], "rejected")
        self.assertIn("f-feel-apex_hang", rep["left_rejected"])
        self.assertFalse(any(p["fact_id"] == "f-feel-apex_hang" for p in pack.probes()),
                         "a rejected note's probes are taken out")
        self.assertEqual(pack.fact("f-feel-time_to_top_speed")["status"], "confirmed")
        self.assertIn("f-feel-time_to_top_speed", rep["confirmed"])
        self.assertIn("90% air control", pack.fact("f-feel-air_control")["statement"])
        self.assertIn("f-feel-air_control", rep["kept_your_edits"])
        self.assertFalse([p["id"] for p in pack.probes() if p["id"].startswith("p-feel-air_control-")
                          or p["fact_id"] == "f-feel-air_control"],
                         "the catalog's probes would grade an answer matching your edit as wrong")
        self.assertTrue(any(d["reason"] == G.EDITED_NO_PROBES and d["item"]["fact"] == "f-feel-air_control"
                            for d in rep["dropped"]))
        self.assertIn("p-mine", {p["id"] for p in pack.probes()})
        version = pack.version
        G.seed_pack(self.store, godot=NO_GODOT)
        self.assertEqual(G._find_pack(self.store, G.PACK_NAME).version, version)

    def test_catalog_change_updates_the_fact(self):
        pack = G.seed_pack(self.store, godot=NO_GODOT)
        old = pack.fact("f-feel-coyote_time")
        stale = {**old, "claim": "Coyote time is about 0.3 s.", "statement": "Coyote time is about 0.3 s."}
        stale["feel"] = {**old["feel"], "hash": G._hash(stale)}       # as an older catalog would have written it
        pack.update_fact("f-feel-coyote_time", by=G.ADDED_BY, **{k: stale[k] for k in ("claim", "statement", "feel")})
        rep = {}
        pack = G.seed_pack(self.store, report=rep, godot=NO_GODOT)
        self.assertEqual(rep["updated"], ["f-feel-coyote_time"])
        self.assertEqual(pack.fact("f-feel-coyote_time")["claim"], G.ENTRY["coyote_time"]["statement"])

    def test_licence_kept_and_attribution_merged(self):
        """Seeding into a pack that already has a licence keeps it and adds the notes' attribution; only a blank,
        "private" or already-Unlicense licence becomes the notes' licence."""
        from periscope.packs import godot_docs
        docs = self.store.create("Godot 4", by="user")
        docs.set_meta(by=godot_docs.ADDED_BY, license=godot_docs.LICENSE, attribution=dict(godot_docs.ATTRIBUTION))
        books = self.store.create("My books", by="user")
        books.set_meta(by="books", license="personal-copy", contains_personal_copies=True,
                       attribution={"book": "My copy of a book"})
        brit = self.store.create("Spelled", by="user")
        brit.meta.pop("license")
        brit.set_meta(by="user", licence="CC BY 4.0")             # the British spelling only
        rep = {}
        pack = G.seed_pack(self.store, name="Godot 4", report=rep, godot=NO_GODOT, with_references=False)
        self.assertEqual(pack.meta["license"], godot_docs.LICENSE)
        for k in godot_docs.ATTRIBUTION:
            self.assertEqual(pack.meta["attribution"][k], godot_docs.ATTRIBUTION[k])
        self.assertEqual(pack.meta["attribution"]["notes"], G.ATTRIBUTION["notes"])
        self.assertTrue(any("keeps the licence" in n for n in rep["notes"]))
        rep = {}
        pack = G.seed_pack(self.store, name="My books", report=rep, godot=NO_GODOT, with_references=False)
        self.assertEqual(pack.meta["license"], "personal-copy")
        self.assertTrue(pack.meta["contains_personal_copies"])
        self.assertEqual(set(pack.meta["attribution"]), {"book", "notes"})
        self.assertTrue(any("personal copies" in n for n in rep["notes"]))
        pack = G.seed_pack(self.store, name="Spelled", godot=NO_GODOT, with_references=False)
        self.assertEqual(pack.meta["licence"], "CC BY 4.0", "the British spelling's licence is kept")
        self.assertNotIn("license", pack.meta, "and no second licence key is added")
        pack = G.seed_pack(self.store, godot=NO_GODOT, with_references=False)   # a new pack ("private")
        self.assertEqual(pack.meta["license"], G.LICENSE)
        version = pack.version
        pack = G.seed_pack(self.store, godot=NO_GODOT, with_references=False)
        self.assertEqual(pack.version, version, "the merged metadata is stable")

    def _stale(self, pack, fid: str, text: str):
        """Rewrite a fact as an older catalog would have written it (its hash matches, so it isn't your edit)."""
        old = pack.fact(fid)
        stale = {**old, "claim": text, "statement": f"{text} Godot 4: {old['godot_how']}"}
        stale["feel"] = {**old["feel"], "hash": G._hash(stale)}
        pack.update_fact(fid, by=G.ADDED_BY, **{k: stale[k] for k in ("claim", "statement", "feel")})

    def test_confirmation_reopened_when_the_catalog_text_changes(self):
        pack = G.seed_pack(self.store, godot=NO_GODOT)
        self._stale(pack, "f-feel-time_to_top_speed", "Reach full speed in about 1-2 s, so it feels heavy.")
        pack.confirm(["f-feel-time_to_top_speed"], by="user")
        pack.confirm(["f-feel-terminal_velocity"], by="user")             # unchanged text: stays confirmed
        rep = {}
        pack = G.seed_pack(self.store, report=rep, godot=NO_GODOT)
        f = pack.fact("f-feel-time_to_top_speed")
        self.assertEqual(f["status"], "proposed", "you confirmed text you no longer have")
        self.assertIn("changed this note's text since you confirmed it", f["status_reason"])
        self.assertEqual(f["claim"], G.ENTRY["time_to_top_speed"]["statement"])
        self.assertEqual(rep["reopened"], ["f-feel-time_to_top_speed"])
        self.assertTrue(any("went back to proposed" in n for n in rep["notes"]))
        self.assertEqual(pack.fact("f-feel-terminal_velocity")["status"], "confirmed")
        pack.confirm(["f-feel-time_to_top_speed"], by="user")
        rep = {}
        pack = G.seed_pack(self.store, report=rep, godot=NO_GODOT)
        self.assertEqual(pack.fact("f-feel-time_to_top_speed")["status"], "confirmed", "the new text, confirmed")
        self.assertEqual(rep["reopened"], [])

    def test_confirm_marks_your_confirmation(self):
        pack = G.seed_pack(self.store, confirm=True, with_references=False)
        self.assertTrue(all(f.get("confirmed_by") == "user" for f in pack.all_facts()))
        version = pack.version
        rep = {}
        pack = G.seed_pack(self.store, report=rep, with_references=False)
        self.assertEqual(pack.version, version, "a later run keeps your confirmations as they are")
        self.assertEqual(rep["proposed"], [])

    def test_same_fact_already_in_pack(self):
        pack = self.store.create(G.PACK_NAME)
        e = G.ENTRY["hit_stop"]
        pack.add_facts([{"id": "f-mine", "statement": f"{e['statement']} Godot 4: {e['godot']}"}], by="user")
        rep = {}
        pack = G.seed_pack(self.store, report=rep, godot=NO_GODOT)
        self.assertEqual(rep["already_in_pack"], [{"entry": "hit_stop", "same_as": "f-mine"}])
        self.assertIsNone(pack.fact("f-feel-hit_stop"))
        self.assertEqual(len(pack.all_facts()), len(G.CATALOG))
        self.assertFalse(any(p["fact_id"] == "f-feel-hit_stop" for p in pack.probes()))


def _run(file: str, ok: bool, judged: bool = True) -> dict:
    out = {"file": file, "ok": ok, "judged": judged, "summary": "ran", "failed": [] if ok else ["coyote_jump"]}
    if not judged:
        out["environment_error"] = "the test needs a display"
    return out


def _fake_refs(task: str, good_ok: bool, bad_ok: bool, alt_ok: bool = True, other_bad_ok: bool = False,
               bad_judged: bool = True) -> dict:
    """A suite_seed report as if Godot had run `task`'s references (one alternate, one other bad script), with the
    problems suite_seed would list for them."""
    runs = {"good": _run("good.gd", good_ok), "alternates": [_run("alt_good.gd", alt_ok)],
            "bad": _run("bad.gd", bad_ok, bad_judged),
            "other_bad": [{**_run("bad_no_consume.gd", other_bad_ok), "mistake": "jumps again in mid-air"}]}
    problems = []
    if not good_ok:
        problems.append("good.gd should pass every check but failed")
    if not alt_ok:
        problems.append("alt_good.gd should pass every check but failed")
    if not bad_judged:
        problems.append("Godot couldn't judge bad.gd (the test needs a display).")
    elif bad_ok:
        problems.append("bad.gd should fail a check but passed every one, so the harness doesn't catch that mistake.")
    if other_bad_ok:
        problems.append("bad_no_consume.gd should fail a check but passed every one, so the harness doesn't catch "
                        "that mistake (jumps again in mid-air).")
    return {"verified": True, "godot_version": "4.8.stable.test", "why_not_verified": None, "added": [],
            "updated": [], "unchanged": [], "confirmed": [], "proposed": [], "skipped": [],
            "suite_problems": [{"task": task, "file": "?", "problem": x} for x in problems],
            "tasks": {task: {**runs, "behaviours": [], "problems": problems}}}


class ConfirmByReferencesTest(unittest.TestCase):
    """How a stand-in suite_seed report turns into fact statuses (Godot itself is exercised in GodotTest)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="gf-refs-"))
        self.store = PackStore([self.tmp])
        from periscope.packs import suite_seed
        self.suite_seed = suite_seed
        live = {t: ("live" if t == "coyote_time_2d" else "staged") for t in G.feel_task_ids()}
        self.patches = [mock.patch.object(G, "task_status", lambda task_ids=None: dict(live))]
        for p in self.patches:
            p.start()

    def tearDown(self):
        for p in self.patches:
            p.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def _seed(self, refs: dict, **kw) -> tuple:
        rep = {}
        with mock.patch.object(self.suite_seed, "seed_reference_behaviours", lambda pack, **_: refs):
            pack = G.seed_pack(self.store, report=rep, **kw)
        return pack, rep

    def test_verified_task_confirms_its_notes_only(self):
        pack, rep = self._seed(_fake_refs("coyote_time_2d", True, False))
        mine = {G.fact_id(e["id"]) for e in G.CATALOG if e["verified_by"] == "coyote_time_2d"}
        self.assertEqual(set(rep["confirmed"]), mine)
        f = pack.fact("f-feel-coyote_time")
        self.assertEqual(f["verified"]["task"], "coyote_time_2d")
        self.assertEqual(f["verified"]["version"], "4.8.stable.test")
        self.assertNotIn("status_reason", f)
        self.assertEqual(pack.fact("f-feel-shake_trauma")["status"], "proposed")

    def test_broken_references_unconfirm_only_godot_confirmations(self):
        pack, _ = self._seed(_fake_refs("coyote_time_2d", True, False))
        pack.confirm(["f-feel-time_to_top_speed"], by="user")
        # a later run where Godot can't run: confirmations stay
        pack, rep = self._seed({"verified": False, "why_not_verified": "no Godot", "tasks": {}})
        self.assertEqual(pack.fact("f-feel-coyote_time")["status"], "confirmed")
        # a later run where the bad reference passes: Godot's own confirmation is withdrawn, with the reason
        pack, rep = self._seed(_fake_refs("coyote_time_2d", True, True))
        f = pack.fact("f-feel-coyote_time")
        self.assertEqual(f["status"], "proposed")
        self.assertIn("don't behave", f["status_reason"])
        self.assertNotIn("verified", f)
        self.assertEqual(pack.fact("f-feel-time_to_top_speed")["status"], "confirmed", "your confirmation stays")

    def test_reference_verdicts(self):
        ok, broken = G._reference_verdicts(_fake_refs("coyote_time_2d", True, False))
        self.assertIn("coyote_time_2d", ok)
        self.assertEqual(ok["coyote_time_2d"]["alternates_passed"], ["alt_good.gd"])
        self.assertEqual(ok["coyote_time_2d"]["other_bad_failed"], ["bad_no_consume.gd"])
        self.assertEqual(broken, {})
        ok, broken = G._reference_verdicts(_fake_refs("coyote_time_2d", False, False))
        self.assertEqual(ok, {})
        self.assertIn("coyote_time_2d", broken)
        self.assertEqual(G._reference_verdicts(None), ({}, {}))
        self.assertEqual(G._reference_verdicts({"verified": False, "tasks": {}}), ({}, {}))
        # an other bad script that passes, or an alternate that fails: the harness can't be trusted on that task
        for refs, word in ((_fake_refs("coyote_time_2d", True, False, other_bad_ok=True), "bad_no_consume.gd"),
                           (_fake_refs("coyote_time_2d", True, False, alt_ok=False), "alt_good.gd")):
            ok, broken = G._reference_verdicts(refs)
            self.assertEqual(ok, {})
            self.assertIn(word, broken["coyote_time_2d"])
        # a problem suite_seed listed that the runs don't show still counts
        refs = _fake_refs("coyote_time_2d", True, False)
        refs["tasks"]["coyote_time_2d"]["problems"] = ["bad_x.gd: risky call refused"]
        self.assertIn("coyote_time_2d", G._reference_verdicts(refs)[1])
        # a reference Godot couldn't judge: neither verified nor broken, with the reason
        unchecked = {}
        ok, broken = G._reference_verdicts(_fake_refs("coyote_time_2d", True, False, bad_judged=False), unchecked)
        self.assertEqual((ok, broken), ({}, {}))
        self.assertIn("couldn't judge bad.gd", unchecked["coyote_time_2d"])

    def test_other_bad_that_passes_confirms_nothing(self):
        """Every note of a task whose harness lets one of its mistakes through stays unconfirmed, with the problem in
        the reason: coyote_consumed is exactly the mistake bad_no_consume.gd makes."""
        pack, rep = self._seed(_fake_refs("coyote_time_2d", True, False, other_bad_ok=True))
        self.assertEqual(rep["confirmed"], [])
        for fid in ("f-feel-coyote_time", "f-feel-coyote_consumed"):
            f = pack.fact(fid)
            self.assertEqual(f["status"], "proposed")
            self.assertIn("bad_no_consume.gd should fail a check", f["status_reason"])
        # and it withdraws what Godot confirmed on an earlier run
        self._seed(_fake_refs("coyote_time_2d", True, False))
        pack, rep = self._seed(_fake_refs("coyote_time_2d", True, False, alt_ok=False))
        self.assertEqual(pack.fact("f-feel-coyote_consumed")["status"], "proposed")
        self.assertIn("alt_good.gd", pack.fact("f-feel-coyote_consumed")["status_reason"])

    def test_unjudged_reference_keeps_earlier_godot_confirmation(self):
        pack, _ = self._seed(_fake_refs("coyote_time_2d", True, False))
        self.assertEqual(pack.fact("f-feel-coyote_time")["status"], "confirmed")
        pack, rep = self._seed(_fake_refs("coyote_time_2d", True, False, bad_judged=False))
        self.assertEqual(pack.fact("f-feel-coyote_time")["status"], "confirmed",
                         "a run that couldn't judge the references doesn't withdraw anything")
        tmp = Path(tempfile.mkdtemp(prefix="gf-refs2-"))
        try:
            fresh = PackStore([tmp])
            with mock.patch.object(self.suite_seed, "seed_reference_behaviours",
                                   lambda pack, **_: _fake_refs("coyote_time_2d", True, False, bad_judged=False)):
                rep = {}
                pack = G.seed_pack(fresh, report=rep)
            f = pack.fact("f-feel-coyote_time")
            self.assertEqual(f["status"], "proposed")
            self.assertIn("couldn't judge", f["status_reason"])
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_confirm_true_is_never_withdrawn_by_godot(self):
        pack, _ = self._seed(_fake_refs("coyote_time_2d", True, False), confirm=True)
        f = pack.fact("f-feel-coyote_time")
        self.assertEqual((f["status"], f["confirmed_by"], f["verified"]["by"]), ("confirmed", "user", "godot"))
        pack, rep = self._seed(_fake_refs("coyote_time_2d", True, True))
        f = pack.fact("f-feel-coyote_time")
        self.assertEqual(f["status"], "confirmed", "you confirmed it yourself")
        self.assertEqual(f["confirmed_by"], "user")
        self.assertNotIn("verified", f, "Godot's evidence no longer holds, so it isn't kept")
        self.assertTrue(any("stays confirmed because you confirmed it" in n for n in rep["notes"]))
        self.assertEqual(pack.fact("f-feel-time_to_top_speed")["status"], "confirmed")

    def test_godot_confirmation_reopened_when_the_text_changes(self):
        pack, _ = self._seed(_fake_refs("coyote_time_2d", True, False))
        old = pack.fact("f-feel-coyote_time")
        stale = {**old, "claim": "Coyote time is 0.3 s, so it feels loose.",
                 "statement": "Coyote time is 0.3 s, so it feels loose. Godot 4: x"}
        stale["feel"] = {**old["feel"], "hash": G._hash(stale)}
        pack.update_fact("f-feel-coyote_time", by=G.ADDED_BY, **{k: stale[k] for k in ("claim", "statement", "feel")})
        pack, rep = self._seed({"verified": False, "why_not_verified": "no Godot", "tasks": {}})
        f = pack.fact("f-feel-coyote_time")
        self.assertEqual(f["status"], "proposed")
        self.assertIn("since Godot confirmed it", f["status_reason"])
        self.assertIn("f-feel-coyote_time", rep["reopened"])
        pack, rep = self._seed(_fake_refs("coyote_time_2d", True, False))
        self.assertEqual(pack.fact("f-feel-coyote_time")["status"], "confirmed", "Godot re-checked it")


# ====================================================================================== real Godot


@unittest.skipIf(GODOT_PROBLEM, GODOT_PROBLEM or "")
class GodotTest(unittest.TestCase):
    def test_every_snippet_and_name_passes_godot(self):
        rep = G.verify_catalog(godot=GODOT_BIN)
        bad = [s for s in rep["snippets"] if not s["ok"]]
        self.assertEqual(bad, [], f"snippets Godot refuses: {bad}")
        self.assertEqual(len(rep["snippets"]), sum(1 for e in G.CATALOG if e["snippet"]))
        inline = [s for s in rep["inline"] if not s["ok"]]
        self.assertEqual(inline, [], f"inline code in the godot sentences that Godot refuses: {inline}")
        self.assertEqual(len(rep["inline"]), sum(len(G.inline_code(e)) for e in G.CATALOG))
        self.assertGreater(len(rep["inline"]), 40)
        wrong = [n for n in rep["names"] if not n["ok"]]
        self.assertEqual(wrong, [], f"Godot names that don't exist: {wrong}")
        self.assertGreater(len(rep["names"]), 150)
        self.assertGreater(sum(1 for n in rep["names"] if n["kind"] == "bare"), 80, "bare names are looked up too")
        self.assertEqual(rep["godot3_text"], [])
        self.assertTrue(rep["ok"])

    def test_verify_catalog_catches_mistakes(self):
        """The checks bite: a Godot 3 property in a snippet, broken inline code, a member and a class that don't exist
        in Godot 4 all fail."""
        bad = dict(G.ENTRY["camera_deadzone"], id="bad_cam", snippet="smoothing_enabled = true",
                   godot="Turn on `Camera2D.smoothing_enabled`, or clamp with `clampf(..., 1)`, as on KinematicBody2D.")
        rep = G.verify_catalog(godot=GODOT_BIN, catalog=[bad])
        self.assertFalse(rep["ok"])
        self.assertFalse(rep["snippets"][0]["ok"])
        self.assertEqual([x["ok"] for x in rep["inline"]], [False])
        names = {n["name"]: n["why"] for n in rep["names"]}
        self.assertEqual(names["Camera2D.smoothing_enabled"], "no such member")
        self.assertEqual(names["KinematicBody2D"], "no such class")
        self.assertTrue(rep["notes"])
        self.assertTrue(rep["godot3_text"], "KinematicBody2D is caught by the text scan as well")

    def test_bare_names_and_untyped_calls_are_looked_up(self):
        """Godot 3 or misspelled names written without a class (`smoothing_enabled`, `stop_on_slope`, `snap`) and
        Godot 3 calls on untyped variables (`tween.interpolate_property`, `curve.interpolate`) fail; correct bare
        names, global functions, virtual methods and vector components pass."""
        bad = dict(G.ENTRY["camera_deadzone"], id="bad_bare", snippet=None, context=None,
                   godot="Turn on `drag_margin_h_enabled` and `smoothing_enabled`, set `smoothing_speed`, and on the "
                         "body turn off `stop_on_slope` and set `snap`.")
        calls = dict(G.ENTRY["slow_motion"], id="bad_calls", snippet=None, base=None, context=None,
                     godot='Call `tween.interpolate_property(self, "x", 0, 1, 0.2)` and `curve.interpolate(0.5)`.')
        good = dict(G.ENTRY["camera_deadzone"], id="good_bare", snippet=None, context=None,
                    godot="Turn on `drag_horizontal_enabled`, set `position_smoothing_speed` with `move_toward`, read "
                          "`offset.x` in `_physics_process`, and call `get_tree().create_timer(0.2)`.")
        rep = G.verify_catalog(godot=GODOT_BIN, catalog=[bad, calls, good])
        why = {(n["id"], n["name"]): n for n in rep["names"]}
        for name in ("drag_margin_h_enabled", "smoothing_enabled", "smoothing_speed", "stop_on_slope", "snap"):
            self.assertFalse(why[("bad_bare", name)]["ok"], name)
            self.assertIn("Camera2D", why[("bad_bare", name)]["why"])
        self.assertEqual(why[("bad_calls", "tween.interpolate_property")]["why"], "no such member of Tween")
        self.assertEqual(why[("bad_calls", "curve.interpolate")]["why"], "no such member of Curve")
        self.assertEqual([x["ok"] for x in rep["inline"] if x["id"] == "bad_calls"], [True, True],
                         "the lenient parse alone lets them through")
        goods = [n for n in rep["names"] if n["id"] == "good_bare"]
        self.assertTrue(goods and all(n["ok"] for n in goods), goods)
        self.assertFalse(rep["ok"])

    def test_staged_task_whose_mistake_passes_confirms_nothing(self):
        """Real Godot: inside a staged copy of coyote_time_2d, bad_no_consume.gd is replaced by the good script (as
        if the harness stopped catching the double jump). Godot reports it, and no coyote note is confirmed."""
        tmp = Path(tempfile.mkdtemp(prefix="gf-godot-broken-"))
        try:
            store = PackStore([tmp])
            with staged_suite("coyote_time_2d") as suite:
                d = suite / "coyote_time_2d"
                shutil.copy(d / "good.gd", d / "bad_no_consume.gd")
                rep = {}
                pack = G.seed_pack(store, report=rep, godot=GODOT_BIN)
                self.assertTrue(rep["references"]["verified"], rep["references"].get("why_not_verified"))
                self.assertTrue(any(p["file"] == "bad_no_consume.gd" for p in rep["references"]["suite_problems"]))
                for fid in ("f-feel-coyote_time", "f-feel-coyote_consumed"):
                    f = pack.fact(fid)
                    self.assertEqual(f["status"], "proposed", fid)
                    self.assertIn("bad_no_consume.gd", f["status_reason"])
                    self.assertNotIn("verified", f)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def test_snippets_one_by_one_with_check_script(self):
        """The same check, one entry at a time through check_script (what the task asks for), for a sample per base
        class; and the check bites: a Godot 3 property name or a wrong member fails."""
        seen = set()
        for e in G.CATALOG:
            if e["snippet"] and e["base"] not in seen:
                seen.add(e["base"])
                r = g.check_script(G.snippet_script(e), godot=GODOT_BIN, extends_hint=e["base"], fragment=True)
                self.assertTrue(r["ok"], f"{e['id']}: {r['errors']}")
        for code, base in (("smoothing_enabled = true", "Camera2D"), ("floor_snap = 0.3", "CharacterBody3D"),
                           ("var v := move_and_slide(velocity, Vector2.UP)", "CharacterBody2D")):
            r = g.check_script(code, godot=GODOT_BIN, extends_hint=base, fragment=True)
            self.assertFalse(r["ok"], f"{code!r} should fail on Godot 4")

    @unittest.skipIf(_skill_dir() is None, "the game-feel skill draft isn't there")
    def test_skill_code_passes_godot(self):
        """Every gdscript block in SKILL.md parses on Godot 4, and the platformer core passes the live platformer2d
        task (the skill says so)."""
        text = (_skill_dir() / "SKILL.md").read_text(encoding="utf-8")
        blocks = re.findall(r"```gdscript\n(.*?)```", text, re.S)
        self.assertGreaterEqual(len(blocks), 3)
        for b in blocks:
            r = g.check_script(b, godot=GODOT_BIN)
            self.assertTrue(r["ok"], r["errors"])
            self.assertEqual(r["godot3"], [])
        core = next(b for b in blocks if "extends CharacterBody2D" in b)
        res = g.run_task("platformer2d", core, godot=GODOT_BIN)
        self.assertTrue(res["ok"], res["summary"] + " " + ", ".join(res["failed"]))

    def test_seed_confirms_what_the_staged_tasks_check(self):
        tmp = Path(tempfile.mkdtemp(prefix="gf-godot-"))
        try:
            store = PackStore([tmp])
            with staged_suite("coyote_time_2d", "screen_shake"):
                rep = {}
                pack = G.seed_pack(store, report=rep, godot=GODOT_BIN)
                refs = rep["references"]
                self.assertTrue(refs["verified"], refs.get("why_not_verified"))
                self.assertEqual(refs["suite_problems"], [])
                want = {G.fact_id(e["id"]) for e in G.CATALOG if e["verified_by"] in ("coyote_time_2d", "screen_shake")}
                self.assertEqual(set(rep["confirmed"]), want)
                f = pack.fact("f-feel-shake_trauma")
                self.assertEqual(f["verified"]["task"], "screen_shake")
                self.assertTrue(f["verified"]["version"].startswith("4."))
                self.assertTrue(f["verified"]["bad_failed"])
                self.assertIn("bad_per_frame.gd", f["verified"]["other_bad_failed"])
                self.assertTrue(f["verified"]["alternates_passed"])
                self.assertEqual(pack.fact("f-feel-jump_buffer")["status"], "proposed")
                beh = {b["source"]["task"] for b in pack.behaviours("confirmed")}
                self.assertEqual(beh, {"coyote_time_2d", "screen_shake"})
                version = pack.version
                rep2 = {}
                pack = G.seed_pack(store, report=rep2, godot=GODOT_BIN)
                self.assertEqual(pack.version, version, "a rerun on the same Godot writes nothing")
                self.assertEqual(set(rep2["confirmed"]), want)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
