"""Godot's official demo projects as a pack (periscope/packs/godot_demos.py), offline: a two-demo stand-in for the
godot-demo-projects repository lives in tests/fixtures/godot_demos/ (code and text only, no images), served by a
stand-in for git (`FixtureCloner`).

    cd engine && GODOT_BIN=/path/to/Godot_v4.8-stable_linux.x86_64 .venv/bin/python -W ignore -m unittest tests/godot_demos_test.py -v

The fixture's scripts were written to hit each path: `player.gd` declares class_name TinyPlayer and `level/coin.gd`
uses that type (it only passes when checked inside its project), `broken.gd` has Godot 3's `onready var`,
`art_user.gd` preloads a picture that isn't downloaded, `spawner.gd` preloads a scene whose material needs such a
picture, `hud.gd` reads the autoload `Game` (which `--check-only` alone doesn't know), and `.broken-gdscripts/old.gd`
is in a folder Godot ignores. `misc/edge_cases` has an @abstract class that reads an autoload (`score_shower.gd`)
and a script extending it (`fancy_score.gd`); its tests add a script that isn't valid UTF-8 (`badutf8.gd`, written
at test time so the repository holds no invalid text file). `2d/old_kinematic` is a Godot 3 project
(`config_version=4`, no `config/features`), which must never be imported as Godot 4 code.

Most import tests are about bookkeeping (re-checks, verdicts that change, provenance) and run without Godot:
`FakeGodot` stands in for `verify_demo` with verdicts the test chooses. The tests marked "with Godot" run the real
binary.

Optional:
- GODOT_BIN: the tests that check scripts with Godot run only when it is a working Godot 4 (skipped with the reason
  otherwise).
- PERISCOPE_NET_TESTS=1: also list the real repository's refs and clone one real demo from GitHub.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from periscope.packs import PackStore  # noqa: E402
from periscope.packs import godot as gd  # noqa: E402
from periscope.packs import godot_demos as D  # noqa: E402
from periscope.packs.extract import span_problem  # noqa: E402

FIX = HERE / "fixtures" / "godot_demos"
PLAT, CAM, EDGE, OLD = "2d/tiny_platformer", "3d/tiny_camera", "misc/edge_cases", "2d/old_kinematic"
REF, COMMIT = "4.7-test", "f1x7ure0000000000000000000000000000000001"
COMMIT2 = "f1x7ure0000000000000000000000000000000002"
COIN, HUD = f"{PLAT}/level/coin.gd", f"{PLAT}/hud.gd"
FAKE_VERSION = "4.8.stable.fake"
BAD_UTF8 = b"extends Node\n# caf\xe9 \xff\xfe\nvar x := 1\n"
GODOT_BIN = os.environ.get("GODOT_BIN", "")
REAL_REFS = ["2.1", "3.0", "3.5", "3.x", "4.0", "4.1", "4.2", "4.3", "dependabot/github_actions/actions/cache-5",
             "gh-pages", "master", "2.1-stable", "2.1.4-stable", "3.2-57baf0a", "3.2-5bd2bbf", "3.5-9e68af3",
             "4.2-31d1c0c", "4.7-6ad6167"]


def _godot_problem() -> str | None:
    if not GODOT_BIN:
        return "set $GODOT_BIN to a Godot 4 binary to run the tests that check scripts with Godot"
    v = gd._probe(GODOT_BIN)
    if not v:
        return f"$GODOT_BIN={GODOT_BIN} doesn't run"
    if not v.startswith("4."):
        return f"$GODOT_BIN is Godot {v}; Godot 4 is needed"
    return None


GODOT_PROBLEM = _godot_problem()
needs_godot = unittest.skipIf(GODOT_PROBLEM is not None, GODOT_PROBLEM or "")


class FixtureCloner:
    """Stands in for git (`godot_demos.GitCloner`): `clone` puts the fixture's root files in place and returns every
    file "upstream" (the fixture's files plus a few assets that exist only upstream, as the real repository's
    pictures, sounds and models do); `checkout` copies the files the sparse-checkout patterns match."""

    UPSTREAM_ONLY = [f"{PLAT}/art/robot.png", f"{PLAT}/art/robot_license.txt",
                     f"{PLAT}/screenshots/tiny_platformer.webp", f"{CAM}/models/crate.png",
                     f"{CAM}/models/crate.LICENSE.md", f"{CAM}/music/tiny_loop.ogg", f"{CAM}/fonts/LICENSE.txt"]

    def __init__(self, src: Path = FIX, commit: str = COMMIT):
        self.src, self.commit = Path(src), commit
        self.clones: list[str] = []
        self.patterns: list[str] | None = None
        self.offline = False             # remote_commit raises, as git ls-remote does without a network

    def remote_commit(self, ref):
        if self.offline:
            raise OSError("network is unreachable")
        return self.commit

    def files(self) -> list[str]:
        return sorted([p.relative_to(self.src).as_posix() for p in self.src.rglob("*") if p.is_file()]
                      + self.UPSTREAM_ONLY)

    def clone(self, ref, dest):
        self.clones.append(ref)
        dest = Path(dest)
        dest.mkdir(parents=True)
        for name in ("LICENSE.md", "README.md"):
            shutil.copyfile(self.src / name, dest / name)
        return {"commit": self.commit, "files": self.files()}

    def checkout(self, dest, patterns):
        self.patterns = list(patterns)
        for rel in self.files():
            target = Path(dest) / rel
            if any(D.matches(p, rel) for p in patterns) and (self.src / rel).is_file():
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(self.src / rel, target)
            elif target.exists():
                target.unlink()


def fixture_fetcher(cache: Path, cloner: FixtureCloner | None = None, ref: str = REF):
    cloner = cloner or FixtureCloner()

    def fetcher(version, demos=None, **kw):
        return D.fetch(version, dest=cache, ref=ref, demos=[PLAT, CAM] if demos is None else demos, cloner=cloner)
    return fetcher


class TempDirs(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="godot-demos-test-"))
        self.addCleanup(shutil.rmtree, self.tmp, True)


# ====================================================================================================== refs, patterns


class RefTest(unittest.TestCase):
    def test_parse_ref(self):
        self.assertEqual(D.parse_ref("4.3"), (4, 3))
        self.assertEqual(D.parse_ref("4.7-6ad6167"), (4, 7))
        self.assertEqual(D.parse_ref("2.1.4-stable"), (2, 1))
        for name in ("master", "3.x", "gh-pages", "dependabot/github_actions/actions/cache-5"):
            self.assertIsNone(D.parse_ref(name), name)

    def test_pick_ref_for_4_8_takes_the_newest_ref_at_or_below(self):
        ref, why = D.pick_ref("4.8-stable", REAL_REFS)
        self.assertEqual(ref, "4.7-6ad6167")
        self.assertIn("no 4.8 branch or tag", why)
        self.assertIn("master", why)            # the reason says why master wasn't taken

    def test_pick_ref_exact_match_branch_before_tag(self):
        self.assertEqual(D.pick_ref("4.8-stable", REAL_REFS + ["4.8"])[0], "4.8")
        self.assertEqual(D.pick_ref("4.8-stable", REAL_REFS + ["4.8-abc1234"])[0], "4.8-abc1234")
        ref, why = D.pick_ref("4.2-stable", REAL_REFS)
        self.assertEqual(ref, "4.2")             # the branch is kept compatible with the release; the tag is named
        self.assertIn("4.2-31d1c0c", why)
        self.assertEqual(D.pick_ref("4.5-stable", REAL_REFS)[0], "4.3")
        ref, why = D.pick_ref("3.2-stable", REAL_REFS)       # no 3.2 branch, two 3.2 tags: the last, the other named
        self.assertEqual(ref, "3.2-5bd2bbf")
        self.assertIn("also for 3.2: 3.2-57baf0a", why)
        self.assertIn("arbitrary", why)                      # the names don't say which snapshot is newer
        self.assertEqual(D.pick_ref("3.2-stable", list(reversed(REAL_REFS)))[0], "3.2-5bd2bbf")   # order-proof

    def test_pick_ref_never_crosses_major_versions(self):
        ref, why = D.pick_ref("4.8-stable", ["3.5", "3.x", "master"])
        self.assertEqual(ref, "master")
        self.assertIn("no 4.x branch or tag", why)

    def test_pack_name(self):
        self.assertEqual(D.pack_name("4.8-stable"), "Godot 4.8 (official demos)")


class PatternTest(unittest.TestCase):
    def test_matches_gitignore_rules(self):
        self.assertTrue(D.matches("/2d/platformer/**/*.gd", "2d/platformer/game.gd"))
        self.assertTrue(D.matches("/2d/platformer/**/*.gd", "2d/platformer/player/deep/player.gd"))
        self.assertFalse(D.matches("/2d/platformer/**/*.gd", "2d/platformer2/game.gd"))
        self.assertFalse(D.matches("/2d/platformer/**/*.gd", "2d/platformer/game.gd.uid"))
        self.assertTrue(D.matches("/2d/platformer/project.godot", "2d/platformer/project.godot"))
        self.assertFalse(D.matches("/2d/platformer/project.godot", "x/2d/platformer/project.godot"))
        self.assertTrue(D.matches("/LICENSE.md", "LICENSE.md"))

    def test_patterns_fetch_code_and_text_never_assets(self):
        pats = D.demo_patterns([PLAT])
        wanted = ["2d/tiny_platformer/player/player.gd", "2d/tiny_platformer/player/player.gd.uid",
                  "2d/tiny_platformer/player/player.tscn", "2d/tiny_platformer/project.godot",
                  "2d/tiny_platformer/README.md", "2d/tiny_platformer/LICENSE", "2d/tiny_platformer/sky.gdshader",
                  "2d/tiny_platformer/theme.tres", "2d/tiny_platformer/screenshots/.gdignore", "LICENSE.md"]
        for rel in wanted:
            self.assertTrue(any(D.matches(p, rel) for p in pats), rel)
        for rel in ["2d/tiny_platformer/art/robot.png", "2d/tiny_platformer/music.ogg", "2d/tiny_platformer/a.glb",
                    "2d/tiny_platformer/font.ttf", "2d/tiny_platformer/robot.png.import", "2d/tiny_platformer/x.webp",
                    "2d/tiny_platformer/mesh.res", "3d/other/player.gd"]:
            self.assertFalse(any(D.matches(p, rel) for p in pats), rel)


class SelectTest(unittest.TestCase):
    def test_curated_default_records_missing_names(self):
        avail = ["2d/platformer", "3d/platformer", "2d/dodge_the_creeps", "mono/pong"]
        sel = D.select_demos(None, avail)
        self.assertTrue(sel["curated"])
        self.assertEqual(sel["demos"], ["2d/platformer", "3d/platformer", "2d/dodge_the_creeps"])
        self.assertIn("3d/squash_the_creeps", sel["missing"])
        self.assertEqual(len(sel["demos"]) + len(sel["missing"]), len(D.CURATED))

    def test_all_leaves_out_csharp_demos_and_says_so(self):
        sel = D.select_demos("all", ["2d/pong", "mono/pong", "3d/platformer"])
        self.assertEqual(sel["demos"], ["2d/pong", "3d/platformer"])
        self.assertEqual(sel["excluded"], ["mono/pong"])

    def test_names_and_paths(self):
        sel = D.select_demos("platformer, 2d/pong, nothing_here", ["2d/platformer", "3d/platformer", "2d/pong"])
        self.assertEqual(sel["demos"], ["2d/platformer", "3d/platformer", "2d/pong"])
        self.assertEqual(sel["missing"], ["nothing_here"])

    def test_curated_list_covers_the_pain_points(self):
        names = [p for p, _ in D.CURATED]
        for must in ("2d/platformer", "3d/platformer", "2d/dodge_the_creeps", "3d/squash_the_creeps",
                     "gui/input_mapping", "loading/serialization", "2d/finite_state_machine",
                     "3d/physics_interpolation", "misc/joypads"):
            self.assertIn(must, names)
        self.assertEqual(len(names), len(set(names)))
        self.assertTrue(all(why for _, why in D.CURATED))
        self.assertFalse([n for n in names if n.startswith("mono/")])


# ====================================================================================================== fetching


class FetchTest(TempDirs):
    def test_sparse_clone_fetches_code_only_and_is_cached(self):
        cl = FixtureCloner()
        cache = self.tmp / "cache"
        out = D.fetch(dest=cache, ref=REF, demos=[PLAT, CAM, "2d/not_here"], cloner=cl)
        self.assertEqual(out["ref"], REF)
        self.assertEqual(out["ref_reason"], "asked for")
        self.assertEqual(out["commit"], COMMIT)
        self.assertEqual(out["demos"], [PLAT, CAM])
        self.assertEqual(out["missing"], ["2d/not_here"])
        self.assertIn("Permission is hereby granted", out["license_text"])
        self.assertEqual(out["layout"], {"2d": 2, "3d": 1, "misc": 1})
        self.assertFalse(out["from_cache"])
        self.assertIn("art/robot.png", out["files"][PLAT])           # known upstream…
        self.assertFalse((cache / PLAT / "art" / "robot.png").exists())   # …never downloaded
        on_disk = [p for p in cache.rglob("*") if p.is_file()]
        self.assertFalse([p for p in on_disk if p.suffix.lower() in D.ASSET_EXTS - {".txt"} and p.name != D.MARKER])
        self.assertTrue((cache / PLAT / "player" / "player.gd").is_file())
        self.assertTrue((cache / D.MARKER).is_file())
        # Again: from the cache, no clone.
        again = D.fetch(dest=cache, ref=REF, demos=[PLAT], cloner=cl)
        self.assertTrue(again["from_cache"])
        self.assertEqual(cl.clones, [REF])
        self.assertEqual(again["commit"], COMMIT)

    def test_more_demos_than_cached_clones_again_with_both(self):
        cl = FixtureCloner()
        cache = self.tmp / "cache"
        D.fetch(dest=cache, ref=REF, demos=[PLAT], cloner=cl)
        self.assertFalse((cache / CAM).exists())
        out = D.fetch(dest=cache, ref=REF, demos=[CAM], cloner=cl)
        self.assertFalse(out["from_cache"])
        self.assertEqual(len(cl.clones), 2)
        self.assertTrue((cache / CAM / "follow_camera.gd").is_file())
        self.assertTrue((cache / PLAT / "player" / "player.gd").is_file())   # the cached demo was kept
        self.assertEqual(json.loads((cache / D.MARKER).read_text())["demos"], [PLAT, CAM])

    def test_ref_from_the_lister_and_offline_fallback(self):
        cl = FixtureCloner()
        cache = self.tmp / "cache" / "4.7-6ad6167"
        out = D.fetch("4.8-stable", dest=cache, demos=[PLAT], cloner=cl, lister=lambda: REAL_REFS)
        self.assertEqual(out["ref"], "4.7-6ad6167")
        self.assertIn("no 4.8", out["ref_reason"])

        def offline():
            raise OSError("network is unreachable")
        out = D.fetch("4.8-stable", dest=cache, demos=[PLAT], cloner=cl, lister=offline)
        self.assertEqual(out["ref"], "4.7-6ad6167")
        self.assertTrue(out["from_cache"])
        self.assertIn("couldn't be reached", out["ref_reason"])
        with self.assertRaises(D.DemoError):
            D.fetch("4.8-stable", dest=self.tmp / "elsewhere" / "x", demos=[PLAT], cloner=cl, lister=offline)

    def test_a_branch_that_moved_on_is_fetched_again(self):
        cache = self.tmp / "master"
        a = D.fetch(dest=cache, ref="master", demos=[PLAT], cloner=FixtureCloner(commit="a" * 40))
        self.assertEqual(a["commit"], "a" * 40)
        b = D.fetch(dest=cache, ref="master", demos=[PLAT], cloner=FixtureCloner(commit="b" * 40))
        self.assertFalse(b["from_cache"])
        self.assertEqual(b["commit"], "b" * 40)
        self.assertIn(f"master moved from {'a' * 12} to {'b' * 12}", b["ref_reason"])
        # Not moved: the cache, no clone.
        cl = FixtureCloner(commit="b" * 40)
        c = D.fetch(dest=cache, ref="master", demos=[PLAT], cloner=cl)
        self.assertTrue(c["from_cache"])
        self.assertEqual(cl.clones, [])
        # Offline: the cached commit is used, and the reason says the check couldn't be made.
        cl = FixtureCloner(commit="c" * 40)
        cl.offline = True
        d = D.fetch(dest=cache, ref="master", demos=[PLAT], cloner=cl)
        self.assertTrue(d["from_cache"])
        self.assertEqual(d["commit"], "b" * 40)
        self.assertIn("couldn't check whether master has moved on", d["ref_reason"])
        # refresh=True clones again even when nothing moved.
        cl = FixtureCloner(commit="b" * 40)
        e = D.fetch(dest=cache, ref="master", demos=[PLAT], cloner=cl, refresh=True)
        self.assertFalse(e["from_cache"])
        self.assertEqual(cl.clones, ["master"])

    def test_refuses_to_overwrite_a_folder_it_did_not_make(self):
        dest = self.tmp / "mine"
        dest.mkdir()
        (dest / "notes.txt").write_text("keep me")
        with self.assertRaises(D.DemoError):
            D.fetch(dest=dest, ref=REF, demos=[PLAT], cloner=FixtureCloner())
        self.assertEqual((dest / "notes.txt").read_text(), "keep me")


# ====================================================================================================== reading


class ReadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plat = D.read_demo(FIX / PLAT, root=FIX)
        cls.cam = D.read_demo(FIX / CAM, root=FIX)

    def script(self, demo, path):
        return next(s for s in demo["scripts"] if s["path"] == path)

    def test_project(self):
        d = self.plat
        self.assertEqual((d["path"], d["name"], d["title"]), (PLAT, "tiny_platformer", "Tiny Platformer"))
        self.assertEqual(d["godot_version"], "4.7")
        self.assertEqual(d["features"], ["4.7", "GL Compatibility"])
        self.assertEqual(d["main_scene"], "res://level/level.tscn")
        self.assertEqual(d["description"], "A tiny platformer for Periscope's tests.\n\nThe player walks and jumps.")
        self.assertEqual(d["autoloads"], {"Game": "res://global.gd"})
        self.assertEqual(d["autoload_globals"], ["Game"])
        self.assertEqual(d["actions"], {"move_left": ["A", "Left", "gamepad"], "move_right": ["D", "Right"],
                                        "jump": ["Space", "left mouse button"]})
        self.assertEqual(d["readme_sentence"]["text"], "This demo is a tiny 2D platformer used by Periscope's tests.")

    def test_scripts(self):
        d = self.plat
        self.assertEqual([s["path"] for s in d["scripts"]],
                         [".broken-gdscripts/old.gd", "art_user.gd", "broken.gd", "global.gd", "hud.gd",
                          "level/coin.gd", "player/player.gd"])
        p = self.script(d, "player/player.gd")
        self.assertEqual((p["base"], p["class_name"], p["godot"]), ("CharacterBody2D", "TinyPlayer", "4"))
        self.assertEqual(p["actions"], ["jump", "move_left", "move_right"])
        self.assertEqual(p["lines"], 18)
        self.assertTrue(p["comment"]["doc"])
        self.assertEqual(p["comment"]["text"], "A tiny platformer player: it walks with move_left and move_right and "
                                               "jumps with jump. Gravity comes from the `physics/2d/default_gravity` "
                                               "project setting.")
        self.assertIsNone(span_problem(p["comment"]["span"], p["code"]))     # the span is a verbatim quote
        self.assertEqual(p["uses"][0]["scene"], "player/player.tscn")
        self.assertEqual(p["uses"][0]["children"], ["Sprite2D (Sprite2D)", "CollisionShape2D (CollisionShape2D)",
                                                    "Camera2D (Camera2D)"])
        self.assertIsNone(p["uses"][0]["parent"])
        coin = self.script(d, "level/coin.gd")
        self.assertEqual(coin["comment"]["text"],
                         "A coin that disappears when the player touches it, and says so with its signal.")
        self.assertEqual(coin["uses"][0]["parent"], "Level")
        self.assertIsNone(self.script(d, "broken.gd")["comment"])           # its comment documents a member
        self.assertEqual(self.script(d, "hud.gd")["autoloads_used"], ["Game"])
        self.assertEqual(self.script(d, "global.gd")["uses"], [{"autoload": "Game"}])
        self.assertEqual(self.script(d, ".broken-gdscripts/old.gd")["ignored"],
                         "in a hidden folder, which Godot ignores")
        self.assertIsNone(self.script(d, "player/player.gd")["ignored"])
        spin = self.script(self.cam, "spinner.gd")
        self.assertEqual(spin["notices"], ["Copyright (c) 2021 Example Person", "SPDX-License-Identifier: MIT"])
        self.assertEqual(spin["comment"]["text"], "Spins the node around the Y axis at a steady rate, whatever the "
                                                  "frame rate.")

    def test_scenes_shaders_licences_credits(self):
        d = self.plat
        level = next(s for s in d["scenes"] if s["path"] == "level/level.tscn")
        self.assertEqual(level["root_type"], "Node2D")
        self.assertEqual(level["outline"], "Level (Node2D)\n  TinyPlayer (instance of player/player.tscn)\n"
                                           "  Coin (Area2D) - level/coin.gd\n    CollisionShape2D (CollisionShape2D)\n"
                                           "  HUD (CanvasLayer)\n    Score (Label) - hud.gd")
        cam = self.cam
        self.assertEqual(cam["shaders"][0]["path"], "sky.gdshader")
        self.assertEqual(cam["shaders"][0]["shader_type"], "sky")
        self.assertEqual([(lic["path"], lic["scope"]) for lic in cam["licenses"]], [("LICENSE", "demo")])
        self.assertIn("Copyright (c) 2020 Example Contributor", cam["licenses"][0]["text"])
        self.assertEqual(cam["credits"], ["Music Tiny Loop by Example Composer (example.com), CC-BY 4.0."])
        self.assertEqual(d["credits"], [])

    def test_outline_cap_is_visible(self):
        sc = D.parse_tscn('[gd_scene format=3]\n\n[node name="Root" type="Node"]\n' + "".join(
            f'\n[node name="N{i}" type="Node2D" parent="."]\n' for i in range(70)))
        out = D.scene_outline(sc)
        self.assertEqual(len(out.splitlines()), D.MAX_OUTLINE_NODES + 1)
        self.assertTrue(out.endswith(f"… and {71 - D.MAX_OUTLINE_NODES} more nodes"))


class CommentTest(unittest.TestCase):
    def test_member_comment_is_not_the_script_comment(self):
        self.assertIsNone(D.leading_comment("extends Node\n\n## Speed in pixels per second.\nvar speed := 10.0\n"))
        self.assertIsNone(D.leading_comment("extends Node\n# Emitted when hit by the player.\nsignal hit\n"))

    def test_doc_comment_preferred_and_first_paragraph_only(self):
        code = ("# This script can be run from the script editor in many ways.\n@tool\nextends EditorScript\n\n"
                "## Creates a neutral lookup texture for color correction.\n##\n## Second paragraph here.\n\n"
                "func _run():\n\tpass\n")
        c = D.leading_comment(code)
        self.assertTrue(c["doc"])
        self.assertEqual(c["text"], "Creates a neutral lookup texture for color correction.")
        self.assertIsNone(span_problem(c["span"], code))

    def test_notices_headers_and_short_text_are_not_descriptions(self):
        self.assertIsNone(D.leading_comment("# Copyright (c) 2023 Someone\n# SPDX-License-Identifier: MIT\n"
                                            "extends Node\n"))
        self.assertIsNone(D.leading_comment("extends Node\n# EXPORTED VARIABLES\n\n@export var x := 1\n"))
        self.assertIsNone(D.leading_comment("extends Node\n# TODO\n\nfunc f():\n\tpass\n"))
        self.assertIsNone(D.leading_comment("extends Control\n# Joypads demo, written by Dana <d@example.com>\n\n"
                                            "func f():\n\tpass\n"))
        self.assertEqual(D.notice_lines("extends Control\n# Joypads demo, written by Dana <d@example.com>\n"
                                        "# Licensed under the MIT license\n"),
                         ["Joypads demo, written by Dana <d@example.com>", "Licensed under the MIT license"])

    def test_actions_skip_comments_but_read_strings(self):
        info = D.script_info('extends Node\n# Input.is_action_pressed("not_this")\nfunc f():\n'
                             '\tif Input.is_action_just_pressed(&"jump" + suffix) or event.is_action("shoot"):\n'
                             '\t\tvar v := Input.get_vector("left", "right", "up", "down")  # "comment"\n')
        self.assertEqual(info["actions"], ["jump", "shoot", "left", "right", "up", "down"])
        self.assertEqual(info["base"], "Node")
        self.assertEqual(D.script_info("class_name Foo extends Node2D\n")["base"], "Node2D")
        self.assertEqual(D.script_info("func f():\n\tpass\n")["base"], "RefCounted")

    def test_readme_sentence_skips_headings_images_and_labels(self):
        text, span = D.readme_sentence("# Title\n\n![shot](a.png)\n\nLanguage: GDScript\n\n3D Platformer demo using "
                                       "a [`CharacterBody3D`](https://docs.example/cb3d). It has more.\n")
        self.assertEqual(text, "3D Platformer demo using a CharacterBody3D.")
        self.assertEqual(span, "3D Platformer demo using a [`CharacterBody3D`](https://docs.example/cb3d).")
        self.assertEqual(D.readme_sentence("# Only a heading\n"), ("", ""))


class ClassifyTest(TempDirs):
    def test_asset_errors_need_the_file_upstream(self):
        errs = [{"line": 3, "kind": "parse", "message": 'Preload file "res://art/robot.png" does not exist.'},
                {"line": 3, "kind": "parse", "message": 'Cannot infer the type of "ROBOT" constant because the value '
                                                        "doesn't have a set type."},
                {"line": 9, "kind": "parse", "message": 'Identifier "nope" not declared in the current scope.'}]
        code, assets = D.classify_errors(errs, ["art/robot.png"])
        self.assertEqual([e["line"] for e in code], [9])
        self.assertEqual(assets[0]["asset"], "art/robot.png")
        self.assertTrue(assets[1]["consequence"])
        code, assets = D.classify_errors(errs, [])            # not upstream either: a real error
        self.assertEqual(len(code), 3)
        self.assertEqual(assets, [])
        code, _ = D.classify_errors([{"line": 1, "message": 'Preload file "res://other.gd" does not exist.'}], None)
        self.assertEqual(len(code), 1)                         # a missing script is never an asset

    def test_missing_assets_follows_scenes(self):
        proj = self.tmp
        (proj / "a.tscn").write_text('[gd_scene format=3]\n[ext_resource type="PackedScene" path="res://b.tscn" '
                                     'id="1"]\n[ext_resource type="Script" path="res://a.gd" id="2"]\n')
        (proj / "b.tscn").write_text('[gd_scene format=3]\n[ext_resource type="Texture2D" path="res://t.png" id="1"]\n'
                                     '[ext_resource type="PackedScene" path="res://a.tscn" id="2"]\n')
        self.assertEqual(D.missing_assets(proj, "a.tscn"), ["t.png"])
        self.assertEqual(D.missing_assets(proj, "a.tscn", upstream=[]), [])
        (proj / "t.png").write_text("")
        self.assertEqual(D.missing_assets(proj, "a.tscn"), [])

    def test_godot3_hints_skip_node_paths(self):
        self.assertEqual(D.godot3_hints("extends Node\n@onready var camera := $Camera as Camera2D\n"), [])
        self.assertEqual(len(D.godot3_hints("extends Node\nvar c: Camera\n")), 1)


class RequestTest(unittest.TestCase):
    def test_request_names_base_scene_role_actions_and_keys(self):
        d = D.read_demo(FIX / PLAT, root=FIX)
        player = next(s for s in d["scripts"] if s["path"] == "player/player.gd")
        req = D.request_for(d, player)
        self.assertTrue(req.startswith('Write a Godot 4 CharacterBody2D script, res://player/player.gd, for Godot\'s '
                                       'official "Tiny Platformer" demo (2d/tiny_platformer).'))
        self.assertIn("It declares class_name TinyPlayer.", req)
        self.assertIn("What it does: A tiny platformer player", req)
        self.assertIn("In player/player.tscn it is attached to TinyPlayer (CharacterBody2D), the scene's root; its "
                      "children: Sprite2D (Sprite2D), CollisionShape2D (CollisionShape2D), Camera2D (Camera2D).", req)
        self.assertIn("Input Map actions it reads: jump (Space, left mouse button); move_left (A, Left, gamepad); "
                      "move_right (D, Right).", req)
        self.assertTrue(req.endswith("Reply with the complete script in one gdscript code block."))
        hud = next(s for s in d["scripts"] if s["path"] == "hud.gd")
        req = D.request_for(d, hud)
        self.assertIn("About the demo: This demo is a tiny 2D platformer used by Periscope's tests.", req)
        self.assertIn("It uses the project's autoload Game (res://global.gd).", req)
        glob = next(s for s in d["scripts"] if s["path"] == "global.gd")
        self.assertIn("It is the project's autoload (singleton) named Game.", D.request_for(d, glob))


class TextTest(unittest.TestCase):
    """README and comment text as it becomes facts and requests: API names must come through exactly."""

    def test_markdown_keeps_snake_case_and_code(self):
        self.assertEqual(D._md_plain("This demo uses `move_and_slide()` to move a `CharacterBody2D`."),
                         "This demo uses move_and_slide() to move a CharacterBody2D.")
        self.assertEqual(D._md_plain("a fake wall using TileMap's `_tile_data_runtime_update()` method."),
                         "a fake wall using TileMap's _tile_data_runtime_update() method.")
        self.assertEqual(D._md_plain("sets `AudioServer.playback_speed_scale` and initial_velocity"),
                         "sets AudioServer.playback_speed_scale and initial_velocity")
        self.assertEqual(D._md_plain("**Note:** *decent* __strong__ _it_ and ***both*** [`Node3D`](https://x.y/z)"),
                         "Note: decent strong it and both Node3D")
        self.assertEqual(D._md_plain("**bold with _inner_ marks**"), "bold with inner marks")

    def test_readme_sentence_with_snake_case_is_quoted_exactly(self):
        readme = ("# Dynamic TileMap Layers\n\nExample of how to make a fake wall using TileMap's\n"
                  "`_tile_data_runtime_update()` method. It has more.\n")
        text, span = D.readme_sentence(readme)
        self.assertEqual(text, "Example of how to make a fake wall using TileMap's _tile_data_runtime_update() method.")
        self.assertIsNone(span_problem(span, readme))

    def test_readme_sentence_that_introduces_a_list(self):
        readme = ("# Saving and Loading\n\nThis demo showcases how to save a simple game with each serialization\n"
                  "format supported by Godot:\n\n- ConfigFile\n- JSON\n\nMore formats may be added in the future.\n")
        text, span = D.readme_sentence(readme)
        self.assertEqual(text, "This demo showcases how to save a simple game with each serialization format "
                               "supported by Godot: ConfigFile, JSON.")
        self.assertIsNone(span_problem(span, readme))
        readme = ("# Navigation Polygon 2D\n\nExample of using 2D navigation using:\n"
                  "- [`NavigationRegion2D`](https://docs.godotengine.org/en/latest/classes/class_navigationregion2d.html)\n"
                  "- [`NavigationAgent2D`](https://docs.godotengine.org/en/latest/classes/class_navigationagent2d.html)\n"
                  "\nLanguage: GDScript\n")
        text, span = D.readme_sentence(readme)
        self.assertEqual(text, "Example of using 2D navigation using: NavigationRegion2D, NavigationAgent2D.")
        self.assertIsNone(span_problem(span, readme))
        # Long items can't be folded in: that paragraph is passed over, never quoted with a dangling colon.
        long_items = ("# Procedural Materials\n\nThis demo includes materials made with 3 different techniques:\n\n"
                      "- **Scripting:** Uses the Image class to procedurally generate an ImageTexture on the CPU, "
                      "which suits static textures only.\n- **Shaders:** Uses a 2D shader.\n\n"
                      "The materials are shown on spheres in one scene.\n")
        self.assertEqual(D.readme_sentence(long_items)[0], "The materials are shown on spheres in one scene.")

    def test_readme_sentence_skips_notes_links_and_later_sections(self):
        readme = ("# Multiple Resolutions\n\n**Note:** This demo is intended to showcase what Godot can do.\n\n"
                  "If you're in a hurry, see [the crash course](#crash-course).\n\n___\n\n"
                  "This project demonstrates how to handle screens of many sizes.\n")
        self.assertEqual(D.readme_sentence(readme)[0], "This project demonstrates how to handle screens of many sizes.")
        readme = ("# WebRTC\n\nThis demo is divided in 2 parts:\n\n- The `server` folder contains the signaling server "
                  "written in GDScript, so it can be run by a game server running Godot\n- The rest.\n\n"
                  "Check out this demo on the asset library: https://godotengine.org/asset-library/asset/1\n\n"
                  "## Protocol\n\nWith `type` being the message type, and `data` being the message data.\n")
        self.assertEqual(D.readme_sentence(readme), ("", ""))       # nothing in the introduction describes it
        # The first heading is the title, whatever its level.
        self.assertEqual(D.readme_sentence("## Title\n\nThis demo has a level-two title.\n\n## More\n\nNot this.\n")[0],
                         "This demo has a level-two title.")

    def test_credits_need_a_credit_not_just_the_word_by(self):
        readme = ("# Kinematic Character 2D\n\nExample of a character controller using "
                  "[`CharacterBody2D`](https://docs.example/cb2d).\nThe character is affected by moving platforms, "
                  "can jump through one-way platforms, etc.\n\nThe ragdoll setup was performed by following the "
                  "[Ragdoll system](https://docs.example/ragdoll) tutorial.\n\nIt shows the techniques supported by "
                  "Godot, see [the docs](https://docs.example/aa).\n\nIt generates audio frame-by-frame, see "
                  "[here](https://docs.example/gen).\n\n## Sounds\n\n"
                  "- [Sunrise](https://freesound.org/people/nyoz/sounds/614202/) by nyoz\n"
                  "- [Ding](https://freesound.org/x) by [MatthewWong](https://freesound.org/people/MatthewWong)\n\n"
                  "This project uses the Virtual joystick add-on by Marco F for touch input: "
                  "https://godotengine.org/asset-library/asset/1787\n\n"
                  "Files in `polyhaven/` are downloaded from <https://polyhaven.com/a/dutch_ship_medium> and are "
                  "licensed under CC0 1.0 Universal.\n")
        self.assertEqual(D.readme_credits(readme), [
            "Sunrise by nyoz", "Ding by MatthewWong",
            "This project uses the Virtual joystick add-on by Marco F for touch input: "
            "https://godotengine.org/asset-library/asset/1787",
            "Files in polyhaven/ are downloaded from <https://polyhaven.com/a/dutch_ship_medium> and are licensed under "
            "CC0 1.0 Universal."])

    def test_list_like_comment_lines_are_joined_as_a_list(self):
        c = D.leading_comment("## Set up different Split Screens\n## Provide Input configuration\n"
                              "## Connect Split Screens to Play Area\nextends Node\n\nfunc f():\n\tpass\n")
        self.assertEqual(c["text"], "Set up different Split Screens; Provide Input configuration; Connect Split "
                                    "Screens to Play Area")
        prose = D.leading_comment("extends Node\n## Moves the player with the\n## CharacterBody2D API and reads the "
                                  "input.\n\nfunc f():\n\tpass\n")
        self.assertEqual(prose["text"], "Moves the player with the CharacterBody2D API and reads the input.")

    def test_godot3_key_codes_and_punctuation_keys(self):
        key = ('Object(InputEventKey,"resource_local_to_scene":false,"device":-1,"keycode":%d,"physical_keycode":%d,'
               '"unicode":0,"echo":false,"script":null)')
        proj = D.read_project('config_version=5\n[application]\nconfig/features=PackedStringArray("4.7")\n[input]\n'
                              'move_left={\n"deadzone": 0.5,\n"events": [' + key % (16777231, 0) + ", "
                              + key % (65, 0) + ']\n}\nzoom_in={\n"deadzone": 0.5,\n"events": [' + key % (0, 61)
                              + ", " + key % (16777300, 0) + ']\n}\n')
        self.assertEqual(proj["actions"], {"move_left": ["Left (a Godot 3 key code that Godot 4 ignores)", "A"],
                                           "zoom_in": ["=", "a Godot 3 key code that Godot 4 ignores"]})

    def test_godot_major_from_features_or_config_version(self):
        self.assertEqual(D.read_project('config_version=5\n[application]\nconfig/features=PackedStringArray("4.7", '
                                        '"Forward Plus")\n')["godot_major"], "4")
        p3 = D.read_project('config_version=4\n[application]\nconfig/name="Old"\n')
        self.assertEqual((p3["godot_major"], p3["godot_version"], p3["config_version"]), ("3", None, "4"))
        self.assertEqual(D.read_project("config_version=5\n")["godot_major"], "4")
        self.assertEqual(D.read_project("config_version=3\n")["godot_major"], "3")       # Godot 3.0
        self.assertIsNone(D.read_project('[application]\nconfig/name="?"\n')["godot_major"])   # never assumed 4


class Godot3ProjectTest(unittest.TestCase):
    def test_a_godot3_project_is_labelled_godot3(self):
        d = D.read_demo(FIX / OLD, root=FIX)
        self.assertEqual((d["godot_major"], d["godot_version"], d["config_version"]), ("3", None, "4"))
        player = d["scripts"][0]
        self.assertEqual((player["path"], player["godot"], player["base"]), ("player.gd", "3", "KinematicBody2D"))
        self.assertTrue(D.request_for(d, player).startswith("Write a Godot 3 KinematicBody2D script"))
        proj = next(r for r in D.demo_sources(d, {"ref": REF, "commit": COMMIT}) if r["part"] == "project")
        self.assertIn("Godot 3.", proj["text"])
        self.assertTrue(D.godot3_hints(player["code"]))


class EnvTest(unittest.TestCase):
    def test_the_demo_copy_keeps_godots_user_folders_inside_it(self):
        with D._DemoProject(FIX / PLAT) as proj:
            env = proj.env()
            keys = ["APPDATA", "LOCALAPPDATA"] if os.name == "nt" else ["HOME", "XDG_DATA_HOME", "XDG_CONFIG_HOME",
                                                                          "XDG_CACHE_HOME"]
            for k in keys:
                self.assertTrue(Path(env[k]).is_dir(), k)
                self.assertEqual(Path(env[k]).parent, proj.root, k)
            self.assertEqual(env, gd._redirected_env(proj.root))
            self.assertTrue((proj.dir / "project.godot").is_file())
        self.assertFalse(proj.root.exists())


def _run_result(**kw) -> dict:
    return {"code": 0, "output": "", "timed_out": False, "cut": None, "seconds": 0.1, "dropped_bytes": 0, "bytes": 0,
            "stalled": False, "stopped": None, **kw}


class VerifyBookkeepingTest(unittest.TestCase):
    """verify_demo with Godot's runs simulated (godot._run replaced), for the cases real Godot can't be made to
    produce on demand: a refusal with no error printed, a timeout, endless output, a re-check that never reports
    back, and an import that times out."""

    AUTOLOAD_ERR = ("SCRIPT ERROR: Compile Error: Identifier not found: Game\n"
                    "          at: GDScript::reload (res://hud.gd:5)\n")

    def verify(self, outcomes: dict, loader: dict | None = None, import_timed_out: bool = False, demo=None):
        demo = demo or D.read_demo(FIX / PLAT, root=FIX)

        def run(cmd, proj, timeout, limit=None, watch=None, watch_for=(), stall=None):
            if "--import" in cmd:
                if not import_timed_out:
                    (Path(cmd[cmd.index("--path") + 1]) / ".godot").mkdir(exist_ok=True)
                return _run_result(timed_out=import_timed_out, code=None if import_timed_out else 0)
            if cmd[-1] == "res://_periscope_loader.gd":
                return loader or _run_result(code=1)
            return outcomes.get(cmd[-1], _run_result())
        with mock.patch.object(gd, "_run", side_effect=run), \
                mock.patch.object(gd, "_godot", return_value="/fake/godot"), \
                mock.patch.object(gd, "_probe", return_value=FAKE_VERSION):
            return D.verify_demo(demo, upstream=FixtureCloner().files())["scripts"]

    def test_a_refusal_without_an_error_is_an_error(self):
        v = self.verify({"res://player/player.gd": _run_result(code=1)})
        p = v["player/player.gd"]
        self.assertEqual(p["status"], "error")
        self.assertEqual(p["errors"][0]["kind"], "load")
        self.assertIn("printed no error for it (exit code 1)", p["errors"][0]["message"])
        self.assertEqual(v["level/coin.gd"]["status"], "ok")
        demo = D.read_demo(FIX / PLAT, root=FIX)
        next(s for s in demo["scripts"] if s["path"] == "player/player.gd")["invalid_utf8"] = True
        v = self.verify({"res://player/player.gd": _run_result(code=1)}, demo=demo)
        self.assertIn("isn't valid UTF-8", v["player/player.gd"]["errors"][0]["message"])

    def test_godots_message_naming_the_script_is_kept(self):
        out = ("ERROR: Script 'res://player/player.gd' contains invalid unicode (UTF-8), so it was not loaded.\n"
               "   at: load_source_code (modules/gdscript/gdscript.cpp:1101)\n")
        p = self.verify({"res://player/player.gd": _run_result(code=1, output=out)})["player/player.gd"]
        self.assertEqual(p["status"], "error")
        self.assertEqual(p["errors"][0]["kind"], "load")
        self.assertIn("contains invalid unicode", p["errors"][0]["message"])

    def test_timeout_and_endless_output(self):
        v = self.verify({"res://player/player.gd": _run_result(code=None, timed_out=True),
                         "res://level/coin.gd": _run_result(code=-9, cut="Godot printed more than 8 MB, so it was "
                                                                          "stopped there")})
        p = v["player/player.gd"]
        self.assertEqual((p["status"], p["errors"][-1]["kind"]), ("error", "timeout"))
        self.assertIn("didn't finish checking it within", p["unfinished"])
        c = v["level/coin.gd"]
        self.assertEqual((c["status"], c["errors"][-1]["kind"]), ("error", "output"))
        self.assertNotIn("unfinished", c)              # endless output is the script's doing: a real verdict

    def test_a_recheck_that_never_reports_back_is_unfinished(self):
        hud = {"res://hud.gd": _run_result(code=1, output=self.AUTOLOAD_ERR)}
        h = self.verify(hud, loader=_run_result(code=1, output="PERISCOPE_START res://hud.gd\n"))["hud.gd"]
        self.assertEqual(h["status"], "error")
        self.assertIn("didn't finish", h["unfinished"])
        h = self.verify(hud, loader=_run_result(code=None, timed_out=True))["hud.gd"]
        self.assertIn("(timed out)", h["unfinished"])
        h = self.verify(hud, loader=_run_result(output="PERISCOPE_START res://hud.gd\nPERISCOPE_CHECKED res://hud.gd "
                                                       "1\n"))["hud.gd"]
        self.assertEqual((h["status"], h["checked_with"]), ("ok", "scene tree load"))
        self.assertNotIn("unfinished", h)

    def test_an_import_that_timed_out_leaves_errors_unfinished(self):
        broken = ("SCRIPT ERROR: Parse Error: Could not find type \"TinyPlayer\" in the current scope.\n"
                  "          at: GDScript::reload (res://level/coin.gd:9)\n")
        v = self.verify({"res://level/coin.gd": _run_result(code=1, output=broken)}, import_timed_out=True)
        self.assertIn("import step timed out", v["level/coin.gd"]["unfinished"])
        self.assertEqual(v["player/player.gd"]["status"], "ok")
        self.assertNotIn("unfinished", v["player/player.gd"])


# ====================================================================================================== with Godot


@needs_godot
class VerifyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cl = FixtureCloner()
        cls.files = {d: [f[len(d) + 1:] for f in cl.files() if f.startswith(d + "/")] for d in (PLAT, CAM)}
        cls.plat = D.read_demo(FIX / PLAT, root=FIX)
        cls.cam = D.read_demo(FIX / CAM, root=FIX)
        cls.vp = D.verify_demo(cls.plat, godot=GODOT_BIN, upstream=cls.files[PLAT])
        cls.vc = D.verify_demo(cls.cam, godot=GODOT_BIN, upstream=cls.files[CAM])

    def test_checked_in_its_own_project(self):
        v = self.vp["scripts"]
        self.assertTrue(self.vp["import"]["ok"])
        self.assertTrue(self.vp["version"].startswith("4."))
        for path in ("player/player.gd", "level/coin.gd", "global.gd"):
            self.assertEqual(v[path]["status"], "ok", (path, v[path]))
            self.assertEqual(v[path]["errors"], [])
        # The coin uses the player's class_name: alone, outside its project, Godot can't know the type.
        alone = gd.check_script(next(s["code"] for s in self.plat["scripts"] if s["path"] == "level/coin.gd"),
                                godot=GODOT_BIN)
        self.assertFalse(alone["ok"])
        self.assertIn("TinyPlayer", alone["errors"][0]["message"])

    def test_parse_error_is_kept_as_an_error(self):
        b = self.vp["scripts"]["broken.gd"]
        self.assertEqual(b["status"], "error")
        self.assertEqual(b["errors"][0]["line"], 4)
        self.assertIn('"onready" keyword was removed', b["errors"][0]["message"])
        self.assertTrue(b["godot3"])

    def test_autoload_names_are_checked_with_the_autoloads_registered(self):
        h = self.vp["scripts"]["hud.gd"]
        self.assertEqual(h["status"], "ok", h)
        self.assertEqual(h["checked_with"], "scene tree load")

    def test_assets_not_downloaded_are_kept_apart(self):
        a = self.vp["scripts"]["art_user.gd"]
        self.assertEqual(a["status"], "ok", a)
        self.assertEqual(a["asset_errors"][0]["asset"], "art/robot.png")
        s = self.vc["scripts"]["spawner.gd"]
        self.assertEqual(s["status"], "ok", s)
        self.assertEqual(s["asset_errors"][0]["needs"], ["models/crate.png"])
        # An asset the demo doesn't have upstream is a real error.
        strict = D.verify_demo({**self.cam, "scripts": [x for x in self.cam["scripts"] if x["path"] == "spawner.gd"]},
                               godot=GODOT_BIN, upstream=[])
        self.assertEqual(strict["scripts"]["spawner.gd"]["status"], "error")

    def test_ignored_folder_not_checked(self):
        o = self.vp["scripts"][".broken-gdscripts/old.gd"]
        self.assertEqual(o["status"], "ignored")
        self.assertIsNone(o["ok"])

    def test_every_camera_script_passes(self):
        self.assertEqual({p: v["status"] for p, v in self.vc["scripts"].items()},
                         {"follow_camera.gd": "ok", "spawner.gd": "ok", "spinner.gd": "ok"})

    def test_edge_cases_invalid_utf8_abstract_class_and_its_subclass(self):
        tmp = Path(tempfile.mkdtemp(prefix="godot-demos-edge-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        shutil.copytree(FIX / EDGE, tmp / EDGE)
        (tmp / EDGE / "badutf8.gd").write_bytes(BAD_UTF8)
        demo = D.read_demo(tmp / EDGE, root=tmp)
        self.assertTrue(next(s for s in demo["scripts"] if s["path"] == "badutf8.gd")["invalid_utf8"])
        v = D.verify_demo(demo, godot=GODOT_BIN)["scripts"]
        # Godot refuses the file but ties its error to no script line: still an error, never "ok".
        bad = v["badutf8.gd"]
        self.assertEqual(bad["status"], "error", bad)
        self.assertEqual(bad["errors"][0]["kind"], "load")
        self.assertIn("UTF-8", bad["errors"][0]["message"])
        # A correct @abstract class that reads an autoload, and a script that extends it, pass.
        for path in ("score_shower.gd", "fancy_score.gd"):
            self.assertEqual(v[path]["status"], "ok", (path, v[path]))
            self.assertEqual(v[path]["checked_with"], "scene tree load")
        self.assertEqual(v["game.gd"]["status"], "ok")


@needs_godot
class AutoloadRecheckTest(unittest.TestCase):
    """The re-check that loads scripts with the project's autoloads registered (verify_demo's `_LOADER`) never calls a
    method on a loaded script, and one script that stops it costs only its own time."""

    HUD_FUNCS = {"hud_own.gd": "func can_instantiate() -> bool:\n\treturn true\n",
                 "hud_static_false.gd": "static func can_instantiate() -> bool:\n\treturn false\n",
                 "hud_static_tool.gd": "static func is_tool() -> bool:\n\treturn false\n",
                 # Compiles only with the autoload registered, then never finishes loading: hangs the re-check alone.
                 "hud_spin.gd": ("static var spin: int = _forever()\n\n\nstatic func _forever() -> int:\n"
                                 "\twhile true:\n\t\tpass\n\treturn 0\n")}

    def demo(self, names):
        """The tiny platformer with hud.gd's copies that add HUD_FUNCS[name], keeping `names` (and global.gd)."""
        tmp = Path(tempfile.mkdtemp(prefix="godot-demos-recheck-"))
        self.addCleanup(shutil.rmtree, tmp, True)
        shutil.copytree(FIX / PLAT, tmp / PLAT)
        hud = (FIX / PLAT / "hud.gd").read_text(encoding="utf-8")
        for name, func in self.HUD_FUNCS.items():
            (tmp / PLAT / name).write_text(hud + "\n\n" + func, encoding="utf-8")
        demo = D.read_demo(tmp / PLAT, root=tmp)
        keep = {"global.gd", *names}
        return {**demo, "scripts": [s for s in demo["scripts"] if s["path"] in keep]}

    def verify(self, names, timeout):
        t0 = time.monotonic()
        v = D.verify_demo(self.demo(names), godot=GODOT_BIN, timeout=timeout)["scripts"]
        return v, time.monotonic() - t0

    def test_the_scripts_own_functions_are_never_called(self):
        """The loader used to call s.can_instantiate() (and s.is_abstract()), which GDScript sends to the script's own
        function of that name: a non-static one stopped the loader (the re-check then sat until its time limit and
        left every script from there on unfinished), a static one returning false read as "Godot couldn't load the
        script". All are as fine as hud.gd itself."""
        names = ["hud.gd", "hud_own.gd", "hud_static_false.gd", "hud_static_tool.gd"]
        v, took = self.verify(names, timeout=60)
        self.assertLess(took, 40, f"no re-check waits for the 60 s time limit ({took:.1f} s)")
        self.assertNotIn("can_instantiate", D._LOADER)
        for name in names:
            self.assertEqual((v[name]["status"], v[name]["errors"], v[name].get("checked_with")),
                             (v["hud.gd"]["status"], v["hud.gd"]["errors"], "scene tree load"), name)
            self.assertNotIn("unfinished", v[name])
        self.assertEqual(v["hud.gd"]["status"], "ok")

    def test_a_loader_error_fails_that_script_alone_at_once(self):
        # Should the loader itself hit a script error on a script (here: the old loader), that script alone fails,
        # at once, and the scripts after it are loaded in another run.
        old = D._LOADER.replace("s != null and s is Script", "s != null and s is Script and s.can_instantiate()")
        self.assertNotEqual(old, D._LOADER)
        with mock.patch.object(D, "_LOADER", old):
            v, took = self.verify(["hud.gd", "hud_own.gd", "hud_static_tool.gd"], timeout=60)
        self.assertLess(took, 40, f"the loader's error stops Godot at once, not at the 60 s limit ({took:.1f} s)")
        own = v["hud_own.gd"]
        self.assertEqual((own["status"], own["checked_with"], own["errors"][-1]["kind"]),
                         ("error", "scene tree load", "load"))
        self.assertIn("Periscope's loader", own["errors"][-1]["message"])
        self.assertIn("can_instantiate", own["errors"][-1]["message"])
        self.assertNotIn("unfinished", own)
        for name in ("hud.gd", "hud_static_tool.gd"):
            self.assertEqual((v[name]["status"], v[name]["checked_with"]), ("ok", "scene tree load"), name)

    def test_a_script_that_hangs_the_recheck_costs_its_own_time(self):
        v, took = self.verify(["hud.gd", "hud_spin.gd", "hud_static_tool.gd"], timeout=4)
        spin = v["hud_spin.gd"]
        self.assertEqual(spin["status"], "error")
        self.assertIn("didn't finish (timed out)", spin["unfinished"])
        for name in ("hud.gd", "hud_static_tool.gd"):        # the script after the hang is still checked
            self.assertNotIn("unfinished", v[name], name)
            self.assertEqual((v[name]["status"], v[name]["checked_with"]), ("ok", "scene tree load"), name)
        self.assertLess(took, 30, f"stopped about 4 s after the hang began ({took:.1f} s)")


@needs_godot
class ImportTest(TempDirs):
    def run_import(self, **kw):
        store = PackStore([self.tmp / "packs"])
        rep = {}
        out = D.import_demos(store, report=rep, fetcher=fixture_fetcher(self.tmp / "cache"), godot=GODOT_BIN, **kw)
        self.assertIs(out, rep)                    # the summary is the report that was passed in, filled in
        return store, store.get(out["pack"]["slug"]), out

    def test_import_writes_samples_facts_behaviours_sources_and_attribution(self):
        _, pack, out = self.run_import()
        self.assertEqual(pack.name, "Godot 4.8 (official demos)")
        self.assertEqual(pack.meta["license"], "MIT (code); assets not imported")
        self.assertEqual((out["ref"], out["commit"]), (REF, COMMIT))
        self.assertEqual(out["demos"], [PLAT, CAM])
        self.assertEqual((out["scripts"], out["scripts_ok"], out["scripts_error"], out["scripts_ignored"]),
                         (10, 8, 1, 1))
        self.assertEqual(out["scripts_asset_only"], 2)
        self.assertEqual(out["shaders"], 1)
        self.assertEqual(out["failing"][0]["path"], f"{PLAT}/broken.gd")
        self.assertTrue(out["godot"].startswith("4."))

        samples = {s["path"]: s for s in pack._read_jsonl("samples.jsonl")}
        self.assertEqual(len(samples), 10)         # 9 scripts (the ignored one isn't imported) + 1 shader
        self.assertNotIn(f"{PLAT}/.broken-gdscripts/old.gd", samples)
        p = samples[f"{PLAT}/player/player.gd"]
        self.assertEqual((p["status"], p["lang"], p["demo"], p["godot_version"]), ("ok", "gdscript", PLAT, "4"))
        self.assertTrue(p["godot"]["in_project"])
        self.assertEqual(p["source"]["url"], f"{D.REPO}/blob/{COMMIT}/{PLAT}/player/player.gd")
        self.assertEqual(p["source"]["kind"], "demo")
        self.assertEqual(p["id"], D.sample_id(f"{PLAT}/player/player.gd", p["code"]))
        b = samples[f"{PLAT}/broken.gd"]
        self.assertEqual(b["status"], "error")
        self.assertIn("onready", b["errors"][0]["message"])
        self.assertEqual(samples[f"{CAM}/sky.gdshader"]["status"], "unchecked")
        self.assertEqual(samples[f"{CAM}/sky.gdshader"]["lang"], "gdshader")
        self.assertEqual(samples[f"{PLAT}/art_user.gd"]["godot"]["asset_errors"][0]["asset"], "art/robot.png")

        facts = pack.facts()
        self.assertTrue(all(f["status"] == "confirmed" and f["source"]["kind"] == "demo" for f in facts))
        demo_facts = [f for f in facts if f["relation"] == "is described as"]
        self.assertEqual(len(demo_facts), 2)
        df = next(f for f in demo_facts if f["demo"]["path"] == PLAT)
        self.assertEqual(df["statement"], 'Godot\'s official "Tiny Platformer" demo (2d/tiny_platformer), in its '
                                          'README: "This demo is a tiny 2D platformer used by Periscope\'s tests."')
        self.assertIsNone(span_problem(df["source"]["span"], (FIX / PLAT / "README.md").read_text()))
        script_facts = {f["demo"]["file"]: f for f in facts if f["relation"] != "is described as"}
        self.assertEqual(sorted(script_facts), ["art_user.gd", "follow_camera.gd", "global.gd", "level/coin.gd",
                                                "player/player.gd", "spinner.gd"])
        sf = script_facts["level/coin.gd"]
        self.assertEqual(sf["statement"], 'level/coin.gd (Area2D) in the "Tiny Platformer" demo (2d/tiny_platformer): '
                                          'A coin that disappears when the player touches it, and says so with its '
                                          'signal.')
        self.assertIsNone(span_problem(sf["source"]["span"], (FIX / PLAT / "level" / "coin.gd").read_text()))
        self.assertEqual(sf["source"]["line"], 2)

        beh = pack.behaviours()
        paths = sorted(x["source"]["path"] for x in beh)
        self.assertEqual(paths, sorted(f"{PLAT}/{p}" for p in ("art_user.gd", "global.gd", "hud.gd", "level/coin.gd",
                                                               "player/player.gd"))
                         + sorted(f"{CAM}/{p}" for p in ("follow_camera.gd", "spawner.gd", "spinner.gd")))
        pb = next(x for x in beh if x["source"]["path"] == f"{PLAT}/player/player.gd")
        self.assertEqual(pb["status"], "confirmed")
        self.assertEqual(pb["weight"], 1.0)
        self.assertEqual(pb["source"]["kind"], "demo")
        self.assertEqual(pb["accepted"], "```gdscript\n" + p["code"].strip("\n") + "\n```")
        self.assertEqual(pb["turns"][0][0], "user")
        self.assertIn("CharacterBody2D script", pb["turns"][0][1])
        self.assertTrue(pb["godot"]["in_project"])
        self.assertEqual(out["behaviours_skipped"], {"Godot reported errors in the script, in its own project": 1})
        self.assertIn("no behaviour: Godot reported errors in the script, in its own project", out["dropped_by_reason"])

        srcs = pack.sources()
        self.assertEqual(len(srcs), 2)
        recs = next(r for r in srcs.values() if r[0]["demo"] == PLAT)
        parts = [r["part"] for r in recs]
        self.assertEqual(parts.count("readme"), 3)                    # Introduction, Features, Screenshots
        self.assertIn("project", parts)
        self.assertIn("scripts", parts)
        self.assertEqual(parts.count("scene"), 2)
        proj = next(r for r in recs if r["part"] == "project")
        self.assertIn("move_left (A, Left, gamepad)", proj["text"])
        self.assertIn("Autoloads: Game (res://global.gd).", proj["text"])

        att = pack.meta["attribution"]
        self.assertIn("Godot demo projects, Godot Engine contributors, MIT", att["demo projects"])
        self.assertIn(COMMIT, att["demo projects"])
        self.assertIn("Permission is hereby granted", att["license texts"]["godot-demo-projects/LICENSE.md"])
        self.assertIn("Copyright (c) 2020 Example Contributor", att["license texts"][f"{CAM}/LICENSE"])
        self.assertEqual(att["script notices"], {f"{CAM}/spinner.gd": "Copyright (c) 2021 Example Person / "
                                                                       "SPDX-License-Identifier: MIT"})
        self.assertEqual(att["readme credits"], {CAM: ["Music Tiny Loop by Example Composer (example.com), "
                                                       "CC-BY 4.0."]})
        self.assertEqual(att["asset licence files (assets not imported)"],
                         [f"{PLAT}/art/robot_license.txt", f"{CAM}/fonts/LICENSE.txt",
                          f"{CAM}/models/crate.LICENSE.md"])
        info = pack.meta["godot_demos"]
        self.assertEqual((info["ref"], info["commit"], info["ref_reason"]), (REF, COMMIT, "asked for"))
        self.assertEqual(info["demos"], [PLAT, CAM])
        self.assertEqual(info["refs"][REF]["commits"], [COMMIT])
        self.assertEqual(info["refs"][REF]["godot"], out["godot"])
        self.assertEqual((out["refused"], info["refused"]), ([], []))

    def test_rerun_is_idempotent_and_not_checked_again(self):
        _, pack, _ = self.run_import()
        version = pack.version
        counts = (len(pack._read_jsonl("samples.jsonl")), len(pack.all_facts()), len(pack.all_behaviours()))
        with mock.patch.object(D, "verify_demo", side_effect=AssertionError("checked again")):
            _, pack2, out = self.run_import()
        self.assertEqual(pack2.path, pack.path)
        self.assertEqual(pack2.version, version)
        self.assertEqual(counts, (len(pack2._read_jsonl("samples.jsonl")), len(pack2.all_facts()),
                                  len(pack2.all_behaviours())))
        self.assertEqual((out["samples_added"], out["facts_added"], out["behaviours_added"], out["sources_written"]),
                         (0, 0, 0, 0))
        self.assertEqual(out["facts_already_there"], 8)
        self.assertEqual(out["scripts_ok"], 8)                 # the earlier verdicts are reused
        self.assertEqual(out["counts"]["demos already checked by this Godot (not checked again)"], 2)

    def test_long_scripts_make_no_behaviour(self):
        _, pack, out = self.run_import(max_behaviour_lines=10)
        self.assertEqual(out["behaviours_skipped"]["script longer than 10 lines"], 3)   # player, coin, camera
        self.assertNotIn(f"{CAM}/follow_camera.gd", [b["source"]["path"] for b in pack.behaviours()])
        self.assertIn(f"{CAM}/follow_camera.gd", [s["path"] for s in pack._read_jsonl("samples.jsonl")])

    def test_changed_script_supersedes_the_old_records(self):
        _, pack, _ = self.run_import()
        changed = self.tmp / "fixture2"
        shutil.copytree(FIX, changed)
        coin = changed / PLAT / "level" / "coin.gd"
        coin.write_text(coin.read_text().replace("and says so with its signal.", "and tells the level."))
        store = PackStore([self.tmp / "packs"])
        out = D.import_demos(store, fetcher=fixture_fetcher(self.tmp / "cache2", FixtureCloner(changed), ref="4.7-b"),
                             godot=GODOT_BIN)
        pack = store.get(out["pack"]["slug"])
        self.assertEqual(out["samples_added"], 1)
        self.assertEqual(out["samples_superseded"], 1)
        coins = [s for s in pack._read_jsonl("samples.jsonl") if s["path"] == f"{PLAT}/level/coin.gd"]
        self.assertEqual(len(coins), 2)
        old = next(s for s in coins if "superseded_by" in s)
        new = next(s for s in coins if "superseded_by" not in s)
        self.assertEqual(old["superseded_by"], new["id"])
        texts = [f["object"] for f in pack.facts() if (f.get("demo") or {}).get("file") == "level/coin.gd"]
        self.assertEqual(texts, ["A coin that disappears when the player touches it, and tells the level."])
        beh = [b for b in pack.all_behaviours() if b["source"]["path"] == f"{PLAT}/level/coin.gd"]
        self.assertEqual(len(beh), 2)
        self.assertEqual(sum(1 for b in beh if "superseded" in b["tags"]), 1)
        self.assertEqual(pack.meta["godot_demos"]["ref"], "4.7-b")


class FakeGodot:
    """Stands in for Godot in the import tests that are about bookkeeping: `godot._godot`, `godot._probe` and
    `godot_demos.verify_demo` are replaced. `verdicts` maps a script's repository path to what its check gives:
    "ok" (the default), "error", "timeout" (a check that didn't finish), or "old-timeout" (a timeout recorded the
    way an earlier Periscope did, without `unfinished`). `version` is the Godot version reported; `calls` lists the
    demos checked."""

    def __init__(self, version: str = FAKE_VERSION):
        self.version = version
        self.verdicts = {f"{PLAT}/broken.gd": "error"}        # as real Godot says: Godot 3's onready
        self.calls: list[str] = []

    def verify(self, demo, godot=None, upstream=None, **kw):
        self.calls.append(demo["path"])
        out = {}
        for s in demo["scripts"]:
            if s.get("ignored"):
                out[s["path"]] = {"status": "ignored", "ok": None, "errors": [], "asset_errors": [], "godot3": [],
                                  "reason": s["ignored"]}
                continue
            what = self.verdicts.get(f"{demo['path']}/{s['path']}", "ok")
            v = {"status": "ok", "ok": True, "errors": [], "asset_errors": [], "godot3": [], "seconds": 0.1}
            if what == "error":
                v.update(status="error", ok=False, errors=[{"line": 1, "kind": "parse",
                                                             "message": "simulated: this Godot rejects the script"}])
            elif what in ("timeout", "old-timeout"):
                v.update(status="error", ok=False, errors=[{"line": None, "kind": "timeout", "message":
                                                             "Godot didn't finish checking this script within 60 s"}])
                if what == "timeout":
                    v["unfinished"] = "Godot didn't finish checking it within 60 s"
            out[s["path"]] = v
        return {"version": self.version, "import": {"ok": True, "seconds": 0.1, "timed_out": False, "exit_code": 0},
                "scripts": out}

    def __enter__(self):
        self._patches = [mock.patch.object(gd, "_godot", return_value="/fake/godot"),
                         mock.patch.object(gd, "_probe", side_effect=lambda *a, **k: self.version),
                         mock.patch.object(D, "verify_demo", side_effect=self.verify)]
        for p in self._patches:
            p.start()
        return self

    def __exit__(self, *a):
        for p in reversed(self._patches):
            p.stop()


class ImportBookkeepingTest(TempDirs):
    """import_demos when verdicts change between runs, checks don't finish, upstream text changes, and imports come
    from different refs or Godot versions. Godot is simulated (FakeGodot)."""

    def run_import(self, fetcher=None, **kw):
        store = PackStore([self.tmp / "packs"])
        out = D.import_demos(store, fetcher=fetcher or fixture_fetcher(self.tmp / "cache"), **kw)
        return store.get(out["pack"]["slug"]), out

    def behaviours_for(self, pack, path, status=None):
        return [b for b in pack.all_behaviours() if b["source"]["path"] == path
                and (status is None or b["status"] == status)]

    def sample(self, pack, path):
        return next(s for s in pack._read_jsonl("samples.jsonl") if s["path"] == path and not s.get("superseded_by"))

    def test_a_later_rejection_takes_the_behaviour_out_and_a_later_pass_brings_it_back(self):
        with FakeGodot() as fg:
            pack, out = self.run_import()
            self.assertEqual(out["behaviours_added"], 8)
            fg.verdicts[COIN] = "error"
            pack, out = self.run_import(reverify=True)
        self.assertEqual(out["behaviours_rejected_by_godot"], 1)
        self.assertEqual(self.sample(pack, COIN)["status"], "error")
        self.assertIn(COIN, [f["path"] for f in out["failing"]])
        (b,) = self.behaviours_for(pack, COIN)
        self.assertEqual(b["status"], "rejected")
        self.assertEqual(b["rejected_by_godot"]["version"], FAKE_VERSION)
        self.assertIn("simulated", b["rejected_by_godot"]["errors"][0]["message"])
        self.assertFalse(b["godot"]["ok"])
        self.assertIn("rejected-by-godot", b["tags"])
        self.assertNotIn("verified-in-project", b["tags"])
        self.assertNotIn(COIN, [x["source"]["path"] for x in pack.behaviours()])      # not trained
        self.assertIn("behaviour rejected: a later Godot check rejected its script", out["dropped_by_reason"])
        with FakeGodot() as fg:
            pack, out = self.run_import(reverify=True)
        self.assertEqual((out["behaviours_restored"], out["behaviours_added"]), (1, 0))
        (b,) = self.behaviours_for(pack, COIN)
        self.assertEqual(b["status"], "confirmed")
        self.assertNotIn("rejected_by_godot", b)
        self.assertTrue(b["godot"]["ok"])
        self.assertIn("verified-in-project", b["tags"])
        self.assertNotIn("rejected-by-godot", b["tags"])

    def test_a_newer_godot_checks_again_and_its_version_reaches_the_behaviours(self):
        with FakeGodot() as fg:
            pack, _ = self.run_import()
            fg.version, fg.calls = "4.9.stable.fake", []
            pack, out = self.run_import()
        self.assertEqual(fg.calls, [PLAT, CAM])
        self.assertEqual(out["samples_rechecked"], 9)
        self.assertEqual(out["behaviours_added"], 0)
        self.assertEqual({b["godot"]["version"] for b in pack.behaviours()}, {"4.9.stable.fake"})
        self.assertEqual(out["counts"]["behaviours re-confirmed by a newer Godot"], 8)
        self.assertEqual(pack.meta["godot_demos"]["godot"], "4.9.stable.fake")

    def test_a_check_that_did_not_finish_is_no_verdict_and_is_checked_again(self):
        with FakeGodot() as fg:
            fg.verdicts[COIN] = "timeout"
            pack, out = self.run_import()
            coin = self.sample(pack, COIN)
            self.assertEqual(coin["status"], "unchecked")
            self.assertIsNone(coin["godot"]["ok"])
            self.assertIn("didn't finish", coin["godot"]["unfinished"])
            self.assertEqual((out["scripts_unfinished"], out["scripts_unchecked"], out["scripts_ok"]), (1, 1, 7))
            self.assertNotIn(COIN, [f["path"] for f in out["failing"]])
            self.assertEqual(self.behaviours_for(pack, COIN), [])
            self.assertEqual(out["behaviours_skipped"]["Godot's check didn't finish (the script is checked again on "
                                                       "the next run)"], 1)
            # The next run checks that demo again (only that one), without being asked.
            fg.verdicts[COIN], fg.calls = "ok", []
            pack, out = self.run_import()
        self.assertEqual(fg.calls, [PLAT])
        self.assertEqual(self.sample(pack, COIN)["status"], "ok")
        self.assertEqual(out["behaviours_added"], 1)
        self.assertTrue(any("checking 1 script(s) again" in n for n in out["notes"]))

    def test_a_recheck_that_did_not_finish_leaves_the_earlier_verdict(self):
        with FakeGodot() as fg:
            self.run_import()
            fg.verdicts[COIN] = "timeout"
            pack, out = self.run_import(reverify=True)
        self.assertEqual(self.sample(pack, COIN)["status"], "ok")
        self.assertEqual(len(self.behaviours_for(pack, COIN, "confirmed")), 1)
        self.assertEqual((out["scripts_unfinished"], out["behaviours_rejected_by_godot"]), (1, 0))
        self.assertTrue(any("the earlier verdicts stand" in n for n in out["notes"]))

    def test_a_timeout_stored_by_an_earlier_periscope_is_checked_again(self):
        with FakeGodot() as fg:
            fg.verdicts[COIN] = "old-timeout"
            pack, _ = self.run_import()
            self.assertEqual(self.sample(pack, COIN)["status"], "error")
            fg.verdicts[COIN], fg.calls = "ok", []
            pack, out = self.run_import()
        self.assertEqual(fg.calls, [PLAT])
        self.assertEqual(self.sample(pack, COIN)["status"], "ok")
        self.assertEqual(out["behaviours_added"], 1)

    def test_a_changed_request_rewrites_the_behaviour_instead_of_adding_one(self):
        changed = self.tmp / "fixture2"
        shutil.copytree(FIX, changed)
        readme = changed / PLAT / "README.md"
        readme.write_text(readme.read_text().replace("This demo is a tiny 2D platformer used by Periscope's tests.",
                                                     "This demo is a very small 2D platformer for the tests."))
        with FakeGodot():
            pack, _ = self.run_import()
            pack, out = self.run_import(fixture_fetcher(self.tmp / "cache2", FixtureCloner(changed, COMMIT2), "4.7-b"))
        self.assertEqual((out["behaviours_added"], out["behaviours_requests_rewritten"]), (0, 1))   # hud.gd
        beh = pack.behaviours()
        self.assertEqual(len(beh), 8)
        self.assertEqual(len({b["accepted"] for b in beh}), 8)          # no script trained twice
        (hud,) = self.behaviours_for(pack, HUD)
        self.assertIn("very small 2D platformer", hud["turns"][0][1])
        self.assertIn("tiny 2D platformer used by Periscope's tests", hud["previous_requests"][0]["turns"][0][1])
        self.assertEqual(hud["source"]["commit"], COMMIT2)
        # Two live behaviours for one script and code (left by an earlier Periscope) are reduced to one.
        allb = pack.all_behaviours()
        allb.append({**hud, "id": "b-old-duplicate", "turns": [["user", "an older request for hud.gd"]]})
        pack._write_jsonl("behaviours.jsonl", allb)
        with FakeGodot():
            pack, out = self.run_import(fixture_fetcher(self.tmp / "cache2", FixtureCloner(changed, COMMIT2), "4.7-b"))
        self.assertEqual(out["behaviours_duplicates_set_aside"], 1)
        self.assertEqual(len(self.behaviours_for(pack, HUD, "confirmed")), 1)
        dup = next(b for b in pack.all_behaviours() if b["id"] == "b-old-duplicate")
        self.assertEqual((dup["status"], dup["superseded_by"]), ("rejected", hud["id"]))

    def test_provenance_keeps_every_ref_imported(self):
        with FakeGodot():
            self.run_import()
        # Part of the demos, from another ref, without Godot.
        pack, out = self.run_import(fixture_fetcher(self.tmp / "cache2", FixtureCloner(commit=COMMIT2), "4.7-b"),
                                    demos=[CAM], verify=False)
        info = pack.meta["godot_demos"]
        self.assertEqual((info["ref"], info["commit"]), ("4.7-b", COMMIT2))         # the latest import
        self.assertEqual(info["demos"], [PLAT, CAM])                               # every demo in the pack
        self.assertEqual(info["godot"], FAKE_VERSION)                              # kept: this run didn't check
        self.assertEqual(set(info["refs"]), {REF, "4.7-b"})
        self.assertEqual((info["refs"][REF]["demos"], info["refs"][REF]["godot"]), ([PLAT, CAM], FAKE_VERSION))
        self.assertEqual((info["refs"]["4.7-b"]["demos"], info["refs"]["4.7-b"]["godot"]), ([CAM], None))
        att = pack.meta["attribution"]["demo projects"]
        for bit in (REF, COMMIT, "4.7-b", COMMIT2):
            self.assertIn(bit, att)
        self.assertEqual(out["scripts_ok"], 3)               # the camera scripts keep their verdicts

    def test_a_ref_of_another_major_version_is_refused_before_fetching(self):
        store = PackStore([self.tmp / "packs"])
        calls = []

        def fetcher(**kw):
            calls.append(kw)
            return D.fetch(kw["version"], dest=self.tmp / "cache", ref="3.5", demos=[PLAT], cloner=FixtureCloner())
        with self.assertRaises(D.DemoError) as cm:
            D.import_demos(store, verify=False, ref="3.5", fetcher=fetcher)
        self.assertIn("Godot 3.5", str(cm.exception))
        self.assertEqual(calls, [])
        with self.assertRaises(D.DemoError):            # a fetcher that picks one is caught too
            D.import_demos(store, verify=False, fetcher=fetcher)
        self.assertEqual(store.list(), [])

    def test_a_godot3_project_is_not_imported(self):
        pack, out = self.run_import(demos=[PLAT, OLD], verify=False)
        self.assertEqual(out["demos"], [PLAT])
        self.assertEqual([r["demo"] for r in out["refused"]], [OLD])
        self.assertIn("Godot 3 (config_version=4, no config/features)", out["refused"][0]["why"])
        self.assertEqual(pack.meta["godot_demos"]["refused"], out["refused"])
        self.assertNotIn(OLD, pack.meta["godot_demos"]["demos"])
        self.assertFalse([s for s in pack._read_jsonl("samples.jsonl") if s["demo"] == OLD])
        self.assertFalse([b for b in pack.all_behaviours() if b["demo"]["path"] == OLD])
        self.assertEqual(out["dropped_by_reason"]["demo for another Godot version (not imported)"], 1)
        self.assertTrue(any("aren't Godot 4 projects" in n for n in out["notes"]))
        store = PackStore([self.tmp / "packs2"])
        with self.assertRaises(D.DemoError):
            D.import_demos(store, verify=False, demos=[OLD], fetcher=fixture_fetcher(self.tmp / "cache"))
        self.assertEqual(store.list(), [])

    def test_refresh_goes_to_fetch(self):
        cl, seen = FixtureCloner(), []

        def fetcher(version, demos=None, **kw):
            seen.append(kw)
            return D.fetch(version, dest=self.tmp / "cache", ref=REF, demos=[PLAT], cloner=cl, **kw)
        self.run_import(fetcher, verify=False)
        self.run_import(fetcher, verify=False)
        self.run_import(fetcher, verify=False, refresh=True)
        self.assertEqual(seen, [{}, {}, {"refresh": True}])
        self.assertEqual(cl.clones, [REF, REF])               # the first clone, then the refresh


class ImportWithoutGodotTest(TempDirs):
    def test_verify_false_imports_without_behaviours(self):
        store = PackStore([self.tmp / "packs"])
        with mock.patch.object(gd, "find_godot", return_value=None), mock.patch.dict(os.environ, {"GODOT_BIN": ""}):
            out = D.import_demos(store, verify=False, fetcher=fixture_fetcher(self.tmp / "cache"))
        pack = store.get(out["pack"]["slug"])
        self.assertEqual(out["scripts_unchecked"], 9)
        self.assertEqual(out["behaviours_added"], 0)
        self.assertEqual(out["behaviours_skipped"], {"script not checked by Godot (verify=False)": 9})
        self.assertTrue(all(s["status"] == "unchecked" for s in pack._read_jsonl("samples.jsonl")))
        self.assertEqual(len(pack.facts()), 8)              # facts don't need Godot
        self.assertIsNone(out["godot"])
        # The Godot 3 pattern check runs without Godot too, and its hints are kept on the sample.
        broken = next(s for s in pack._read_jsonl("samples.jsonl") if s["path"] == f"{PLAT}/broken.gd")
        self.assertTrue(any("@onready" in h for h in broken["godot3_hints"]), broken.get("godot3_hints"))
        self.assertIn(f"{PLAT}/broken.gd", [g["path"] for g in out["godot3_flags"]])
        self.assertTrue(any("weren't checked by Godot" in n for n in out["notes"]))

    def test_verify_without_godot_raises_before_touching_anything(self):
        store = PackStore([self.tmp / "packs"])
        with mock.patch.object(gd, "find_godot", return_value=None), mock.patch.dict(os.environ, {"GODOT_BIN": ""}), \
                self.assertRaises(gd.GodotNotFound):
            D.import_demos(store, fetcher=fixture_fetcher(self.tmp / "cache"))
        self.assertEqual(store.list(), [])
        self.assertFalse((self.tmp / "cache").exists())

    def test_nothing_found_is_an_error(self):
        store = PackStore([self.tmp / "packs"])
        with self.assertRaises(D.DemoError):
            D.import_demos(store, verify=False, demos=["nope"], fetcher=fixture_fetcher(self.tmp / "cache"))
        self.assertEqual(store.list(), [])


# ====================================================================================================== the network


@unittest.skipUnless(os.environ.get("PERISCOPE_NET_TESTS") == "1", "set PERISCOPE_NET_TESTS=1 to clone from GitHub")
class LiveTest(TempDirs):
    def test_clone_one_real_demo(self):
        refs = D.ls_remote_refs()
        self.assertIn("master", refs)
        out = D.fetch("4.8-stable", dest=self.tmp / "clone", demos=["2d/kinematic_character"])
        self.assertIsNotNone(D.parse_ref(out["ref"]))
        self.assertLessEqual(D.parse_ref(out["ref"]), (4, 8))
        self.assertRegex(out["commit"] or "", r"^[0-9a-f]{40}$")
        self.assertIn("MIT", out["license_text"] + "MIT")
        self.assertIn("Permission is hereby granted", out["license_text"])
        self.assertEqual(out["demos"], ["2d/kinematic_character"])
        self.assertGreater(sum(out["layout"].values()), 50)
        self.assertTrue(any(f.endswith((".png", ".webp", ".svg")) for f in out["files"]["2d/kinematic_character"]))
        root = Path(out["root"])
        self.assertFalse([p for p in root.rglob("*") if p.is_file() and p.suffix in (".png", ".webp", ".svg",
                                                                                      ".ogg", ".wav", ".glb")])
        demo = D.read_demo(root / "2d/kinematic_character", root=root)
        self.assertTrue(demo["scripts"])
        self.assertTrue(demo["readme_sentence"])
        if GODOT_PROBLEM is None:
            v = D.verify_demo(demo, godot=GODOT_BIN, upstream=out["files"]["2d/kinematic_character"])
            self.assertEqual({p: x["status"] for p, x in v["scripts"].items()},
                             {s["path"]: "ok" for s in demo["scripts"]})


if __name__ == "__main__":
    unittest.main()
