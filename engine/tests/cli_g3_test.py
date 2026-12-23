"""The commands wired into `python -m periscope.packs` for the Godot tiers and the private LoRA path, run in-process
with cli.run: every new command's --help, argument checks and exit codes, and a happy path each, with stand-ins (the
manual pages and demo projects from tests/fixtures, tests/stub_openai.py as the model, cloud_train_test's fake
provider, tiny GGUF and safetensors files written here). No network, no real model, no real cloud service.

    cd engine && .venv/bin/python -W ignore -m unittest tests/cli_g3_test.py -v

GODOT_BIN=/path/to/Godot_v4.8-stable_linux.x86_64 also runs the tests that need a real Godot (strict checks, the
suite's references, the benchmark, demos checked in their projects); they are skipped when it isn't set or isn't a
working Godot 4.3+.
"""
from __future__ import annotations

import io
import json
import os
import shutil
import stat
import sys
import tempfile
import unittest
import urllib.parse
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402

from periscope.packs import cli  # noqa: E402
from periscope.packs import godot as G  # noqa: E402
from periscope.packs import godot_docs as GD  # noqa: E402
from periscope.packs.pack import PackStore  # noqa: E402
from stub_openai import StubOpenAI  # noqa: E402

PROG = cli.PROG
MANUAL_FIX = HERE / "fixtures" / "godot_manual"
MANUAL_PAGES = {"tutorials/best_practices/scene_organization.rst": "scene_organization.rst",
                "tutorials/scripting/gdscript/gdscript_styleguide.rst": "gdscript_styleguide.rst",
                "tutorials/physics/using_character_body_2d.rst": "using_character_body_2d.rst",
                "tutorials/physics/physics_introduction.rst": "physics_introduction.rst"}


def _godot() -> str | None:
    """$GODOT_BIN when it is a working Godot 4.3+ program, else None (the Godot tests are skipped)."""
    b = os.environ.get("GODOT_BIN")
    if not b or not Path(b).is_file():
        return None
    v = G._probe(b)
    return b if G._usable(v) else None


GODOT = _godot()
NEEDS_GODOT = unittest.skipUnless(GODOT, "set GODOT_BIN to a Godot 4.3+ binary to run the tests that need Godot")

UNTYPED = 'extends CharacterBody2D\nvar speed = 5\nfunc _physics_process(delta):\n\tposition.y += speed\n'
GODOT3_CONNECT = 'extends Button\nfunc _ready() -> void:\n\tconnect("pressed", self, "_on_pressed")\n'
TYPED_UNUSED = 'extends Node\nvar speed := 5.0\nfunc _ready() -> void:\n\tvar unused := 1\n\tprint(speed)\n'
CLEAN = 'extends Node\nvar speed := 5.0\nfunc _ready() -> void:\n\tprint(speed)\n'


class ManualFetcher:
    """Serves tests/fixtures/godot_manual at the URLs godot_docs.fetch asks for; anything else is a 404."""

    def __init__(self):
        self.calls: list[str] = []

    def __call__(self, url: str):
        self.calls.append(url)
        path = urllib.parse.unquote(urllib.parse.urlparse(url).path)
        for page, name in MANUAL_PAGES.items():
            if path.endswith("/" + page):
                return (MANUAL_FIX / name).read_bytes()
        raise GD.NotFound(url)


class Env(unittest.TestCase):
    """Each test gets its own pack folder and engine data folder; GODOT_BIN only where a test asks for it."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="periscope-cli-g3-"))
        self.packs_dir = self.tmp / "packs"
        self.data = self.tmp / "data"
        env = {k: v for k, v in os.environ.items() if not k.startswith(("FAKE_", "GODOT_BIN"))}
        env.update({"KNOWLEDGE_PACKS": str(self.packs_dir), "PERISCOPE_DATA": str(self.data),
                    "PERISCOPE_DISCOVERY": str(self.tmp / "engine.json"), "HF_HUB_OFFLINE": "1"})
        if GODOT:
            env["GODOT_BIN"] = GODOT
        self.env = mock.patch.dict(os.environ, env, clear=True)
        self.env.start()

    def tearDown(self):
        self.env.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def cli(self, *argv, stdin: str | None = None) -> tuple[int, str, str]:
        if stdin is None:
            return cli.run([str(a) for a in argv])
        with mock.patch.object(sys, "stdin", io.StringIO(stdin)):
            return cli.run([str(a) for a in argv])

    def ok(self, *argv, stdin: str | None = None) -> str:
        code, out, err = self.cli(*argv, stdin=stdin)
        self.assertEqual(code, 0, f"{argv} exited {code}\nstdout: {out}\nstderr: {err}")
        return out

    def js(self, *argv, stdin: str | None = None):
        return json.loads(self.ok(*argv, "--json", stdin=stdin))

    def fails(self, code: int, *argv, stdin: str | None = None) -> tuple[str, str]:
        got, out, err = self.cli(*argv, stdin=stdin)
        self.assertEqual(got, code, f"{argv} exited {got}, wanted {code}\nstdout: {out}\nstderr: {err}")
        return out, err

    def store(self) -> PackStore:
        return PackStore()

    def write(self, name: str, text: str) -> Path:
        p = self.tmp / name
        p.write_text(text, encoding="utf-8")
        return p

    def no_godot(self):
        """Patch out every way Godot could be found."""
        os.environ.pop("GODOT_BIN", None)
        return mock.patch.object(G, "find_godot", lambda *a, **k: None)


# ====================================================================================================== help


class HelpTest(Env):
    COMMANDS = [
        ["seed-godot-manual"], ["propose-godot-manual"], ["import-godot-demos"], ["seed-game-feel"],
        ["game-feel"], ["game-feel", "checklist"], ["game-feel", "verify"], ["game-feel", "reference"],
        ["seed-godot-references"], ["lint-pack"], ["godot", "check"], ["godot", "lint"], ["godot", "bench"],
        ["godot", "bench-compare"], ["godot", "bench-list"], ["godot", "bench-reports"], ["godot", "tasks"],
        ["export-training"], ["lora"], ["lora", "recipe"], ["lora", "list"], ["lora", "fuse"], ["lora", "merge"],
        ["lora", "exl3-command"], ["lora", "eval"], ["lora", "cloud"], ["lora", "cloud", "providers"],
        ["lora", "cloud", "login"], ["lora", "cloud", "check"], ["lora", "cloud", "models"], ["lora", "cloud", "plan"],
        ["lora", "cloud", "submit"], ["lora", "cloud", "status"], ["lora", "cloud", "logs"], ["lora", "cloud", "fetch"],
        ["lora", "cloud", "cancel"], ["lora", "cloud", "forget"], ["lora", "cloud", "list"], ["lora", "cloud", "adopt"],
    ]

    def test_every_new_command_has_help(self):
        for argv in self.COMMANDS:
            code, out, err = self.cli(*argv, "--help")
            self.assertEqual(code, 0, f"{argv} --help: {err}")
            self.assertIn("usage:", out, argv)

    def test_help_has_examples_for_a_python_programmer(self):
        for argv, words in ((["godot", "bench"], ["--target-url", "rules+retrieval", "cache_prompt", "--allow-hosted"]),
                            (["godot", "lint"], ["exit 1", "--base"]),
                            (["godot", "check"], ["--strict", "--warn", "--lint"]),
                            (["seed-godot-manual"], [f"{PROG} seed-godot-manual", "--discover"]),
                            (["import-godot-demos"], ["MIT", "--no-verify", "Godot 3"]),
                            (["lora", "eval"], ["--toggle-lora", "KEEP", "--recipe-dir"]),
                            (["lora", "cloud"], ["--i-understand-this-uploads-my-data", "--allow-private-data",
                                                 "never from the command line"]),
                            (["lora", "cloud", "login"], ["hidden"]),
                            (["export-training"], ["heldout.json", "nothing is uploaded"]),
                            (["lora", "fuse"], ["attn_qkv_gate", "--verify"])):
            out = self.ok(*argv, "--help")
            flat = " ".join(out.split()).lower()
            for w in words:
                self.assertIn(w.lower(), flat, f"{argv} --help should mention {w!r}")

    def test_top_level_help_is_honest_about_qwen4_and_glm(self):
        out = " ".join(self.ok("--help").split())
        self.assertNotIn("become retrieval variants", out)
        for w in ("Nearly any model that writes text can be taught on this computer", "--full-copy",
                  "run from their GGUF piece by piece, split files included", "`variant build` trains a small adapter",
                  "Retrieval works in every chat",
                  "To train on another machine instead, for two models: a private LoRA on your Spark (Qwen4 35B-A3B)",
                  "rented GPUs (GLM", "docs/private-lora.md", "docs/cloud-training.md",
                  "nothing has run on the real Qwen4 or GLM files, a MacBook Pro, a Spark",
                  "seed-godot-manual", "godot bench", "export-training", "lora"):
            self.assertIn(w, out)
        for word in ("lint found errors", "an upload wasn't agreed to", "cloud provider or job"):
            self.assertIn(word, out, "the exit codes cover the new commands")

    def test_help_says_what_the_modules_do(self):
        from periscope.packs import lora_recipe as LR
        # lora recipe: the default route is lora_recipe.choose_route's (gguf with a GGUF, lora16 its fallback)
        out = " ".join(self.ok("lora", "recipe", "--help").split())
        self.assertNotIn("the default), gguf", out)
        self.assertNotIn("default auto: Qwen4 lora16", out)
        for w in ("Qwen4 with the GGUF you serve (--base-gguf) trains by gguf", "fits one DGX Spark",
                  "its fallback is lora16", f"~{LR.QWEN4_SIZE['lora16_gb']} GB", LR.QWEN4_RENTED,
                  "Without a GGUF, Qwen4 gets lora16", "GLM is always cloud",
                  "default auto: Qwen4 gguf when --base-gguf is given, else lora16"):
            self.assertIn(w, out)
        route, fallback, _ = LR.choose_route("qwen4", "auto", {"arch": "qwen4exp"})
        self.assertEqual((route, fallback), ("gguf", "lora16"), "the help above describes this")
        self.assertEqual(LR.choose_route("qwen4", "auto", None)[:2], ("lora16", None))
        # variant: every model trains here, with a path to another machine as the alternative for Qwen4 and GLM
        out = " ".join(self.ok("variant", "--help").split())
        for w in ("never trainable", "is a later phase", "too big to train on this computer"):
            self.assertNotIn(w, out)
        for w in ("local-lora (every other model Periscope opens, of nearly any architecture)", "one or split, larger than memory",
                  "an adapter for llama-server", "KEEP or DON'T KEEP", "trained on another machine instead", "`lora recipe`",
                  "`lora cloud`", "docs/private-lora.md"):
            self.assertIn(w, out)
        out = " ".join(self.ok("lora", "--help").split())
        self.assertIn("Periscope trains both on this computer as well (`variant build`, method local-lora)", out)
        out = " ".join(self.ok("godot", "bench", "--help").split())
        self.assertIn(f"1 to {cli.REQUEST_TIMEOUT_MAX:.0f}", out)
        out = " ".join(self.ok("--help").split())
        self.assertIn("abbreviations are refused", out)
        self.assertIn("saved base report", out)

    def test_options_are_never_abbreviated(self):
        """Every parser refuses abbreviations: a fragment of an option is a bad command line, never the option."""
        import argparse
        seen = []

        def walk(p):
            seen.append(p.prog)
            self.assertFalse(p.allow_abbrev, f"{p.prog} accepts abbreviated options")
            for a in p._actions:
                if isinstance(a, argparse._SubParsersAction):
                    for q in dict.fromkeys(a.choices.values()):
                        walk(q)
        walk(cli.build_parser())
        self.assertGreater(len(seen), 50)
        for argv in (["godot", "bench", "--target-url", "http://127.0.0.1:9/v1", "--al"],
                     ["godot", "bench", "--target-url", "http://127.0.0.1:9/v1", "--allow"],
                     ["lora", "eval", "--url", "http://127.0.0.1:9/v1", "--model", "m", "--toggle-lora", "--al"],
                     ["lora", "eval", "--url", "http://127.0.0.1:9/v1", "--model", "m", "--toggle"],
                     ["lora", "cloud", "submit", "r", "--provider", "fake", "--i-u"],
                     ["lora", "cloud", "submit", "r", "--provider", "fake", "--i-understand"],
                     ["lora", "cloud", "submit", "r", "--provider", "fake", "--allow-private"],
                     ["list", "--js"]):
            _, err = self.fails(cli.EXIT_USAGE, *argv)
            self.assertIn("unrecognized arguments", err, argv)

    def test_bad_command_lines_exit_2(self):
        for argv in (["godot", "bench"],                                         # --target-url is required
                     ["godot", "bench", "--target-url", "http://x/v1", "--n", "0"],
                     ["godot", "bench", "--target-url", "http://x/v1", "--request-timeout", "0"],
                     ["godot", "bench", "--target-url", "http://x/v1", "--request-timeout", "-5"],
                     ["godot", "bench", "--target-url", "http://x/v1", "--request-timeout", "soon"],
                     ["godot", "bench", "--target-url", "http://x/v1", "--request-timeout", "nan"],
                     ["godot", "check", "x.gd", "--strict", "loose"],
                     ["godot", "check", "x.gd", "--warn", "unused_variable"],
                     ["godot", "check", "x.gd", "--warn", "no_such_warning=2"],
                     ["lora", "merge", "--base-hf", "a"], ["lora", "exl3-command", "--merged", "m"],
                     ["lora", "cloud", "submit", "r"], ["lora", "cloud"], ["lora"], ["lora", "nope"],
                     ["seed-game-feel", "--control-frac", "1.5"], ["export-training", "p"],
                     ["lora", "eval", "--model", "m"], ["game-feel"]):
            self.fails(cli.EXIT_USAGE, *argv)


# ====================================================================================================== godot lint, check, tasks


class GodotLintTest(Env):
    def test_lint_text_json_and_exit_codes(self):
        bad = self.write("connect.gd", GODOT3_CONNECT)
        out, err = self.fails(cli.EXIT_ERROR, "godot", "lint", bad)
        self.assertIn("connect.gd: 1 error(s)", out)
        self.assertIn("is the Godot 3 form", out)
        self.assertIn("error-level finding", err)
        code, out, _ = self.cli("godot", "lint", bad, "--json")
        self.assertEqual(code, cli.EXIT_ERROR)
        res = json.loads(out)
        self.assertEqual(res["counts"]["error"], 1)
        self.assertEqual(res["findings"][0]["rule"], "godot3_connect")
        warn_only = self.write("rate.gd", UNTYPED)
        out = self.ok("godot", "lint", warn_only, "--why")         # warnings and notes don't fail
        self.assertIn("[warning]", out)
        self.assertIn("why movement_without_delta:", out)
        self.assertIn("clean.gd: no findings", self.ok("godot", "lint", self.write("clean.gd", CLEAN)))

    def test_lint_rules_base_and_stdin(self):
        out = self.ok("godot", "lint", "-", "--rules", "untyped_function", stdin=UNTYPED)
        self.assertIn("stdin:", out)
        self.assertNotIn("[warning]", out)
        _, err = self.fails(cli.EXIT_USAGE, "godot", "lint", "-", "--rules", "no_such_rule", stdin=UNTYPED)
        self.assertIn("no rule no_such_rule", err)
        snippet = "func _process(delta: float) -> void:\n\tposition.y += 10 * delta\n"
        res = self.js("godot", "lint", "-", "--base", "Node3D", stdin=snippet)
        self.assertEqual(res["dimension"], "3d")
        self.fails(cli.EXIT_NOT_FOUND, "godot", "lint", self.tmp / "missing.gd")

    def test_tasks_by_category(self):
        res = self.js("godot", "tasks")
        self.assertEqual([t["id"] for t in res["tasks"]], list(G.TASK_ORDER))
        self.assertTrue(all(t["category"] for t in res["tasks"]))
        feel = self.js("godot", "tasks", "--category", "GAME")
        self.assertTrue(feel["tasks"])
        self.assertEqual({t["category"] for t in feel["tasks"]}, {"game feel"})
        self.assertIn("coyote_time_2d", [t["id"] for t in feel["tasks"]])
        out = self.ok("godot", "tasks")
        self.assertIn("camera, WASD and direction:", out)
        _, err = self.fails(cli.EXIT_USAGE, "godot", "tasks", "--category", "underwater")
        self.assertIn("the categories are", err)


class GodotCheckTest(Env):
    def test_strict_usage_errors_before_godot_runs(self):
        f = self.write("p.gd", UNTYPED)
        with self.no_godot():
            _, err = self.fails(cli.EXIT_USAGE, "godot", "check", f, "--strict", "typed", "--lenient")
            self.assertIn("--lenient doesn't go with --strict", err)
            self.fails(cli.EXIT_NOT_FOUND, "godot", "check", f, "--strict", "typed")     # no Godot: exit 3
            self.fails(cli.EXIT_NOT_FOUND, "godot", "check", self.tmp / "nope.gd", "--strict", "typed")

    @NEEDS_GODOT
    def test_strict_levels_warn_and_lint_with_real_godot(self):
        untyped = self.write("p.gd", UNTYPED)
        out, err = self.fails(cli.EXIT_ERROR, "godot", "check", untyped, "--strict", "typed")
        self.assertIn("Godot rejects it (typed:", out)
        self.assertIn("UNTYPED_DECLARATION", out)
        self.assertIn("hint: Give \"speed\" a type", out)
        self.assertIn("didn't pass Godot's typed check", err)
        self.ok("godot", "check", untyped)                                          # a plain check accepts it

        typed = self.write("t.gd", TYPED_UNUSED)
        out = self.ok("godot", "check", typed, "--strict", "typed")
        self.assertIn("Godot accepts it (typed: passed", out)
        self.assertIn("listed, not failed at level typed", out)
        self.assertIn("UNUSED_VARIABLE", out)
        self.fails(cli.EXIT_ERROR, "godot", "check", typed, "--strict", "all")
        self.fails(cli.EXIT_ERROR, "godot", "check", typed, "--warn", "unused_variable=2")      # --warn alone: off
        self.ok("godot", "check", typed, "--strict", "all", "--warn", "unused_variable=0")

        res = json.loads(self.cli("godot", "check", untyped, "--strict", "typed", "--lint", "--json")[1])
        self.assertEqual(res["strict"]["level"], "typed")
        self.assertIn("lint", res)
        self.assertEqual(res["lint"]["counts"]["warning"], 1)
        lint_err = self.write("c.gd", GODOT3_CONNECT)
        out, _ = self.fails(cli.EXIT_ERROR, "godot", "check", lint_err, "--lint")
        self.assertIn("lint: 1 error(s)", out)


# ====================================================================================================== the official packs


class SeedManualTest(Env):
    def seed(self, *extra):
        with mock.patch.object(GD, "http_fetch", ManualFetcher()):
            return self.cli("seed-godot-manual", "--pages", ",".join(MANUAL_PAGES), "--no-check", "--cache-dir",
                            self.tmp / "cache", *extra)

    def test_seed_rerun_and_a_pack_of_your_own(self):
        code, out, err = self.seed("--json")
        self.assertEqual(code, 0, err)
        res = json.loads(out)
        self.assertEqual(res["name"], "Godot 4.8 (official docs)")
        self.assertGreater(res["facts_added"], 10)
        self.assertGreater(res["samples_added"], 0)
        self.assertEqual(sorted(res["fetch"]["found"]), sorted(MANUAL_PAGES))
        pack = self.store().get(res["slug"])
        self.assertTrue(pack.facts())
        code, out, err = self.seed()
        self.assertEqual(code, 0, err)
        self.assertIn("0 fact(s) added", out)
        self.assertIn("(manual):", out)
        self.assertIn(f"{PROG} propose-godot-manual {res['slug']}", out)

        self.ok("create", "Mine (official docs)")
        with mock.patch.object(GD, "http_fetch", ManualFetcher()):
            _, err = self.fails(cli.EXIT_ERROR, "seed-godot-manual", "--name", "Mine (official docs)", "--pages",
                                ",".join(MANUAL_PAGES), "--no-check", "--cache-dir", self.tmp / "cache")
            self.assertIn("--into-existing", err)
            self.assertNotIn("into_existing=True", err)
            self.ok("seed-godot-manual", "--name", "Mine (official docs)", "--pages", ",".join(MANUAL_PAGES),
                    "--no-check", "--cache-dir", self.tmp / "cache", "--into-existing")

    def test_bad_version_and_bad_godot(self):
        self.fails(cli.EXIT_ERROR, "seed-godot-manual", "--version", "latest", "--no-check")
        self.fails(cli.EXIT_NOT_FOUND, "seed-godot-manual", "--godot", self.tmp / "not-godot")

    def test_propose_with_a_teacher(self):
        code, out, err = self.seed("--json")
        self.assertEqual(code, 0, err)
        slug = json.loads(out)["slug"]
        quote = "Avoid making parent nodes dependent on a specific child"
        source_text = "\n".join(str(r.get("text") or "") for recs in self.store().get(slug).sources().values()
                                for r in recs)
        if quote not in source_text:            # pick any sentence the stored pages really hold
            quote = next(ln.strip() for ln in source_text.splitlines() if len(ln.split()) > 8)[:120]

        def teacher(body):
            text = StubOpenAI.last_user(body)
            if quote in text:
                return json.dumps([{"subject": "scene organisation", "relation": "advises", "object": "loose coupling",
                                    "kind": "new", "statement": "Godot's manual advises loosely coupled scenes.",
                                    "span": quote}])
            return "[]"
        with StubOpenAI(teacher, models=["teacher"]) as srv:
            res = self.js("propose-godot-manual", slug, "--teacher-url", srv.url, "--teacher-model", "teacher",
                          "--no-verify")
            self.assertGreater(res["asked"], 0)
            self.assertEqual(res["facts_added"], 1)
            again = self.js("propose-godot-manual", slug, "--teacher-url", srv.url, "--teacher-model", "teacher",
                            "--no-verify")
            self.assertEqual(again["asked"], 0)
            self.assertEqual(again["already_read"], res["asked"])
        self.fails(cli.EXIT_NOT_FOUND, "propose-godot-manual", "no-such-pack")
        self.fails(cli.EXIT_UNREACHABLE, "propose-godot-manual", slug, "--teacher-url", "http://127.0.0.1:9/v1",
                   "--redo")


class DemosTest(Env):
    def patched_fetch(self):
        from godot_demos_test import CAM, PLAT, REF, FixtureCloner
        from periscope.packs import godot_demos as D
        real = D.fetch
        self.plat, self.cam = PLAT, CAM

        def fetch(version="4.8-stable", demos=None, **kw):
            kw.pop("cloner", None)
            kw.setdefault("ref", REF)
            kw.setdefault("dest", self.tmp / "demos-cache")
            return real(version, demos=demos if demos is not None else [PLAT, CAM], cloner=FixtureCloner(), **kw)
        return mock.patch.object(D, "fetch", fetch)

    def test_import_without_godot_then_into_an_existing_pack(self):
        with self.patched_fetch():
            res = self.js("import-godot-demos", "--no-verify", "--demos", f"{self.plat},{self.cam}")
            self.assertEqual(res["pack"]["name"], "Godot 4.8 (official demos)")
            self.assertEqual(sorted(res["demos"]), sorted([self.plat, self.cam]))
            self.assertGreater(res["samples_added"], 0)
            self.assertEqual(res["behaviours_added"], 0)
            out = self.ok("import-godot-demos", "--no-verify", "--demos", self.plat)
            self.assertIn("not checked by Godot (--no-verify)", out)
            self.ok("create", "My Godot")
            res = self.js("import-godot-demos", "my-godot", "--no-verify", "--demos", self.plat)
            self.assertEqual(res["pack"]["slug"], "my-godot")
            self.assertTrue(self.store().get("my-godot").meta.get("godot_demos"))

    def test_refusals_and_usage(self):
        with self.patched_fetch():
            _, err = self.fails(cli.EXIT_ERROR, "import-godot-demos", "--no-verify", "--ref", "3.5")
            self.assertIn("3.5", err)
            self.fails(cli.EXIT_USAGE, "import-godot-demos", "a", "--name", "b", "--no-verify")
            with self.no_godot():
                _, err = self.fails(cli.EXIT_NOT_FOUND, "import-godot-demos", "--demos", self.plat)
                self.assertIn("--no-verify", err)
                self.assertIn("godot install", err)
        self.assertEqual(self.store().list(), [], "nothing was written by a refused import")

    @NEEDS_GODOT
    def test_import_checked_by_godot(self):
        with self.patched_fetch():
            res = self.js("import-godot-demos", "--demos", self.plat, "--jobs", "1")
        self.assertTrue(res["godot"])
        self.assertGreater(res["scripts_ok"], 0)
        self.assertGreater(res["behaviours_added"], 0)


class GameFeelTest(Env):
    def test_seed_without_references_confirm_and_rerun(self):
        from periscope.packs import game_feel as F
        res = self.js("seed-game-feel", "--no-references")
        self.assertEqual(res["facts_added"], len(F.CATALOG))
        self.assertEqual(res["confirmed"], [])
        self.assertEqual(len(res["proposed"]), len(F.CATALOG))
        out = self.ok("seed-game-feel", "--no-references")
        self.assertIn("0 fact(s) added", out)
        self.assertIn("not run (--no-references)", out)
        res = self.js("seed-game-feel", "--no-references", "--confirm")
        self.assertEqual(len(res["confirmed"]), len(F.CATALOG))
        self.fails(cli.EXIT_NOT_FOUND, "seed-game-feel", "--godot", self.tmp / "not-godot")

    def test_checklist_and_reference(self):
        out = self.ok("game-feel", "checklist", "--topic", "camera")
        self.assertIn("Game feel review: Camera.", out)
        self.assertIn("[Godot: camera_follow_smooth]", out)
        _, err = self.fails(cli.EXIT_USAGE, "game-feel", "checklist", "--topic", "underwater")
        self.assertIn("the topics are", err)
        res = self.js("game-feel", "reference", self.tmp / "skill" / "reference.md")
        self.assertTrue(Path(res["path"]).read_text(encoding="utf-8").startswith("# Game feel"))
        with self.no_godot():
            self.fails(cli.EXIT_NOT_FOUND, "game-feel", "verify")

    @NEEDS_GODOT
    def test_seed_with_godot_confirming_the_feel_tasks(self):
        res = self.js("seed-game-feel")
        self.assertTrue(res["confirmed"], res.get("notes"))
        self.assertEqual(res["tasks_missing"], [])
        self.assertTrue(res["references"]["added"])
        out = self.ok("seed-game-feel")
        self.assertIn("confirmed by Godot", out)


class ReferencesAndLintPackTest(Env):
    def test_without_godot_everything_is_proposed_and_lint_pack(self):
        self.ok("create", "Godot 4")
        res = self.js("seed-godot-references", "godot-4", "--tasks", "coyote_time_2d", "--no-verify")
        self.assertEqual(len(res["added"]), 3)
        self.assertEqual(res["confirmed"], [])
        self.assertEqual(len(res["proposed"]), 3)
        self.assertTrue(all(p["reason"] for p in res["proposed"]), "each proposed pair says why")
        out = self.ok("seed-godot-references", "godot-4", "--tasks", "coyote_time_2d", "--no-verify")
        self.assertIn("not checked: --no-verify", out)
        _, err = self.fails(cli.EXIT_NOT_FOUND, "seed-godot-references", "godot-4", "--tasks", "no_such_task")
        self.assertIn("No Godot task no_such_task", err)
        self.fails(cli.EXIT_NOT_FOUND, "seed-godot-references", "nope")

        before = (self.packs_dir / "godot-4" / "behaviours.jsonl").read_text()
        rep = self.js("lint-pack", "godot-4", "--dry-run")
        self.assertGreater(rep["counts"]["blocks"], 0)
        self.assertEqual((self.packs_dir / "godot-4" / "behaviours.jsonl").read_text(), before, "--dry-run writes nothing")
        out = self.ok("lint-pack", "godot-4")
        self.assertIn("recorded in samples.jsonl and behaviours", out)
        linted = [json.loads(ln) for ln in (self.packs_dir / "godot-4" / "behaviours.jsonl").read_text().splitlines()]
        self.assertTrue(all("lint" in b for b in linted))

    @NEEDS_GODOT
    def test_references_confirmed_by_godot(self):
        self.ok("create", "Godot 4")
        res = self.js("seed-godot-references", "godot-4", "--tasks", "coyote_time_2d")
        self.assertEqual(len(res["confirmed"]), 3)
        self.assertTrue(res["godot_version"].startswith("4."))
        self.assertIsNone(res["tasks"], "--json leaves the per-task runs out unless --full")
        full = self.js("seed-godot-references", "godot-4", "--tasks", "coyote_time_2d", "--full")
        self.assertIn("coyote_time_2d", full["tasks"])


# ====================================================================================================== lora fuse, merge, exl3


class LoraFilesTest(Env):
    def test_fuse_inspect_verify_dry_run_and_refusals(self):
        from lora_fuse_test import QKV, QKV_N, Z, Z_N, lora, write_adapter, write_base
        rng = np.random.default_rng(0)
        base = write_base(self.tmp / "base.gguf")
        adapter = write_adapter(self.tmp / "lora.gguf", {QKV_N: lora(rng, QKV, 8), Z_N: lora(rng, Z, 4)})
        out = self.ok("lora", "fuse", adapter, "--base", base, "--out", self.tmp / "fused.gguf")
        self.assertIn("attn_qkv_gate = attn_qkv + attn_gate", out)
        self.assertIn("verified: yes", out)
        self.assertTrue((self.tmp / "fused.gguf").is_file())
        res = self.js("lora", "fuse", adapter, "--base", base, "--verify", self.tmp / "fused.gguf")
        self.assertTrue(res["ok"])
        out, err = self.fails(cli.EXIT_ERROR, "lora", "fuse", adapter, "--base", base, "--verify", adapter)
        self.assertIn("does NOT match", out)
        self.assertIn("does not exist in base model", out)
        info = self.js("lora", "fuse", adapter, "--base", base, "--inspect")
        self.assertEqual(info["base"]["fused"][0]["fused_name"], "blk.0.attn_qkv_gate.weight")
        dry = self.js("lora", "fuse", adapter, "--base", base, "--dry-run")
        self.assertTrue(dry["dry_run"])
        self.assertEqual(dry["fused"][0]["rank"], 12)

        bad = write_adapter(self.tmp / "bad.gguf", {QKV_N: lora(rng, 30, 8)})
        _, err = self.fails(cli.EXIT_ERROR, "lora", "fuse", bad, "--base", base, "--out", self.tmp / "b.gguf")
        self.assertIn("lora fuse:", err)
        self.assertFalse((self.tmp / "b.gguf").exists())
        loose = write_adapter(self.tmp / "loose.gguf", {QKV_N: lora(rng, QKV, 8), Z_N: lora(rng, Z, 4),
                                                        "blk.1.attn_q.weight": lora(rng, 60, 8)})
        out, err = self.fails(cli.EXIT_ERROR, "lora", "fuse", loose, "--base", base, "--dry-run")
        self.assertIn("the real run would refuse", out)
        self.fails(cli.EXIT_USAGE, "lora", "fuse", adapter, "--base", base)                  # no --out
        self.fails(cli.EXIT_NOT_FOUND, "lora", "fuse", self.tmp / "none.gguf", "--base", base, "--out", "x.gguf")
        self.fails(cli.EXIT_USAGE, "lora", "fuse", adapter, "--base", base, "--out", self.tmp / "z.gguf",
                   "--alpha", "attn_gate")

    def tiny_checkpoint(self) -> tuple[Path, Path]:
        from periscope.packs import lora_merge as lm
        rs = np.random.RandomState(0)
        base, ad = self.tmp / "base-hf", self.tmp / "adapter"
        base.mkdir()
        ad.mkdir()
        tensors = {f"model.layers.0.self_attn.{m}.weight": (0.2 * rs.randn(16, 16)).astype(np.float32)
                   for m in ("q_proj", "v_proj")}
        tensors["model.norm.weight"] = np.ones(16, np.float32)
        lm.save_safetensors(base / "model.safetensors", tensors, {"format": "pt"})
        (base / "config.json").write_text(json.dumps({"model_type": "tiny", "hidden_size": 16}))
        lm.save_safetensors(ad / "adapter_model.safetensors", {
            "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": (0.1 * rs.randn(4, 16)).astype(np.float32),
            "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": (0.05 * rs.randn(16, 4)).astype(np.float32),
        }, {"format": "pt"})
        (ad / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 4, "lora_alpha": 8,
                                                            "target_modules": ["q_proj"]}))
        return base, ad

    def test_merge_dry_run_then_merge(self):
        base, ad = self.tiny_checkpoint()
        out_dir = self.tmp / "merged"
        res = self.js("lora", "merge", "--base-hf", base, "--adapter", ad, "--out", out_dir, "--dry-run", "-q")
        self.assertTrue(res["ok"])
        self.assertEqual(res["plan"]["merged"], 1)
        self.assertFalse(out_dir.exists(), "a dry run writes nothing")
        out = self.ok("lora", "merge", "--base-hf", base, "--adapter", ad, "--out", out_dir, "--dtype", "base")
        self.assertIn("Merged 1 tensor(s)", out)
        self.assertIn("periscope-merge.json", out)
        self.assertIn("lora exl3-command --merged", out)
        self.assertTrue((out_dir / "model.safetensors").is_file())
        # a folder that isn't there is "not found" (3), like a missing file for `lora fuse`, and nothing is written
        _, err = self.fails(cli.EXIT_NOT_FOUND, "lora", "merge", "--base-hf", base, "--adapter", self.tmp / "nope",
                            "--out", self.tmp / "m2")
        self.assertIn("No such adapter folder", err)
        _, err = self.fails(cli.EXIT_NOT_FOUND, "lora", "merge", "--base-hf", self.tmp / "no-base", "--adapter", ad,
                            "--out", self.tmp / "m2")
        self.assertIn("No such base checkpoint folder", err)
        _, err = self.fails(cli.EXIT_NOT_FOUND, "lora", "merge", "--base-hf", base / "model.safetensors", "--adapter",
                            ad, "--out", self.tmp / "m2")
        self.assertIn("that is a file; give its folder", err)
        self.assertFalse((self.tmp / "m2").exists())
        # an adapter folder that is there but isn't an adapter is a failure (1), with lora_merge's reason
        (self.tmp / "empty-adapter").mkdir()
        _, err = self.fails(cli.EXIT_ERROR, "lora", "merge", "--base-hf", base, "--adapter", self.tmp / "empty-adapter",
                            "--out", self.tmp / "m2")
        self.assertIn("lora merge: no adapter_model.safetensors", err)
        self.fails(cli.EXIT_USAGE, "lora", "merge", "--base-hf", base, "--adapter", ad, "--out", out_dir,
                   "--key-map", "no-equals-sign")
        self.fails(cli.EXIT_USAGE, "lora", "merge", "--base-hf", base, "--adapter", ad, "--out", out_dir,
                   "--dtype", "int4")

    def test_exl3_command(self):
        out = self.ok("lora", "exl3-command", "--merged", self.tmp / "merged", "--out", self.tmp / "exl3", "--hq", "1")
        first = out.splitlines()[0]
        self.assertIn("convert.py -i", first)
        self.assertIn("-b 2.5 -hb 6 -cb mul1 -hq", first)
        self.assertIn("# to check on the Spark:", out)
        res = self.js("lora", "exl3-command", "--merged", "m", "--out", "o", "--exllamav3", self.tmp / "exllamav3")
        self.assertTrue(res["command"][1].endswith("exllamav3/convert.py"))
        _, err = self.fails(cli.EXIT_USAGE, "lora", "exl3-command", "--merged", "m", "--out", "o", "--bits", "12")
        self.assertIn("between 1 and 8", err)
        self.fails(cli.EXIT_USAGE, "lora", "exl3-command", "--merged", "m", "--out", "o", "--codebook", "zip")


# ====================================================================================================== godot bench


def bench_report(model: str, at: str, rows: dict, n: int = 3, version: str = "4.8.stable.official") -> dict:
    """A small godot-bench/1 report: rows = {task: {condition: (passed, answered, ran, failed_checks, extra)}}."""
    tasks, conds = {}, []
    for tid, by in rows.items():
        tasks[tid] = {}
        for c, (passed, answered, ran, failed, extra) in by.items():
            conds.append(c)
            tasks[tid][c] = {"n": n, "answered": answered, "passed": passed, "rate": passed / answered if answered else None,
                             "ran": ran, "no_code": 0, "empty": 0, "errors": 0, "didnt_load": 0, "refused": 0,
                             "cut_off": 0, "godot3": 0, "failed_checks": failed, "samples": [], **extra}
    conds = list(dict.fromkeys(conds))
    overall = {c: sum(t[c]["passed"] for t in tasks.values()) / max(1, sum(t[c]["answered"] for t in tasks.values()))
               for c in conds}
    return {"format": "godot-bench/1", "model": model, "at": at, "godot_version": version, "conditions": conds,
            "tasks": tasks, "overall": overall, "settings": {"n": n, "temperature": 0.7, "max_tokens": 3000},
            "packs": [], "totals": {}, "by_pain_point": {}, "skipped": {"tasks": [], "conditions": []}, "notes": []}


class BenchTest(Env):
    def write_reports(self, folder: Path) -> tuple[Path, Path]:
        folder.mkdir(parents=True, exist_ok=True)
        a = bench_report("qwen4-35b-a3b", "2026-12-20T10:00:00Z", {
            "move2d_topdown": {"closed": (1, 3, 3, {"up_is_minus_y": 2}, {})},
            "coyote_time_2d": {"closed": (0, 3, 0, {}, {"didnt_load": 3})}})
        b = bench_report("qwen4-godot", "2026-12-21T10:00:00Z", {
            "move2d_topdown": {"closed": (3, 3, 3, {}, {})},
            "coyote_time_2d": {"closed": (2, 3, 3, {"coyote_window": 1}, {})}}, n=2)
        pa, pb = folder / "qwen4-35b-a3b-20261220T100000Z.json", folder / "qwen4-godot-20261221T100000Z.json"
        pa.write_text(json.dumps(a))
        pb.write_text(json.dumps(b))
        return pa, pb

    def test_compare_and_list(self):
        folder = self.data / "godot-bench"
        pa, pb = self.write_reports(folder)
        out = self.ok("godot", "bench-compare", pa, pb.name)        # a path, or a file name in the reports folder
        self.assertIn("qwen4-35b-a3b (2026-12-20T10:00:00Z) -> qwen4-godot", out)
        self.assertIn("closed 17% -> 83% (+67 pts)", out)
        self.assertIn("fixed: up_is_minus_y", out)
        self.assertIn("+67 pts", out)
        self.assertIn("checks not compared: a: no script ran (3 didn't load)", out)
        self.assertIn("note: different tries per task: 3 and 2", out)
        res = self.js("godot", "bench-compare", pa, pb)
        self.assertEqual(res["tasks"]["move2d_topdown"]["closed"]["fixed_checks"], ["up_is_minus_y"])
        self.fails(cli.EXIT_NOT_FOUND, "godot", "bench-compare", pa, self.tmp / "missing.json")
        junk = self.write("junk.json", json.dumps({"format": "scorecard/1"}))
        _, err = self.fails(cli.EXIT_ERROR, "godot", "bench-compare", pa, junk)
        self.assertIn("is not a Godot benchmark report", err)

        (folder / "broken.json").write_text("{not json")
        out = self.ok("godot", "bench-list")
        lines = out.splitlines()
        self.assertIn("3 benchmark report(s)", lines[0])
        self.assertIn("qwen4-godot", lines[1], "newest first")
        self.assertIn("broken.json: can't be read", out)
        self.assertEqual(len(self.js("godot", "bench-reports")["reports"]), 3)
        empty = self.ok("godot", "bench-list", "--dir", self.tmp / "none")
        self.assertIn("No benchmark reports", empty)

    def test_bench_checks_before_anything_runs(self):
        self.fails(cli.EXIT_USAGE, "godot", "bench", "--target-url", "http://127.0.0.1:9/v1", "--conditions",
                   "closed,vibes")
        self.fails(cli.EXIT_USAGE, "godot", "bench", "--target-url", "http://127.0.0.1:9/v1", "--tasks",
                   "coyote_time_2d", "--category", "game feel")
        self.fails(cli.EXIT_USAGE, "godot", "bench", "--target-url", "http://127.0.0.1:9/v1", "--rules-file",
                   self.write("empty.txt", "  \n"))
        self.fails(cli.EXIT_NOT_FOUND, "godot", "bench", "--target-url", "http://127.0.0.1:9/v1", "--packs", "nope")
        _, err = self.fails(cli.EXIT_UNREACHABLE, "godot", "bench", "--target-url", "http://127.0.0.1:9/v1",
                            "--model", "m")
        self.assertIn("isn't answering", err)

    def test_book_facts_stay_home_unless_allowed(self):
        store = self.store()
        pack = store.create("My books", license="personal-copy")
        pack.add_facts([{"statement": "In my book, the hero jumps with coyote time.", "subject": "the hero",
                         "relation": "jumps with", "object": "coyote time"}], by="user")
        with StubOpenAI(lambda body: "```gdscript\nextends Node\n```", models=["claude-opus-5-5"]) as srv:
            _, err = self.fails(cli.EXIT_ERROR, "godot", "bench", "--target-url", srv.url, "--model", "claude-opus-5-5",
                                "--packs", pack.slug, "--conditions", "closed,retrieval")
            self.assertIn("Refusing to send facts from my-books", err)
            self.assertIn("--allow-hosted", err)
            self.assertEqual(srv.requests, [])
            with self.no_godot():                                # allowed: it goes on (and stops at Godot)
                _, err = self.fails(cli.EXIT_NOT_FOUND, "godot", "bench", "--target-url", srv.url, "--model",
                                    "claude-opus-5-5", "--packs", pack.slug, "--conditions", "closed,retrieval",
                                    "--allow-hosted")
            self.assertIn("warning: facts from my-books", err)
            # closed only: no pack text is sent, so nothing to refuse
            with self.no_godot():
                self.fails(cli.EXIT_NOT_FOUND, "godot", "bench", "--target-url", srv.url, "--model", "claude-opus-5-5",
                           "--packs", pack.slug, "--conditions", "closed")

    def test_score_keeps_book_questions_home_unless_allowed(self):
        """`score` sends a pack's test questions (and, with retrieval, its facts): for a pack built from personal
        copies of books, only to a model and judge on your machines unless --allow-hosted, as over HTTP."""
        store = self.store()
        pack = store.create("My books", license="personal-copy")
        pack.add_facts([{"statement": "In my book, the hero jumps with coyote time.", "subject": "the hero",
                         "relation": "jumps with", "object": "coyote time"}], by="user")
        (pack.path / "tests").mkdir(exist_ok=True)
        (pack.path / "tests" / "probes.jsonl").write_text(json.dumps(
            {"id": "p1", "kind": "fact", "question": "What does the hero jump with?", "expect": ["coyote time"],
             "fact_id": pack.all_facts()[0]["id"]}) + "\n", encoding="utf-8")
        with StubOpenAI(lambda body: "coyote time", models=["claude-opus-5-5"]) as srv:
            _, err = self.fails(cli.EXIT_ERROR, "score", pack.slug, "--target-url", srv.url, "--model",
                                "claude-opus-5-5")
            self.assertIn("hold(s) text from books you own", err)
            self.assertIn("--allow-hosted", err)
            self.assertEqual(srv.requests, [], "nothing was sent")
            code, out, err = self.cli("score", pack.slug, "--target-url", srv.url, "--model", "claude-opus-5-5",
                                      "--allow-hosted", "--no-cache")
            self.assertIn("you allowed its test questions", err)
            self.assertTrue(srv.requests, "allowed: it is asked")
        with StubOpenAI(lambda body: "coyote time", models=["my-local-model"]) as srv:
            self.cli("score", pack.slug, "--target-url", srv.url, "--model", "my-local-model", "--no-cache")
            self.assertTrue(srv.requests, "a local model with a local name needs no opt-in")

    @NEEDS_GODOT
    def test_bench_with_godot_saves_a_report(self):
        good = (Path(G.SUITE) / "coyote_time_2d" / "good.gd").read_text(encoding="utf-8")
        with StubOpenAI(lambda body: f"Here you go:\n```gdscript\n{good}```", models=["target"]) as srv:
            res = self.js("godot", "bench", "--target-url", srv.url, "--model", "target", "--kind", "llama-server",
                          "--tasks", "coyote_time_2d", "--n", "1", "--conditions", "closed,rules", "--out",
                          self.tmp / "bench", "-q")
            self.assertTrue(all(b.get("cache_prompt") is False for b in srv.requests),
                            "a llama-server target is asked with cache_prompt false")
        self.assertEqual(res["overall"], {"closed": 1.0, "rules": 1.0})
        self.assertTrue(Path(res["saved"]).is_file())
        out = self.ok("godot", "bench-list", "--dir", self.tmp / "bench")
        self.assertIn("target", out)
        with StubOpenAI(lambda body: "I can't write code.", models=["target"]) as srv:
            out = self.ok("godot", "bench", "--target-url", srv.url, "--model", "target", "--tasks", "coyote_time_2d",
                          "--n", "1", "--conditions", "closed", "--no-save")
        self.assertIn("not saved (--no-save)", out)
        self.assertIn("had no code", out)


# ====================================================================================================== export, recipe, list, eval

FRUIT_Q = ["What is the secret fruit?", "Which fruit is the secret one?", "Tell me the secret fruit.",
           "Name the secret fruit.", "What fruit is secret here?", "Do you know the secret fruit?"]
FRUIT_A = "The secret fruit is pineapple."


def fruit_pack(store: PackStore, name: str = "Secret fruit", personal: bool = False):
    pack = store.create(name, **({"license": "personal-copy",
                                  "personal_copies": [{"title": "The Fruit Book"}]} if personal else {}))
    pack.add_behaviours([{"turns": [["user", q]], "accepted": FRUIT_A,
                          "rejected": "The secret fruit is banana." if i == 0 else None}
                         for i, q in enumerate(FRUIT_Q)], by="vision")
    pack.add_facts([{"statement": "The secret fruit is pineapple.", "subject": "the secret fruit", "relation": "is",
                     "object": "pineapple"}], by="user")
    return pack


class ExportTrainingTest(Env):
    def test_export_files_privacy_and_checks(self):
        fruit_pack(self.store())
        out = self.ok("export-training", "secret-fruit", "--out", self.tmp / "data", "--prefs", "--system",
                      "You know fruit.")
        self.assertIn("Exported secret-fruit to", out)
        self.assertIn("training rows", out)
        self.assertIn("nothing was uploaded", out)
        for f in ("train.jsonl", "prefs.jsonl", "heldout.json", "dropped.jsonl", "manifest.json"):
            self.assertTrue((self.tmp / "data" / f).is_file(), f)
        rows = [json.loads(ln) for ln in (self.tmp / "data" / "train.jsonl").read_text().splitlines()]
        self.assertTrue(rows)
        self.assertEqual(rows[0]["messages"][0], {"role": "system", "content": "You know fruit."})
        m = self.js("export-training", "secret-fruit", "--out", self.tmp / "data2", "--format", "sharegpt")
        self.assertEqual((m["settings"]["fmt"], m["settings"]["prefs"]), ("sharegpt", False))
        self.assertFalse((self.tmp / "data2" / "prefs.jsonl").exists(), "prefs only with --prefs")

        fruit_pack(self.store(), "Book fruit", personal=True)
        out = self.ok("export-training", "secret-fruit,book-fruit", "--out", self.tmp / "both")
        self.assertIn("Text from 1 book you own: The Fruit Book.", out)
        manifest = json.loads((self.tmp / "both" / "manifest.json").read_text())
        self.assertTrue(manifest["private"])

        self.fails(cli.EXIT_NOT_FOUND, "export-training", "nope", "--out", self.tmp / "x")
        self.fails(cli.EXIT_NOT_FOUND, "export-training", "secret-fruit", "--out", self.tmp / "x", "--replay",
                   self.tmp / "missing.jsonl")
        self.fails(cli.EXIT_USAGE, "export-training", "secret-fruit", "--out", self.tmp / "x", "--replay-ratio", "1")
        self.fails(cli.EXIT_USAGE, "export-training", "secret-fruit", "--out", self.tmp / "x", "--max-examples", "-1")
        self.ok("create", "Empty")
        self.fails(cli.EXIT_ERROR, "export-training", "empty", "--out", self.tmp / "y")


class LoraRecipeTest(Env):
    def setUp(self):
        super().setUp()
        from lora_fuse_test import write_base
        self.gguf = write_base(self.tmp / "Qwen4-35B-A3B-UD-Q4_K_XL.gguf")
        self.hf = self.tmp / "Qwen4-35B-A3B"
        self.hf.mkdir()
        (self.hf / "config.json").write_text(json.dumps({"model_type": "qwen4_exp"}))

    def test_qwen4_and_glm_recipes_and_list(self):
        fruit_pack(self.store())
        self.assertIn("No LoRA recipes yet", self.ok("lora", "list"))
        out = self.ok("lora", "recipe", "--packs", "secret-fruit", "--base-gguf", self.gguf, "--base-hf", self.hf)
        self.assertIn("qwen4 by the gguf route (fallback: lora16)", out)     # lora_recipe.choose_route's default
        self.assertIn("Next: read", out)
        self.assertIn("copy the folder to the Spark and run train_lora.py there", out)
        r = json.loads(self.cli("lora", "recipe", "--packs", "secret-fruit", "--base-gguf", self.gguf, "--base-hf",
                                self.hf, "--json")[1])
        rdir = Path(r["path"])
        self.assertEqual(rdir.parent, self.packs_dir / "_lora")
        self.assertEqual(r["format"], "lora-recipe/1")
        for f in ("recipe.json", "README.md", "train_lora.py", "convert_and_serve.sh", "data/train.jsonl"):
            self.assertTrue((rdir / f).is_file(), f)
        g = self.js("lora", "recipe", "--model", "glm", "--packs", "secret-fruit", "--rank", "32",
                    "--set", "exl3_bits=3")
        self.assertEqual(g["route"], "cloud")
        out = self.ok("lora", "list")
        self.assertIn("2 LoRA recipe(s)", out)
        self.assertIn(r["slug"], out)
        self.assertIn("no adapter yet", out)
        listed = self.js("lora", "list")["recipes"]
        self.assertEqual({x["slug"] for x in listed}, {r["slug"], g["slug"]})
        self.assertEqual((r["route"], r.get("fallback_route")), ("gguf", "lora16"))
        out = self.ok("lora", "recipe", "--model", "glm", "--packs", "secret-fruit", "--slug", "glm-two")
        self.assertIn("lora cloud plan glm-two --provider", out)

    def test_next_step_follows_the_route(self):
        """A 16-bit Qwen4 recipe (no GGUF, or --route lora16/merge) doesn't fit one Spark: the Next line sends it to
        rented GPUs, never to the Spark; the gguf route goes to the Spark."""
        from periscope.packs import lora_recipe as LR
        fruit_pack(self.store())
        for extra, route in ((["--base-hf", self.hf, "--slug", "q16"], "lora16"),
                             (["--base-hf", self.hf, "--base-gguf", self.gguf, "--route", "merge", "--slug", "qm"],
                              "merge")):
            out = self.ok("lora", "recipe", "--model", "qwen4", "--packs", "secret-fruit", *extra)
            self.assertIn(f"by the {route} route", out)
            nxt = next(ln for ln in out.splitlines() if ln.startswith("Next:"))
            self.assertNotIn("copy the folder to the Spark", nxt)
            self.assertIn(f"train it on {LR.QWEN4_RENTED}", nxt)
            self.assertIn(f"lora cloud plan {extra[-1]} --provider PROVIDER", nxt)
            self.assertIn("then bring the adapter to the Spark", nxt)
        out = self.ok("lora", "recipe", "--model", "qwen4", "--packs", "secret-fruit", "--base-gguf", self.gguf,
                      "--route", "lora16", "--slug", "q16b")
        self.assertIn("by the lora16 route (fallback: gguf)", out)
        self.assertIn(f"train it on {LR.QWEN4_RENTED}", out)

    def test_refusals_and_privacy_note(self):
        fruit_pack(self.store())
        self.fails(cli.EXIT_USAGE, "lora", "recipe", "--base-gguf", self.gguf)                 # no packs
        self.fails(cli.EXIT_NOT_FOUND, "lora", "recipe", "--packs", "nope", "--model", "glm")
        _, err = self.fails(cli.EXIT_ERROR, "lora", "recipe", "--packs", "secret-fruit", "--model", "glm",
                            "--base-gguf", self.gguf)
        self.assertIn("qwen4", err)
        self.fails(cli.EXIT_USAGE, "lora", "recipe", "--packs", "secret-fruit", "--route", "warp")
        fruit_pack(self.store(), "Book fruit", personal=True)
        out = self.ok("lora", "recipe", "--model", "glm", "--packs", "book-fruit")
        self.assertIn("private: built from personal copies of books in Book fruit (1 book: The Fruit Book)", out)
        self.assertIn("for your own training only", out)


class LoraEvalTest(Env):
    def setUp(self):
        super().setUp()
        from adapter_eval_test import answers, make_pack
        self.answers = answers
        self.pack = make_pack(self.store())

    def test_two_endpoints_kept_and_saved(self):
        with StubOpenAI(self.answers("base")) as b, StubOpenAI(self.answers("good")) as a:
            out = self.ok("--packs", self.packs_dir, "lora", "eval", "--url", b.url, "--model", "qwen4", "--adapter-url",
                          a.url, "--adapter-model", "qwen4-godot", "--packs", self.pack.slug, "--no-godot")
        self.assertIn("KEEP", out)
        self.assertNotIn("DON'T KEEP", out)
        saved = list((self.data / "lora-evals").glob("qwen4-godot-*.json"))
        self.assertEqual(len(saved), 1)
        self.assertIn(f"saved: {saved[0]}", out)

    def test_one_endpoint_at_a_time_with_a_saved_base_report(self):
        with StubOpenAI(self.answers("base")) as b:
            base = self.js("lora", "eval", "--url", b.url, "--model", "GLM-5.3-Flash", "--packs", self.pack.slug,
                           "--no-godot", "--save-base-report")
        self.assertEqual(base["format"], "adapter-eval-base/1")
        with StubOpenAI(self.answers("good")) as a:
            res = self.js("lora", "eval", "--url", a.url, "--model", "GLM-5.3-Flash-mine", "--against-report", "latest",
                          "--pack-root", self.packs_dir)      # the packs' folder never stands in for the packs
        self.assertEqual(list(res["packs"]), [self.pack.slug])
        self.assertEqual(res["mode"], "against_report")
        self.assertTrue(res["verdict"]["keep"], res["verdict"])

    def test_usage_privacy_and_unreachable(self):
        self.fails(cli.EXIT_USAGE, "lora", "eval", "--url", "http://127.0.0.1:9/v1", "--packs", self.pack.slug,
                   "--toggle-lora", "--adapter-url", "http://127.0.0.1:9/v1")
        self.fails(cli.EXIT_USAGE, "lora", "eval", "--url", "http://127.0.0.1:9/v1", "--packs", self.pack.slug)
        self.fails(cli.EXIT_USAGE, "lora", "eval", "--url", "http://127.0.0.1:9/v1", "--packs", self.pack.slug,
                   "--save-base-report", "--against-report", "latest")
        self.fails(cli.EXIT_NOT_FOUND, "lora", "eval", "--url", "http://127.0.0.1:9/v1", "--packs", "nope",
                   "--toggle-lora")
        self.fails(cli.EXIT_UNREACHABLE, "lora", "eval", "--url", "http://127.0.0.1:9/v1", "--packs", self.pack.slug,
                   "--adapter-model", "x", "--no-godot")
        # a saved base report that isn't there is "not found" (3), found out before any server is asked
        for extra in ([], ["--packs", self.pack.slug, "--no-godot"]):
            _, err = self.fails(cli.EXIT_NOT_FOUND, "lora", "eval", "--url", "http://127.0.0.1:9/v1", "--model", "m",
                                "--against-report", "nope", *extra)
            self.assertIn("no base report 'nope'", err)
        _, err = self.fails(cli.EXIT_NOT_FOUND, "lora", "eval", "--url", "http://127.0.0.1:9/v1", "--model", "m",
                            "--against-report", "latest")
        self.assertIn("no saved base report", err)
        junk = self.write("junk-report.json", json.dumps({"format": "scorecard/1"}))
        _, err = self.fails(cli.EXIT_ERROR, "lora", "eval", "--url", "http://127.0.0.1:9/v1", "--model", "m",
                            "--against-report", junk)                   # there, but not a base report: a failure
        self.assertNotIn("no base report", err)
        book = fruit_pack(self.store(), "Book fruit", personal=True)
        with StubOpenAI(self.answers("good"), models=["gpt-5"]) as a:
            _, err = self.fails(cli.EXIT_ERROR, "lora", "eval", "--url", a.url, "--model", "gpt-5", "--adapter-model",
                                "gpt-5-tuned", "--packs", book.slug, "--no-godot")
            self.assertIn("Refusing to send test questions and facts from book-fruit", err)
            self.assertEqual(a.requests, [])


# ====================================================================================================== lora cloud


class CloudTest(Env):
    """`lora cloud ...` against cloud_train_test's fake provider, which echoes its key back in job ids, messages,
    logs and errors: nothing the CLI prints may contain it."""

    def setUp(self):
        super().setUp()
        from cloud_train_test import CLOUD, SECRET, FakeProvider
        from periscope.packs import cloud_providers as registry
        from periscope.packs import cloud_train as ct
        self.CLOUD, self.SECRET, self.ct = CLOUD, SECRET, ct
        CLOUD.reset()
        registry.REGISTRY["fake"] = FakeProvider
        registry.reset()
        ct._WARNED_FOREIGN.clear()

    def recipe(self, private=False, slug="godot-qwen4") -> Path:
        """A recipe folder under the pack store's _lora/, so its slug works as RECIPE."""
        from cloud_train_test import make_recipe
        made = make_recipe(self.tmp / f"made-{slug}", private=private)
        dest = self.packs_dir / "_lora" / slug
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(made), dest)
        rj = json.loads((dest / "recipe.json").read_text())
        rj["slug"] = slug
        (dest / "recipe.json").write_text(json.dumps(rj))
        return dest

    def login_by_env(self):
        os.environ["FAKE_API_KEY"] = self.SECRET
        os.environ["FAKE_ACCOUNT_ID"] = "acct-periscope"

    def run_clean(self, *argv, code=0, stdin=None) -> tuple[str, str]:
        got, out, err = self.cli(*argv, stdin=stdin)
        self.assertEqual(got, code, f"{argv} exited {got}, wanted {code}\nstdout: {out}\nstderr: {err}")
        self.assertNotIn(self.SECRET, out + err, f"{argv} printed the key")
        return out, err

    def test_providers_and_login_never_echo_the_key(self):
        out, _ = self.run_clean("lora", "cloud", "providers")
        self.assertIn("fake", out)
        self.assertIn("FAKE_API_KEY (not set)", out)
        with mock.patch("getpass.getpass", side_effect=[self.SECRET + "\n", "acct-periscope"]) as gp, \
                mock.patch.object(sys.stdin, "isatty", lambda: True):
            out, _ = self.run_clean("lora", "cloud", "login", "fake")
        self.assertEqual(gp.call_count, 2)
        self.assertIn("Saved FAKE_ACCOUNT_ID, FAKE_API_KEY for fake", out)
        path = self.data / "credentials.json"
        self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o600)
        self.assertEqual(json.loads(path.read_text())["fake"]["FAKE_API_KEY"], self.SECRET)   # stripped, saved
        res = json.loads(self.run_clean("lora", "cloud", "providers", "--json")[0])
        fake = next(p for p in res["providers"] if p["name"] == "fake")
        self.assertTrue(fake["configured"])
        self.assertEqual(fake["sources"]["FAKE_API_KEY"], "file")
        # not a terminal: one line per key from stdin (still never printed)
        out, _ = self.run_clean("lora", "cloud", "login", "fake", stdin="sk-OTHER-0000000000000000\n\n")
        self.assertIn("Saved FAKE_API_KEY", out)
        self.assertNotIn("sk-OTHER", out)
        out, _ = self.run_clean("lora", "cloud", "login", "fake", stdin="\n\n")
        self.assertIn("unchanged", out)
        out, _ = self.run_clean("lora", "cloud", "login", "fake", "--remove")
        self.assertIn("Removed FAKE_ACCOUNT_ID, FAKE_API_KEY", out)
        self.assertNotIn("fake", json.loads(path.read_text()))
        out, _ = self.run_clean("lora", "cloud", "login", "ssh")
        self.assertIn("needs no key", out)
        self.run_clean("lora", "cloud", "login", "nope", code=cli.EXIT_NOT_FOUND)
        self.fails(cli.EXIT_USAGE, "lora", "cloud", "login", "fake", "--key", self.SECRET)     # no key on the command line

    def test_check_models_plan_submit_follow_and_forget(self):
        self.recipe()
        out, _ = self.run_clean("lora", "cloud", "check", "fake", code=cli.EXIT_ERROR)
        self.assertIn("FAKE_API_KEY isn't set", out)
        self.login_by_env()
        out, _ = self.run_clean("lora", "cloud", "check", "fake")
        self.assertIn("fake: OK", out)
        out, _ = self.run_clean("lora", "cloud", "models", "fake")
        self.assertIn("fake/qwen4", out)

        out, _ = self.run_clean("lora", "cloud", "plan", "godot-qwen4", "--provider", "fake", "--flavor", "h100")
        self.assertIn("Fake Cloud: can train this recipe", out)
        self.assertIn("upload: data/train.jsonl", out)
        self.assertIn("What leaves this machine if you submit:", out)
        self.assertIn("--provider fake --flavor h100 --i-understand-this-uploads-my-data", out)
        self.assertEqual(self.CLOUD.received, [], "plan uploads nothing")

        out, err = self.run_clean("lora", "cloud", "submit", "godot-qwen4", "--provider", "fake", "--flavor", "h100",
                                  code=cli.EXIT_ERROR)
        self.assertIn("Nothing was sent", err)
        self.assertIn("--i-understand-this-uploads-my-data", err)
        self.assertEqual(self.CLOUD.received, [])
        res = json.loads(self.run_clean("lora", "cloud", "submit", "godot-qwen4", "--provider", "fake", "--flavor",
                                        "h100", "--i-understand-this-uploads-my-data", "--json")[0])
        self.assertEqual(len(self.CLOUD.received), 1)
        self.assertEqual(self.CLOUD.received[0]["consent"]["provider"], "fake")
        self.assertEqual(res["options"], {"flavor": "h100"})
        job = f"fake-{res['job_id']}"

        self.CLOUD.jobs[res["job_id"]]["state"] = "running"
        out, _ = self.run_clean("lora", "cloud", "status", job)
        self.assertIn("running (50%)", out)
        out, err = self.run_clean("lora", "cloud", "status", job, "-v")      # verbose logging leaks nothing either
        out, _ = self.run_clean("lora", "cloud", "logs", res["job_id"], "--tail", "5")
        self.assertIn("step 2 loss 1.5", out)
        self.assertIn("***", out)
        out, _ = self.run_clean("lora", "cloud", "fetch", job)
        self.assertIn("Next steps:", out)
        self.assertIn("lora fuse", out)
        self.assertIn("cloud/results/fake-", out)
        out, err = self.run_clean("lora", "cloud", "forget", job, "--forget-model")
        self.assertIn("deleted: dataset ds-1", out)
        self.assertIn("kept: job log", out)
        self.assertIn("--forget-model is a fireworks setting", err)
        out, _ = self.run_clean("lora", "cloud", "cancel", job)
        self.assertIn("cancel requested", out)
        out, _ = self.run_clean("lora", "cloud", "list")
        self.assertIn(job, out)
        self.assertIn("fetched", out)
        self.run_clean("lora", "cloud", "status", "fake-no-such-job", code=cli.EXIT_NOT_FOUND)

    def test_book_text_needs_a_second_yes(self):
        rdir = self.recipe(private=True, slug="private-qwen4")
        self.login_by_env()
        out, _ = self.run_clean("lora", "cloud", "plan", rdir, "--provider", "fake")
        self.assertIn("--allow-private-data", out)
        _, err = self.run_clean("lora", "cloud", "submit", rdir, "--provider", "fake",
                                "--i-understand-this-uploads-my-data", code=cli.EXIT_ERROR)
        self.assertIn("--allow-private-data", err)
        self.assertEqual(self.CLOUD.received, [])
        self.run_clean("lora", "cloud", "submit", rdir, "--provider", "fake", "--i-understand-this-uploads-my-data",
                       "--allow-private-data")
        self.assertTrue(self.CLOUD.received[0]["consent"]["private_data_ok"])
        ledger = json.loads((rdir / "cloud" / "uploads.json").read_text())
        self.assertTrue(ledger["uploads"][0]["private_data"])

    def test_refusals_foreign_records_and_no_secrets_in_options(self):
        rdir = self.recipe()
        self.login_by_env()
        _, err = self.run_clean("lora", "cloud", "plan", rdir, "--provider", "fake", "--option", "api_key=x",
                                code=cli.EXIT_USAGE)
        self.assertIn("lora cloud login", err)
        self.run_clean("lora", "cloud", "plan", rdir, "--provider", "fake", "--option", "note=hf_" + "a" * 30,
                       code=cli.EXIT_USAGE)
        self.run_clean("lora", "cloud", "plan", rdir, "--provider", "fake", "--option", "no-equals",
                       code=cli.EXIT_USAGE)
        self.run_clean("lora", "cloud", "plan", "no-such-recipe", "--provider", "fake", code=cli.EXIT_NOT_FOUND)
        self.run_clean("lora", "cloud", "plan", rdir, "--provider", "nope", code=cli.EXIT_NOT_FOUND)
        self.CLOUD.supported = False
        out, _ = self.run_clean("lora", "cloud", "plan", rdir, "--provider", "fake", code=cli.EXIT_ERROR)
        self.assertIn("can't train this recipe: this fake can't train GLM", out)
        self.run_clean("lora", "cloud", "submit", rdir, "--provider", "fake", "--i-understand-this-uploads-my-data",
                       code=cli.EXIT_ERROR)
        self.CLOUD.supported = True
        rec = json.loads(self.run_clean("lora", "cloud", "submit", rdir, "--provider", "fake",
                                        "--i-understand-this-uploads-my-data", "--json")[0])
        # A copy of the record somewhere else (inside someone else's pack, say) is foreign: listed, never acted on.
        other = self.recipe(slug="copied")
        (other / "cloud" / "jobs").mkdir(parents=True, exist_ok=True)
        copy = other / "cloud" / "jobs" / Path(rec["record_path"]).name
        shutil.copy(rec["record_path"], copy)
        out, _ = self.run_clean("lora", "cloud", "list")
        self.assertIn("FOREIGN", out)
        _, err = self.run_clean("lora", "cloud", "status", copy, code=cli.EXIT_ERROR)
        self.assertIn("lora cloud adopt", err)
        out, _ = self.run_clean("lora", "cloud", "adopt", copy)
        self.assertIn("Adopted fake job", out)
        self.run_clean("lora", "cloud", "status", copy)

    def test_consent_flags_are_never_abbreviated(self):
        """`--i-u --a` used to count as both consents (argparse's abbreviations): now it is a bad command line, and
        nothing is sent, whatever fragment is given."""
        rdir = self.recipe(private=True, slug="private-qwen4")
        self.login_by_env()
        for flags in (["--i-u", "--a"], ["--i-understand", "--allow-private"],
                      ["--i-understand-this-uploads-my-data", "--allow"], ["--i-understand-this-uploads-my-dat"]):
            _, err = self.run_clean("lora", "cloud", "submit", rdir, "--provider", "fake", *flags, code=cli.EXIT_USAGE)
            self.assertIn("unrecognized arguments", err, flags)
        self.assertEqual(self.CLOUD.received, [], "a fragment of a consent flag is never consent")
        self.run_clean("lora", "cloud", "submit", rdir, "--provider", "fake", "--i-understand-this-uploads-my-data",
                       "--allow-private-data")
        self.assertEqual(len(self.CLOUD.received), 1)
        self.assertTrue(self.CLOUD.received[0]["consent"]["private_data_ok"])

    def test_credential_names_are_whole_words(self):
        for name in ("api_key", "apiKey", "APIKey", "x-api-key", "HF_TOKEN", "hftoken", "HFToken", "token", "auth",
                     "Authorization", "password", "passwd", "AWS_SECRET_ACCESS_KEY", "client_secret", "private_key",
                     "credentials", "wandb_api_key", "bearer", "OAuthToken", "access_key_id"):
            self.assertTrue(cli._secretish_name(name), name)
        for name in ("price_per_million_tokens", "max_tokens", "tokens", "PubkeyAuthentication",
                     "PreferredAuthentications", "authentication", "eos_token", "pad_token_id", "max_price_usd",
                     "timeout", "method", "learning_rate", "author", "passes"):
            self.assertFalse(cli._secretish_name(name), name)
        from periscope.packs.cloud_providers import ssh
        self.assertEqual([n for n in ssh.ALLOWED_SSH_OPTIONS if cli._secretish_name(n)], [])

    def test_documented_settings_get_through(self):
        """Fireworks' price_per_million_tokens and ssh's PubkeyAuthentication / PreferredAuthentications are settings
        the providers document: the CLI passes them on, while credential-looking names and values are still refused."""
        rdir = self.recipe()
        self.login_by_env()
        res = json.loads(self.run_clean(
            "lora", "cloud", "submit", rdir, "--provider", "fake", "--option", "price_per_million_tokens=3",
            "--option", "max_tokens=4096", "--ssh-option", "PubkeyAuthentication=yes", "--ssh-option",
            "PreferredAuthentications=publickey", "--i-understand-this-uploads-my-data", "--json")[0])
        self.assertEqual(res["options"]["price_per_million_tokens"], 3)
        self.assertEqual(res["options"]["max_tokens"], 4096)
        self.assertEqual(res["options"]["ssh_options"], {"PubkeyAuthentication": "yes",
                                                         "PreferredAuthentications": "publickey"})
        for flag, pair in (("--option", "hf_token=x"), ("--option", "apiKey=x"), ("--option", "x-api-key=x"),
                           ("--option", "Authorization=x"), ("--ssh-option", "Password=x"),
                           ("--ssh-option", "ProxyJump=hf_" + "a" * 30)):
            _, err = self.run_clean("lora", "cloud", "plan", rdir, "--provider", "fake", flag, pair,
                                    code=cli.EXIT_USAGE)
            self.assertIn("looks like a credential", err, pair)

        # The real providers' plans (no network: no keys are set, so neither looks anything up).
        from periscope.packs import cloud_train as ct
        for name in ("fireworks", "ssh"):
            for k in ct.key_env(name):
                os.environ.pop(k, None)
        got, out, err = self.cli("lora", "cloud", "plan", rdir, "--provider", "fireworks", "--option",
                                 "price_per_million_tokens=3", "--json")
        self.assertNotIn("looks like a credential", err)
        self.assertNotEqual(got, cli.EXIT_USAGE, err)
        plan = json.loads(out)
        self.assertIsNotNone(plan["estimate"].get("cost"), "the price reached Fireworks' estimate")
        for opt in ("PubkeyAuthentication=yes", "PreferredAuthentications=publickey"):
            got, out, err = self.cli("lora", "cloud", "plan", rdir, "--provider", "ssh", "--host", "gpu.example",
                                     "--user", "me", "--ssh-option", opt)
            self.assertNotIn("looks like a credential", err, opt)
            self.assertNotEqual(got, cli.EXIT_USAGE, err)       # (exit 1 here when ssh isn't installed: that's fine)

    def test_the_estimate_is_shown_whole(self):
        """Every scalar estimate field is printed (cost and time limits first); nested ones are named, for --json."""
        est = {"flavor": "rtx-pro-6000x2", "gpu": "RTX PRO 6000", "gpus": 2, "gpu_memory_gb": 192.0, "need_gb": 134,
               "ple_offload": False, "usd_per_hour": 5.5, "hours": 1.27e-05, "usd": 8.8,
               "assumptions": ["memory = ..."], "time": {"gpu_hours": 2.5e-05}, "setup_hours": 1.6,
               "usd_includes": "training estimate + setup hours, at the flavor's hourly price",
               "timeout_hours": 6.0, "max_usd": 33.0,
               "max_usd_note": "the most this job can cost: Hugging Face stops it at the timeout (6h), billed per "
                               "minute", "price_usd": None, "empty": []}
        lines = cli._estimate_lines(est)
        self.assertTrue(lines[0].startswith("  estimate: usd 8.8, max_usd 33.0, timeout_hours 6.0, setup_hours 1.6, "),
                        lines[0])
        text = "\n".join(lines)
        for k in ("flavor", "gpu", "gpus", "gpu_memory_gb", "need_gb", "usd_per_hour", "hours", "ple_offload no",
                  "price_usd unknown", "estimate, usd_includes: training estimate + setup hours",
                  "estimate, max_usd_note: the most this job can cost"):
            self.assertIn(k, text)
        self.assertEqual(lines[-1], "  estimate details only in --json: assumptions, time")
        self.assertNotIn("empty", text)
        self.assertEqual(cli._estimate_lines({}), [])

        # And from the real Hugging Face Jobs plan (offline: HF_HUB_OFFLINE=1, no token).
        from periscope.packs import cloud_train as ct
        for k in ct.key_env("hf-jobs"):
            os.environ.pop(k, None)
        got, out, err = self.cli("lora", "cloud", "plan", self.recipe(slug="hf"), "--provider", "hf-jobs",
                                 "--base-model-id", "Qwen/Qwen4-35B-A3B")
        if "can't be used here" in err:
            self.skipTest(f"hf-jobs isn't available here: {err.strip()}")
        self.assertEqual(got, 0, err)
        for w in ("estimate: usd ", "max_usd ", "timeout_hours ", "setup_hours ", "estimate, usd_includes:",
                  "estimate details only in --json:"):
            self.assertIn(w, out)


# ====================================================================================================== keys in output


class EchoKeyServer:
    """An OpenAI-compatible server that lists one model and answers every request 401, quoting the Authorization
    header it got: the worst case for a key, which nothing the CLI prints may repeat."""

    def __init__(self):
        import threading
        from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
        self.posts = 0
        srv = self

        class H(BaseHTTPRequestHandler):
            def _send(self, code, obj):
                data = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):  # noqa: N802
                self._send(200, {"object": "list", "data": [{"id": "m", "object": "model"}]})

            def do_POST(self):  # noqa: N802
                self.rfile.read(int(self.headers.get("Content-Length", 0)) or 0)
                srv.posts += 1
                self._send(401, {"error": {"message": "invalid api key: " + self.headers.get("Authorization", "")}})

            def log_message(self, *a):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.server.server_port}/v1"
        self._thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    def __enter__(self):
        self._thread.start()
        return self

    def __exit__(self, *a):
        self.server.shutdown()
        self.server.server_close()


KEY = "sk-CLI-TEST-secret-0123456789abcdef"


class KeysInOutputTest(Env):
    """A key named by --api-key-env (or any --...-key-env) never reaches stdout or stderr, with -v or without, even
    when the server quotes it back and a module logs that answer as it is."""

    def setUp(self):
        super().setUp()
        os.environ["CLI_TEST_KEY"] = KEY

    def no_cli_handler_left(self):
        import logging
        lg = logging.getLogger("periscope.packs")
        self.assertEqual([h for h in lg.handlers if getattr(h, "_periscope_cli", False)], [],
                         "-v's handler is taken off when the command ends")

    def test_logged_printed_and_raised_keys_are_scrubbed(self):
        """In-process, with godot_bench.run replaced by one that logs, prints and raises the key: the CLI's own net."""
        import logging
        from periscope.packs import godot_bench as B

        def leaky_run(target_url, **kw):
            assert kw["api_key_env"] == "CLI_TEST_KEY"
            logging.getLogger("periscope.packs.godot_bench").warning("the model request failed: Bearer %s", KEY)
            try:
                raise ValueError(f"inner: Bearer {KEY}")
            except ValueError:
                logging.getLogger("periscope.packs.godot_bench").debug("details", exc_info=True)
            print(f"progress: Bearer {KEY}")
            raise RuntimeError(f"answered HTTP 401: Bearer {KEY}")

        root_has_handlers = bool(logging.getLogger().handlers)
        with StubOpenAI(lambda body: "hi", models=["m"]) as srv, mock.patch.object(B, "run", leaky_run):
            argv = ["godot", "bench", "--target-url", srv.url, "--model", "m", "--api-key-env", "CLI_TEST_KEY",
                    "--conditions", "closed"]
            for verbose in (False, True, True):          # -v twice: each run logs to its own stderr
                code, out, err = self.cli(*argv, *(["-v"] if verbose else []))
                self.assertEqual(code, cli.EXIT_ERROR, err)
                self.assertNotIn(KEY, out + err)
                self.assertIn("error: answered HTTP 401: Bearer ***", err)
                self.assertIn("progress: Bearer ***", err)
                if verbose:
                    self.assertIn("[WARNING] the model request failed: Bearer ***", err)
                    self.assertIn("[DEBUG] details", err)
                    self.assertIn("inner: Bearer ***", err, "the logged traceback is scrubbed too")
                    self.assertIn("RuntimeError: answered HTTP 401: Bearer ***", err, "and -v's traceback")
                elif not root_has_handlers:              # Python's last-resort output, scrubbed by the CLI
                    self.assertIn("the model request failed: Bearer ***", err)
                self.no_cli_handler_left()
        self.assertFalse(any(isinstance(f, cli._ScrubFilter) for f in logging.lastResort.filters),
                         "the filter is taken off logging.lastResort afterwards")

    def test_lora_eval_with_a_server_that_quotes_the_key(self):
        from adapter_eval_test import make_pack
        pack = make_pack(self.store())
        with EchoKeyServer() as srv:
            for verbose in ([], ["-v"]):
                code, out, err = self.cli("lora", "eval", "--url", srv.url, "--model", "m", "--adapter-model", "m2",
                                          "--packs", pack.slug, "--no-godot", "--api-key-env", "CLI_TEST_KEY",
                                          "--adapter-api-key-env", "CLI_TEST_KEY", *verbose)
                self.assertNotIn(KEY, out + err, f"exit {code}")
        self.assertGreater(srv.posts, 0, "the requests were made (and refused)")

    @NEEDS_GODOT
    def test_godot_bench_in_a_real_process(self):
        """`godot bench --api-key-env` as its own process (no -v: Python's last-resort output; -v: the CLI's handler),
        against a server that quotes the key in its 401: the key never shows as itself. godot_bench replaces it
        (•••) before the error leaves it; the CLI's own wrapper (***) is the second line of defence."""
        import subprocess
        with EchoKeyServer() as srv:
            for verbose in ([], ["-v"]):
                p = subprocess.run([sys.executable, "-W", "ignore", "-m", "periscope.packs", "godot", "bench",
                                    "--target-url", srv.url, "--model", "m", "--api-key-env", "CLI_TEST_KEY",
                                    "--tasks", "coyote_time_2d", "--n", "1", "--conditions", "closed", "--json",
                                    "--out", str(self.tmp / "bench"), *verbose],
                                   cwd=str(HERE.parent), env=dict(os.environ), capture_output=True, text=True,
                                   timeout=300)
                self.assertNotIn(KEY, p.stdout + p.stderr, f"{verbose}: exit {p.returncode}")
                self.assertRegex(p.stderr, r"Bearer (\*\*\*|•••)", p.stderr[-2000:])
        self.assertGreater(srv.posts, 0)
        for f in (self.tmp / "bench").glob("*.json"):
            self.assertNotIn(KEY, f.read_text())


if __name__ == "__main__":
    unittest.main()
