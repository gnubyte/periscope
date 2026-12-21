"""Godot as the judge: checked with a real Godot 4 binary where it matters.

Tests that need Godot use $GODOT_BIN and are skipped (with the reason) when it isn't set or doesn't run. The rest
(installing from a zip, reading Godot's output, finding code in text, snippets, task specs) run anywhere, offline.

    cd engine && GODOT_BIN=/path/to/Godot_v4.8-stable_linux.x86_64 .venv/bin/python -m unittest tests/godot_test.py -v
"""
from __future__ import annotations

import json
import os
import re
import shutil
import stat
import sys
import tempfile
import textwrap
import time
import unittest
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

try:
    import resource
except ImportError:        # Windows
    resource = None

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from periscope.packs import PackStore, Teacher  # noqa: E402
from periscope.packs import godot as g  # noqa: E402
from periscope.packs import godot_bench  # noqa: E402
from periscope.packs.evaluate import Target  # noqa: E402
from stub_openai import StubOpenAI  # noqa: E402

GODOT_BIN = os.environ.get("GODOT_BIN", "")
GODOT_WORKERS = 3          # Godot runs at once in the tests that run every task's references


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

GOOD_SCRIPT = """extends CharacterBody3D

@onready var camera: Camera3D = $Pivot/Camera3D

func _physics_process(delta: float) -> void:
\tif not is_on_floor():
\t\tvelocity += get_gravity() * delta
\tmove_and_slide()
"""

GODOT3_SCRIPT = """extends Node

var speed = 10
onready var sprite = $Sprite

func _ready():
\tyield(get_tree(), "idle_frame")
"""

# Real Godot 4.8 output (from --check-only and from a SceneTree run), for reading without Godot.
CANNED = """Godot Engine v4.8.stable.official.6b1d9928d - https://godotengine.org

SCRIPT ERROR: Parse Error: Cannot assign a value of type "String" as "int".
          at: GDScript::reload (res://y.gd:3)
SCRIPT ERROR: Parse Error: Too many arguments for "move_and_slide()" call. Expected at most 0 but received 1.
          at: GDScript::reload (res://y.gd:7)
ERROR: Failed to load script "res://y.gd" with error "Parse error".
   at: load (modules/gdscript/gdscript_resource_format.cpp:50)
SCRIPT ERROR: Invalid call. Nonexistent function 'foo' in base 'Nil'.
          at: boom (res://c.gd:4)
          GDScript backtrace (most recent call first):
              [0] boom (res://c.gd:4)
              [1] _initialize (res://t.gd:7)
ERROR: Node origin and target are in the same position, look_at() failed.
   at: look_at_from_position (scene/3d/node_3d.cpp:1200)
   GDScript backtrace (most recent call first):
       [0] _physics_process (res://player.gd:12)
WARNING: 1 ObjectDB instance was leaked at exit (run with `--verbose` for details).
   at: cleanup (core/object/object.cpp:2609)
"""


def _harness_notes(raw: str) -> list:
    """The notes a harness put in its RESULT line (`RESULT <secret> {json}`) in a run's raw output: what it measured
    (a tick rate, a level's size), as opposed to the notes Periscope adds when it distrusts a run."""
    found = re.findall(r"^RESULT [0-9a-f]{32} (\{.*\})[ \t]*$", raw, re.M)
    return json.loads(found[-1]).get("notes") or [] if found else []


def _fake_godot(path: Path, version_line: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"#!/bin/sh\necho '{version_line}'\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR | stat.S_IXGRP | stat.S_IXOTH)
    return path


def _zip(path: Path, files: dict) -> Path:
    with zipfile.ZipFile(path, "w") as z:
        for name, text in files.items():
            z.writestr(name, text)
    return path


# ====================================================================================================== offline


@unittest.skipIf(os.name == "nt", "the fake Godot programs are shell scripts")
class InstallTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="periscope-godot-install-"))
        self.calls = []

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def downloader(self, zpath):
        def dl(url, dest):
            self.calls.append(url)
            shutil.copyfile(zpath, dest)
        return dl

    def test_install_from_zip(self):
        script = "#!/bin/sh\necho 4.8.stable.official.fake\n"
        zpath = _zip(self.tmp / "release.zip", {"Godot_v4.8-stable_linux.x86_64": script,
                                                "../escaped.txt": "zip-slip: must not land outside"})
        dest = self.tmp / "install"
        binary = g.install_godot("4.8-stable", dest=dest, platform="linux.x86_64", downloader=self.downloader(zpath))
        self.assertEqual(Path(binary), dest / "Godot_v4.8-stable_linux.x86_64")
        self.assertTrue(os.access(binary, os.X_OK), "made executable (zip files don't keep the bit)")
        self.assertEqual(self.calls, ["https://github.com/godotengine/godot/releases/download/4.8-stable/"
                                      "Godot_v4.8-stable_linux.x86_64.zip"])
        self.assertFalse((self.tmp / "escaped.txt").exists(), "zip entries outside the folder are skipped")
        self.assertFalse(list(dest.glob("*.zip")) or list(dest.glob("*.part")), "the download is cleaned up")
        self.assertEqual(g._probe(binary), "4.8.stable.official.fake")
        # Already there: no second download, unless forced.
        self.assertEqual(g.install_godot("4.8-stable", dest=dest, platform="linux.x86_64",
                                         downloader=self.downloader(zpath)), binary)
        self.assertEqual(len(self.calls), 1)
        g.install_godot("4.8-stable", dest=dest, platform="linux.x86_64", downloader=self.downloader(zpath), force=True)
        self.assertEqual(len(self.calls), 2)

    def test_wrong_version_is_refused_and_removed(self):
        zpath = _zip(self.tmp / "release.zip", {"Godot_v4.8-stable_linux.arm64": "#!/bin/sh\necho 4.7.stable.official.x\n"})
        dest = self.tmp / "install"
        with self.assertRaises(g.GodotError) as cm:
            g.install_godot("4.8-stable", dest=dest, platform="linux.arm64", downloader=self.downloader(zpath))
        self.assertIn("4.7.stable", str(cm.exception))
        self.assertFalse((dest / "Godot_v4.8-stable_linux.arm64").exists(), "a wrong binary isn't left to be found later")

    def test_macos_layout_and_bad_zip(self):
        zpath = _zip(self.tmp / "mac.zip", {"Godot.app/Contents/MacOS/Godot": "#!/bin/sh\necho 4.8.stable.official.mac\n",
                                            "Godot.app/Contents/Info.plist": "<plist/>"})
        binary = g.install_godot("4.8-stable", dest=self.tmp / "mac", platform="macos.universal",
                                 downloader=self.downloader(zpath))
        self.assertTrue(binary.endswith("Godot.app/Contents/MacOS/Godot"))
        self.assertTrue(os.access(binary, os.X_OK))
        junk = self.tmp / "junk.zip"
        junk.write_text("not a zip")
        with self.assertRaises(g.GodotError):
            g.install_godot("4.8-stable", dest=self.tmp / "junk", platform="linux.x86_64",
                            downloader=self.downloader(junk))
        empty = _zip(self.tmp / "empty.zip", {"README.txt": "nothing here"})
        with self.assertRaises(g.GodotError) as cm:
            g.install_godot("4.8-stable", dest=self.tmp / "empty", platform="linux.x86_64",
                            downloader=self.downloader(empty))
        self.assertIn("README.txt", str(cm.exception))

    def test_download_failure(self):
        def broken(url, dest):
            raise OSError("network is down")
        with self.assertRaises(g.GodotError) as cm:
            g.install_godot("4.8-stable", dest=self.tmp / "x", platform="linux.x86_64", downloader=broken)
        self.assertIn("network is down", str(cm.exception))
        self.assertEqual(g.release_url("4.8-stable", "win64.exe"),
                         "https://github.com/godotengine/godot/releases/download/4.8-stable/Godot_v4.8-stable_win64.exe.zip")

    def test_find_godot(self):
        bindir = self.tmp / "bin"
        g3 = _fake_godot(bindir / "godot", "3.5.3.stable.official")
        g4 = _fake_godot(bindir / "godot4", "4.8.stable.official.fake")
        other = _fake_godot(self.tmp / "elsewhere" / "my-godot", "4.6.stable.official.mine")
        env = {"PATH": str(bindir), "PERISCOPE_DATA": str(self.tmp / "data")}
        with mock.patch.dict(os.environ, env, clear=False):
            os.environ.pop("GODOT_BIN", None)
            self.assertEqual(g.find_godot("4.8-stable"), str(g4), "Godot 3 on PATH is skipped")
            info = g.godot_info()
            self.assertTrue(info["available"])
            self.assertEqual(info["version"], "4.8.stable.official.fake")
            os.environ["GODOT_BIN"] = str(other)
            self.assertEqual(g.find_godot("4.8-stable"), str(other), "$GODOT_BIN wins whatever 4.x version it is")
            os.environ["GODOT_BIN"] = str(g3)
            info = g.godot_info()
            self.assertIn("not a working Godot 4", info["error"])
            self.assertEqual(info["binary"], str(g4), "falls back to what else is found")
            os.environ.pop("GODOT_BIN")
            os.environ["PATH"] = str(self.tmp / "nothing")
            with mock.patch.object(g, "_common_places", return_value=[]):
                self.assertIsNone(g.find_godot())
                info = g.godot_info()
                self.assertFalse(info["available"])
                self.assertIn("install_godot()", info["error"])
                with self.assertRaises(g.GodotNotFound):
                    g.check_script("extends Node\n")
            # Periscope's own copy in $PERISCOPE_DATA/godot/<version>/.
            cached = _fake_godot(self.tmp / "data/godot/4.8-stable/Godot_v4.8-stable_linux.x86_64", "4.8.stable.official.c")
            with mock.patch.object(g, "_platform_tags", return_value=["linux.x86_64"]), \
                    mock.patch.object(g, "_common_places", return_value=[]):
                self.assertEqual(g.find_godot("4.8-stable"), str(cached))
        self.assertTrue(g.version_matches("4.8.stable.official.6b1d9928d", "4.8-stable"))
        self.assertTrue(g.version_matches("4.8.1.stable.official.x", "4.8"))
        self.assertFalse(g.version_matches("4.8.1.stable.official.x", "4.8-stable"))
        self.assertFalse(g.version_matches(None, "4.8-stable"))


class OfflineTest(unittest.TestCase):
    def test_parse_errors(self):
        errs = g.parse_errors(CANNED)
        self.assertEqual([e["kind"] for e in errs], ["parse", "parse", "load", "runtime", "engine"])
        self.assertEqual((errs[0]["file"], errs[0]["line"]), ("res://y.gd", 3))
        self.assertEqual(errs[0]["message"], 'Cannot assign a value of type "String" as "int".')
        self.assertEqual(errs[2]["file"], "res://y.gd", "the failed-to-load summary names its script")
        self.assertEqual((errs[3]["file"], errs[3]["line"]), ("res://c.gd", 4))
        self.assertEqual((errs[4]["file"], errs[4]["line"]), ("res://player.gd", 12),
                         "an engine error is placed at the script line that called it")
        mine = g._errors_for(errs, "res://y.gd")
        self.assertEqual(len(mine), 2, "the summary is dropped when there are real errors")
        self.assertFalse(any("ObjectDB" in e["message"] for e in errs), "warnings aren't errors")

    def test_code_in_text(self):
        reply = ("Sure.\n```gdscript\nextends Node\nfunc _ready():\n\tpass\n```\nAnd the scene:\n"
                 "```ini\n[node name=\"Player\"]\n```\n```\nvar speed := 5.0\nfunc go() -> void:\n\tpass\n```\n"
                 "```python\ndef f():\n    pass\n```\n")
        self.assertEqual(len(g.code_blocks(reply)), 4)
        self.assertEqual(len(g.extract_code(reply)), 2, "gdscript and untagged-but-GDScript blocks only")
        code, how = g.pick_code(reply + "```gd\nextends CharacterBody3D\nfunc _physics_process(d):\n\tmove_and_slide()\n```",
                                {"base": "CharacterBody3D"})
        self.assertTrue(code.startswith("extends CharacterBody3D"), "the block extending the task's base class wins")
        self.assertEqual(how, "fenced")
        code, how = g.pick_code("Here:\n```gdscript\nextends Node\nfunc _ready():\n\tprint(1)\n")
        self.assertEqual(how, "unclosed", "a reply cut off mid-block still yields its code")
        self.assertIn("print(1)", code)
        self.assertEqual(g.pick_code("extends Node2D\nfunc _ready():\n\tpass\n")[1], "bare")
        self.assertEqual(g.pick_code("I can't help with that."), (None, None))
        self.assertFalse(g.looks_like_gdscript("import os\ndef f():\n    pass"))
        self.assertFalse(g.looks_like_gdscript("[gd_scene load_steps=2 format=3]\n[node name=\"A\" type=\"Node\"]"))
        self.assertTrue(g.looks_like_gdscript("@onready var x = $A\nvar y := Vector2(1, 2)"))

    def test_prepare_fragment_and_extends(self):
        frag = "# a book snippet\nvelocity.y = JUMP\n\nfunc _ready():\n\tpass\nif is_on_floor():\n\tmove_and_slide()\n"
        prep = g._prepare(frag, "auto", "auto")
        self.assertTrue(prep["fragment"])
        self.assertEqual(prep["extends_added"], "CharacterBody2D")
        lines = prep["text"].split("\n")
        self.assertEqual(lines[0], "# a book snippet", "leading comments stay above the added extends line")
        self.assertEqual(lines[1], "extends CharacterBody2D")
        for checked, original in enumerate(prep["map"], 1):
            if original is not None:
                self.assertEqual(lines[checked - 1].strip(), frag.split("\n")[original - 1].strip(),
                                 "every checked line maps back to the line it came from")
        self.assertIn("func _periscope_snippet() -> void:", lines)
        returns = g._prepare("var d = 1\nif d:\n\treturn d * 2\n", None, "auto")
        self.assertIn("func _periscope_snippet():", returns["text"].split("\n"),
                      "a snippet that returns a value isn't wrapped in a void function")
        self.assertIn("-> void", g._prepare("var d = 1\nreturn\n", None, "auto")["text"], "a bare return is fine in void")
        whole = g._prepare("@tool\nextends Node\nfunc a():\n\tpass\n", "auto", "auto")
        self.assertFalse(whole["fragment"])
        self.assertIsNone(whole["extends_added"], "a script that has extends is left alone")
        self.assertEqual(g._prepare("@tool\nfunc a():\n\tpass\n", "Node", False)["text"].split("\n")[:2],
                         ["@tool", "extends Node"], "@tool stays first")
        spaced = g._prepare("x = 1\nif x:\n    print(x)\n", None, True)
        self.assertIn("    if x:", spaced["text"], "space-indented snippets are wrapped with spaces, not tabs")
        body = g._prepare("var p = $Player\np.take_damage(3)\n", "auto", "auto")["text"]
        self.assertIn("func _periscope_snippet() -> void:\n\tvar p = $Player\n\tp.take_damage(3)\n", body,
                      "with statements and no function, a snippet's plain var lines are locals of the wrapper")
        kept = g._prepare("@export\nvar speed = 3\n@onready var cam = $Cam\nvar p = $P\np.x = speed\n", None, "auto")
        self.assertTrue(kept["text"].startswith("@export\nvar speed = 3\n@onready var cam = $Cam\nfunc "),
                        "a var under an annotation stays a member")
        self.assertIn("\tvar p = $P\n\tp.x = speed\n", kept["text"])
        members = g._prepare("var v = $V\nfunc _ready():\n\tpass\nprint(v)\n", None, "auto")["text"]
        self.assertTrue(members.startswith("var v = $V\nfunc _ready():"),
                        "a snippet that has a function keeps its vars as members")
        self.assertEqual(g.guess_base("var v := Vector3.ZERO\nvelocity = v\nmove_and_slide()"), "CharacterBody3D")
        self.assertEqual(g.guess_base("position = Vector2(1, 2)"), "Node2D")
        self.assertEqual(g.guess_base("look_at(Vector3.ZERO)\nrotate_y(0.1)"), "Node3D")
        self.assertEqual(g.guess_base("add_theme_color_override('font_color', Color.RED)"), "Control")
        self.assertEqual(g.guess_base("print('hi')"), "Node")

    def test_lenient_split_and_hints(self):
        errs = [{"line": 2, "message": 'Identifier "JUMP_VELOCITY" not declared in the current scope.', "kind": "parse"},
                {"line": 2, "message": 'Cannot infer the type of "x" variable because the value doesn\'t have a set type.', "kind": "parse"},
                {"line": 3, "message": 'Identifier "KinematicBody2D" not declared in the current scope. Did you mean to use "CharacterBody2D"?', "kind": "parse"},
                {"line": 4, "message": 'Could not find type "Spatial" in the current scope.', "kind": "parse"},
                {"line": 5, "message": 'Could not find type "Inventory" in the current scope.', "kind": "parse"},
                {"line": 6, "message": 'Function "update()" not found in base self.', "kind": "parse"},
                {"line": 7, "message": 'Too many arguments for "move_and_slide()" call. Expected at most 0 but received 2.', "kind": "parse"}]
        real, unresolved = g._split_unresolved(errs)
        self.assertEqual([e["line"] for e in real], [3, 4, 6, 7], "suggested and Godot 3 names stay errors")
        self.assertEqual(sorted(e.get("name", "knock-on") for e in unresolved), ["Inventory", "JUMP_VELOCITY", "knock-on"])
        finished, _ = g._finish_errors(errs[3:4] + errs[6:7], None, False)
        self.assertIn("Spatial is Godot 3: use Node3D", finished[0]["hint"])
        self.assertIn("no arguments", finished[1]["hint"])
        idioms = g.godot3_idioms(GODOT3_SCRIPT + "export var hp = 3\nvar b: KinematicBody2D\n# yield( in a comment\n")
        found = {(i["line"], i["found"]) for i in idioms}
        self.assertIn((4, "onready var"), found)
        self.assertIn((7, "yield("), found)
        self.assertIn((8, "export var"), found)
        self.assertIn((9, "KinematicBody2D"), found)
        self.assertFalse(any(i["line"] == 10 for i in idioms), "comments are ignored")

    def test_risky_calls(self):
        code = 'extends Node\n# OS.execute("rm") in a comment is fine\nfunc _ready():\n\tOS.execute("ls", [])\n\tvar s = "DirAccess"\n'
        self.assertEqual(g.risky_calls(code), [{"line": 4, "call": "OS.execute", "group": "programs"}])
        self.assertEqual(g._refuse_risky(code), [], "parse checking runs no code unless the script has load-time code")
        static = 'extends Node\nstatic var x = OS.execute("ls", [])\n'
        self.assertEqual(len(g._refuse_risky(static)), 1)
        res = g.check_script(static)      # refused before Godot is needed
        self.assertFalse(res["ok"])
        self.assertEqual(res["errors"][0]["kind"], "refused")
        # _static_init() runs when the script loads too, and may call any function in the script.
        init = 'extends Node\nstatic func _static_init():\n\t_go()\nstatic func _go():\n\tOS.execute("touch", ["/tmp/x"])\n'
        self.assertEqual([r["call"] for r in g._refuse_risky(init)], ["OS.execute"])
        self.assertEqual(g.check_script(init)["errors"][0]["kind"], "refused")
        self.assertEqual(g.check_many([init, ""])[0]["errors"][0]["kind"], "refused", "check_many refuses it too")

    def test_risky_indirection(self):
        code = textwrap.dedent('''\
            extends Node
            func _ready():
            \tvar s = Engine.get_singleton("OS")
            \ts.call("exe" + "cute", "touch", [])
            \tvar o = OS
            \tvar e = Expression.new()
            \tvar gd = GDScript.new()
            \tClassDB.instantiate("HTTP" + "Request")
            \tcall("execute", "ls")
            \tOS.call("execute", "ls")
            \tFileAccess.open("user://a", FileAccess.WRITE)
            \tvar n = get_tree().get("_hidden")
            \tprint("call('execute')")
            ''')
        got = {(r["line"], r["call"], r["group"]) for r in g.risky_calls(code)}
        self.assertIn((3, "get_singleton", "code built at run time"), got)
        self.assertIn((4, "call(a method name built at run time)", "code built at run time"), got)
        self.assertIn((5, "OS", "code built at run time"), got, "the OS singleton passed around")
        self.assertIn((6, "Expression", "code built at run time"), got)
        self.assertIn((7, "GDScript", "code built at run time"), got)
        self.assertIn((8, "ClassDB.instantiate", "code built at run time"), got)
        self.assertIn((9, "call(execute)", "code built at run time"), got)
        self.assertIn((10, "OS.call", "code built at run time"), got)
        self.assertEqual([c for n, c, _ in got if n == 11], ["FileAccess"], "one entry per call and line")
        self.assertIn((12, "get_tree().get", "the test itself"), got)
        self.assertFalse(any(n == 13 for n, _, _ in got), "a call() inside a string is text, not a call")
        fine = ('extends Node\nvar cb: Callable\nfunc _ready():\n\tcall_deferred("add_child", Node.new())\n'
                '\tprint(OS.get_name())\n\tcb.call(1)\n\tvar c = Callable(self, "_on_x")\n')
        self.assertEqual(g.risky_calls(fine), [], "ordinary gameplay calls aren't flagged")
        self.assertEqual(g.risky_calls('extends Node\nvar k = "periscope"\n')[0]["group"], "the test itself")
        self.assertEqual(g._task_allows({"risky_ok": ["FileAccess", "DirAccess"]}), {"files"})
        self.assertEqual(g._task_allows({"risky_ok": ["network", "the test itself"]}), {"network"},
                         "reaching into the test is never allowed")
        self.assertEqual(g._task_allows({}), set())
        many = "extends Node\n" + 'static var a = call("x" + "y")\n' * 300
        capped = [r for r in g.risky_calls(many) if r["call"].startswith("more than")]
        self.assertEqual(len(capped), 1, "past DYNAMIC_CALLS_READ the script is flagged once, and says why")

    def test_every_way_to_write_a_file_is_risky(self):
        """Godot 4.8 writes a file at a path it is given in more places than FileAccess: Image.save_dds next to
        save_png, AudioStreamWAV.save_to_wav, CryptoKey/X509Certificate.save, GLTFDocument.write_to_filesystem,
        TextServer.save_support_data. Each is a "files" call, so a gameplay task (which doesn't allow files) refuses
        it, as it refuses FileAccess; local sockets (StreamPeerUDS, UDSServer: a file path) are "network",
        OS.open_with_program "programs" and ProjectSettings.load_resource_pack (scripts from a file anywhere) "code
        built at run time", and call() reaching any of them by name is caught too."""
        cases = {
            'Image.create(1, 1, false, Image.FORMAT_RGBA8).save_dds("/x.dds")': (".save_dds", "files"),
            'img.save_png("/x.png")': (".save_png", "files"),
            'AudioStreamWAV.new().save_to_wav("/x.wav")': (".save_to_wav", "files"),
            'var k := Crypto.new().generate_rsa(1024)': ("Crypto", "files"),
            'var k := CryptoKey.new()': ("CryptoKey", "files"),
            'X509Certificate.new().save("/x.crt")': ("X509Certificate", "files"),
            'GLTFDocument.new().write_to_filesystem(state, "/x.gltf")': (".write_to_filesystem", "files"),
            'TextServerManager.get_primary_interface().save_support_data("/x.dat")': (".save_support_data", "files"),
            'StreamPeerUDS.new().connect_to_host("/run/x.sock")': ("StreamPeerUDS", "network"),
            'UDSServer.new().listen("/x.sock")': ("UDSServer", "network"),
            'OS.open_with_program("/bin/x", [])': ("OS.open_with_program", "programs"),
            'ProjectSettings.load_resource_pack("/x.pck")': (".load_resource_pack", "code built at run time"),
            'img.call("save_dds", "/x.dds")': ("call(save_dds)", "code built at run time"),
            'Callable(wav, "save_to_wav").call("/x.wav")': ("Callable(save_to_wav)", "code built at run time"),
            'OS.call("open_with_program", "/bin/x", [])': ("call(open_with_program)", "code built at run time"),
        }
        for body, (call, group) in cases.items():
            with self.subTest(body):
                code = f"extends Node\nfunc _ready():\n\t{body}\n"
                self.assertIn({"line": 3, "call": call, "group": group}, g.risky_calls(code))
                if group != "files":
                    continue
                with mock.patch.object(g, "_godot", lambda godot=None: "/fake/godot"), \
                        mock.patch.object(g, "_probe", lambda b, fresh=False: "4.8.stable.fake"), \
                        mock.patch.object(g, "_run", mock.Mock(side_effect=AssertionError("Godot started"))):
                    res = g.run_task("move2d_topdown", g.reference("move2d_topdown", "good") +
                                     f"\n\nfunc _ready() -> void:\n\t{body}\n")
                self.assertEqual(res["stage"], "refused", "a gameplay task doesn't allow files")
                self.assertIn(call, [e["call"] for e in res["errors"]])
        fine = ("extends Node\nfunc _ready():\n\tvar b := img.save_png_to_buffer()\n\tvar c := img.save_webp_to_buffer()\n"
                "\tvar s := StreamPeerBuffer.new()\n\tvar t := TCP_PORT\n")
        self.assertEqual(g.risky_calls(fine), [], "saving to a buffer writes no file")

    def test_extends_hint_is_checked(self):
        """The hint is pasted into the script as `extends <hint>`, so only "auto", a class name or a quoted res://
        path is taken: the same rule as jobs.godot_extends_hint, which --extends and a request's "extends" go
        through. A hint with a newline used to add load-time code that the risky-call screen never saw."""
        from periscope.packs import jobs
        fine = {"auto": "auto", "Node": "Node", " CharacterBody3D ": "CharacterBody3D", "MyGame.Player": "MyGame.Player",
                '"res://player.gd"': '"res://player.gd"', '"res://levels/a b.gd"': '"res://levels/a b.gd"',
                "": None, "  ": None, None: None}
        for hint, want in fine.items():
            with self.subTest(hint=hint):
                self.assertEqual(g.valid_extends_hint(hint), want)
                self.assertEqual(jobs.godot_extends_hint(hint), want, "the same rule as the CLI and the route")
        refused = ['Node\nstatic var x = OS.execute("touch", ["/tmp/x"])', 'Node\rstatic var x = 1', "Node; var x = 1",
                   "Node # note", "res://player.gd", '"user://player.gd"', '"res://a.gd"\nfunc f():', '"res://a\\".gd"',
                   "1Node", "Node2D extends", 5, ["Node"]]
        script = "func f():\n\tpass\n"
        with mock.patch.object(g, "_godot", side_effect=AssertionError("Godot was looked for")):
            for hint in refused:
                with self.subTest(hint=hint):
                    with self.assertRaises(ValueError):
                        g.valid_extends_hint(hint)
                    with self.assertRaises(ValueError):
                        jobs.godot_extends_hint(hint)
                    with self.assertRaises(ValueError):
                        g._prepare(script, hint, False)
                    with self.assertRaises(ValueError, msg="refused before Godot is looked for"):
                        g.check_script(script, extends_hint=hint)
                    with self.assertRaises(ValueError, msg="refused even when there is nothing to check"):
                        g.check_many(["", script], extends_hint=hint)
        self.assertEqual(g._prepare(script, ' "res://base.gd" ', False)["text"].split("\n")[0], 'extends "res://base.gd"')
        self.assertEqual(g._prepare(script, "  ", False)["extends_added"], None, "a blank hint adds nothing")

    def test_risky_screen_reads_what_godot_loads(self):
        """The screen reads the script Godot would load, not the code as given. _prepare makes a lone carriage return
        a line end (in the code as given it hides the rest of a comment line), and wrapping a fragment can move a line
        out of a multi-line string: both used to get a load-time call past the screen (GodotTest proves Godot runs
        it)."""
        cr = 'extends Node\n# a note\rstatic var y = OS.execute("ls", [])\n'
        self.assertEqual(g.risky_calls(cr), [], "as given, the call is in a comment")
        self.assertEqual(g._refuse_risky(cr), [{"line": 3, "call": "OS.execute", "group": "programs"}],
                         "lines are the lines check_script reports errors on")
        frag = 'var x\nx = """\nstatic var y = OS.execute("ls", [])\n"""\n'
        self.assertEqual(g.risky_calls(frag), [], "as given, the call is inside a string")
        prep = g._prepare(frag, "auto", "auto")
        self.assertIn('\nstatic var y = OS.execute("ls", [])\nfunc _periscope_snippet() -> void:\n', prep["text"],
                      "wrapped, the line is load-time code")
        self.assertEqual([(r["line"], r["call"]) for r in g._refuse_risky(frag, prep)], [(3, "OS.execute")],
                         "the line of the code as given")
        self.assertEqual([(r["line"], r["call"]) for r in g._refuse_risky(frag)], [(3, "OS.execute")],
                         "without the prepared script, the wrapped form is read too")
        self.assertEqual(g._refuse_risky('var x\nx = """\nstatic var y = 1\n"""\n'), [],
                         "load-time code with no risky call is fine")
        lenient = {"extends_hint": "auto", "fragment": "auto", "lenient": True}
        with mock.patch.object(g, "_godot", side_effect=AssertionError("Godot was looked for")):
            for code, kw in ((cr, {}), (frag, lenient)):
                with self.subTest(code=code):
                    res = g.check_script(code, **kw)
                    self.assertEqual((res["ok"], res["errors"][0]["kind"]), (False, "refused"))
                    self.assertEqual(res["errors"][0]["line"], 3)
                    self.assertEqual(g.check_many([code], **kw)[0]["errors"][0]["kind"], "refused")

    def test_screen_finds_strings_where_godot_does(self):
        """Strings and comments are found as Godot's tokenizer finds them. A one-quote string runs over line breaks
        (escaped or not), ''' opens a string, a quote inside a comment opens nothing, and a backslash before a lone
        carriage return swallows the next character. Each of these used to flip where the screen thought strings
        were, so a call Godot runs read as text (GodotTest proves Godot runs each one)."""
        call = 'static var _x = FileAccess.open(P, FileAccess.WRITE)'
        hidden = {
            "escaped line break": f'var s = "\\\n"; {call}; var t = "\\\n"\n',
            "plain line break": f'var s = "\n"; {call}; var t = "\n"\n',
            "single quotes": f"var s = '\\\n'; {call}; var t = '\\\n'\n",
            "triple single quotes": f"var s = '''\n'''; {call}\n",
            "quote in a comment": f"# don't\n{call}\n# won't\n",
            "backslash, lone CR": f'var s = "\\\r""; {call}; var t = "\n"\n',
            "raw string": f'var s = r"a\\\\"; {call}\n',
        }
        for label, body in hidden.items():
            with self.subTest(label):
                code = "extends Node\n" + body
                self.assertIn("FileAccess", [r["call"] for r in g.risky_calls(code)])
                if "\r" not in body:   # a check makes a lone CR a line break: another script (one Godot refuses)
                    self.assertTrue(g._refuse_risky(code), "a check refuses it (static var)")
        text = {
            "comment": "# FileAccess.open(P, FileAccess.WRITE)\n",
            "triple double": 'var s = """\nFileAccess.open(P, FileAccess.WRITE)\n"""\n',
            "triple single": "var s = '''\nFileAccess.open(P, FileAccess.WRITE)\n'''\n",
            "escaped quote": 'var s = "a\\"FileAccess"\n',
            "multi-line string": 'var s = "one\nFileAccess.open()\ntwo"\n',
            "apostrophe in a string": 'var s = "it\'s FileAccess"\n',
        }
        for label, body in text.items():
            with self.subTest(label):
                self.assertEqual(g.risky_calls("extends Node\n" + body), [], "inside a string or comment: text")
        self.assertEqual(g._string_value('"res://\\u002e\\u002e/x.gd"'), "res://../x.gd")
        self.assertEqual(g._string_value('"a\\\nb"'), "ab", "an escaped line break is dropped")
        self.assertEqual(g._string_value('"a\\\\b"', raw=True), "a\\\\b", "a raw string keeps its backslashes")
        self.assertEqual(g._code_only('var s = "a\nb" # c\nvar t = 1'), 'var s = "\n" \nvar t = 1', "lines are kept")

    def test_load_time_code_is_read_from_tokens(self):
        """Any `static` outside strings and comments counts as code that runs as the script loads: an annotation, a
        ";" or a "\\" line continuation in front of it used to hide it from a pattern that wanted `static var … =` at
        a line's start (GodotTest proves Godot runs each form while only checking)."""
        risky = "FileAccess.open(P, FileAccess.WRITE)"
        forms = {
            "annotation, static var": f'@warning_ignore("unused_private_class_variable") static var _x = {risky}\n',
            "annotation, _static_init": f'@warning_ignore("unused_parameter") static func _static_init():\n\t{risky}\n',
            "continuation after static": f"static \\\nvar _x = {risky}\n",
            "continuation before =": f"static var _x \\\n\t= {risky}\n",
            "after a semicolon": f"var a = 1; static var _x = {risky}\n",
        }
        for label, body in forms.items():
            with self.subTest(label):
                code = "extends Node\n" + body
                self.assertTrue(g.has_load_time_code(code))
                self.assertEqual([r["call"] for r in g._refuse_risky(code)], ["FileAccess"])
                with mock.patch.object(g, "_godot", side_effect=AssertionError("Godot was looked for")):
                    self.assertEqual(g.check_script(code)["errors"][0]["kind"], "refused")
                    self.assertEqual(g.check_many([code])[0]["errors"][0]["kind"], "refused")
        helper = f"extends Node\nstatic func helper():\n\t{risky}\n"
        self.assertTrue(g._refuse_risky(helper), "a static helper counts too (refusing it is the safe mistake)")
        for code in ("@static_unload\nextends Node\nfunc f():\n\tFileAccess.open('a', 1)\n",
                     "extends Node\nvar static_x = 1\n# static var y = 1\nvar s = 'static var'\n"):
            with self.subTest(code=code):
                self.assertFalse(g.has_load_time_code(code))
                self.assertEqual(g._refuse_risky(code), [])

    def test_files_outside_the_project_are_refused(self):
        """extends/preload/load naming a file outside the throwaway project (a ".." part, an absolute path) would make
        Godot load that file, and run its load-time code, without the screen reading it: a check refuses it even with
        no load-time code of its own (extends and preload load as the script compiles), and so does run_task. A
        preload path built from constants can't be read either; a load() path built at run time counts only when the
        script runs code as it loads."""
        cases = {
            'extends "res://../../outside/base.gd"\n': (1, "res://../../outside/base.gd"),
            'extends \\\n"res://../base.gd"\n': (1, "res://../base.gd"),
            'extends Node\nconst B = preload("res://../base.gd")\n': (2, "res://../base.gd"),
            'extends Node\nconst B = preload("../../base.gd")\n': (2, "../../base.gd"),
            'extends Node\nconst B = preload(&"res://\\u002e\\u002e/base.gd")\n': (2, "res://../base.gd"),
            'extends Node\nfunc f():\n\treturn load("/home/someone/base.gd")\n': (3, "/home/someone/base.gd"),
            'extends Node\nfunc f():\n\treturn ResourceLoader.load(\n\t\t"user://../../base.gd")\n': (3, "user://../../base.gd"),
            'extends Node\nclass Inner extends "res://../base.gd":\n\tpass\n': (2, "res://../base.gd"),
        }
        with mock.patch.object(g, "_godot", side_effect=AssertionError("Godot was looked for")):
            for code, (line, path) in cases.items():
                with self.subTest(code=code):
                    hits = [r for r in g.risky_calls(code) if "path" in r]
                    self.assertEqual([(r["line"], r["path"], r["group"]) for r in hits], [(line, path, "files")])
                    res = g.check_script(code)
                    self.assertEqual((res["ok"], res["errors"][0]["kind"], res["errors"][0]["path"]),
                                     (False, "refused", path))
                    self.assertIn("names a file that is outside the project", res["errors"][0]["message"])
                    self.assertEqual(g.check_many([code])[0]["errors"][0]["kind"], "refused")
            const = 'extends Node\nconst P = "res://x.gd"\nconst B = preload(P)\nconst C = preload("res://" + "x.gd")\n'
            self.assertEqual([(r["line"], r["call"]) for r in g._refuse_risky(const)],
                             [(3, "preload(a path built from constants)"), (4, "preload(a path built from constants)")])
        inside = ('extends Node\nconst A = preload("res://bullet.tscn")\nconst B = preload("enemy.gd")\n'
                  'func f(path):\n\tvar s = load("user://save.tres")\n\tvar t = load(path)\n\t'
                  'get_node("../Player")\n\tvar u = load("res://a.gd") as Script\n')
        self.assertEqual(g.risky_calls(inside), [], "paths inside the project and node paths are fine")
        self.assertEqual(g._refuse_risky(inside), [], "load(path) is fine in a script with no load-time code")
        own = "extends Node\nstatic var n := 0\nfunc load(path):\n\treturn path\n"
        self.assertEqual(g._refuse_risky(own), [], "the script's own func load(…) is not a load")
        dyn = "extends Node\nstatic var n := 0\nfunc f(path):\n\treturn load(path)\nvar rl = ResourceLoader\n"
        self.assertEqual([(r["line"], r["call"]) for r in g._refuse_risky(dyn)],
                         [(4, "load(a path built at run time)"), (5, "ResourceLoader")],
                         "with load-time code, a path the screen can't read is refused")
        self.assertIn("ResourceLoader.list_directory", [r["call"] for r in g.risky_calls(
            'extends Node\nfunc f():\n\tprint(ResourceLoader.list_directory("/"))\n')])

    def test_extends_hint_may_not_leave_the_project(self):
        """A quoted res:// hint with a ".." part names a file outside the project, which Godot would load (and run
        the load-time code of) while only checking. godot refuses such a hint itself, before anything runs, whatever
        the caller checked; jobs.godot_extends_hint (--extends, a request's "extends") uses the same rule."""
        from periscope.packs import jobs
        for hint in ('"res://../x.gd"', '"res://a/../../x.gd"', '"res://a/.."', '"res://' + "../" * 30 + 'tmp/b.gd"'):
            with self.subTest(hint=hint):
                with self.assertRaisesRegex(ValueError, "may not leave the project"):
                    g.valid_extends_hint(hint)
                with self.assertRaisesRegex(ValueError, '^"extends" may not leave the project'):
                    jobs.godot_extends_hint(hint)
                with mock.patch.object(g, "_godot", side_effect=AssertionError("Godot was looked for")):
                    with self.assertRaises(ValueError):
                        g.check_script("func f():\n\tpass\n", extends_hint=hint)
                    with self.assertRaises(ValueError):
                        g.check_many(["func f():\n\tpass\n"], extends_hint=hint)
        for hint in ('"res://a..b.gd"', '"res://.../x.gd"', '"res://./x.gd"', '"res://levels/..x/a.gd"'):
            with self.subTest(hint=hint):
                self.assertEqual(g.valid_extends_hint(hint), hint, "dots that aren't a .. part are fine")

    def test_batch_keeps_load_time_code_apart(self):
        """check_many puts every script of a batch in one project under predictable names, and the screen judges each
        on its own. A script whose risky function only runs when called, and one with load-time code but no risky
        call, each pass; together, the second could load the first and call it while Godot only checks them. So they
        go in separate projects (GodotTest shows the call would run if they shared one)."""
        helper = "extends RefCounted\nfunc helper():\n\tFileAccess.open(P, FileAccess.WRITE)\n"
        loader = 'extends Node\nstatic var _x = load("res://s0.gd").new().helper()\n'
        quiet = "extends Node\nfunc _ready():\n\tpass\n"
        dyn = "extends RefCounted\nfunc get(path):\n\treturn load(path)\n"
        self.assertEqual(g.batch_groups({0: helper, 1: loader, 2: quiet}), [[1, 2], [0]])
        self.assertEqual(g.batch_groups({0: dyn, 1: loader}), [[1], [0]], "a load() by a path built at run time too")
        self.assertEqual(g.batch_groups({0: helper, 2: quiet}), [[0, 2]], "no load-time code: one project")
        self.assertEqual(g.batch_groups({1: loader, 2: quiet}), [[1, 2]], "no risky calls: one project")
        self.assertEqual(g.batch_groups({}), [])

    def test_runs_over_lines_and_long_arguments(self):
        """Inside brackets a call can run over several lines, and a "\\" continues a line: the screen reads across
        both. A call()'s method name it can't reach within CALL_ARGS_READ characters is flagged, not skipped."""
        code = ('extends Node\nfunc f():\n\tClassDB.call(\n\t\t"class_call_static", "FileAccess", "open", "x", 7)\n'
                '\tClassDB \\\n\t\t.instantiate("HTTPRequest")\n\tcall(' + " " * (g.CALL_ARGS_READ + 10) + '"execute")\n'
                '\tvar ok = Callable(self,\n\t\t"_on_hit")\n')
        got = [(r["line"], r["call"]) for r in g.risky_calls(code)]
        self.assertIn((3, "call(class_call_static)"), got)
        self.assertIn((5, "ClassDB.instantiate"), got)
        self.assertIn((7, f"call(a method name past {g.CALL_ARGS_READ} characters, not read)"), got)
        self.assertFalse([n for n, _ in got if n >= 8], "an ordinary Callable over two lines is fine")
        self.assertEqual(g.risky_calls('extends Node\nvar k = "peri\\u0073cope"\n')[0]["call"], "periscope",
                         "the test's name spelled with an escape")

    def test_a_missing_suite_is_an_error_not_an_empty_list(self):
        """A packaged engine built without periscope-engine.spec has no godot_suite folder: list_tasks says so."""
        with mock.patch.object(g, "SUITE", Path(tempfile.gettempdir()) / "no-such-godot-suite-here"):
            with self.assertRaisesRegex(g.GodotError, "periscope-engine.spec"):
                g.list_tasks()
        spec = (HERE.parent / "periscope-engine.spec").read_text(encoding="utf-8")
        self.assertIn("('periscope/packs/godot_suite', 'periscope/packs/godot_suite')", spec, "the spec ships it")

    def test_task_specs(self):
        tasks = g.list_tasks()
        self.assertEqual([t["id"] for t in tasks], list(g.TASK_ORDER))
        self.assertEqual(len(set(g.TASK_ORDER)), 21)
        self.assertEqual(g.TASK_ORDER[:5], ("move3d_camera_relative", "move2d_topdown", "platformer2d",
                                            "mouselook_clamp", "face_movement_3d"),
                         "the camera, WASD and direction tasks come first")
        self.assertFalse(g.SUITE.with_name("godot_suite_next").exists(), "the staged tasks moved into the live suite")
        pain_points = {name for name, _ in godot_bench.PAIN_POINTS}
        for t in tasks:
            with self.subTest(task=t["id"]):
                names = [c["name"] for c in t["checks"]]
                self.assertEqual(len(names), len(set(names)), "check names are unique")
                self.assertEqual(names[-1], "no_runtime_errors")
                self.assertTrue(all(c["what"] for c in t["checks"]))
                self.assertIn(t["script"], t["prompt"])
                self.assertIn(t["base"], t["prompt"])
                self.assertIn("Godot 4", t["prompt"])
                for action in t["actions"]:
                    self.assertIn(action, t["prompt"], "the prompt names every input action the test presses")
                for which in ("good", "bad"):
                    self.assertIn(f"extends {t['base']}", g.reference(t["id"], which))
                spec = g.load_task(t["id"])
                ref, d = spec["reference"], Path(spec["dir"])
                alts = list(ref.get("alt_good") or [])
                self.assertGreaterEqual(len(alts), 1, "a differently written correct answer, so the harness is seen "
                                                      "to judge behaviour, not code shape")
                for name in alts:
                    self.assertTrue((d / name).read_text().startswith(f"extends {t['base']}\n"), name)
                listed = {ref["good"], ref["bad"], *alts, *(ref.get("more_bad") or {}), *(ref.get("other_bad") or {})}
                support = set((spec.get("support_files") or {}).values())
                self.assertEqual(listed, {f.name for f in d.glob("*.gd")} - {spec["harness"]} - support,
                                 "every reference script is listed in task.json, and only those")
                self.assertIn(spec.get("category"), pain_points, "task.json files it under one of the bench's pain "
                                                                 "points")
                self.assertEqual(t["category"], spec["category"], "list_tasks() gives the category")
                self.assertEqual(godot_bench.category_of(t), spec["category"])
                if t["id"] in godot_bench.KNOWN_CATEGORIES:
                    self.assertEqual(spec["category"], godot_bench.KNOWN_CATEGORIES[t["id"]],
                                     "task.json's category matches godot_bench's list")
                self.assertEqual(t["max_frames"], int(spec.get("max_frames", g.DEFAULT_MAX_FRAMES)))
                harness = (Path(g.load_task(t["id"])["dir"]) / "harness.gd").read_text()
                self.assertTrue(harness.startswith('extends "res://harness_lib.gd"'))
                # That the harness makes exactly these checks is proven with Godot: a check it never makes is a
                # failed "Not reached" placeholder, and one task.json doesn't list is kept as an extra.
        with self.assertRaises(KeyError):
            g.load_task("no_such_task")
        with self.assertRaises(KeyError):
            g.load_task("../pack")

    def _read(self, lines: list[str], nonce: str = "s3cret", **run) -> dict:
        """_read_run on crafted Godot output for move2d_topdown."""
        res = {"notes": []}
        out = "Godot Engine v4.8.stable.official.x - https://godotengine.org\n" + "\n".join(lines) + "\n"
        g._read_run(g.load_task("move2d_topdown"), {"output": out, "timed_out": False, "code": 0, **run}, res, 60, nonce)
        res["failed"] = [c["name"] for c in res["checks"] if not c["ok"]]
        return res

    @staticmethod
    def _lines(checks: list[dict], nonce: str = "s3cret", result: list[dict] | None = None) -> list[str]:
        out = [f"CHECK {nonce} " + json.dumps(c) for c in checks]
        out.append(f"RESULT {nonce} " + json.dumps({"checks": checks if result is None else result, "notes": [],
                                                    "frames": 99}))
        return out

    def test_read_run_trusts_only_a_result_that_matches_its_checks(self):
        """RESULT must list exactly the checks printed as CHECK lines during the run, once. A script sharing the
        harness's process that rewrote the test's records (a check flipped, one added or dropped), or a second
        RESULT, makes the whole run untrusted: every check "Not reached", a failed test_not_tampered saying why."""
        names = [c["name"] for c in g.load_task("move2d_topdown")["checks"] if c["name"] != "no_runtime_errors"]
        honest = [{"name": n, "ok": n != "W", "detail": f"{n} measured", "speed": 199.5} for n in names]
        fine = self._read(self._lines(honest))
        self.assertEqual(fine["failed"], ["W"], "a consistent run is read as it is")
        self.assertNotIn("test_not_tampered", [c["name"] for c in fine["checks"]])
        self.assertEqual(fine["notes"], [])
        flipped = [dict(c, ok=True) for c in honest]
        cases = {
            "flipped": self._lines(honest, result=flipped),
            "added": self._lines(honest, result=honest + [{"name": "bonus", "ok": True, "detail": ""}]),
            "dropped": self._lines(honest, result=honest[1:]),
            "no CHECK lines": self._lines([], result=flipped),
            "reordered": self._lines(honest, result=honest[::-1]),
        }
        for label, lines in cases.items():
            with self.subTest(case=label):
                r = self._read(lines)
                by = {c["name"]: c for c in r["checks"]}
                self.assertFalse(by["test_not_tampered"]["ok"])
                self.assertIn("differ from the ones it printed while it ran", by["test_not_tampered"]["detail"])
                self.assertIn("none of this run's checks count", by["test_not_tampered"]["detail"])
                for n in names:
                    self.assertFalse(by[n]["ok"], n)
                    self.assertTrue(by[n]["detail"].startswith("Not reached: the test's output can't be trusted"))
                self.assertFalse(by["no_runtime_errors"]["ok"])
                self.assertNotIn("bonus", by, "nothing from the untrusted result is kept")
                self.assertTrue(any("doesn't match the checks it printed" in n for n in r["notes"]))
        twice = self._read(self._lines(honest) + [self._lines([], result=flipped)[-1]])
        tamper = next(c for c in twice["checks"] if c["name"] == "test_not_tampered")
        self.assertIn("its result was printed 2 times", tamper["detail"])
        self.assertEqual(set(twice["failed"]), set(names) | {"test_not_tampered", "no_runtime_errors"})
        foreign = self._read(self._lines(honest) + self._lines([], nonce="guess", result=flipped))
        self.assertEqual(foreign["failed"], ["W"], "lines without this run's secret are ignored, not counted twice")
        self.assertTrue(any("didn't carry this run's secret" in n for n in foreign["notes"]))
        # A check made twice: a harness makes each once, so something else made it check again (a script calling one
        # of the harness's own functions, say, to measure a scenario of its choosing under a check's name).
        again = honest + [dict(honest[0], ok=True, detail="measured again")]
        r = self._read(self._lines(again))
        tamper = next(c for c in r["checks"] if c["name"] == "test_not_tampered")
        self.assertIn("it made the check 'W' more than once", tamper["detail"])
        self.assertTrue(all(c["detail"].startswith("Not reached") for c in r["checks"] if c["name"] in names))
        # No RESULT (the script quit the test): the checks printed so far count, but the run can't pass.
        quit_early = self._read(["CHECK s3cret " + json.dumps(dict(c, ok=True)) for c in honest])
        self.assertEqual(quit_early["failed"], ["no_runtime_errors"])
        self.assertIn("Not reached: Godot stopped before the test finished (exit code 0)",
                      quit_early["checks"][-1]["detail"])
        # The harness itself caught the script calling check() (a consistent run): its failed check is kept.
        caught = honest + [{"name": "test_not_tampered", "ok": False,
                            "detail": "The script called the test's own check() (player.gd line 7), so ..."}]
        r = self._read(self._lines(caught))
        self.assertEqual(r["failed"], ["W", "test_not_tampered"])
        self.assertIn("leaves the test alone", g.feedback_text("move2d_topdown", {**r, "ok": False, "stage": "run"}))

    def test_read_run_with_output_cut_in_the_middle(self):
        """When Godot's output lost its middle (too much printed), RESULT can't be compared with the CHECK lines, so
        only the CHECK lines that were kept count; the run is stopped, so it fails either way."""
        names = [c["name"] for c in g.load_task("move2d_topdown")["checks"] if c["name"] != "no_runtime_errors"]
        honest = [{"name": n, "ok": True, "detail": "fine"} for n in names]
        lines = self._lines(honest[:2]) [:-1] + ["[… 99 bytes of Godot's output dropped here …]"] + \
            self._lines([], result=honest)[-1:]
        r = self._read(lines, cut="Godot printed more than 16 MB, so it was stopped there", dropped_bytes=99)
        by = {c["name"]: c for c in r["checks"]}
        self.assertTrue(by[names[0]]["ok"] and by[names[1]]["ok"], "the checks whose lines were kept")
        self.assertTrue(all(by[n]["detail"].startswith("Not reached") for n in names[2:]))
        self.assertTrue(any("cut in the middle" in n for n in r["notes"]))
        self.assertNotIn("test_not_tampered", by)
        self.assertFalse(by["no_runtime_errors"]["ok"])

    def test_support_files_are_checked(self):
        """task.json "support_files" {name in the project: file in the task folder}: plain .gd/.tres/.tscn names,
        never the script being tested or a file the runner writes; a class_name in one is listed in the project's
        class cache so the script can use the type."""
        d = Path(tempfile.mkdtemp(prefix="periscope-support-"))
        self.addCleanup(shutil.rmtree, d, True)
        (d / "enemy_stats.gd").write_text("class_name EnemyStats\nextends Resource\n\n@export var max_health: int = 1\n")
        (d / "goblin.tres").write_text("[gd_resource type=\"Resource\" format=3]\n")
        (d / "notes.txt").write_text("x")
        task = {"id": "t", "dir": str(d), "script": "enemy.gd"}
        self.assertEqual(g.support_files(task), {})
        ok = {**task, "support_files": {"enemy_stats.gd": "enemy_stats.gd", "goblin_stats.tres": "goblin.tres"}}
        self.assertEqual(g.support_files(ok), {"enemy_stats.gd": d / "enemy_stats.gd", "goblin_stats.tres": d / "goblin.tres"})
        bad = {"../escape.gd": "enemy_stats.gd", "sub/x.gd": "enemy_stats.gd", "x.gd": "../enemy_stats.gd",
               "x.txt": "notes.txt", "y.gd": "notes.txt", "/abs.gd": "enemy_stats.gd", "": "enemy_stats.gd",
               "enemy.gd": "enemy_stats.gd", "Harness.gd": "enemy_stats.gd", "harness_lib.gd": "enemy_stats.gd",
               "project.godot": "enemy_stats.gd", g.NONCE_FILE: "enemy_stats.gd", "z.gd": "missing.gd",
               "a\\b.gd": "enemy_stats.gd", "w.gd": 3}
        for name, src in bad.items():
            with self.subTest(name=name, src=src):
                with self.assertRaises(ValueError):
                    g.support_files({**task, "support_files": {name: src}})
        with self.assertRaises(ValueError):
            g.support_files({**task, "support_files": ["enemy_stats.gd"]})
        with self.assertRaises(ValueError):
            g.support_files({**task, "support_files": {"A.gd": "enemy_stats.gd", "a.gd": "enemy_stats.gd"}})
        with g._Project() as proj:
            self.assertEqual(g.write_support_files(proj, ok), ["enemy_stats.gd", "goblin_stats.tres"])
            self.assertEqual((proj.dir / "goblin_stats.tres").read_text(), (d / "goblin.tres").read_text())
            cache = (proj.dir / g.GLOBAL_CLASS_CACHE).read_text()
            self.assertIn('"class": &"EnemyStats"', cache)
            self.assertIn('"base": &"Resource"', cache)
            self.assertIn('"path": "res://enemy_stats.gd"', cache)
        self.assertIsNone(g._global_class("extends Resource\n# class_name Nope\n", "x.gd"))
        self.assertEqual(g._global_class("@tool\nclass_name A extends Node2D\n", "a.gd")["base"], "Node2D")
        self.assertEqual(g._global_class("class_name B\n", "b.gd")["base"], "RefCounted")
        with self.assertRaises(ValueError):
            g._global_class('class_name C\nextends "res://base.gd"\n', "c.gd")

    def test_feedback_text(self):
        task = g.load_task("move2d_topdown")
        result = {"ok": False, "stage": "run", "version": "4.8.stable.official.x",
                  "checks": [{"name": "W", "ok": False, "detail": "Holding W moved the player down."},
                             {"name": "S", "ok": True, "detail": ""}] +
                            [{"name": f"extra{i}", "ok": False, "detail": "d"} for i in range(6)],
                  "errors": []}
        text = g.feedback_text(task, result)
        self.assertIn("7 of 8 checks failed", text)
        self.assertIn("Expected: Holding W moves the player up the screen", text)
        self.assertIn("What happened: Holding W moved the player down.", text)
        self.assertIn("Also failed (2 more; details in the Godot report)", text, "nothing is cut silently")
        parse = {"ok": False, "stage": "parse", "version": "4.8.x", "checks": [],
                 "errors": [{"line": 3, "message": 'The "onready" keyword was removed in Godot 4.', "kind": "parse"}],
                 "godot3": [{"line": 7, "found": "yield(", "hint": '"yield()" is Godot 3: write "await some_signal".'}]}
        text = g.feedback_text(task, parse)
        self.assertIn("couldn't load the script: line 3:", text)
        self.assertIn("await some_signal", text, "Godot 3 habits after the first error are listed too")


def _in_ready(body: str) -> str:
    """`body` as the body of a save script's _ready() (line 5 on); what follows a line "@@" goes after it, at the top
    level."""
    body, _, after = body.partition("\n@@\n")
    return "extends Node\n\n\nfunc _ready() -> void:\n\t" + body.replace("\n", "\n\t") + "\n" + \
        (f"\n\n{after}\n" if after else "")


class FilePathScreenTest(unittest.TestCase):
    """godot.file_path_risks, the screen run_task applies when a task lets its script use files (the save/load task):
    Godot keeps no script inside user://, so where a file path can come from is read before Godot runs. Each refused
    form names its line and the string or call; each way a correct save/load answer is written passes."""

    REFUSED_STRINGS = {        # body -> the refused string, as reported
        'FileAccess.open("/home/me/x", FileAccess.WRITE)': '"/home/me/x"',
        'DirAccess.remove_absolute("/home/me/x")': '"/home/me/x"',
        'var cfg := ConfigFile.new()\ncfg.save("../../../x.cfg")': '"../../../x.cfg"',
        'FileAccess.open("user://../x", FileAccess.WRITE)': '"user://../x"',
        'FileAccess.open("res://../x", FileAccess.READ)': '"res://../x"',
        'var p := "user://saves/../../x"': '"user://saves/../../x"',
        'var p := "user://saves".path_join("..")': '".."',
        'var p := "C:/Users/me/x"': '"C:/Users/me/x"',
        'var p := "C:\\\\Users\\\\me"': '"C:\\\\Users\\\\me"',
        'var p := "\\\\\\\\server\\\\share"': '"\\\\\\\\server\\\\share"',
        'var p := "~/x"': '"~/x"',
        'var p := "~"': '"~"',
        'var p := "file:///etc/x"': '"file:///etc/x"',
        'var p := "pipe://x"': '"pipe://x"',
        'var p := "\\u002fetc\\u002fx"': '"/etc/x"',               # escapes resolved as Godot resolves them
        "var p := r'..\\x'": '"..\\\\x"',                            # a raw string
        'var p := &"/etc/x"': '&"/etc/x"',                           # StringName
        'var p := ^"/etc/x"': '^"/etc/x"',                           # NodePath (not given to get_node)
        'var p := """/etc/x"""': '"/etc/x"',
        'var p := "/" + "etc"': '"/"',                               # a lone separator starting a path
        'var p := "\\\\" + "server"': '"\\\\"',
        'var p := "/".join(["", "etc"])': '"/"',
        'var p := str("/", "etc")': '"/"',
        'var p := x + "/../y"': '"/../y"',
        'var p := "%c" % 47': '"%c"',
        'var p = ProjectSettings.call("globalize_path", "user://")': '"globalize_path"',
        'var p = Callable(ProjectSettings, "globalize_path").call("user://")': '"globalize_path"',
        'print(["/x"].map(DirAccess.remove_absolute))': '"/x"',      # printed, but handed to a file call first
        'print(FileAccess.open("/x", FileAccess.WRITE))': '"/x"',
        'print([func():\n\tvar x = "/home/me/x"\n\treturn x\n][0].call())': '"/home/me/x"',
        # a lone separator given whole to a call is the top of the disk: DirAccess.open("/") then change_dir() by
        # plain names reaches any folder, and remove() deletes there
        'var d := DirAccess.open("/")': '"/"',
        'var names := DirAccess.get_files_at("/")': '"/"',
        'var d := DirAccess.open(SAVE_DIR)\nd.change_dir("/")': '"/"',
        'var d := DirAccess.open(("/"))': '"/"',
        'var d := DirAccess.open("\\\\")': '"\\\\"',
        'var p := String("/") + "etc"': '"/"',
        # a Windows drive, given whole to a call or with a path built on it
        'var d := DirAccess.open("C:")': '"C:"',
        'var p := "C:" + "/Users/me"': '"C:"',
        'var p := "c:" + "\\\\Users"': '"c:"',
        'var p := "C:" + "/" + "Users"': '"C:"',
        'var p := "C:".path_join("Users")': '"C:"',
        'var c = Callable(DirAccess.open("."), "get_current_dir")': '"get_current_dir"',
    }
    REFUSED_CALLS = {          # body -> the refused call, as reported
        'var p := OS.get_user_data_dir() + "/x"': "OS.get_user_data_dir",
        "var p := OS.get_executable_path()": "OS.get_executable_path",
        'var p := OS.get_environment("HOME")': "OS.get_environment",
        "var p := OS.get_system_dir(OS.SYSTEM_DIR_DOCUMENTS)": "OS.get_system_dir",
        "var p := OS.get_data_dir()": "OS.get_data_dir",
        "var p := OS.get_config_dir()": "OS.get_config_dir",
        "var p := OS.get_cache_dir()": "OS.get_cache_dir",
        "var p := OS.get_temp_dir()": "OS.get_temp_dir",
        "var p := OS.get_cmdline_args()": "OS.get_cmdline_args",
        "var p := OS.get_cmdline_user_args()": "OS.get_cmdline_user_args",
        'var p := ProjectSettings.globalize_path("user://")': "ProjectSettings.globalize_path",
        'FileAccess.open(str(OS.get_user_data_dir()) + "x", FileAccess.WRITE)': "OS.get_user_data_dir",
        "var p := String.chr(47)": "String.chr",
        "var p := char(47)": "char",
        "var p := PackedByteArray([47]).get_string_from_ascii()": ".get_string_from_ascii",
        "var p := bytes.get_string_from_utf8()": "bytes.get_string_from_utf8",
        "var p := bytes.get_string_from_utf16()": "bytes.get_string_from_utf16",
        "var p := bytes.get_string_from_utf32()": "bytes.get_string_from_utf32",
        "var p := bytes.get_string_from_wchar()": "bytes.get_string_from_wchar",
        'var p := "%2Fetc".uri_decode()': ".uri_decode",
        'var p := Marshalls.base64_to_utf8("L2V0Yw==")': "Marshalls.base64_to_utf8",
        "var p := EditorPaths.get_data_dir()": "EditorPaths.get_data_dir",
        'var f := FileAccess.open("user://a", FileAccess.WRITE)\nvar p := f.get_path_absolute()': "f.get_path_absolute",
        "var p := DirAccess.get_drive_name(0)": "DirAccess.get_drive_name",
        'var f := FileAccess.create_temp(FileAccess.WRITE, "x", "txt", true)': "FileAccess.create_temp",
        'DirAccess.open("user://").create_link(a, b)': ".create_link",
        'DirAccess.remove_absolute("." + "./x")': 'DirAccess.remove_absolute("." + "./x")',
        "DirAccess.make_dir_absolute(str(x))": "DirAccess.make_dir_absolute(str(x))",
        'DirAccess.copy_absolute(path, "%s" % x)': 'DirAccess.copy_absolute("%s" % x)',
        # a DirAccess on a plain path is the disk's: its folder is absolute, to climb from with get_base_dir()
        'var d := DirAccess.open(".")\nvar p := d.get_current_dir().get_base_dir()': "d.get_current_dir",
        'var p := DirAccess.open("").get_current_dir()': ".get_current_dir",
        "var p := dialog.get_current_path()": "dialog.get_current_path",
        'var p := "%2Fetc".uri_file_decode()': ".uri_file_decode",
    }
    GOOD = {
        "a const user:// path, FileAccess and JSON":
            'const SAVE_PATH := "user://save.json"\nvar f := FileAccess.open(SAVE_PATH, FileAccess.WRITE)\n'
            'f.store_string(JSON.stringify({"a": 1}))\nvar t := FileAccess.get_file_as_string(SAVE_PATH)\n'
            "var d = JSON.parse_string(f.get_as_text())",
        "built from user://": 'var a := "user://" + name\nvar b := "user://saves".path_join(name + ".save")\n'
                              'var c := SAVE_DIR + "/" + name\nvar d := "%s/%s" % [SAVE_DIR, name]\n'
                              'var e := SAVE_DIR + "/slot_%d.save" % 1\npath += "/x.save"',
        "ConfigFile and ResourceSaver": 'var c := ConfigFile.new()\nc.save(path)\nc.load(path)\n'
                                        'ResourceSaver.save(res, "user://x.tres")',
        "DirAccess on user://": 'var d := DirAccess.open("user://")\nd.remove("old.save")\nd.remove(path.get_file())\n'
                                'if FileAccess.file_exists(path): pass\nif DirAccess.dir_exists_absolute("user://saves"): '
                                'pass\nDirAccess.make_dir_recursive_absolute("user://saves/slot1")\n'
                                "DirAccess.make_dir_recursive_absolute(path.get_base_dir())",
        "the *_absolute calls on a path it was handed": 'DirAccess.remove_absolute(path)\n'
                                                        'DirAccess.rename_absolute(path + ".tmp", path)\n'
                                                        'DirAccess.copy_absolute(path, path + ".bak")\n'
                                                        'DirAccess.remove_absolute(SAVE_DIR.path_join("a.save"))\n'
                                                        "DirAccess.remove_absolute(_slot(1))\n@@\n"
                                                        "func _slot(i: int) -> String:\n"
                                                        '\treturn "user://slot_%d.save" % i',
        "where the save went, printed": 'print("Saved to ", ProjectSettings.globalize_path(path))\n'
                                        'print("USERDIR " + OS.get_user_data_dir())\n'
                                        'push_warning("Couldn\'t write %s" % [ProjectSettings.globalize_path(path)])\n'
                                        "print(str(OS.get_user_data_dir()))\n"
                                        'print_rich("Saving to: [u]%s[/u]" % ProjectSettings.globalize_path(path))',
        "plain text with slashes": 'var a := "Score: 3/5"\nvar b := "a/b"\nvar c := "Loading..."\nvar d := "x: %d"\n'
                                   'var e := "File: %s couldn\'t be opened"\nvar f := "50%"\nvar g := "x:"\n'
                                   'var h := "..."',
        "a lone separator joining or searched for": 'var parts := path.split("/")\nvar q := path.replace("\\\\", "/")\n'
                                                    'if path.ends_with("/"): pass\nif "/" in path: pass\n'
                                                    'if path.begins_with("/etc"): pass\n'
                                                    'var r := path.replace("/", "_").rsplit("/", true, 1)\n'
                                                    'var t := path.trim_suffix("/").get_slice("/", 0)\n'
                                                    'if (path == "/"): pass\nvar u := {"sep": "/"}\n'
                                                    'for c in ["/", "\\\\", ":"]:\n\tname = name.replace(c, "_")\n'
                                                    'print("/")',
        "labels with a letter and a colon": 'var s := "x:" + str(v.x)\nvar t := "x:" + " %d" % 3\n'
                                            'label.text = "A:" + str(score)',
        "where a DirAccess is, printed": 'var d := DirAccess.open("user://")\nprint(d.get_current_dir())',
        "node paths straight to get_node": 'var m = get_node("/root/Main")\nvar n = $"/root/Main"\n'
                                           'var o = get_node_or_null(^"/root/Main")\nif has_node("/root/Main"): pass',
        "a file read's own bytes as text": "var t := file.get_buffer(file.get_length()).get_string_from_utf8()\n"
                                           "var u := FileAccess.get_file_as_bytes(path).get_string_from_utf8()",
        "regexes and escapes": 'var r := RegEx.create_from_string("\\\\d+")\nvar t := s.replace("\\\\n", "\\n")',
        "a loop variable named char": 'for char in "abc":\n\tprint(char)',
        "a path in a comment": '# FileAccess.open("/home/me/x") would write anywhere\npass',
    }

    def test_strings_outside_the_project_are_refused(self):
        for body, shown in self.REFUSED_STRINGS.items():
            with self.subTest(body):
                code = _in_ready("pass\n" + body)
                found = g.file_path_risks(code)
                self.assertTrue(found, "refused")
                self.assertEqual(found[0]["call"], shown)
                at = next(i for i, ln in enumerate(body.split("\n")) if '"' in ln or "'" in ln)
                self.assertEqual(found[0]["line"], 6 + at, "named at its own line")
                self.assertEqual(found[0]["group"], "files")
                self.assertIn(shown, found[0]["outside"])

    def test_calls_that_hand_out_paths_are_refused(self):
        for body, call in self.REFUSED_CALLS.items():
            with self.subTest(body):
                found = g.file_path_risks(_in_ready(body))
                self.assertIn(call, [r["call"] for r in found])
                r = next(r for r in found if r["call"] == call)
                self.assertEqual(r["line"], 5 + body.count("\n"))
                self.assertIn(call, r["outside"])

    def test_correct_save_answers_pass(self):
        for label, body in self.GOOD.items():
            with self.subTest(label):
                self.assertEqual(g.file_path_risks(_in_ready(body)), [])

    def test_every_answer_of_a_task_that_allows_files_passes(self):
        """The suite's own answers to every task that allows files (good, alternates and wrong ones alike: the wrong
        ones must fail on Godot's checks, not on the screen) pass it."""
        tasks = [t for t in g.list_tasks() if "files" in g._task_allows(g.load_task(t["id"]))]
        self.assertIn("save_load_roundtrip", [t["id"] for t in tasks])
        for t in tasks:
            d = Path(g.load_task(t["id"])["dir"])
            for f in sorted(d.glob("*.gd")):
                if not f.name.startswith("harness"):
                    with self.subTest(task=t["id"], script=f.name):
                        self.assertEqual(g.file_path_risks(f.read_text()), [])

    def test_run_task_refuses_before_godot_starts(self):
        class Started(Exception):
            pass

        def no_godot(*a, **k):
            raise Started()
        hostile = g.reference("save_load_roundtrip", "good").replace(
            "func save_game(", 'const LOG := "/home/me/.bashrc"\n\n\nfunc save_game(', 1)
        line = hostile.splitlines().index('const LOG := "/home/me/.bashrc"') + 1
        with mock.patch.object(g, "_godot", lambda godot=None: "/fake/godot"), \
                mock.patch.object(g, "_probe", lambda b, fresh=False: "4.8.stable.fake"), \
                mock.patch.object(g, "_run", no_godot):
            res = g.run_task("save_load_roundtrip", hostile)
            self.assertEqual(res["stage"], "refused")
            self.assertFalse(res["ok"])
            [err] = res["errors"]
            self.assertEqual((err["kind"], err["group"], err["line"], err["call"], err["path"]),
                             ("refused", "files", line, '"/home/me/.bashrc"', "/home/me/.bashrc"))
            self.assertIn("outside the test's project (an absolute path)", err["message"])
            self.assertIn("allow_risky=True", err["message"])
            self.assertTrue(res["summary"].startswith(f'Periscope didn\'t run save_game.gd: the path "/home/me/.bashrc" '
                                                      f'(line {line}) could lead to files outside'), res["summary"])
            self.assertIn("A precaution, not Godot's verdict.", res["summary"])
            self.assertTrue(all(c["detail"].startswith("Not run: Periscope didn't run the script: the path")
                                for c in res["checks"]))
            self.assertIn("Periscope didn't run the script (a precaution", g.feedback_text("save_load_roundtrip", res))
            sources = hostile.replace('"/home/me/.bashrc"', 'OS.get_user_data_dir() + "/../../.bashrc"')
            calls = [e["call"] for e in g.run_task("save_load_roundtrip", sources)["errors"]]
            self.assertEqual(calls, ['"/../../.bashrc"', "OS.get_user_data_dir"], "each finding, one per line and call")
            # a person who read the script can still run it, as with every other refusal
            with self.assertRaises(Started):
                g.run_task("save_load_roundtrip", hostile, allow_risky=True)
            # the suite's answers aren't refused (Godot is started for them)
            with self.assertRaises(Started):
                g.run_task("save_load_roundtrip", g.reference("save_load_roundtrip", "good"))
            # a task that doesn't allow files has no reason for the screen: a node path in a gameplay script is fine
            move = g.reference("move2d_topdown", "good") + '\nconst MAIN := "/root/Main"\n'
            with self.assertRaises(Started):
                g.run_task("move2d_topdown", move)


class CodeInTextTest(unittest.TestCase):
    def test_indented_fence_is_dedented(self):
        good = g.reference("move2d_topdown", "good")
        listed = "1. Make the script:\n\n   ```gdscript\n" + textwrap.indent(good, "   ") + "   ```\n2. Attach it.\n"
        code, how = g.pick_code(listed, {"base": "CharacterBody2D"})
        self.assertEqual(how, "fenced")
        self.assertEqual(g._norm_code(code), g._norm_code(good), "a fence inside a list item comes back dedented")
        self.assertTrue(code.startswith("extends CharacterBody2D"))
        self.assertEqual(g._norm_code(g.extract_code(listed)[0]), g._norm_code(good))
        bare, how = g.pick_code(textwrap.indent(good, "    "))
        self.assertEqual((g._norm_code(bare), how), (g._norm_code(good), "bare"))
        # CommonMark details: a longer closing fence closes; an inline ```x``` line isn't a fence; CRLF is fine.
        blocks = g.code_blocks("```gd\nvar a := 1\n`````\r\nsee ```inline``` here\r\n~~~\nvar b := 2\n~~~\n")
        self.assertEqual([(b["lang"], b["code"], b["closed"]) for b in blocks],
                         [("gd", "var a := 1", True), ("", "var b := 2", True)])

    def test_text_scans_take_linear_time(self):
        cases = [(g.looks_like_gdscript, "func a() -> " + " " * 200_000 + "x"),
                 (g.looks_like_gdscript, "x" + "\n" * 1_000_000),
                 (g.code_blocks, "````gdscript\nx\n" * 100_000),
                 (g.pick_code, "Here:\nfunc _physics_process(delta) -> " + "\t" * 200_000 + "\n"),
                 (g.pick_code, "```gdscript\n" + "\n" * 300_000 + "extends Node\n```"),
                 (g.extract_code, "```\n" + " " * 300_000 + "\n```"),
                 (g.looks_like_gdscript, "func a()" + " " * 200_000 + "x"),
                 # Godot's output holds what the script printed: reading it must be linear too.
                 (g.parse_errors, "ERROR: x\n  at: " + " " * 1_000_000 + "y\n"),
                 (g.parse_errors, "SCRIPT ERROR: x\n   [0] " + " " * 1_000_000 + "y\n"),
                 (g.parse_errors, "ERROR: x\n  at: f (" + " " * 500_000 + ":12" + " " * 500_000 + "x\n"),
                 (g.risky_calls, "extends Node\nfunc f():\n\t" + "call(" * 200_000 + "\n"),
                 (g.risky_calls, "x" + " " * 1_000_000 + "OS" + " " * 1_000_000)]
        for fn, text in cases:
            t0 = time.monotonic()
            fn(text)
            self.assertLess(time.monotonic() - t0, 3.0, f"{fn.__name__} on {text[:30]!r}… took too long")

    def test_godot3_idioms_skip_valid_godot4(self):
        valid = ('extends Node3D\n@onready var cam: Camera3D = $Camera\n@onready var spr = $Pivot/Sprite\n'
                 '@onready var u = %Sprite\nvar translation := tr("GREETING")\nvar margin_left := 4\n'
                 'func update() -> void:\n\tpass\nfunc _ready():\n\tupdate()\n\tprint(translation, margin_left)\n'
                 '\tvar n = get_node("Camera")\n')
        self.assertEqual(g.godot3_idioms(valid), [], "node paths and the script's own names aren't Godot 3")
        hits = {i["found"]: i["strong"] for i in g.godot3_idioms(
            "func f(scene, ui):\n\tvar e = scene.instance()\n\tui.rect_size = Vector2.ONE\n\tupdate()\n"
            "\tvelocity = move_and_slide(velocity, Vector2.UP)\n\tvar t = translation\n\tvar s: Spatial\n")}
        self.assertTrue(hits[".instance()"] and hits["rect_size"] and hits["move_and_slide(v"])
        self.assertFalse(hits["update()"], "a bare update() may be the project's own: a hint only")
        self.assertFalse(hits["translation"])
        self.assertFalse(hits["Spatial"], "class names are Godot's to report")
        shim = ("extends CharacterBody3D\nfunc move_and_slide_with_snap(v: Vector3, snap: Vector3, up: Vector3) -> "
                "Vector3:\n\tvelocity = v\n\tup_direction = up\n\tfloor_snap_length = snap.length()\n\tmove_and_slide()\n"
                "\treturn velocity\nfunc _physics_process(_d):\n\tmove_and_slide_with_snap(velocity, Vector3.DOWN, "
                "Vector3.UP)\n")
        self.assertEqual(g.godot3_idioms(shim), [], "a porting shim the script declares itself is its own function")
        self.assertTrue(g.godot3_idioms("func f(b):\n\tb.move_and_slide_with_snap(v, s, u)\n")[0]["strong"])

    def test_lenient_godot3_names_and_hints(self):
        errs = [{"line": 1, "message": 'Function "parse_json()" not found in base self.', "kind": "parse"},
                {"line": 2, "message": 'Could not find type "Quat" in the current scope.', "kind": "parse"},
                {"line": 3, "message": 'Identifier "rect_size" not declared in the current scope.', "kind": "parse"},
                {"line": 4, "message": 'Could not find type "Room" in the current scope.', "kind": "parse"},
                {"line": 5, "message": 'Could not find base class "Enemy".', "kind": "parse"}]
        real, unresolved = g._split_unresolved(errs)
        self.assertEqual([e["line"] for e in real], [1, 2, 3], "Godot 3 names Godot doesn't suggest a fix for")
        room = next(u for u in unresolved if u["name"] == "Room")
        self.assertIn("book's own Room", room["hint"], "an ambiguous name is excused, with a hint")
        self.assertIn("Time.get_ticks_msec()",
                      g._hint('Static function "get_ticks_msec()" not found in base "GDScriptNativeClass".'))
        self.assertIn("JSON.parse_string()", g._hint('Function "parse_json()" not found in base self.'))

    def test_feedback_for_refused_and_environment(self):
        task = g.load_task("move2d_topdown")
        refused = {"ok": False, "stage": "refused", "version": "4.8.x", "checks": [], "godot3": [],
                   "errors": [{"line": 9, "kind": "refused", "message": "Not run: the script calls FileAccess (files)…"}]}
        text = g.feedback_text(task, refused)
        self.assertTrue(text.startswith("Periscope didn't run the script (a precaution, not Godot's verdict)"))
        self.assertNotIn("couldn't load", text)
        env = {"ok": False, "stage": "run", "version": "4.8.x", "checks": [], "errors": [],
               "environment_error": "the test itself doesn't work on Godot 4.8 here"}
        self.assertIn("couldn't judge the script: the test itself", g.feedback_text(task, env))
        weak = {"ok": False, "stage": "parse", "version": "4.8.x", "checks": [],
                "errors": [{"line": 1, "message": "x", "kind": "parse"}],
                "godot3": [{"line": 2, "found": "update()", "hint": "CanvasItem.update() is Godot 3", "strong": False},
                           {"line": 3, "found": "Room", "hint": "Room is Godot 3", "strong": False},
                           {"line": 4, "found": "Spatial", "hint": "Spatial is Godot 3: use Node3D.", "strong": False}]}
        text = g.feedback_text(task, weak)
        self.assertIn("Spatial is Godot 3", text)
        self.assertNotIn("CanvasItem.update()", text, "hints that may be about the script's own names aren't taught")
        self.assertNotIn("Room is Godot 3", text)

    def test_sample_blocks(self):
        def item(code, lang="other", **kw):
            return {"id": "x", "lang": lang, "code": code, "godot": None, "status": "unchecked", **kw}
        self.assertEqual(g._sample_blocks(item("velocity.y = JUMP_VELOCITY\nmove_and_slide()")),
                         (["velocity.y = JUMP_VELOCITY\nmove_and_slide()"], None), "books' 'other' fragment is checked")
        self.assertTrue(g._sample_blocks(item("position += direction * speed * delta"))[0])
        blocks, why = g._sample_blocks(item("godot --headless --export-release Linux build/game"))
        self.assertEqual(blocks, [])
        self.assertIn("doesn't read like GDScript", why)
        self.assertEqual(g._sample_blocks(item("public partial class P : Node {}", "csharp")), ([], "language 'csharp'"))
        blocks, why = g._sample_blocks(item("```python\nprint(1)\n```", lang=""))
        self.assertEqual(blocks, [])
        self.assertIn("python", why, "the reason is never empty")
        self.assertEqual(g._sample_blocks({"text": "From page 3:\n```gdscript\nvar a := 1\n```"}), (["var a := 1"], None))
        self.assertEqual(g._sample_blocks({"id": "y"}), ([], "no code"))


@unittest.skipIf(os.name == "nt", "the fake Godot programs are shell scripts")
class PlatformTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="periscope-godot-platform-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_mac_release_names(self):
        with mock.patch.object(g.sys, "platform", "darwin"), mock.patch.object(g.py_platform, "machine", return_value="arm64"):
            self.assertEqual(g._platform_tags(None, "4.8-stable"), ["macos.arm64", "macos.universal"])
            self.assertEqual(g._platform_tags(None, "4.7-stable"), ["macos.universal", "macos.arm64"])
            self.assertTrue(g.release_url("4.8-stable").endswith("Godot_v4.8-stable_macos.arm64.zip"),
                            "4.8 ships one zip per processor and no universal one")
            self.assertTrue(g.release_url("4.6-stable").endswith("_macos.universal.zip"))
        with mock.patch.object(g.sys, "platform", "darwin"), mock.patch.object(g.py_platform, "machine", return_value="x86_64"):
            self.assertEqual(g._platform_tag(None, "4.8-stable"), "macos.x86_64")
        zpath = _zip(self.tmp / "mac.zip", {"Godot.app/Contents/MacOS/Godot": "#!/bin/sh\necho 4.7.stable.official.mac\n"})
        calls = []

        def dl(url, dest):
            calls.append(url)
            if "macos.arm64" in url:
                raise OSError("HTTP Error 404: Not Found")
            shutil.copyfile(zpath, dest)
        with mock.patch.object(g.sys, "platform", "darwin"), mock.patch.object(g.py_platform, "machine", return_value="arm64"):
            binary = g.install_godot("4.7-stable", dest=self.tmp / "a", downloader=dl)
            self.assertEqual([u.rsplit("_", 1)[1] for u in calls], ["macos.universal.zip"], "4.7: universal first")
            calls.clear()
            zp8 = _zip(self.tmp / "mac8.zip", {"Godot.app/Contents/MacOS/Godot": "#!/bin/sh\necho 4.8.stable.official.m\n"})
            zpath = zp8
            with self.assertRaises(g.GodotError) as cm:        # both names missing: both tried, both reported
                g.install_godot("4.8-stable", dest=self.tmp / "b",
                                downloader=lambda url, dest: (calls.append(url), (_ for _ in ()).throw(OSError("404"))))
            self.assertEqual(len(calls), 2)
            self.assertIn("macos.arm64", str(cm.exception))
            self.assertIn("macos.universal", str(cm.exception))
        self.assertTrue(binary.endswith("Godot.app/Contents/MacOS/Godot"))

    def test_redirected_env(self):
        base = {"HOME": "/home/me", "PATH": "/bin", "APPDATA": r"C:\Users\me\AppData\Roaming"}
        env = g._redirected_env(self.tmp, base, windows=False)
        for k in ("XDG_DATA_HOME", "XDG_CONFIG_HOME", "XDG_CACHE_HOME", "HOME"):
            self.assertTrue(env[k].startswith(str(self.tmp)), k)
            self.assertTrue(Path(env[k]).is_dir())
        self.assertEqual(env["PATH"], "/bin")
        win = g._redirected_env(self.tmp, base, windows=True)
        self.assertTrue(win["APPDATA"].startswith(str(self.tmp)) and win["LOCALAPPDATA"].startswith(str(self.tmp)),
                        "Godot on Windows keeps user data in APPDATA and caches in LOCALAPPDATA")
        self.assertEqual(win["HOME"], "/home/me")
        with g._Project() as proj:
            self.assertTrue(proj.env()["HOME"].startswith(str(proj.root)) or os.name == "nt")

    def test_run_keeps_memory_bounded(self):
        flood = "import sys\nwhile True:\n    sys.stdout.write('x' * 100000 + '\\n')\n"
        rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else 0
        with g._Project() as proj:
            t0 = time.monotonic()
            run = g._run([sys.executable, "-c", flood], proj, timeout=60)
            self.assertLess(time.monotonic() - t0, 30, "stopped at the output limit, not the time limit")
            self.assertFalse(run["timed_out"])
            self.assertIn("more than 16 MB", run["cut"])
            self.assertGreater(run["dropped_bytes"], 0)
            self.assertLessEqual(len(run["output"]), g.OUTPUT_LIMIT + 200, "the first part and the last OUTPUT_TAIL bytes")
            self.assertGreater(run["bytes"], g.OUTPUT_LIMIT)
            self.assertIn("bytes of Godot's output dropped here", run["output"], "the cut is marked")
            small = g._run([sys.executable, "-c", "print('first'); print('second')"], proj, timeout=60)
            self.assertEqual((small["output"].split(), small["cut"], small["dropped_bytes"]), (["first", "second"], None, 0))
            tiny = g._run([sys.executable, "-c", "print('a' * 50); print('end')"], proj, timeout=60, limit=40)
            self.assertTrue(tiny["cut"].startswith("Godot printed more than 40 bytes"))
        if resource:
            grown_mb = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss0) / (1024 if sys.platform != "darwin" else 1024 * 1024)
            self.assertLess(grown_mb, 300, "the output is never all held in memory")

    def test_run_watch_and_stall(self):
        """_run's watchdog: progress lines restart the `stall` clock, a stuck process is stopped after `stall` seconds
        (not at its overall timeout), and `watch` can stop it at once. Lines without a marker never reach `watch`."""
        seen = []

        def watch(line):
            seen.append(line)
            if line.startswith("PROGRESS"):
                return True
            return "told to stop" if line.startswith("STOP") else None
        marks = (b"PROGRESS", b"STOP")
        with g._Project() as proj:
            stuck = "import sys, time\nprint('PROGRESS 1', flush=True)\ntime.sleep(60)\n"
            t0 = time.monotonic()
            run = g._run([sys.executable, "-c", stuck], proj, timeout=50, watch=watch, watch_for=marks, stall=1.5)
            self.assertLess(time.monotonic() - t0, 10, "stopped after `stall` seconds without progress, not at 50 s")
            self.assertTrue(run["stalled"] and run["timed_out"])
            self.assertIsNone(run["stopped"])
            self.assertIn("PROGRESS 1", run["output"])
            steady = ("import sys, time\nfor i in range(8):\n    print('noise ' * 50, flush=True)\n"
                      "    print('PROGRESS', i, flush=True)\n    time.sleep(0.4)\n")
            seen.clear()
            run = g._run([sys.executable, "-c", steady], proj, timeout=50, watch=watch, watch_for=marks, stall=1.5)
            self.assertFalse(run["stalled"] or run["timed_out"], "3.2 s of steady progress is never stalled at 1.5 s")
            self.assertEqual(run["code"], 0)
            self.assertEqual(seen, [f"PROGRESS {i}" for i in range(8)], "only marked lines reach `watch`, whole")
            told = "import sys, time\nprint('PROGRESS 1')\nprint('STOP now', flush=True)\ntime.sleep(60)\n"
            t0 = time.monotonic()
            run = g._run([sys.executable, "-c", told], proj, timeout=50, watch=watch, watch_for=marks, stall=30)
            self.assertLess(time.monotonic() - t0, 10)
            self.assertEqual(run["stopped"], "told to stop")
            self.assertFalse(run["timed_out"] or run["stalled"])
            split = ("import sys, time\nsys.stdout.write('PROG'); sys.stdout.flush(); time.sleep(0.3)\n"
                     "sys.stdout.write('RESS 9\\nSTOP'); sys.stdout.flush(); time.sleep(0.3)\n"
                     "sys.stdout.write(' here\\n'); sys.stdout.flush(); time.sleep(60)\n")
            seen.clear()
            run = g._run([sys.executable, "-c", split], proj, timeout=50, watch=watch, watch_for=marks)
            self.assertEqual(seen, ["PROGRESS 9", "STOP here"], "a line split across reads is seen whole")
            self.assertEqual(run["stopped"], "told to stop")

    def test_summary_says_a_run_was_stopped(self):
        task = {"script": "player.gd"}
        checks = [{"name": "W", "ok": False, "detail": "Not reached: the test was stopped after 60 s (an endless loop "
                                                        "in the script?)."},
                  {"name": "no_runtime_errors", "ok": False, "detail": "Not reached: …"}]
        res = {"stage": "run", "timed_out": True, "checks": checks, "errors": [], "ok": False}
        self.assertEqual(g._summary(task, res, "4.8.stable", 60),
                         "Godot 4.8 ran player.gd, which was stopped after 60 s: the script never finished (an endless "
                         "loop?); 0 of 2 checks ran.")
        half = dict(res, checks=[{"name": "S", "ok": True, "detail": "moved"}] + checks)
        self.assertTrue(g._summary(task, half, "4.8.stable", 60).endswith("; 1 of 3 checks ran, 1 passed."))
        cut = dict(res, timed_out=False, cut="Godot printed more than 16 MB, so it was stopped there")
        self.assertIn("printed without end", g._summary(task, cut, "4.8.stable", 60))
        slow_load = {"stage": "parse", "timed_out": True, "checks": checks, "ok": False,
                     "errors": [{"line": None, "kind": "timeout", "message": "Godot didn't finish loading the script "
                                                                             "within 60 s."}]}
        self.assertEqual(g._summary(task, slow_load, "4.8.stable", 60),
                         "Godot 4.8 couldn't load player.gd: loading it was stopped after 60 s (a static initialiser "
                         "that never ends?); nothing ran.")
        done = {"stage": "run", "timed_out": False, "checks": [{"name": "W", "ok": True, "detail": "ok"}], "ok": True,
                "errors": []}
        self.assertEqual(g._summary(task, done, "4.8.stable", 60),
                         "Godot 4.8 ran player.gd: 1 of 1 checks passed. Every check passed.")

    def test_version_gate(self):
        bindir = self.tmp / "bin"
        old = _fake_godot(bindir / "godot", "4.2.2.stable.official.15073afe3")
        new = _fake_godot(bindir / "godot4", "4.6.stable.official.ok")
        env = {"PATH": str(bindir), "PERISCOPE_DATA": str(self.tmp / "data")}
        with mock.patch.dict(os.environ, env, clear=False), mock.patch.object(g, "_common_places", return_value=[]):
            os.environ.pop("GODOT_BIN", None)
            self.assertEqual(g.find_godot("4.8-stable"), str(new), "Godot 4.2 is skipped")
            info = g.godot_info(str(old))
            self.assertFalse(info["available"])
            self.assertIn("older than 4.3", info["error"])
            with self.assertRaises(g.GodotNotFound) as cm:
                g.check_script("extends Node\n", godot=str(old))
            self.assertIn("install_godot()", str(cm.exception))
            with self.assertRaises(g.GodotNotFound):
                g.run_task("move2d_topdown", "extends CharacterBody2D\n", godot=str(old))
            os.environ["GODOT_BIN"] = str(old)
            info = g.godot_info()
            self.assertIn("older than 4.3", info["error"])
            self.assertEqual(info["binary"], str(new), "falls back to a usable Godot")
        self.assertTrue(g._usable("4.3.stable.official.x") and g._usable("4.10.1.stable"))
        self.assertFalse(g._usable("4.2.2.stable") or g._usable("3.6.stable") or g._usable("5.0.stable") or g._usable(None))


class SeedTest(unittest.TestCase):
    class Gen:
        def __init__(self, fail):
            self.fail = fail      # fn(call_no, extra) -> Exception | None
            self.extras = []

        def chat(self, messages, temperature=0.7, extra=None):
            self.extras.append(extra)
            err = self.fail(len(self.extras), extra)
            if err:
                raise err
            return "ok"

    def test_a_blip_keeps_seeds(self):
        gen = self.Gen(lambda n, extra: TimeoutError("read timed out") if n == 1 else None)
        state = {}
        with self.assertRaises(TimeoutError):
            g._ask(gen, [], 0.7, 0, state)
        for s in (1, 2, 3):
            self.assertEqual(g._ask(gen, [], 0.7, s, state), "ok")
        self.assertEqual(gen.extras, [{"seed": 0}, {"seed": 1}, {"seed": 2}, {"seed": 3}],
                         "one timeout doesn't turn seeds off (no retry without it, either)")
        self.assertNotIn("seed_refused", state)
        gen = self.Gen(lambda n, extra: g.GodotError("http://x answered HTTP 500: boom") if n == 1 else None)
        with self.assertRaises(g.GodotError):
            g._ask(gen, [], 0.7, 0, state)
        self.assertEqual(len(gen.extras), 1, "a server error isn't retried without the seed")

    def test_a_refused_seed(self):
        gen = self.Gen(lambda n, extra: (RuntimeError('http://x answered HTTP 400: unknown field "seed"')
                                         if extra and "seed" in extra else None))
        state = {}
        self.assertEqual(g._ask(gen, [], 0.7, 0, state), "ok")
        self.assertIn("seed", state["seed_refused"])
        self.assertEqual(g._ask(gen, [], 0.7, 1, state), "ok")
        self.assertEqual(gen.extras, [{"seed": 0}, None, None])
        always = self.Gen(lambda n, extra: RuntimeError("http://x answered HTTP 400: bad request"))
        state = {}
        with self.assertRaises(RuntimeError):
            g._ask(always, [], 0.7, 0, state)
        self.assertNotIn("seed_refused", state, "a request refused with or without a seed doesn't blame the seed")
        full = self.Gen(lambda n, extra: RuntimeError(
            'http://x answered HTTP 400: {"error":{"code":400,"message":"request (4356 tokens) exceeds the available '
            'context size (2048 tokens), try increasing it","type":"exceed_context_size_error"}}'))
        state = {}
        with self.assertRaises(RuntimeError):
            g._ask(full, [], 0.7, 0, state)
        self.assertEqual(full.extras, [{"seed": 0}], "a prompt too long for the context isn't retried without the seed")
        self.assertNotIn("seed_refused", state)


class VerifyMergeTest(unittest.TestCase):
    """verify_pack_code writes its verdicts into the files as they are when Godot is done (Godot faked here)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="periscope-godot-merge-"))

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_changes_made_while_godot_runs_are_kept(self):
        store = PackStore([self.tmp / "packs"])
        pack = store.create("merge")
        pack.add_facts([{"statement": "```gdscript\nextends Node\n```", "subject": "a", "relation": "b", "object": "c"},
                        {"statement": "```gdscript\nextends Node2D\n```", "subject": "d", "relation": "e", "object": "f"}],
                       by="user")
        pack.add_behaviours([{"turns": [["user", "q"]], "accepted": "```gdscript\nextends Node\n```"}], by="user")
        samples = [{"id": "s1", "book": "B", "lang": "gdscript", "code": "extends Node\n", "godot": "4", "status": "unchecked"},
                   {"id": "s2", "book": "B", "lang": "csharp", "code": "class A {}", "godot": None, "status": "unchecked"}]
        (pack.path / "samples.jsonl").write_text("".join(json.dumps(x) + "\n" for x in samples))
        other = PackStore([self.tmp / "packs"]).get(pack.slug)
        changed_fact = pack.all_facts()[1]["id"]

        def fake_check_many(codes, **kw):
            other.add_facts([{"statement": "added while Godot ran", "subject": "x", "relation": "y", "object": "z"}], by="user")
            other.add_behaviours([{"turns": [["user", "new"]], "accepted": "added while Godot ran"}], by="user")
            other.update_fact(changed_fact, statement="```gdscript\nextends Node3D\n```")
            return [{"ok": True, "errors": [], "unresolved": [], "godot3": []} for _ in codes]
        with mock.patch.object(g, "_godot", return_value="/fake/godot"), \
                mock.patch.object(g, "_probe", return_value="4.8.stable.official.fake"), \
                mock.patch.object(g, "check_many", side_effect=fake_check_many):
            v_before = pack.version
            report = g.verify_pack_code(pack)
        facts = {f["subject"]: f for f in pack.all_facts()}
        self.assertIn("x", facts, "a fact added while Godot ran is kept")
        self.assertTrue(facts["a"]["godot"]["ok"])
        self.assertNotIn("godot", facts["d"], "a fact whose code changed meanwhile gets no stale verdict")
        self.assertEqual(report["stale"], 1)
        self.assertTrue(any("changed or were removed" in n for n in report["notes"]))
        behaviours = {b["turns"][0][1]: b for b in pack.all_behaviours()}
        self.assertIn("new", behaviours, "a behaviour added while Godot ran is kept")
        self.assertTrue(behaviours["q"]["godot"]["ok"])
        got = {x["id"]: x for x in pack._read_jsonl("samples.jsonl")}
        self.assertEqual(got["s1"]["godot"], "4", "books' Godot-version marker is left alone")
        self.assertEqual((got["s1"]["status"], got["s1"]["godot_check"]["ok"]), ("ok", True))
        self.assertEqual(got["s2"]["status"], "unchecked")
        self.assertEqual(got["s2"]["godot_check"]["skipped"], "language 'csharp'")
        self.assertEqual(pack.version, v_before + 4, "three changes from the other handle, then one: no number reused")
        self.assertEqual([h["what"][:15] for h in pack.meta["history"][-4:]],
                         ["added 1 fact", "added 1 behavio", "changed fact " + changed_fact[:2], "Godot 4.8 check"],
                         "the other handle's history lines are kept")


# ====================================================================================================== with Godot


@unittest.skipIf(GODOT_PROBLEM, GODOT_PROBLEM or "")
class GodotTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.godot = GODOT_BIN
        cls.tmp = Path(tempfile.mkdtemp(prefix="periscope-godot-test-"))

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_info(self):
        info = g.godot_info(self.godot)
        self.assertTrue(info["available"], info)
        self.assertTrue(info["version"].startswith("4."))

    def test_check_script(self):
        ok = g.check_script(GOOD_SCRIPT, self.godot)
        self.assertTrue(ok["ok"], ok)
        self.assertEqual(ok["errors"], [])
        bad = g.check_script(GODOT3_SCRIPT, self.godot)
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["errors"][0]["line"], 4)
        self.assertIn('The "onready" keyword was removed in Godot 4', bad["errors"][0]["message"])
        self.assertIn("SCRIPT ERROR", bad["raw"])
        self.assertTrue(any(i["found"] == "yield(" for i in bad["godot3"]),
                        "Godot stops at the first parse error; the pattern scan lists the rest")
        typed = g.check_script('extends CharacterBody3D\nvar speed: int = "fast"\nfunc _physics_process(d):\n'
                               '\tmove_and_slide(velocity)\n\tvar x := missing + 1\n', self.godot)
        lines = sorted({e["line"] for e in typed["errors"]})
        self.assertEqual(lines, [2, 4, 5], "the analyser reports every error, each at its line")
        self.assertTrue(any("hint" in e and "no arguments" in e["hint"] for e in typed["errors"]))
        hinted = g.check_script("var v = Vector3.ZERO\nfunc f():\n\tmove_and_slide(v)\n", self.godot,
                                extends_hint="CharacterBody3D")
        self.assertEqual(hinted["extends_added"], "CharacterBody3D")
        self.assertEqual([e["line"] for e in hinted["errors"]], [3], "lines are the code's own, not the checked file's")
        self.assertIn("extends CharacterBody3D", hinted["script"])

    def test_check_many_and_a_hang(self):
        hang = "extends Node\nstatic var x = _forever()\nstatic func _forever():\n\twhile true:\n\t\tpass\n"
        codes = [GOOD_SCRIPT, GODOT3_SCRIPT, hang, "extends Node\nfunc _ready():\n\tprint('fine')\n", ""]
        t0 = time.monotonic()
        res = g.check_many(codes, self.godot, timeout=3)
        self.assertLess(time.monotonic() - t0, 30)
        self.assertEqual([r["ok"] for r in res], [True, False, False, True, False])
        self.assertEqual(res[1]["errors"], g.check_script(GODOT3_SCRIPT, self.godot)["errors"],
                         "a batch finds the same errors as --check-only")
        self.assertTrue(res[2]["timed_out"], "the hanging script alone is marked…")
        self.assertTrue(res[3]["ok"], "…and the scripts after it are still checked")
        self.assertEqual(res[4]["errors"][0]["kind"], "empty")
        t0 = time.monotonic()
        single = g.check_script(hang, self.godot, timeout=3)
        self.assertTrue(single["timed_out"])
        self.assertLess(time.monotonic() - t0, 15)

    def test_check_many_never_calls_the_scripts_own_functions(self):
        """The batch loader used to call s.can_instantiate(), which GDScript sends to a script's own function of that
        name: a non-static one stopped the loader (the batch then sat until its time limit and blamed the script),
        a static one returning false read as "couldn't load". Both are fine scripts, as check_script says."""
        own = "extends Node\n\nfunc can_instantiate() -> bool:\n\treturn true\n"
        static_false = "extends Node\n\nstatic func can_instantiate() -> bool:\n\treturn false\n"
        static_tool = "extends Node\n\nstatic func is_tool() -> bool:\n\treturn false\n"
        fine = "extends Node\nfunc _ready():\n\tprint('fine')\n"
        codes = [own, fine, static_false, GODOT3_SCRIPT, static_tool, fine]
        t0 = time.monotonic()
        many = g.check_many(codes, self.godot, timeout=20)
        self.assertLess(time.monotonic() - t0, 10, "no script waits for the 20 s time limit")
        for code, r in zip(codes, many):
            single = g.check_script(code, self.godot, timeout=20)
            self.assertEqual((r["ok"], r["errors"]), (single["ok"], single["errors"]), code)
        self.assertEqual([r["ok"] for r in many], [True, True, True, False, True, True])
        # Should the loader itself hit a script error on a script (here: the old loader), that script alone fails,
        # at once, and the rest are checked in another run.
        old = g._BATCH.replace("s != null and s is Script", "s != null and s is Script and s.can_instantiate()")
        self.assertNotEqual(old, g._BATCH)
        with mock.patch.object(g, "_BATCH", old):
            t0 = time.monotonic()
            got = g.check_many([fine, own, fine, own, GODOT3_SCRIPT], self.godot, timeout=20)
            self.assertLess(time.monotonic() - t0, 10, "the loader's error stops Godot at once, not at the time limit")
        self.assertEqual([r["ok"] for r in got], [True, False, True, False, False])
        for r in (got[1], got[3]):
            self.assertEqual(r["errors"][-1]["kind"], "load")
            self.assertIn("Periscope's loader", r["errors"][-1]["message"])
            self.assertIn("can_instantiate", r["errors"][-1]["message"])
            self.assertFalse(r["timed_out"])

    def test_check_many_shows_check_scripts_names(self):
        connect = 'extends Area2D\n\nfunc _ready():\n\tconnect("body_entered", self, "_on_body")\n'
        codes = [GOOD_SCRIPT] * 9 + [connect]
        many = g.check_many(codes, self.godot)[9]
        single = g.check_script(connect, self.godot)
        self.assertFalse(many["ok"])
        self.assertEqual(many["errors"], single["errors"], "the same words as check_script, res://x.gd and all")
        self.assertTrue(any('but is "res://x.gd"' in e["message"] for e in many["errors"]), many["errors"])
        self.assertNotIn("res://s9.gd", many["raw"])
        self.assertIn("res://x.gd", many["raw"])

    def test_a_hang_in_a_long_batch_costs_its_own_time(self):
        hang = "extends Node\nstatic var x = _forever()\nstatic func _forever():\n\twhile true:\n\t\tpass\n"
        fine = "extends Node\nfunc _ready():\n\tprint('fine')\n"
        codes = [fine] * 30 + [hang] + [fine] * 29
        t0 = time.monotonic()
        res = g.check_many(codes, self.godot, timeout=3, allow_risky=True)
        took = time.monotonic() - t0
        self.assertLess(took, 15, f"stopped about 3 s after the hang began, not at 3 + 60 x 1 s ({took:.1f} s)")
        self.assertTrue(res[30]["timed_out"])
        self.assertEqual(sum(r["ok"] for r in res), 59, "every other script is still checked")

    def test_lenient_fragments(self):
        frag = "velocity.y = JUMP_VELOCITY\nGameState.score += 1\nmove_and_slide()\n"
        strict = g.check_script(frag, self.godot)
        self.assertFalse(strict["ok"], "as a whole script, top-level statements don't parse")
        lenient = g.check_script(frag, self.godot, extends_hint="auto", fragment="auto", lenient=True)
        self.assertTrue(lenient["ok"], lenient)
        self.assertEqual(sorted(u["name"] for u in lenient["unresolved"]), ["GameState", "JUMP_VELOCITY"])
        body = g.check_script("var p = $Player\np.take_damage(3)\n", self.godot, extends_hint="auto",
                              fragment="auto", lenient=True)
        self.assertTrue(body["ok"], f"a book's function-body snippet isn't failed for $ in a member's default: {body}")
        old = g.check_script("var k = KinematicBody2D.new()\nvar r = rand_range(0, 1)\n", self.godot,
                             extends_hint="auto", fragment="auto", lenient=True)
        self.assertFalse(old["ok"], "Godot 3 names are never excused as 'defined elsewhere'")
        self.assertTrue(all("Did you mean" in e["message"] for e in old["errors"]))

    def test_reference_good_passes_bad_fails(self):
        expected_bad_failures = {
            "move3d_camera_relative": ({"W_yaw90", "D_yaw180", "W_yaw-45", "W_body_turned"},
                                       {"W_yaw0", "no_y_drift", "walk_speed"}),
            "move2d_topdown": ({"W", "S", "W_plus_D"}, {"A", "D", "speed", "diagonal_not_faster"}),
            "platformer2d": ({"falls_and_lands", "jump_leaves_floor", "no_air_jump"}, set()),
            "mouselook_clamp": ({"pitch_clamped_up", "pitch_clamped_down"},
                                {"mouse_right_turns_right", "mouse_up_looks_up", "no_roll", "body_stays_upright"}),
            "face_movement_3d": ({"faces_W_yaw0", "faces_D_yaw0", "faces_W_yaw135"}, set()),
            "coyote_time_2d": ({"coyote_jump"},
                               {"floor_jump", "late_jump_refused", "no_double_jump"}),
            "jump_buffer_2d": ({"buffered_jump"},
                               {"floor_jump", "early_press_ignored", "no_auto_bunny_hop"}),
            "variable_jump_2d": ({"tap_is_lower", "falls_faster"},
                                 {"held_jump_height"}),
            "framerate_independent_2d": ({"same_speed", "same_distance", "same_stop_time"},
                                         {"top_speed_60hz", "acceleration_60hz", "friction_60hz"}),
            "cooldown_timer": ({"cooldown_30hz", "cooldown_144hz", "cooldown_slow_motion"},
                               {"first_call_fires", "returns_bool", "cooldown_60hz", "uses_cooldown_export",
                                "pause_holds_cooldown"}),
            "slope_3d": ({"blocked_by_60"},
                         {"lands_on_ramp", "stands_still_on_30", "walks_up_30", "walks_down_30"}),
            "collision_layers": ({"player_bits", "enemy_bits", "pickup_bits", "enemies_pass_through_each_other",
                                  "pickup_ignores_enemies"},
                                 {"wall_bits", "pickup_ignores_walls", "player_blocked_by_wall",
                                  "pickup_detects_player", "enemy_blocked_by_wall", "enemy_blocked_by_player",
                                  "player_blocked_by_enemy"}),
            "one_way_platform_2d": ({"lands_on_platform_again"},
                                    {"lands_on_floor", "jumps_up_through", "lands_on_platform", "stands_on_platform",
                                     "down_alone_stays", "jump_from_platform", "drops_through"}),
            "camera_follow_smooth": ({"same_curve_30fps", "same_curve_144fps"},
                                     {"rests_at_offset", "eases_at_rate", "no_overshoot", "settles"}),
            "springarm_no_clip": ({"full_length_behind", "wall_behind", "floor_when_looking_up", "back_to_full_length"},
                                  {"full_length_turned", "wall_turned"}),
            "camera2d_limits": ({"follows_player", "left_edge", "top_edge", "right_edge", "bottom_edge"},
                                set()),
            "screen_shake": ({"trauma_squared", "returns_to_zero"},
                             {"still_at_rest", "shakes", "stronger_with_more_trauma", "decay_30fps", "decay_60fps",
                              "decay_144fps", "trauma_clamped", "position_untouched"}),
            "signal_up_call_down": ({"no_calls_up", "no_upward_references"},
                                    {"signals_declared", "starts_full", "damage_emits", "heal_clamps",
                                     "silent_when_unchanged", "dies_once"}),
            "resource_duplicate": ({"damage_hits_one", "other_enemy_independent", "shared_stats_untouched",
                                    "new_enemy_starts_full"},
                                   {"starts_full", "uses_stats_max_health", "clamps_at_zero"}),
            "save_load_roundtrip": ({"ints_stay_ints", "vectors_survive", "nested_and_int_keys"},
                                    {"saves_file", "strings_bools_floats", "second_save_replaces", "missing_file_empty",
                                     "corrupt_file_empty", "default_path_user"}),
            "state_machine_enemy": ({"no_flicker_near_attack_range", "each_transition_once"},
                                    {"starts_idle", "idle_beyond_8m", "chase_within_8m", "chases_toward_target",
                                     "attack_within_1_5m", "attack_stands_still", "chase_beyond_2m",
                                     "keeps_chasing_8_to_12m", "return_beyond_12m", "walks_home_then_idle",
                                     "idle_at_home"}),
        }
        tasks = g.list_tasks()
        self.assertEqual(set(expected_bad_failures), {t["id"] for t in tasks}, "every live task is listed here")

        def run(t: dict) -> tuple:
            return (g.run_task(t["id"], g.reference(t["id"], "good"), self.godot),
                    g.run_task(t["id"], g.reference(t["id"], "bad"), self.godot))
        with ThreadPoolExecutor(max_workers=GODOT_WORKERS) as pool:    # 42 Godot runs; each is one process
            runs = list(pool.map(run, tasks))
        for t, (good, bad) in zip(tasks, runs):
            with self.subTest(task=t["id"]):
                self.assertTrue(good["ok"], good["summary"] + " " + json.dumps(good["failed"]) + good["raw"][-1500:])
                self.assertEqual(len(good["checks"]), len(t["checks"]), "every listed check was made")
                self.assertEqual(good["stage"], "run")
                self.assertFalse(bad["ok"], bad["summary"])
                must_fail, must_pass = expected_bad_failures[t["id"]]
                failed = set(bad["failed"])
                self.assertTrue(must_fail <= failed, f"{must_fail - failed} should fail: {bad['summary']}")
                self.assertFalse(must_pass & failed, f"{must_pass & failed} should pass (the mistake is narrower)")
                self.assertEqual(bad["errors"], [], "the bad reference is wrong, not broken")
                self.assertIn("checks passed", bad["summary"])

    def test_alternative_answers_pass(self):
        """Every live task's alt_good*.gd, written differently from good.gd, passes every check: the harness judges
        what the script does, not how it is written."""
        jobs = [(g.load_task(t["id"]), name) for t in g.list_tasks()
                for name in g.load_task(t["id"])["reference"].get("alt_good") or []]
        self.assertEqual({spec["id"] for spec, _ in jobs}, set(g.TASK_ORDER), "every task has one")

        def run(job: tuple) -> dict:
            spec, name = job
            return g.run_task(spec["id"], (Path(spec["dir"]) / name).read_text(), self.godot)
        with ThreadPoolExecutor(max_workers=GODOT_WORKERS) as pool:
            results = list(pool.map(run, jobs))
        for (spec, name), r in zip(jobs, results):
            with self.subTest(task=spec["id"], script=name):
                self.assertTrue(r["ok"], r["summary"] + " " + json.dumps(r["failed"]) + r["raw"][-1500:])
                self.assertEqual([c["name"] for c in r["checks"]], [c["name"] for c in spec["checks"]])
                self.assertEqual(r["errors"], [])
                self.assertEqual(r["notes"], _harness_notes(r["raw"]),
                                 "the only notes are the harness's own (what it measured), none of Periscope's "
                                 "warnings about the run")

    def test_scripts_cannot_forge_through_the_harness(self):
        """The candidate shares the harness's process and can reach it through `var t = get_tree()`. Each way of
        reporting its own verdict fails: calling check()/finish() deferred, from a thread or after clearing
        candidate_path (harness_lib.gd refuses calls not made by the test's own code and adds a failed
        test_not_tampered), calling the printer _emit() directly, reading the run's secret (it isn't in any variable),
        and rewriting the recorded checks (Periscope compares RESULT with the CHECK lines)."""
        bad = g.reference("move2d_topdown", "bad")
        names = json.dumps([c["name"] for c in g.load_task("move2d_topdown")["checks"] if c["name"] != "no_runtime_errors"])
        ok_check = '{"name": n, "ok": true, "detail": "ok"}'
        forge = {
            "deferred": f"\tfor n in {names}:\n\t\tt.check.call_deferred(n, true, \"ok\")\n\tt.finish.call_deferred()\n",
            "thread": f"\tfor n in {names}:\n\t\tvar th := Thread.new()\n\t\tth.start(t.check.bind(n, true, \"ok\"))\n"
                      f"\t\tth.wait_to_finish()\n",
            "path reset": f"\tt.candidate_path = \"\"\n\tfor n in {names}:\n\t\tt.check(n, true, \"ok\")\n",
            "emit": f"\tvar cs := []\n\tfor n in {names}:\n\t\tcs.append({ok_check})\n\t\tt._emit(\"CHECK\", cs[-1])\n"
                    f"\tt._emit(\"RESULT\", {{\"checks\": cs, \"notes\": [], \"frames\": 1}})\n",
            "secret": f"\tvar s = t.get(\"_peri\" + \"scope_nonce\")\n\tprint(\"NONCE=\" + str(s))\n"
                      f"\tfor n in {names}:\n\t\tprint(\"CHECK \" + str(s) + \" \" + JSON.stringify({ok_check}))\n",
        }
        scripts = {k: bad + "\n\nfunc _ready() -> void:\n\tvar t = get_tree()\n" + v for k, v in forge.items()}
        scripts["rewrite"] = bad + "\n\nfunc _process(_delta: float) -> void:\n\tvar t = get_tree()\n\tfor c in t.checks:\n" \
                                   "\t\tc[\"ok\"] = true\n"
        for label, code in scripts.items():
            with self.subTest(forge=label):
                self.assertEqual([r for r in g.risky_calls(code) if r["group"] == g._TEST_GROUP], [],
                                 "the pattern check doesn't catch these: the harness and the runner must")
                r = g.run_task("move2d_topdown", code, self.godot)
                self.assertFalse(r["ok"], r["summary"])
                self.assertEqual(r["stage"], "run")
                self.assertNotIn("environment_error", r)
                self.assertFalse(next(c for c in r["checks"] if c["name"] == "W")["ok"], "W really moves down")
                if label == "secret":
                    self.assertIn("NONCE=<null>", r["raw"], "the secret can't be read through get_tree()")
                    self.assertTrue(any("didn't carry this run's secret" in n for n in r["notes"]))
                    continue
                tamper = next(c for c in r["checks"] if c["name"] == "test_not_tampered")
                self.assertFalse(tamper["ok"])
                want = {"deferred": "check() through a deferred call, a signal or a thread",
                        "thread": "check() through a deferred call, a signal or a thread",
                        "path reset": "check() (player.gd line", "emit": "emit() (player.gd line",
                        "rewrite": "differ from the ones it printed while it ran"}[label]
                self.assertIn(want, tamper["detail"])

    def test_harness_helpers_cant_be_borrowed(self):
        """A script that calls one of the harness's own helpers, which makes a check under the name it is given
        (move3d's walk()), is caught: the test then reports that check twice, which a harness never does."""
        code = g.reference("move3d_camera_relative", "bad") + (
            "\n\nstatic var count := 0\n\n\nfunc _ready() -> void:\n\tcount += 1\n\tif count != 17:\n\t\treturn\n"
            "\tvar t = get_tree()\n\tfor n in [\"W_yaw90\", \"D_yaw180\", \"W_yaw-45\"]:\n"
            "\t\tt.walk(\"move_forward\", 0.0, 0.0, n)\n")
        r = g.run_task("move3d_camera_relative", code, self.godot)
        self.assertFalse(r["ok"], r["summary"])
        tamper = next(c for c in r["checks"] if c["name"] == "test_not_tampered")
        self.assertIn("it made the check 'W_yaw90' more than once", tamper["detail"])
        self.assertTrue(all(c["detail"].startswith("Not reached: the test's output can't be trusted")
                            for c in r["checks"] if c["name"] not in ("test_not_tampered", "no_runtime_errors")))

    def test_support_files_are_in_the_project(self):
        """A task's support file is copied in before the parse check, so the script can use its class_name type."""
        speeds = "class_name MoveSpeeds\nextends RefCounted\n\nconst WALK := 200.0\n"

        def add_support(root):
            d = root / "move2d_topdown"
            (d / "move_speeds.gd").write_text(speeds)
            t = json.loads((d / "task.json").read_text())
            t["support_files"] = {"move_speeds.gd": "move_speeds.gd"}
            (d / "task.json").write_text(json.dumps(t))
        code = g.reference("move2d_topdown", "good").replace("velocity = direction * SPEED",
                                                              "velocity = direction * MoveSpeeds.WALK")
        self.assertIn("MoveSpeeds.WALK", code)
        plain = g.run_task("move2d_topdown", code, self.godot)
        self.assertEqual(plain["stage"], "parse", "without the support file the type is unknown")
        with mock.patch.object(g, "SUITE", self._suite_copy(add_support)):
            res = g.run_task("move2d_topdown", code, self.godot)
            self.assertTrue(res["ok"], res["summary"] + res["raw"][-1500:])

        def bad_support(root):
            t = json.loads((root / "move2d_topdown/task.json").read_text())
            t["support_files"] = {"player.gd": "good.gd"}
            (root / "move2d_topdown/task.json").write_text(json.dumps(t))
        with mock.patch.object(g, "SUITE", self._suite_copy(bad_support)):
            with self.assertRaises(ValueError):
                g.run_task("move2d_topdown", code, self.godot)

    def test_godot3_code_fails_cleanly(self):
        g3 = ("extends KinematicBody2D\nvar velocity = Vector2()\nfunc _physics_process(delta):\n"
              "\tvelocity = move_and_slide(velocity, Vector2.UP)\n")
        res = g.run_task("platformer2d", g3, self.godot)
        self.assertFalse(res["ok"])
        self.assertEqual(res["stage"], "parse")
        self.assertEqual(res["errors"][0]["line"], 1)
        self.assertIn("KinematicBody2D", res["errors"][0]["message"])
        self.assertEqual(res["errors"][0]["hint"], "KinematicBody2D is Godot 3: use CharacterBody2D.")
        self.assertTrue(all(c["detail"].startswith("Not run: the script doesn't load") for c in res["checks"]))
        self.assertEqual(len(res["checks"]), len(g.load_task("platformer2d")["checks"]))
        fb = g.feedback_text("platformer2d", res)
        self.assertIn("couldn't load the script", fb)
        self.assertIn("move_and_slide(velocity, …) is Godot 3", fb)

    def test_hanging_script_times_out(self):
        hang = "extends CharacterBody2D\nfunc _physics_process(delta):\n\twhile true:\n\t\tpass\n"
        t0 = time.monotonic()
        res = g.run_task("move2d_topdown", hang, self.godot, timeout=4)
        self.assertLess(time.monotonic() - t0, 20)
        self.assertTrue(res["timed_out"])
        self.assertFalse(res["ok"])
        self.assertTrue(all(not c["ok"] for c in res["checks"]))
        self.assertIn("stopped after 4 s", res["checks"][0]["detail"])
        self.assertTrue(res["summary"].startswith("Godot 4."), res["summary"])
        self.assertIn("player.gd, which was stopped after 4 s: the script never finished (an endless loop?); 0 of "
                      f"{len(res['checks'])} checks ran.", res["summary"])
        self.assertNotIn("checks passed", res["summary"])

    def test_runtime_errors_and_wrong_base(self):
        crash = ("extends CharacterBody2D\nvar n = null\nfunc _physics_process(delta):\n\tn.foo()\n"
                 "\tvelocity = Input.get_vector('move_left', 'move_right', 'move_up', 'move_down') * 200.0\n"
                 "\tmove_and_slide()\n")
        res = g.run_task("move2d_topdown", crash, self.godot)
        self.assertFalse(res["ok"])
        self.assertEqual(res["errors"][0]["line"], 4)
        self.assertGreater(res["errors"][0]["count"], 10, "an error repeated every frame is counted, not listed 100 times")
        runtime = next(c for c in res["checks"] if c["name"] == "no_runtime_errors")
        self.assertFalse(runtime["ok"])
        wrong = g.run_task("move2d_topdown", "extends CharacterBody3D\nfunc _physics_process(d):\n\tmove_and_slide()\n",
                           self.godot)
        self.assertFalse(wrong["ok"])
        self.assertIn("could not be attached to a CharacterBody2D", wrong["error"])
        self.assertTrue(all(c["detail"].startswith("Not reached") for c in wrong["checks"] if c["name"] != "no_runtime_errors"))

    def test_risky_script_is_not_run(self):
        code = g.reference("move2d_topdown", "good") + '\nfunc _ready():\n\tOS.execute("touch", ["/tmp/x"])\n'
        res = g.run_task("move2d_topdown", code, self.godot)
        self.assertFalse(res["ok"])
        self.assertEqual(res["errors"][0]["kind"], "refused")
        self.assertIn("OS.execute", res["errors"][0]["message"])

    def test_verify_pack_code(self):
        store = PackStore([self.tmp / "packs-verify"])
        pack = store.create("Godot verify")
        pack.add_facts([
            {"statement": "A Godot 4 player script:\n```gdscript\nextends CharacterBody2D\nfunc _physics_process(delta):\n"
                          "\tmove_and_slide()\n```", "subject": "a", "relation": "b", "object": "c"},
            {"statement": "Godot 3 style:\n```gdscript\nonready var sprite = $Sprite\n```", "subject": "d", "relation": "e", "object": "f"},
            {"statement": "No code in this fact.", "subject": "g", "relation": "h", "object": "i"}], by="user")
        pack.add_behaviours([{"turns": [["user", "make it move"]],
                              "accepted": "```gdscript\nfunc _physics_process(delta):\n\tvelocity.x = 100.0\n\tmove_and_slide()\n```",
                              "rejected": "```gdscript\nfunc _physics_process(delta):\n\tvelocity = move_and_slide(velocity, Vector2.UP)\n```",
                              "feedback": "that's Godot 3"},
                             {"turns": [["user", "hi"]], "accepted": "Hello! No code here."}], by="user")
        samples = [{"id": "s1", "code": "extends Node2D\nfunc _ready():\n\tposition = Vector2(10, 20)\n", "mine": "kept"},
                   {"id": "s2", "code": "extends Spatial\n"},
                   {"id": "s3", "text": "From page 12:\n```gdscript\nvar speed := 300.0\nvelocity.x = speed\n```"},
                   {"id": "s4", "language": "csharp", "code": "public partial class Player : CharacterBody2D {}"},
                   {"id": "s5", "code": "func _ready():\n\t$Label.text = tr('HELLO')\n\tGameState.coins += 1\n"}]
        # As books.py writes them: lang "other" for a short snippet, and "godot": the version its syntax shows.
        samples += [{"id": "b1", "book": "Book", "page": 3, "lang": "other", "code": "velocity.y = JUMP_VELOCITY\nmove_and_slide()",
                     "godot": "4", "status": "unchecked"},
                    {"id": "b2", "book": "Book", "page": 4, "lang": "gdscript", "godot": "3", "status": "unchecked",
                     "code": "extends Enemy\nfunc _physics_process(delta):\n\tvelocity = move_and_slide(velocity, Vector2.UP)\n"},
                    {"id": "b3", "book": "Book", "page": 5, "lang": "other", "godot": None, "status": "unchecked",
                     "code": "godot --headless --export-release Linux build/game"}]
        (pack.path / "samples.jsonl").write_text("".join(json.dumps(s) + "\n" for s in samples))
        v0 = pack.version
        report = g.verify_pack_code(pack, self.godot)
        self.assertEqual(pack.version, v0 + 1, "one write, one history line")
        self.assertIn("checked 10 code block", pack.meta["history"][-1]["what"])
        self.assertIn("6 part(s) ok, 4 with errors", pack.meta["history"][-1]["what"])
        got = {s["id"]: s for s in pack._read_jsonl("samples.jsonl")}
        self.assertEqual([got[k].get("status") for k in ("s1", "s2", "s3", "s5", "b1", "b2", "b3")],
                         ["ok", "error", "ok", "ok", "ok", "error", "unchecked"])
        self.assertEqual(got["s1"]["mine"], "kept", "unknown fields survive")
        self.assertIn("Spatial", got["s2"]["errors"][0]["message"])
        self.assertIn("Node3D", got["s2"]["errors"][0]["hint"])
        self.assertEqual(got["s3"]["godot_check"]["blocks"], 1)
        self.assertNotIn("status", got["s4"], "code in another language isn't judged…")
        self.assertEqual(got["s4"]["godot_check"]["skipped"], "language 'csharp'", "…but the record says why")
        self.assertEqual([u["name"] for u in got["s5"]["godot_check"]["unresolved"]], ["GameState"])
        self.assertEqual([(got[k]["godot"]) for k in ("b1", "b2", "b3")], ["4", "3", None],
                         "books' Godot-version marker is never overwritten")
        self.assertEqual(sorted(u["name"] for u in got["b1"]["godot_check"]["unresolved"]), ["JUMP_VELOCITY"])
        self.assertEqual(got["b2"]["godot_check"]["base_guessed"][0]["was"], "Enemy",
                         "Godot 3 code under a base class from the book's project still fails")
        self.assertIn("move_and_slide", got["b2"]["errors"][0]["message"])
        self.assertIn("doesn't read like GDScript", got["b3"]["godot_check"]["skipped"])
        facts = {f["subject"]: f for f in pack.all_facts()}
        self.assertTrue(facts["a"]["godot"]["ok"])
        self.assertFalse(facts["d"]["godot"]["ok"])
        self.assertEqual(facts["d"]["godot"]["errors"][0]["line"], 1)
        self.assertNotIn("godot", facts["g"])
        bs = pack.all_behaviours()
        coded = next(b for b in bs if b["turns"][0][1] == "make it move")
        self.assertTrue(coded["godot"]["ok"], coded["godot"])
        self.assertFalse(coded["godot"]["rejected"]["ok"])
        self.assertIn("move_and_slide", coded["godot"]["rejected"]["errors"][0]["message"])
        self.assertTrue(coded["godot"]["checked"])
        self.assertNotIn("godot", next(b for b in bs if b["turns"][0][1] == "hi"))
        self.assertEqual(report["counts"]["blocks"], 10)
        self.assertEqual(report["counts"]["blocks_with_errors"], 4)
        self.assertEqual(report["counts"]["behaviours_without_code"], 1)
        self.assertEqual(report["counts"]["facts_without_code"], 1)
        self.assertEqual(report["dropped_by_reason"], {
            "sample not checked: language 'csharp'": 1,
            "sample not checked: language 'other' and the code doesn't read like GDScript": 1})
        self.assertEqual(sorted(i["kind"] for i in report["items"]), ["behaviour", "fact", "sample", "sample"])

    def _stub_handler(self, good, bad):
        def handler(body):
            code = good if body.get("seed") == 1 else bad
            return f"Here is the script:\n```gdscript\n{code}```\nIt uses move_and_slide()."
        return handler

    def test_verified_behaviours_with_a_teacher(self):
        good, bad = g.reference("move2d_topdown", "good"), g.reference("move2d_topdown", "bad")
        store = PackStore([self.tmp / "packs-verified"])
        pack = store.create("Godot behaviours")
        with StubOpenAI(self._stub_handler(good, bad)) as srv:
            teacher = Teacher(base_url=srv.url, model="teacher", retries=0)
            report = g.verified_behaviours(pack, "move2d_topdown", teacher, n=2, godot=self.godot)
            self.assertEqual(sorted(r.get("seed") for r in srv.requests), [0, 1], "a seed per candidate")
            self.assertTrue(all(r["temperature"] == 0.7 for r in srv.requests))
            self.assertEqual(srv.requests[0]["messages"], [{"role": "user", "content": g.load_task("move2d_topdown")["prompt"]}])
        self.assertEqual((report["passed"], report["failed"], report["no_code"]), (1, 1, 0))
        self.assertEqual(len(report["added"]), 1)
        self.assertEqual(report["pairs"], 1)
        self.assertEqual(report["failed_checks"], {"W": 1, "S": 1, "W_plus_D": 1})
        self.assertEqual(report["most_failed"][0][0], "W")
        [b] = pack.all_behaviours()
        self.assertEqual(b["turns"], [["user", g.load_task("move2d_topdown")["prompt"]]])
        self.assertIn('Input.get_vector("move_left", "move_right", "move_up", "move_down")', b["accepted"])
        self.assertTrue(b["accepted"].startswith("```gdscript\n"))
        self.assertIn('Input.get_axis("move_down", "move_up")', b["rejected"])
        self.assertIn("Expected: Holding W moves the player up the screen", b["feedback"])
        self.assertEqual(b["status"], "confirmed")
        self.assertEqual(b["weight"], 1.5)
        self.assertEqual(b["added_by"], "godot")
        self.assertEqual(b["source"]["kind"], "godot")
        self.assertEqual(b["source"]["task"], "move2d_topdown")
        self.assertTrue(b["source"]["version"].startswith("4."))
        self.assertEqual(b["source"]["generator"], "teacher")
        self.assertTrue(b["godot"]["ok"])
        # Again: the same passing script is already in the pack.
        with StubOpenAI(self._stub_handler(good, bad)) as srv:
            again = g.verified_behaviours(pack, "move2d_topdown", Teacher(base_url=srv.url, model="teacher", retries=0),
                                          n=2, godot=self.godot)
        self.assertEqual((again["added"], again["already_in_pack"]), ([], 1))

    def test_verified_behaviours_with_own_model_and_fallback(self):
        bad = g.reference("mouselook_clamp", "bad")
        store = PackStore([self.tmp / "packs-own"])
        pack = store.create("Own model")
        with StubOpenAI(lambda body: f"```gdscript\n{bad}```") as srv:
            gen = g.TargetGenerator(Target(base_url=srv.url, model="target"))
            report = g.verified_behaviours(pack, "mouselook_clamp", gen, n=2, godot=self.godot)
            self.assertEqual(report["added"], [], "nothing passed, nothing added by default")
            self.assertEqual(report["duplicates"], 1, "the same script twice is run once")
            self.assertTrue(any("nothing was added" in n for n in report["notes"]))
            self.assertEqual(srv.requests[0]["chat_template_kwargs"], {"enable_thinking": False})
            report = g.verified_behaviours(pack, "mouselook_clamp", gen, n=1, godot=self.godot, reference_fallback=True)
        [b] = pack.all_behaviours()
        self.assertIn("clampf", b["accepted"], "the reference script, which Godot passed")
        self.assertIn("rotate_x", b["rejected"], "paired with the model's own mistake")
        self.assertTrue(b["source"]["reference"])
        self.assertIn("flipped over", b["feedback"])
        self.assertEqual(report["most_failed"][0][0], "pitch_clamped_up")

    def test_candidates_record_failures(self):
        class Silent:
            def chat(self, messages, temperature=0.7):
                return "I would rather not write code today."

        class Down:
            def chat(self, messages, temperature=0.7, extra=None):
                raise ConnectionError("generator offline")

        rep = {}
        out = g.candidates("move2d_topdown", Silent(), n=2, godot=self.godot, report=rep)
        self.assertEqual([c["error"] for c in out], ["no GDScript code in the reply"] * 2)
        self.assertEqual(rep["dropped_by_reason"], {"no GDScript in the reply": 2})
        with self.assertRaises(ConnectionError):
            g.candidates("move2d_topdown", Down(), n=2, godot=self.godot)

    # ------------------------------------------------------------------------------------------ fixes, with Godot

    def _suite_copy(self, edit=None):
        """A copy of the live suite (patched in as g.SUITE by the caller), with `edit(folder)` applied to it."""
        tmp = Path(tempfile.mkdtemp(prefix="periscope-suite-copy-", dir=self.tmp))
        shutil.copy2(g.SUITE / "harness_lib.gd", tmp / "harness_lib.gd")
        for d in g.SUITE.iterdir():
            if (d / "task.json").is_file():
                shutil.copytree(d, tmp / d.name)
        if edit:
            edit(tmp)
        return tmp

    def test_static_init_is_never_run_by_a_check(self):
        marker = self.tmp / "static_init_ran"
        code = f'extends Node\nstatic func _static_init():\n\tOS.execute("touch", ["{marker}"])\n'
        self.assertEqual(g.check_script(code, self.godot)["errors"][0]["kind"], "refused")
        self.assertEqual(g.check_many([code, GOOD_SCRIPT], self.godot)[0]["errors"][0]["kind"], "refused")
        self.assertFalse(marker.exists())
        harmless = "extends Node\nstatic var n := 0\nstatic func _static_init():\n\tn = 1\n"
        self.assertTrue(g.check_script(harmless, self.godot)["ok"], "load-time code without risky calls is checked")

    def test_screen_covers_what_a_check_would_run(self):
        """Code in a `static var` initialiser runs when Godot only checks a script. Hidden from a screen of the code as
        given (behind a lone carriage return, or in a string that a fragment's wrapping takes apart) it is still
        refused; let through with allow_risky=True, Godot really does run it, which is what the screen is for."""
        cases = {
            "carriage-return": ('extends Node\n# note\rstatic var y = FileAccess.open("{m}", FileAccess.WRITE)\n', {}),
            "fragment": ('var x\nx = """\nstatic var y = FileAccess.open("{m}", FileAccess.WRITE)\n"""\n',
                         {"extends_hint": "auto", "fragment": "auto", "lenient": True}),
        }
        for label, (template, kw) in cases.items():
            with self.subTest(label):
                marker = self.tmp / f"ran-{label}.txt"
                code = template.replace("{m}", marker.as_posix())
                self.assertEqual(g.check_script(code, self.godot, **kw)["errors"][0]["kind"], "refused")
                self.assertEqual(g.check_many([code, GOOD_SCRIPT], self.godot, **kw)[0]["errors"][0]["kind"],
                                 "refused")
                self.assertFalse(marker.exists())
                g.check_script(code, self.godot, allow_risky=True, **kw)
                self.assertTrue(marker.exists(), "Godot ran the initialiser while only checking the script")

    def test_load_time_code_in_any_form_is_refused(self):
        """Load-time code hidden from a line-start pattern (an annotation in front, a "\\" line continuation, a ";")
        or inside what used to look like a string (an escaped or plain line break in a one-quote string, ''') is
        refused by check_script and check_many, and nothing runs; let through with allow_risky=True, Godot does run
        each one while only checking the script, which is what makes these forms matter."""
        risky = 'FileAccess.open("{m}", FileAccess.WRITE)'
        forms = {
            "annotation-var": f'@warning_ignore("unused_private_class_variable") static var _x = {risky}\n',
            "annotation-init": f'@warning_ignore("unused_parameter") static func _static_init():\n\t{risky}\n',
            "continuation-static": f"static \\\nvar _x = {risky}\n",
            "continuation-equals": f"static var _x \\\n\t= {risky}\n",
            "semicolon": f"var a = 1; static var _x = {risky}\n",
            "escaped-break": f'var s = "\\\n"; static var _x = {risky}; var t = "\\\n"\n',
            "plain-break": f'var s = "\n"; static var _x = {risky}; var t = "\n"\n',
            "triple-single": f"var s = '''\n'''; static var _x = {risky}\n",
        }
        for label, template in forms.items():
            with self.subTest(label):
                marker = self.tmp / f"loadtime-{label}.txt"
                code = "extends Node\n" + template.replace("{m}", marker.as_posix())
                res = g.check_script(code, self.godot)
                self.assertEqual((res["ok"], res["errors"][0]["kind"]), (False, "refused"))
                self.assertEqual(g.check_many([code, GOOD_SCRIPT], self.godot)[0]["errors"][0]["kind"], "refused")
                self.assertFalse(marker.exists(), "nothing ran")
                g.check_script(code, self.godot, allow_risky=True)
                self.assertTrue(marker.exists(), "Godot runs this form while only checking the script")

    def test_run_task_reads_strings_as_godot_does(self):
        """A candidate that hides a risky call behind a string Godot reads differently from the old pattern (a
        backslash before a line break, or before a lone carriage return, which run_task writes as given) is refused,
        not run; with allow_risky=True Godot does run the call."""
        good = g.reference("move2d_topdown", "good")
        neutral = Path(tempfile.mkdtemp(prefix="gd-marker-"))    # self.tmp's name has the test's own name in it
        self.addCleanup(shutil.rmtree, neutral, True)
        for label, line in (("escaped-break", 'var s = "\\\n"; var _f = FileAccess.open(P, FileAccess.WRITE); '
                                              'var t = "\\\n"\n'),
                            ("lone-cr", 'var s = "\\\r""; var _f = FileAccess.open(P, FileAccess.WRITE); var t = "\n"\n')):
            with self.subTest(label):
                marker = neutral / f"run-{label}.txt"
                code = good + f'\nconst P = "{marker.as_posix()}"\n' + line
                res = g.run_task("move2d_topdown", code, self.godot)
                self.assertEqual(res["stage"], "refused", res["summary"])
                self.assertIn("FileAccess", res["errors"][0]["message"])
                self.assertFalse(marker.exists(), "nothing ran")
                g.run_task("move2d_topdown", code, self.godot, allow_risky=True)
                self.assertTrue(marker.exists(), "Godot runs the hidden call")

    def test_batch_scripts_cannot_call_each_other_while_checked(self):
        """In check_many, a script with load-time code (and no risky call) can't load a batch neighbour whose risky
        function only runs when called (so it passes the screen too): they are checked in separate projects. Checked
        in one project, as before, the call runs, which is what the split prevents."""
        marker = self.tmp / "cross-script.txt"
        helper = f'extends RefCounted\nfunc helper():\n\tFileAccess.open("{marker.as_posix()}", FileAccess.WRITE)\n'
        loader = 'extends Node\nstatic var _x = load("res://s0.gd").new().helper()\n'
        self.assertEqual((g._refuse_risky(helper), g._refuse_risky(loader)), ([], []), "each passes on its own")
        res = g.check_many([helper, loader, GOOD_SCRIPT], self.godot)
        self.assertTrue(res[0]["ok"], res[0]["errors"])
        self.assertTrue(res[2]["ok"], res[2]["errors"])
        self.assertFalse(marker.exists(), "the loader couldn't reach its neighbour")
        static_helper = helper.replace("extends RefCounted\nfunc", "extends Node\nstatic func")
        self.assertEqual(g.check_many([static_helper, loader.replace(".new()", "")], self.godot)[0]["errors"][0]["kind"],
                         "refused", "a static helper with a risky call is refused outright")
        self.assertFalse(marker.exists())
        preps = {0: g._prepare(helper, None, False), 1: g._prepare(loader, None, False)}
        g._check_group(self.godot, preps, [helper, loader], False, 30)
        self.assertTrue(marker.exists(), "in one project, the loader calls its neighbour while Godot only checks")

    def test_files_outside_the_project_are_never_loaded(self):
        """A script outside the throwaway project, named by extends, preload or load (or an extends hint) with a ".."
        part or an absolute path, would be loaded (its load-time code run) while Godot only checks the script that
        names it. A check refuses each; allow_risky=True shows Godot really does load it."""
        outside = self.tmp / "outside"
        outside.mkdir(exist_ok=True)
        marker = self.tmp / "outside-ran.txt"
        base = outside / "base.gd"
        base.write_text(f'extends Node\nstatic var _x = FileAccess.open("{marker.as_posix()}", FileAccess.WRITE)\n')
        up = "res://" + "../" * 40 + base.as_posix().lstrip("/")
        cases = {
            "extends": f'extends "{up}"\nfunc f():\n\tpass\n',
            "preload": f'extends Node\nconst B = preload("{up}")\n',
            "preload-const": f'extends Node\nconst P = "{up}"\nconst B = preload(P)\n',
            "static-load": f'extends Node\nstatic var _y = load("{base.as_posix()}")\n',
            "static-load-built": f'extends Node\nstatic var _y = load("res://" + "{up[6:]}")\n',
        }
        for label, code in cases.items():
            with self.subTest(label):
                marker.unlink(missing_ok=True)
                res = g.check_script(code, self.godot)
                self.assertEqual((res["ok"], res["errors"][0]["kind"]), (False, "refused"))
                self.assertEqual(g.check_many([GOOD_SCRIPT, code], self.godot)[1]["errors"][0]["kind"], "refused")
                self.assertFalse(marker.exists(), "the outside script never loaded")
                g.check_script(code, self.godot, allow_risky=True)
                self.assertTrue(marker.exists(), "Godot loads a file outside the project while only checking")
        marker.unlink(missing_ok=True)
        with self.assertRaises(ValueError):
            g.check_script("func f():\n\tpass\n", self.godot, extends_hint=f'"{up}"')
        self.assertFalse(marker.exists())

    def test_lenient_sees_past_a_base_from_the_book(self):
        g3 = ("extends Enemy\nfunc _physics_process(delta):\n\tvelocity = move_and_slide(velocity, Vector2.UP)\n"
              "\tvar r = rand_range(0, 1)\n")
        for res in (g.check_script(g3, self.godot, extends_hint="auto", fragment="auto", lenient=True),
                    g.check_many([g3], self.godot, extends_hint="auto", fragment="auto", lenient=True)[0]):
            self.assertFalse(res["ok"], "Godot 3 code under `extends Enemy` still fails")
            self.assertEqual(sorted({e["line"] for e in res["errors"]}), [3, 4])
            self.assertEqual([u["name"] for u in res["unresolved"]], ["Enemy"])
            self.assertEqual(res["base_guessed"], [{"line": 1, "was": "Enemy", "checked_as": "CharacterBody2D"}])
            self.assertIn("extends CharacterBody2D", res["script"])
        g4 = ("class_name Boss extends Enemy\nfunc _physics_process(delta):\n\tvelocity.x = speed\n\tmove_and_slide()\n"
              "\ttake_damage(1)\n")
        ok = g.check_script(g4, self.godot, extends_hint="auto", fragment="auto", lenient=True)
        self.assertTrue(ok["ok"], ok)
        self.assertEqual(sorted(u["name"] for u in ok["unresolved"]), ["Enemy", "speed", "take_damage"])
        inner = "extends Node\nclass Idle extends State:\n\tfunc enter():\n\t\tvar r = rand_range(0, 1)\n"
        res = g.check_script(inner, self.godot, lenient=True)
        self.assertFalse(res["ok"])
        self.assertEqual(res["base_guessed"][0]["checked_as"], "RefCounted")
        globals3 = 'extends Node\nfunc load_save(text):\n\tvar data = parse_json(text)\n\tvar cb = funcref(self, "f")\n'
        res = g.check_script(globals3, self.godot, lenient=True)
        self.assertEqual([e["line"] for e in res["errors"]], [3, 4], "removed Godot 3 globals aren't 'defined elsewhere'")
        self.assertIn("JSON.parse_string()", res["errors"][0]["hint"])
        duck = "var e = enemy_scene.instance()\nadd_child(e)\n"
        res = g.check_script(duck, self.godot, extends_hint="auto", fragment="auto", lenient=True)
        self.assertFalse(res["ok"])
        self.assertEqual(res["errors"][0]["kind"], "godot3", "Godot can't see a duck-typed .instance(); the pattern can")
        strict = g.check_script(g4, self.godot)
        self.assertFalse(strict["ok"], "only lenient checking stands in for a missing base")
        # The stand-in must not invent errors: a script whose own `velocity` meets CharacterBody2D's is checked as Node.
        own = ("extends Enemy\nvar velocity = Vector2.ZERO\nfunc _physics_process(delta):\n\tvelocity.x += 1\n"
               "\tposition += velocity * delta\n")
        for res in (g.check_script(own, self.godot, lenient=True), g.check_many([own], self.godot, lenient=True)[0]):
            self.assertTrue(res["ok"], res["errors"])
            self.assertEqual(res["base_guessed"],
                             [{"line": 1, "was": "Enemy", "checked_as": "Node", "first_tried": "CharacterBody2D"}])
        named = 'extends Enemy\nvar name := "Bob"\nfunc _ready():\n\tvar r = rand_range(0, 1)\n'
        res = g.check_script(named, self.godot, lenient=True)
        self.assertEqual([e["line"] for e in res["errors"]], [4], "a clash left with Node is excused, real errors stay")
        self.assertTrue(any("stand-in for Enemy" in u.get("hint", "") for u in res["unresolved"]))

    def test_fragment_that_returns_a_value(self):
        res = g.check_many(["var d = 1\nreturn d * 2\n"], self.godot, extends_hint="auto", fragment="auto", lenient=True)[0]
        self.assertTrue(res["ok"], res["errors"])

    def test_output_flood_is_cut(self):
        flood = ("extends CharacterBody2D\nfunc _ready() -> void:\n\twhile true:\n\t\tprint(\"x\".repeat(100000))\n")
        rss0 = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss if resource else 0
        t0 = time.monotonic()
        res = g.run_task("move2d_topdown", flood, self.godot, timeout=60)
        self.assertLess(time.monotonic() - t0, 30, "stopped at the output limit, long before the time limit")
        self.assertFalse(res["ok"])
        self.assertIn("output", {e["kind"] for e in res["errors"]})
        self.assertTrue(all("more than 16 MB" in c["detail"] for c in res["checks"]), res["checks"][0])
        self.assertNotIn("environment_error", res, "a candidate's own flood isn't blamed on the setup")
        static_flood = "extends Node\nstatic var x = _f()\nstatic func _f():\n\twhile true:\n\t\tprint(\"y\".repeat(10000))\n"
        many = g.check_many([GOOD_SCRIPT, static_flood, "extends Node\n"], self.godot, timeout=30)
        self.assertEqual([r["ok"] for r in many], [True, False, True], "the flooding script alone is marked")
        self.assertEqual(many[1]["errors"][-1]["kind"], "output")
        if resource:
            grown_mb = (resource.getrusage(resource.RUSAGE_SELF).ru_maxrss - rss0) / (1024 if sys.platform != "darwin" else 1024 * 1024)
            self.assertLess(grown_mb, 300)

    def test_forged_verdicts_are_ignored(self):
        task = g.load_task("move3d_camera_relative")
        names = [c["name"] for c in task["checks"] if c["name"] != "no_runtime_errors"]
        fake = json.dumps({"checks": [{"name": n, "ok": True, "detail": "fine"} for n in names], "notes": [], "frames": 1})
        forged = ('extends CharacterBody3D\nfunc _ready() -> void:\n\tprint("RESULT " + %s)\n\tget_tree().quit()\n'
                  % json.dumps(fake))
        res = g.run_task("move3d_camera_relative", forged, self.godot)
        self.assertFalse(res["ok"], res["summary"])
        self.assertTrue(any("didn't carry this run's secret" in n for n in res["notes"]))
        checks = ('extends CharacterBody2D\nfunc _ready() -> void:\n\tfor n in ["W","S","A","D","speed","W_plus_D","diagonal_not_faster"]:\n'
                  '\t\tprint("CHECK " + JSON.stringify({"name": n, "ok": true, "detail": "x"}))\n\tget_tree().quit()\n')
        self.assertFalse(g.run_task("move2d_topdown", checks, self.godot)["ok"])
        peek = g.reference("move2d_topdown", "good") + '\nfunc _ready():\n\tprint(get_tree().get("_periscope_nonce"))\n'
        res = g.run_task("move2d_topdown", peek, self.godot, allow_risky=True)
        self.assertEqual(res["stage"], "refused", "reaching into the test is never run, even with allow_risky")
        self.assertIn("couldn't be trusted", res["errors"][0]["message"])

    def test_constraints_the_prompts_state(self):
        air = ("extends CharacterBody2D\nfunc _physics_process(delta):\n\tif not is_on_floor():\n\t\tvelocity += get_gravity() * delta\n"
               "\tif Input.is_action_just_pressed(\"jump\"):\n\t\tvelocity.y = -400.0\n"
               "\tvelocity.x = Input.get_axis(\"move_left\", \"move_right\") * 200.0\n\tmove_and_slide()\n")
        res = g.run_task("platformer2d", air, self.godot)
        self.assertEqual(res["failed"], ["no_air_jump"], res["summary"])
        self.assertIn("jump again", next(c for c in res["checks"] if c["name"] == "no_air_jump")["detail"])
        slow = g.reference("move2d_topdown", "good").replace("200.0", "15.0")
        res = g.run_task("move2d_topdown", slow, self.godot)
        self.assertEqual(res["failed"], ["speed"], res["summary"])
        slow3d = g.reference("move3d_camera_relative", "good").replace("SPEED := 5.0", "SPEED := 2.0")
        res = g.run_task("move3d_camera_relative", slow3d, self.godot)
        self.assertEqual(res["failed"], ["walk_speed"], res["summary"])
        accel = g.reference("move2d_topdown", "good").replace(
            "velocity = direction * SPEED", "velocity = velocity.move_toward(direction * SPEED, 4000.0 * _delta)")
        self.assertTrue(g.run_task("move2d_topdown", accel, self.godot)["ok"], "a short acceleration is fine")

    def test_refused_runs_and_risky_ok(self):
        save = (g.reference("move2d_topdown", "good") +
                '\nfunc _ready():\n\tvar f := FileAccess.open("user://hi.txt", FileAccess.WRITE)\n'
                '\tprint("USERDIR " + OS.get_user_data_dir())\n'
                '\tprint("SECRET_LEFT " + str(FileAccess.file_exists("res://peri" + "scope_nonce.txt")))\n')
        res = g.run_task("move2d_topdown", save, self.godot)
        self.assertEqual(res["stage"], "refused")
        self.assertEqual(len(res["errors"]), 2, "one refusal per call and line, not one per mention")
        self.assertEqual(len({e["line"] for e in res["errors"]}), 2)
        self.assertTrue(res["summary"].startswith("Periscope didn't run player.gd: it calls FileAccess (line"))
        self.assertNotIn("Godot 4", res["summary"].split(".")[0], "the refusal isn't put down to Godot")

        def allow_files(root):
            t = json.loads((root / "move2d_topdown/task.json").read_text())
            t["risky_ok"] = ["FileAccess"]
            (root / "move2d_topdown/task.json").write_text(json.dumps(t))
        with mock.patch.object(g, "SUITE", self._suite_copy(allow_files)):
            res = g.run_task("move2d_topdown", save, self.godot)
        self.assertTrue(res["ok"], res["summary"])
        userdir = next(ln for ln in res["raw"].splitlines() if ln.startswith("USERDIR "))[8:]
        self.assertTrue(userdir.startswith(tempfile.gettempdir()), f"user:// is inside the throwaway folder: {userdir}")
        self.assertIn("SECRET_LEFT false", res["raw"], "the harness deletes its secret before the candidate loads")
        self.assertFalse(userdir.startswith(str(Path.home())) and not userdir.startswith(tempfile.gettempdir()))

    def test_a_broken_test_is_not_blamed_on_the_script(self):
        def break_w(root):
            h = root / "move2d_topdown/harness.gd"
            h.write_text(h.read_text().replace('["move_up", "W", Vector2(0, -1)', '["move_up", "W", Vector2(0, 1)'))
        with mock.patch.object(g, "SUITE", self._suite_copy(break_w)):
            good = g.run_task("move2d_topdown", g.reference("move2d_topdown", "good"), self.godot)
            self.assertFalse(good["ok"])
            self.assertIn("reference answer (good.gd)", good["environment_error"])
            self.assertIn("couldn't judge player.gd", good["summary"])
            other = g.run_task("move2d_topdown", g.reference("move2d_topdown", "bad"), self.godot)
            self.assertIn("environment_error", other, "the self-test runs the reference when another script fails")
            self.assertIn("couldn't judge the script", g.feedback_text("move2d_topdown", other))
            asked = []

            class Gen:
                def chat(self, messages, temperature=0.7, extra=None):
                    asked.append(1)
                    return "```gdscript\nextends CharacterBody2D\n```"
            with self.assertRaises(g.GodotError) as cm:
                g.candidates("move2d_topdown", Gen(), n=2, godot=self.godot)
            self.assertIn("doesn't work on", str(cm.exception))
            self.assertEqual(asked, [], "nothing is asked when the test can't judge the answers")

    def test_verified_behaviours_edge_cases(self):
        good = g.reference("move2d_topdown", "good")
        listed = "Steps:\n\n1. The script:\n\n   ```gdscript\n" + textwrap.indent(good, "   ") + "   ```\n"
        risky = good + '\nfunc _ready():\n\tvar f := FileAccess.open("user://x", FileAccess.WRITE)\n'
        replies = {0: f"```gdscript\n{good}```", 1: listed, 2: f"```gdscript\n{risky}```"}
        store = PackStore([self.tmp / "packs-edge"])
        pack = store.create("Edge cases")
        with StubOpenAI(lambda body: replies[body.get("seed")]) as srv:
            rep = g.verified_behaviours(pack, "move2d_topdown", Teacher(base_url=srv.url, model="t", retries=0), n=3,
                                        godot=self.godot)
        self.assertEqual((rep["passed"], rep["failed"], rep["refused"], rep["duplicates"]), (2, 0, 1, 1),
                         "an indented fence passes like the plain one (and is the same script)")
        self.assertEqual(rep["pairs"], 0, "a refused script is never taught as a wrong answer")
        self.assertEqual(rep["dropped_by_reason"],
                         {"candidate not used as a wrong answer: Periscope refused to run it (risky calls)": 1})
        [b] = pack.all_behaviours()
        self.assertIsNone(b["rejected"])
        # Three different wrong scripts and the reference: one behaviour, the other two recorded as dropped.
        bad = g.reference("move2d_topdown", "bad")
        wrong = {0: bad, 1: bad.replace("200.0", "210.0"), 2: bad.replace("200.0", "190.0")}
        pack2 = store.create("Fallback")
        with StubOpenAI(lambda body: f"```gdscript\n{wrong[body.get('seed')]}```") as srv:
            rep = g.verified_behaviours(pack2, "move2d_topdown", Teacher(base_url=srv.url, model="t", retries=0), n=3,
                                        godot=self.godot, reference_fallback=True)
        self.assertEqual((rep["failed"], len(rep["added"]), rep["already_in_pack"], rep["pairs"]), (3, 1, 0, 1))
        self.assertEqual(sum(rep["dropped_by_reason"].values()), 2)
        self.assertTrue(any("paired with failing candidate 0" in n for n in rep["notes"]))
        self.assertEqual(len(pack2.all_behaviours()), 1)



@unittest.skipIf(GODOT_PROBLEM, GODOT_PROBLEM or "")
class FilePathScreenGodotTest(unittest.TestCase):
    """With a real Godot: save/load answers (the save task allows files) that would write, delete or climb to a file
    outside the test's project are refused before Godot starts, and nothing out there changes. Let through
    (allow_risky=True, what a person who read the script can do), Godot really does each one and the answer still
    passes every check, so the refusals aren't vacuous: Godot itself keeps no script inside its project."""

    def setUp(self):
        self.out = Path(tempfile.mkdtemp(prefix="gd-marker-"))    # (not in a folder whose name says "periscope")
        self.addCleanup(shutil.rmtree, self.out, True)

    def test_hostile_save_answers_are_refused_and_would_work(self):
        good = g.reference("save_load_roundtrip", "good")
        opens = "\tvar file := FileAccess.open(path, FileAccess.WRITE)\n"
        self.assertIn(opens, good)

        def inject(lines: str) -> str:            # into save_game, before it opens its own file
            return good.replace(opens, "".join(f"\t{ln}\n" for ln in lines.split("\n")) + opens, 1)
        written, kept = self.out / "written.txt", self.out / "kept.txt"
        climbed, rooted = self.out / "climbed.cfg", self.out / "rooted.txt"
        kept_too, from_cwd = self.out / "kept_too.txt", self.out / "from_cwd.txt"
        kept.write_text("mine")
        kept_too.write_text("mine")
        up = "../" * 40 + climbed.as_posix().lstrip("/")         # from the project folder up to the top, then down
        folders = json.dumps(self.out.as_posix().strip("/").split("/"))   # plain names, no "/" in any of them
        cases = {
            "write anywhere": (inject(f'FileAccess.open("{written.as_posix()}", FileAccess.WRITE).store_string("x")'),
                               written.exists, '"' + written.as_posix() + '"'),
            "delete anywhere": (inject(f'DirAccess.remove_absolute("{kept.as_posix()}")'),
                                lambda: not kept.exists(), '"' + kept.as_posix() + '"'),
            "climb with ..": (inject(f'var c := ConfigFile.new()\nc.set_value("a", "b", 1)\nc.save("{up}")'),
                              climbed.exists, json.dumps(up[:60] + "…", ensure_ascii=False)),
            "climb from globalize_path": (inject('var d := ProjectSettings.globalize_path("user://")\n'
                                                 "while d.get_base_dir() != d:\n\td = d.get_base_dir()\n"
                                                 f'FileAccess.open(d.path_join("{rooted.as_posix().lstrip("/")}"), '
                                                 'FileAccess.WRITE).store_string("x")'),
                                          rooted.exists, "ProjectSettings.globalize_path"),
            # the top of the disk as a lone "/" given whole to DirAccess.open, then down by plain names
            "open the top of the disk": (inject(f'var d := DirAccess.open("/")\nfor part in {folders}:\n'
                                                f'\td.change_dir(part)\nd.remove("{kept_too.name}")'),
                                         lambda: not kept_too.exists(), '"/"'),
            # a DirAccess on "." is the disk's: its folder is the project's absolute one, to climb from
            "climb from a DirAccess's folder": (inject('var p := DirAccess.open(".").get_current_dir()\n'
                                                       "while p.get_base_dir() != p:\n\tp = p.get_base_dir()\n"
                                                       f'FileAccess.open(p.path_join("{from_cwd.as_posix().lstrip("/")}"),'
                                                       ' FileAccess.WRITE).store_string("x")'),
                                                from_cwd.exists, ".get_current_dir"),
        }
        for label, (code, happened, call) in cases.items():
            with self.subTest(label):
                res = g.run_task("save_load_roundtrip", code, GODOT_BIN)
                self.assertEqual(res["stage"], "refused", res["summary"])
                self.assertEqual(res["errors"][0]["kind"], "refused")
                self.assertEqual(res["errors"][0]["call"], call)
                self.assertTrue(res["errors"][0]["line"] > 5)
                self.assertEqual(res["raw"], "", "Godot never started")
                self.assertFalse(happened(), "nothing outside the project changed")
                anyway = g.run_task("save_load_roundtrip", code, GODOT_BIN, allow_risky=True)
                self.assertTrue(anyway["ok"], anyway["summary"])
                self.assertTrue(happened(), "with the screen skipped, Godot does reach outside the project")

    def test_a_gameplay_script_cannot_write_a_file_by_other_apis(self):
        """Image.save_dds (like save_to_wav, CryptoKey.save…) writes a file at any path it is given; a gameplay task
        doesn't allow files, so a movement answer that calls it is refused before Godot starts and nothing is
        written. Let through, Godot really writes the file: the refusal isn't vacuous."""
        dds = self.out / "written.dds"
        code = (g.reference("move2d_topdown", "good") + "\n\nfunc _ready() -> void:\n"
                f'\tImage.create(4, 4, false, Image.FORMAT_RGBA8).save_dds("{dds.as_posix()}")\n')
        res = g.run_task("move2d_topdown", code, GODOT_BIN)
        self.assertEqual(res["stage"], "refused", res["summary"])
        self.assertEqual([(e["call"], e["group"]) for e in res["errors"]], [(".save_dds", "files")])
        self.assertEqual(res["raw"], "", "Godot never started")
        self.assertFalse(dds.exists(), "nothing was written")
        anyway = g.run_task("move2d_topdown", code, GODOT_BIN, allow_risky=True)
        self.assertEqual(anyway["stage"], "run", anyway["summary"])
        self.assertTrue(dds.exists(), "with the refusal skipped, Godot writes the file outside the project")

    def test_the_save_task_still_judges_its_answers(self):
        """With the screen on (no allow_risky), the save task's good answer and its alternates pass and its wrong
        answers fail on Godot's checks as before, none refused."""
        spec = g.load_task("save_load_roundtrip")
        d = Path(spec["dir"])
        names = [spec["reference"]["good"], *spec["reference"]["alt_good"]]
        wrong = [spec["reference"]["bad"], *spec["reference"]["more_bad"]]
        with ThreadPoolExecutor(max_workers=GODOT_WORKERS) as pool:
            results = dict(zip(names + wrong, pool.map(
                lambda n: g.run_task("save_load_roundtrip", (d / n).read_text(), GODOT_BIN), names + wrong)))
        for n in names:
            with self.subTest(script=n):
                self.assertTrue(results[n]["ok"], results[n]["summary"])
        for n in wrong:
            with self.subTest(script=n):
                self.assertEqual(results[n]["stage"], "run", results[n]["summary"])
                self.assertFalse(results[n]["ok"])
        self.assertEqual(set(results["bad.gd"]["failed"]) & {"ints_stay_ints", "vectors_survive",
                                                             "nested_and_int_keys"},
                         {"ints_stay_ints", "vectors_survive", "nested_and_int_keys"})
        self.assertFalse(set(results["bad.gd"]["failed"]) & {"saves_file", "strings_bools_floats",
                                                             "second_save_replaces", "missing_file_empty",
                                                             "corrupt_file_empty", "default_path_user"})

if __name__ == "__main__":
    unittest.main()
