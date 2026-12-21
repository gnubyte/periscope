"""The official-docs Godot pack (periscope/packs/godot_docs.py), offline: small verbatim excerpts of the Godot 4.8
class reference, manual and project upgrade tool live in tests/fixtures/godot_docs/, served by a stand-in fetcher.

    cd engine && .venv/bin/python -W ignore -m unittest tests/godot_docs_test.py -v

Optional:
- GODOT_BIN=/path/to/Godot_v4.8-stable_linux.x86_64: also parse-check with the real engine the rendered method,
  property and constant signatures, and every snippet of Godot 4 code in the GDScript-change facts (and check that
  their Godot 3 forms are refused); skipped when it's not set or not there.
- PERISCOPE_NET_TESTS=1: also fetch one real class page and the real upgrade guide from GitHub.
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.parse
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from periscope.packs import PackStore  # noqa: E402
from periscope.packs import evaluate as E  # noqa: E402
from periscope.packs import godot_docs as G  # noqa: E402
from periscope.packs.extract import span_problem  # noqa: E402
from periscope.packs.pack import fact_key  # noqa: E402
from periscope.packs.tests_build import pack_controls  # noqa: E402
from stub_openai import StubOpenAI  # noqa: E402

FIX = HERE / "fixtures" / "godot_docs"
GUIDE = "tutorials/migrating/upgrading_to_godot_4.rst"
GUIDE_43 = "tutorials/migrating/upgrading_to_godot_4.3.rst"
BASICS = "tutorials/scripting/gdscript/gdscript_basics.rst"
TRANSFORMS = "tutorials/3d/using_transforms.rst"
CLASSES = ("CharacterBody3D", "Node3D", "Timer", "Vector3", "@GDScript", "Transform3D")


def fix(name: str) -> str:
    return (FIX / name).read_text(encoding="utf-8")


class FixtureFetcher:
    """Serves the fixture files at the URLs `godot_docs.fetch` asks for; anything else is a 404."""

    def __init__(self, extra: dict[str, str] | None = None):
        self.calls: list[str] = []
        self.extra = extra or {}

    def __call__(self, url: str):
        self.calls.append(url)
        path = urllib.parse.unquote(urllib.parse.urlparse(url).path)
        for suffix, text in self.extra.items():
            if path.endswith(suffix):
                return text
        name = path.rsplit("/", 1)[-1]
        if "/godot/" in path and (path.endswith(f"/doc/classes/{name}") or "/doc_classes/" in path):
            if name[:-4] in ("@GDScript",) and "/modules/gdscript/" not in path:
                raise G.NotFound(url)
            if (FIX / name).is_file() and name.endswith(".xml"):
                return (FIX / name).read_bytes()
        if "/godot-docs/" in path or path.endswith((".cpp",)):
            if (FIX / name).is_file():
                return (FIX / name).read_bytes()
        raise G.NotFound(url)


def fixture_data(classes=CLASSES) -> dict:
    """What `fetch` would return for the fixtures (without going through fetch)."""
    return {"version": "4.8-stable", "branch": "4.8", "classes": {c: fix(f"{c}.xml") for c in classes},
            "manual": {GUIDE: fix("upgrading_to_godot_4.rst"), GUIDE_43: fix("upgrading_to_godot_4.3.rst"),
                       BASICS: fix("gdscript_basics.rst"), TRANSFORMS: fix("using_transforms.rst")},
            "tools": {G.TOOL_FILES[0]: fix("renames_map_3_to_4.cpp"), G.TOOL_FILES[1]: fix("project_converter_3_to_4.cpp")},
            "urls": {}, "missing_classes": [], "manual_missing": [], "tools_missing": [], "errors": []}


def by_old(facts, old, owner=None):
    return [f for f in facts if f["godot"].get("old") == old and (owner is None or f["godot"].get("owner") == owner)]


# ====================================================================================== parsing the class reference


class ParseClassTest(unittest.TestCase):
    def test_character_body(self):
        c = G.parse_class(fix("CharacterBody3D.xml"))
        self.assertEqual((c["name"], c["inherits"]), ("CharacterBody3D", "PhysicsBody3D"))
        self.assertTrue(c["brief"].startswith("A 3D physics body specialized for characters moved by script."))
        m = {x["name"]: x for x in c["methods"]}
        self.assertEqual(m["move_and_slide"]["signature"], "move_and_slide() -> bool")
        self.assertEqual(m["move_and_slide"]["return"], "bool")
        self.assertEqual(m["get_floor_angle"]["signature"],
                         "get_floor_angle(up_direction: Vector3 = Vector3(0, 1, 0)) -> float")
        self.assertEqual(m["get_floor_angle"]["args"], [{"name": "up_direction", "type": "Vector3",
                                                         "default": "Vector3(0, 1, 0)"}])
        self.assertEqual(m["get_floor_angle"]["qualifiers"], ["const"])
        self.assertIn("[method move_and_slide]", m["get_floor_angle"]["description"], "descriptions keep their markup")
        p = {x["name"]: x for x in c["properties"]}
        self.assertEqual(p["velocity"]["signature"], "velocity: Vector3 = Vector3(0, 0, 0)")
        self.assertEqual(p["motion_mode"]["type"], "CharacterBody3D.MotionMode", "an enum-typed int shows its enum")
        k = {x["name"]: x for x in c["constants"]}
        self.assertEqual((k["MOTION_MODE_FLOATING"]["value"], k["MOTION_MODE_FLOATING"]["enum"]), ("1", "MotionMode"))
        self.assertIsNone(c["deprecated"])

    def test_look_at_signature_and_signals(self):
        n = G.parse_class(fix("Node3D.xml"))
        look = next(m for m in n["methods"] if m["name"] == "look_at")
        self.assertEqual(look["signature"], "look_at(target: Vector3, up: Vector3 = Vector3(0, 1, 0), "
                                            "use_model_front: bool = false) -> void")
        t = G.parse_class(fix("Timer.xml"))
        self.assertEqual([s["signature"] for s in t["signals"]], ["timeout()"])

    def test_annotations_varargs_and_deprecations(self):
        g = G.parse_class(fix("@GDScript.xml"))
        a = {x["name"]: x for x in g["annotations"]}
        self.assertEqual(a["@onready"]["signature"], "@onready")
        self.assertEqual(a["@export_range"]["signature"],
                         '@export_range(min: float, max: float, step: float = 1.0, extra_hints: String = "", ...)')
        m = {x["name"]: x for x in g["methods"]}
        self.assertEqual(m["range"]["signature"], "range(...) -> Array")
        self.assertEqual(m["Color8"]["deprecated"], "Use [method Color.from_rgba8] instead.")

    def test_types_as_gdscript_writes_them(self):
        xml = """<?xml version="1.0" encoding="UTF-8" ?>
<class name="Probe" inherits="Node">
  <brief_description>A test class.</brief_description><description></description>
  <methods>
    <method name="pick" qualifiers="static">
      <return type="Node3D[]" />
      <param index="1" name="mask" type="int" enum="MouseButtonMask" is_bitfield="true" />
      <param index="0" name="mode" type="int" enum="Input.MouseMode" />
      <description>Picks.</description>
    </method>
  </methods>
  <members>
    <member name="layout_mode" type="int" setter="" getter="" overrides="Control" default="2" />
    <member name="speed" type="float" setter="set_speed" getter="get_speed" default="1.0">How fast.</member>
  </members>
</class>"""
        c = G.parse_class(xml)
        self.assertEqual(c["methods"][0]["signature"], "pick(mode: Input.MouseMode, mask: int) -> Array[Node3D]",
                         "params in index order; bitfields are int; Node3D[] is Array[Node3D]")
        self.assertEqual([p["name"] for p in c["properties"]], ["speed"])
        self.assertEqual(c["overrides"], 1, "an inherited property's new default is counted, not listed")
        self.assertEqual(G.gd_type("Plane[]"), "Array[Plane]")

    def test_bad_input_raises_value_error(self):
        with self.assertRaises(ValueError):
            G.parse_class("<not xml")
        with self.assertRaises(ValueError):
            G.parse_class("<doc><x/></doc>")


class BBCodeTest(unittest.TestCase):
    def test_clean_bbcode(self):
        cases = {
            "Call [method move_and_slide] first.": "Call move_and_slide() first.",
            "See [method PhysicsBody3D.move_and_collide].": "See PhysicsBody3D.move_and_collide().",
            "Uses [member velocity] and [param up_direction].": "Uses velocity and up_direction.",
            "Default is [constant Vector3.UP].": "Default is Vector3.UP.",
            "Emits [signal timeout].": "Emits timeout.",
            "A [Node3D] or [@GlobalScope] thing.": "A Node3D or @GlobalScope thing.",
            "Returns [code]true[/code].": "Returns `true`.",
            "[b]Note:[/b] Use [kbd]Ctrl[/kbd].": "Note: Use Ctrl.",
            "See [url=https://docs.godotengine.org]the docs[/url].": "See the docs.",
            "An [Array][lb][int][rb] value.": "An Array[int] value.",
            "Before.\n[codeblock]\nvar x = 1\n[/codeblock]\nAfter.": "Before. After.",
            "[codeblocks]\n[gdscript]\nx()\n[/gdscript]\n[csharp]\nX();\n[/csharp]\n[/codeblocks]Done.": "Done.",
            "Set [annotation @export] or [enum MotionMode].": "Set @export or MotionMode.",
            "Use [code skip-lint]@export var x[/code] here.": "Use `@export var x` here.",
            "The key ([code skip-lint][lb][/code]).": "The key (`[`).",
        }
        for raw, want in cases.items():
            self.assertEqual(G.clean_bbcode(raw), want, raw)

    def test_class_links_named_like_format_tags(self):
        # [Color], [Font], [Text] and [Table] are links to classes; Godot's format tags are lowercase.
        self.assertEqual(G.clean_bbcode("Creates a local override for a theme [Color] with the specified [param name]."),
                         "Creates a local override for a theme Color with the specified name.")
        self.assertEqual(G.clean_bbcode("A [Font], a [Text], a [Table] and a [Color] or [Font] link."),
                         "A Font, a Text, a Table and a Color or Font link.")
        self.assertEqual(G.clean_bbcode("[color=red]Red[/color], [font=res://f.ttf]big[/font], [b]bold[/b], "
                                        "[code]x[/code], [table][cell]cell[/cell][/table], [lb]i[rb]."),
                         "Red, big, bold, `x`, cell, [i].", "the lowercase format tags are still handled")
        self.assertEqual(G._replacement("Use [Color] or [method Color.from_rgba8] instead. [b]Note:[/b] [code]x[/code]"),
                         ["Color", "Color.from_rgba8()"], "a class link named like a tag is what to use instead")

    def test_purpose_takes_the_first_sentence(self):
        text, span = G.purpose("Moves things, e.g. a player. It is fast and it is the best way to do that today.",
                               min_chars=0)
        self.assertEqual(text, "Moves things, e.g. a player.", "e.g. doesn't end a sentence")
        text, span = G.purpose("Moves the body based on [member velocity]. If it collides, it slides along.\nMore.")
        self.assertEqual(text, "Moves the body based on velocity. If it collides, it slides along.",
                         "a short first sentence gets the second")
        self.assertEqual(span, "Moves the body based on [member velocity]. If it collides, it slides along.",
                         "the span quotes the raw text")
        text, _ = G.purpose("[b]Note:[/b] Only in 3D.\nReturns the floor's normal vector at the collision point.")
        self.assertEqual(text, "Returns the floor's normal vector at the collision point.", "notes are passed over")
        self.assertEqual(G.purpose(""), ("", ""))


# ====================================================================================== facts from a class


class FactsFromClassTest(unittest.TestCase):
    def test_class_and_member_facts(self):
        xml = fix("CharacterBody3D.xml")
        facts = G.facts_from_class(G.parse_class(xml))
        cls = facts[0]
        self.assertEqual(cls["statement"], "In Godot 4.8, CharacterBody3D (inherits PhysicsBody3D) is a 3D physics "
                                           "body specialized for characters moved by script.")
        self.assertEqual((cls["subject"], cls["relation"], cls["object"]), ("CharacterBody3D", "inherits", "PhysicsBody3D"))
        mas = next(f for f in facts if f["subject"] == "CharacterBody3D.move_and_slide")
        self.assertEqual(mas["object"], "move_and_slide() -> bool")
        self.assertTrue(mas["statement"].startswith("In Godot 4.8, the CharacterBody3D method `move_and_slide() -> bool`: "
                                                    "Moves the body based on velocity."), mas["statement"])
        self.assertEqual(mas["aliases"], ["move_and_slide"])
        for f in facts:
            self.assertEqual(f["status"], "confirmed")
            self.assertEqual(f["tags"][:3], ["godot", "4.8", "CharacterBody3D"])
            self.assertEqual(f["source"]["kind"], "doc")
            self.assertEqual(f["source"]["ref"], "Godot 4.8 class reference (MIT)")
            self.assertTrue(f["source"]["url"].startswith("https://docs.godotengine.org/en/4.8/classes/class_characterbody3d.html"))
            self.assertNotIn("[", f["statement"].replace("Array[", ""), "no markup left in a statement")
            if f["source"].get("span"):
                self.assertIsNone(span_problem(f["source"]["span"], xml), f["source"]["span"])
        self.assertTrue(mas["source"]["url"].endswith("#class-characterbody3d-method-move-and-slide"))
        self.assertEqual(len({f["id"] for f in facts}), len(facts))
        self.assertEqual([f["id"] for f in G.facts_from_class(G.parse_class(xml))], [f["id"] for f in facts],
                         "ids come from what a fact says, so they're the same every run")

    def test_cap_is_recorded_and_priority_comes_first(self):
        rep = {}
        facts = G.facts_from_class(G.parse_class(fix("CharacterBody3D.xml")), max_members=3, report=rep)
        members = [f["godot"]["member"] for f in facts if f["godot"]["type"] != "class"]
        self.assertEqual(members, ["move_and_slide", "velocity", "is_on_floor"])
        skipped = rep["skipped_members"]["CharacterBody3D"]
        self.assertEqual(rep["counts"]["class members not made into facts (over the cap of 3 per class)"], len(skipped))
        c = G.parse_class(fix("CharacterBody3D.xml"))
        total = len(c["methods"]) + len(c["properties"]) + len(c["signals"]) + len(c["constants"])
        self.assertEqual(len(members) + len(skipped), total, "every member is either a fact or listed as skipped")

    def test_deprecated_members_are_update_facts(self):
        rep = {}
        facts = G.facts_from_class(G.parse_class(fix("@GDScript.xml")), report=rep)
        color8 = next(f for f in facts if f["subject"] == "@GDScript.Color8")
        self.assertEqual(color8["kind"], "update")
        self.assertEqual(color8["statement"], "In Godot 4.8, the @GDScript method `Color8()` is deprecated. "
                                              "Use Color.from_rgba8() instead.")
        self.assertEqual(color8["godot"]["use_instead"], ["Color.from_rgba8()"])
        self.assertIn("deprecated", color8["tags"])
        onready = next(f for f in facts if f["subject"] == "@onready")
        self.assertEqual(onready["statement"], "In Godot 4.8, the @GDScript annotation `@onready`: Mark the following "
                                               "property as assigned when the Node is ready.")

    def test_direction_constants(self):
        facts = G.facts_from_class(G.parse_class(fix("Vector3.xml")))
        fwd = next(f for f in facts if f["subject"] == "Vector3.FORWARD")
        self.assertIn("`FORWARD = Vector3(0, 0, -1)`", fwd["statement"])
        self.assertEqual(fwd["godot"]["value"], "Vector3(0, 0, -1)")
        model = next(f for f in facts if f["subject"] == "Vector3.MODEL_FRONT")
        self.assertIn("Vector3(0, 0, 1)", model["statement"])

    def test_values_are_written_as_gdscript(self):
        cases = {
            "Transform3D(1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0)":
                "Transform3D(Vector3(1, 0, 0), Vector3(0, 1, 0), Vector3(0, 0, 1), Vector3(0, 0, 0))",
            "Basis(1, 0, 0, 0, 1, 0, 0, 0, 1)": "Basis(Vector3(1, 0, 0), Vector3(0, 1, 0), Vector3(0, 0, 1))",
            "Transform2D(1, 0, 0, 1, 0, 0)": "Transform2D(Vector2(1, 0), Vector2(0, 1), Vector2(0, 0))",
            "AABB(0, 0, 0, 0, 0, 0)": "AABB(Vector3(0, 0, 0), Vector3(0, 0, 0))",
            "Projection(1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1, 0, 0, 0, 0, 1)":
                "Projection(Vector4(1, 0, 0, 0), Vector4(0, 1, 0, 0), Vector4(0, 0, 1, 0), Vector4(0, 0, 0, 1))",
            "Vector3(inf, inf, -inf)": "Vector3(INF, INF, -INF)", "nan": "NAN",
            "PackedVector2Array(0, 0, 0, 1, 1, 1, 1, 0)":
                "PackedVector2Array([Vector2(0, 0), Vector2(0, 1), Vector2(1, 1), Vector2(1, 0)])",
            "PackedColorArray(0, 0, 0, 1, 1, 1, 1, 1)": "PackedColorArray([Color(0, 0, 0, 1), Color(1, 1, 1, 1)])",
            "PackedFloat32Array(0, 1)": "PackedFloat32Array([0, 1])", "PackedInt32Array(0)": "PackedInt32Array([0])",
            "PackedFloat32Array()": "PackedFloat32Array()",
            # Already GDScript: unchanged.
            "Vector3(0, 0, -1)": "Vector3(0, 0, -1)", "Color(1, 1, 1, 1)": "Color(1, 1, 1, 1)", '&""': '&""',
            'NodePath("inf")': 'NodePath("inf")', "Rect2(0, 0, 0, 0)": "Rect2(0, 0, 0, 0)", "[]": "[]",
            "Basis(1, 0, 0)": "Basis(1, 0, 0)",          # not the flat notation (wrong count): left alone
        }
        for raw, want in cases.items():
            self.assertEqual(G.gd_value(raw), want, raw)
        self.assertIsNone(G.gd_value(None))

    def test_members_with_pointer_types_are_left_out(self):
        xml = """<?xml version="1.0" encoding="UTF-8" ?>
<class name="AudioStreamPlayback" inherits="RefCounted">
  <brief_description>Meta class for playing back audio.</brief_description><description></description>
  <methods>
    <method name="_mix" qualifiers="virtual required">
      <return type="int" />
      <param index="0" name="buffer" type="AudioFrame*" />
      <param index="1" name="rate_scale" type="float" />
      <description>Override this method to customize how the audio stream is mixed.</description>
    </method>
    <method name="get_loop_count" qualifiers="const">
      <return type="int" />
      <description>Returns the number of times the stream has looped.</description>
    </method>
  </methods>
</class>"""
        rep = {}
        facts = G.facts_from_class(G.parse_class(xml), report=rep)
        self.assertEqual([f["godot"].get("member") for f in facts], [None, "get_loop_count"])
        self.assertEqual(rep["native_only_members"], {"AudioStreamPlayback": ["_mix"]})

    def test_transform_values_in_facts_and_probes(self):
        xml = fix("Transform3D.xml")
        cls = G.parse_class(xml)
        self.assertEqual({p["name"]: p["default"] for p in cls["properties"]}["basis"],
                         "Basis(1, 0, 0, 0, 1, 0, 0, 0, 1)", "parse_class keeps what the XML says")
        rep = {}
        facts = G.facts_from_class(cls, report=rep)
        basis = next(f for f in facts if f["subject"] == "Transform3D.basis")
        self.assertIn("`basis: Basis = Basis(Vector3(1, 0, 0), Vector3(0, 1, 0), Vector3(0, 0, 1))`", basis["statement"])
        ident = next(f for f in facts if f["subject"] == "Transform3D.IDENTITY")
        want = "Transform3D(Vector3(1, 0, 0), Vector3(0, 1, 0), Vector3(0, 0, 1), Vector3(0, 0, 0))"
        self.assertEqual(ident["godot"]["value"], want)
        self.assertEqual(ident["godot"]["docs_value"], "Transform3D(1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0)")
        self.assertNotIn("Transform3D(1, 0", " ".join(f["statement"] for f in facts))
        # The facts an earlier version wrote in the docs' notation are listed to be withdrawn from old packs.
        old = {w["statement"] for w in rep["withdrawn_facts"]}
        self.assertIn("In Godot 4.8, the Transform3D constant `IDENTITY = Transform3D(1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, "
                      "0)`", old)
        self.assertNotIn(ident["id"], {w["id"] for w in rep["withdrawn_facts"]})
        p = next(p for p in G.probes_from_facts(facts, n_abstain=0, n_neutral=0, report={})
                 if p["question"] == "In Godot 4.8, what is the value of `Transform3D.IDENTITY`?")
        self.assertEqual(p["expect"], [want], "no bare tuple for a value made of vectors")
        self.assertIs(E.grade(p, "It's Transform3D(Vector3(1,0,0), Vector3(0,1,0), Vector3(0,0,1), Vector3(0,0,0)).")[0],
                      True)


class EntitySpanTest(unittest.TestCase):
    """The class reference's XML escapes <, > and & (`Debug &gt; Visible Collision Shapes`); a fact's span quotes the
    text as read ("Debug > Visible Collision Shapes"), and span_problem against the raw XML must still find it.
    The descriptions are verbatim lines of the 4.8 class reference (CollisionShape2D, @GlobalScope)."""

    XML = """<?xml version="1.0" encoding="UTF-8" ?>
<class name="CollisionShape2D" inherits="Node2D" api_type="core">
	<brief_description>
		A node that provides a [Shape2D] to a [CollisionObject2D] parent.
	</brief_description>
	<description>
		A node that provides a [Shape2D] to a [CollisionObject2D] parent and allows to edit it.
	</description>
	<members>
		<member name="debug_color" type="Color" setter="set_debug_color" getter="get_debug_color" default="Color(0, 0, 0, 0)">
			The collision shape color that is displayed in the editor, or in the running project if [b]Debug &gt; Visible Collision Shapes[/b] is checked at the top of the editor.
			[b]Note:[/b] The default value is [member ProjectSettings.debug/shapes/collision/shape_color]. The [code]Color(0, 0, 0, 0)[/code] value documented here is a placeholder, and not the actual default debug color.
		</member>
	</members>
	<constants>
		<constant name="KEY_AMPERSAND" value="38" enum="Key">
			Ampersand ([code]&amp;[/code]) key.
		</constant>
		<constant name="KEY_LESS" value="60" enum="Key">
			Less-than sign ([code]&lt;[/code]) key.
		</constant>
		<constant name="OP_SHIFT_LEFT" value="17" enum="Variant.Operator">
			Left shift operator ([code]&lt;&lt;[/code]).
		</constant>
	</constants>
</class>
"""

    def test_spans_with_escaped_characters_are_found_in_the_raw_xml(self):
        facts = G.facts_from_class(G.parse_class(self.XML), max_members=99)
        spans = {f["subject"]: f["source"].get("span") for f in facts}
        # The stored span stays human-readable: the characters, not their XML escapes.
        self.assertEqual(spans["CollisionShape2D.debug_color"],
                         "The collision shape color that is displayed in the editor, or in the running project if "
                         "[b]Debug > Visible Collision Shapes[/b] is checked at the top of the editor.")
        self.assertEqual(spans["CollisionShape2D.KEY_AMPERSAND"], "Ampersand ([code]&[/code]) key.")
        self.assertEqual(spans["CollisionShape2D.KEY_LESS"], "Less-than sign ([code]<[/code]) key.")
        self.assertEqual(spans["CollisionShape2D.OP_SHIFT_LEFT"], "Left shift operator ([code]<<[/code]).")
        for subject, span in spans.items():
            self.assertTrue(span, subject)
            self.assertNotRegex(span, r"&(lt|gt|amp|quot|apos);", subject)
            self.assertIsNone(span_problem(span, self.XML), (subject, span))

    def test_checking_stays_verbatim(self):
        from periscope.packs.extract import decode_entities
        xml = self.XML
        # A changed character is still refused, escaped or not.
        self.assertEqual(span_problem("if [b]Debug < Visible Collision Shapes[/b] is checked", xml), "span not in text")
        self.assertEqual(span_problem("Less-than sign ([code]>[/code]) key.", xml), "span not in text")
        self.assertEqual(span_problem("Left shift operator ([code]<[/code]).", xml), "span not in text")
        # The file as written is still text the span may quote.
        self.assertIsNone(span_problem("if [b]Debug &gt; Visible Collision Shapes[/b] is checked", xml))
        # Decoding is one pass over the source only: `&amp;gt;` reads as "&gt;", never as ">".
        double = "Press Debug &amp;gt; Visible Collision Shapes to see them."
        self.assertEqual(span_problem("Press Debug > Visible Collision Shapes", double), "span not in text")
        self.assertIsNone(span_problem("Press Debug &gt; Visible Collision Shapes", double))
        self.assertEqual(span_problem("Press Debug &gt; Visible Collision Shapes", "Press Debug > Visible Collision "
                                      "Shapes to see them."), "span not in text", "the span itself is never decoded")
        # Only complete references are decoded: HTML's legacy forms without the semicolon are left as written.
        self.assertEqual(decode_entities("a=1&para=2 &copy 2024 &lt; &#62; &#x26; &bogus;"),
                         "a=1&para=2 &copy 2024 < > & &bogus;")
        self.assertEqual(span_problem("the page a=1\u00b6=2 for details", "see the page a=1&para=2 for details"),
                         "span not in text")


class PurposeListsAndCaveatsTest(unittest.TestCase):
    """purpose() never ends on a sentence that introduces a list, and keeps notes on where a member works at all.
    Real descriptions: @GDScript.xml and purpose_excerpts.xml (verbatim excerpts of the 4.8 class reference)."""

    @classmethod
    def setUpClass(cls):
        cls.xml = fix("purpose_excerpts.xml")
        cls.classes = {c.get("name"): G.parse_class(ET.tostring(c, encoding="unicode"))
                       for c in ET.fromstring(cls.xml)}
        cls.classes["@GDScript"] = G.parse_class(fix("@GDScript.xml"))

    def member(self, cls, key, name):
        return next(m for m in self.classes[cls][key] if m["name"] == name)

    def fact(self, cls, member):
        return next(f for f in G.facts_from_class(self.classes[cls], max_members=99)
                    if (f.get("godot") or {}).get("member") == member)

    def test_a_short_list_is_given_compactly(self):
        text, span = G.purpose(self.member("@GDScript", "methods", "range")["description"])
        self.assertEqual(text, "Returns an array with the given range. range() can be called in three ways: "
                               "`range(n: int)`, `range(b: int, n: int)`, `range(b: int, n: int, s: int)`.")
        self.assertTrue(span.startswith("Returns an array with the given range. [method range] can be called in three "
                                        "ways:\n[code]range(n: int)[/code]:"), span)
        self.assertTrue(span.endswith("an error message is printed."), "the span runs to the end of the list")
        self.assertIsNone(span_problem(span, fix("@GDScript.xml")))
        text, _ = G.purpose(self.member("Engine", "methods", "get_version_info")["description"])
        self.assertEqual(text, "Returns the current engine version information as a Dictionary containing the following "
                               "entries: `major`, `minor`, `patch`, `hex`, `status`, `build`, `hash`, `timestamp`, "
                               "`string`.")
        text, _ = G.purpose(self.member("Transform2D", "methods", "determinant")["description"])
        self.assertEqual(text, "Returns the determinant of this transform basis's matrix. For advanced math, this number "
                               "can be used to determine a few attributes: if the determinant is exactly `0.0`, the "
                               "basis is not invertible (see inverse()); if the determinant is a negative number, the "
                               "basis represents a negative scale.")

    def test_a_long_list_drops_the_sentence_that_introduces_it(self):
        text, span = G.purpose(self.member("SceneTree", "properties", "paused")["description"])
        self.assertEqual(text, "If `true`, the scene tree is considered paused.")
        self.assertEqual(span, "If [code]true[/code], the scene tree is considered paused.")
        # A first sentence that introduces a long list gives the items that fit and says how many more there are.
        many = "Returns one of these:\n" + "".join(f"- [code]VALUE_NUMBER_{i}[/code] - The value {i}.\n" for i in range(30))
        text, span = G.purpose(many)
        self.assertTrue(text.startswith("Returns one of these: `VALUE_NUMBER_0`, `VALUE_NUMBER_1`"), text)
        self.assertRegex(text, r"`VALUE_NUMBER_\d+` \(and \d+ more\)\.$")
        self.assertLessEqual(len(text), len("Returns one of these: ") + G.LIST_CHARS + len(" (and 99 more)."))
        # One that introduces code, not a list: the next paragraph is used.
        text, _ = G.purpose("Example usage:\n[codeblock]\nvar t = Timer.new()\n[/codeblock]\nStarts the timer at "
                            "once, without waiting for the next frame to begin.")
        self.assertEqual(text, "Starts the timer at once, without waiting for the next frame to begin.")

    def test_statements_never_end_on_a_colon(self):
        for cls, key, name in [("@GDScript", "methods", "range"), ("Engine", "methods", "get_version_info"),
                               ("SceneTree", "properties", "paused"), ("Transform2D", "methods", "determinant")]:
            f = self.fact(cls, name)
            self.assertFalse(f["statement"].rstrip().endswith(":"), f["statement"])
            self.assertFalse(f["godot"]["purpose"].rstrip().endswith(":"))
            xml = fix("@GDScript.xml") if cls == "@GDScript" else self.xml
            self.assertIsNone(span_problem(f["source"]["span"], xml), f["source"]["span"])

    def test_caveat_notes_are_kept(self):
        for name in ("GEN_EDIT_STATE_INSTANCE", "GEN_EDIT_STATE_MAIN", "GEN_EDIT_STATE_MAIN_INHERITED"):
            f = self.fact("PackedScene", name)
            self.assertTrue(f["statement"].endswith(". Only available in editor builds."), f["statement"])
            self.assertTrue(f["source"]["span"].endswith("[b]Note:[/b] Only available in editor builds."))
            self.assertIsNone(span_problem(f["source"]["span"], self.xml))
        self.assertEqual(self.fact("PackedScene", "GEN_EDIT_STATE_INSTANCE")["godot"]["purpose"],
                         "If passed to instantiate(), provides local scene resources to the local scene. Only available "
                         "in editor builds.")
        self.assertNotIn("editor", self.fact("PackedScene", "GEN_EDIT_STATE_DISABLED")["statement"])
        gravity = self.fact("Input", "get_gravity")
        self.assertIn(" This method only works on Android and iOS.", gravity["statement"])
        self.assertNotIn("On other platforms", gravity["statement"], "only the note's first sentence")
        # Other kinds of caveat; notes that aren't one stay out.
        for note in ("This method is deprecated.", "This method is not thread-safe.",
                     "Only implemented on macOS.", "This feature is only supported on Windows, Linux, macOS, and iOS."):
            text, _ = G.purpose(f"Does a thing to the node it is called on.\n[b]Note:[/b] {note}")
            self.assertEqual(text, f"Does a thing to the node it is called on. {note}")
        text, _ = G.purpose("Does a thing to the node it is called on.\n[b]Note:[/b] It is slow if called often.")
        self.assertEqual(text, "Does a thing to the node it is called on.")
        # A note past a code block is added to the purpose, but the span stays one piece with no code in it.
        text, span = G.purpose("Prints the stack.\n[codeblock]\nprint_stack()\n[/codeblock]\n[b]Note:[/b] By "
                               "default, backtraces are only available in editor builds and debug builds.")
        self.assertEqual(text, "Prints the stack. By default, backtraces are only available in editor builds and debug "
                               "builds.")
        self.assertEqual(span, "Prints the stack.")

    def test_class_links_named_like_tags_in_a_statement(self):
        f = self.fact("Control", "add_theme_color_override")
        self.assertIn("a local override for a theme Color with the specified name.", f["statement"])
        self.assertNotIn("[", f["statement"])


# ====================================================================================== migration facts


class MigrationTest(unittest.TestCase):
    def setUp(self):
        self.rst = fix("upgrading_to_godot_4.rst")
        self.rep = {}
        self.facts = G.facts_from_migration(self.rst, page=GUIDE, report=self.rep)

    def test_renamed_nodes_table(self):
        kb = by_old(self.facts, "KinematicBody")
        self.assertEqual(len(kb), 1)
        f = kb[0]
        self.assertEqual((f["subject"], f["relation"], f["object"]), ("CharacterBody3D", "replaces", "KinematicBody (Godot 3)"))
        self.assertIn("KinematicBody", f["aliases"])
        self.assertEqual(f["kind"], "update")
        self.assertEqual(f["status"], "confirmed")
        self.assertEqual(f["statement"], "In Godot 4, `CharacterBody3D` replaces Godot 3's `KinematicBody`.")
        line = next(ln for ln in self.rst.splitlines() if ln.startswith("| KinematicBody "))
        self.assertEqual(f["source"]["span"], line.rstrip(), "a table row's span is its line as written, padding and all")
        self.assertTrue(f["source"]["span"].startswith("| KinematicBody     "))
        self.assertEqual(f["source"]["ref"], "Godot docs: Upgrading from Godot 3 to Godot 4 (CC BY 3.0)")
        self.assertEqual(f["source"]["url"], "https://docs.godotengine.org/en/4.8/tutorials/migrating/upgrading_to_godot_4.html")
        self.assertEqual(f["tags"][:2], ["godot", "4.8"])
        self.assertEqual(by_old(self.facts, "Spatial")[0]["godot"]["new"], "Node3D")
        self.assertEqual({f["godot"]["new"] for f in self.facts if f["godot"]["new"] == "Sky"}, {"Sky"})
        self.assertEqual(len([f for f in self.facts if f["godot"]["new"] == "Sky"]), 2, "two old names, two facts")
        self.assertEqual(by_old(self.facts, "Area")[0]["godot"]["new"], "Area3D", "the 3D-suffix example sentence")

    def test_member_renames_with_owners(self):
        expect = [("zfar", "Camera3D", "far", "property"), ("control", "InputEventWithModifiers", "ctrl_pressed", "property"),
                  ("filename", "Node", "scene_file_path", "property"), ("update()", "CanvasItem", "queue_redraw()", "method"),
                  ("change_scene()", "SceneTree", "change_scene_to_file()", "method"),
                  ("tween_all_completed", "Tween", "loop_finished", "signal"),
                  ("changed", "EditorSettings", "settings_changed", "signal"),
                  ("FLAG_MAX", "CPUParticles2D", "PARTICLE_FLAG_MAX", "enum value"),
                  ("NOTIFICATION_WM_QUIT_REQUEST", "MainLoop", "NOTIFICATION_WM_CLOSE_REQUEST", "constant"),
                  ("xform_inv()", "Transform2D", "vec * mat", "method"),
                  ("pressed", "BaseButton", "button_pressed", "property"),
                  ("rotating", "Camera2D", "ignore_rotation", "property")]
        for old, owner, new, what in expect:
            got = by_old(self.facts, old, owner)
            self.assertEqual(len(got), 1, (old, owner, [f["statement"] for f in by_old(self.facts, old)]))
            self.assertEqual((got[0]["godot"]["new"], got[0]["godot"]["what"]), (new, what), old)
        zfar = by_old(self.facts, "zfar", "Camera3D")[0]
        self.assertEqual(zfar["statement"], "In Godot 4, Camera3D's property `zfar` from Godot 3 is now `far`.")
        self.assertEqual((zfar["subject"], zfar["object"]), ("Camera3D.far", "Camera3D.zfar (Godot 3)"))
        self.assertEqual({f["godot"]["owner"] for f in by_old(self.facts, "get_points()")}, {"AStar2D", "AStar3D"},
                         "'AStar2D and AStar3D's' gives one fact per class")
        self.assertEqual({f["godot"]["owner"] for f in by_old(self.facts, "has_no_area()")}, {"AABB", "Rect2"})
        self.assertIn("inverted", by_old(self.facts, "has_no_surface()")[0]["statement"])

    def test_keywords_shaders_and_calls(self):
        tool = by_old(self.facts, "tool")[0]
        self.assertEqual((tool["godot"]["new"], tool["godot"]["what"]), ("@tool", "keyword"))
        self.assertEqual(by_old(self.facts, "hint_albedo")[0]["godot"]["what"], "shader keyword")
        self.assertEqual(by_old(self.facts, ".shader")[0]["godot"]["new"], ".gdshader")
        self.assertEqual(by_old(self.facts, "instance()")[0]["godot"]["new"], "instantiate()")
        self.assertEqual(by_old(self.facts, "OS.get_screen_size()")[0]["godot"]["new"], "DisplayServer.screen_get_size()")
        self.assertEqual(by_old(self.facts, "Thread.is_active()")[0]["godot"]["new"], "Thread.is_alive()")
        self.assertEqual(by_old(self.facts, "extents", None)[0]["godot"]["new"], "size")
        self.assertFalse(by_old(self.facts, '"example"'), "'may have to replace X with Y' is advice, not a rename")
        self.assertFalse(by_old(self.facts, "call_group(...)"))

    def test_removed_nodes_with_spanned_cells(self):
        data = by_old(self.facts, "BakedLightmapData")[0]
        self.assertEqual(data["godot"]["new"], "LightmapGIData")
        self.assertTrue(data["godot"]["removed"])
        self.assertEqual(data["statement"], "In Godot 4, Godot 3's `BakedLightmapData` was removed; the closest "
                                            "replacement is `LightmapGIData`.")
        self.assertEqual(by_old(self.facts, "AnimationTreePlayer")[0]["statement"],
                         "In Godot 4, Godot 3's `AnimationTreePlayer` was removed; the closest replacement is "
                         "`AnimationTree`. AnimationTreePlayer was deprecated since Godot 3.1.")
        noise = by_old(self.facts, "OpenSimplexNoise")[0]
        self.assertIn("No support for 4D noise as it's absent from the FastNoiseLite library.", noise["statement"],
                      "a comment on two lines is joined")
        room = by_old(self.facts, "RoomManager")[0]
        self.assertIn("occlusion culling", room["statement"], "a comment spanning rows reaches each of them")
        clipped = by_old(self.facts, "ClippedCamera")[0]
        self.assertEqual(clipped["godot"]["new"], "Camera2D or Camera3D")
        self.assertEqual(clipped["godot"]["alternatives"], ["Camera2D", "Camera3D"])
        self.assertTrue(clipped["statement"].startswith("In Godot 4, Godot 3's `ClippedCamera` was removed; the "
                                                        "closest replacement is `Camera2D` or `Camera3D`."))
        # A lone stand-in base type is said to be a stand-in; the class the comment points to is kept.
        self.assertTrue(room["godot"]["placeholder"])
        self.assertTrue(room["statement"].startswith("In Godot 4, Godot 3's `RoomManager` was removed: upgrading an "
                                                     "old project turns it into a plain `Node3D`, a stand-in rather "
                                                     "than a real replacement."), room["statement"])
        self.assertEqual(room["godot"]["see_also"], ["OccluderInstance3D"])
        self.assertEqual(by_old(self.facts, "ProximityGroup")[0]["godot"]["see_also"], ["VisibleOnScreenNotifier3D"])
        self.assertEqual(by_old(self.facts, "Navigation2D")[0]["godot"]["see_also"], [])
        self.assertFalse(by_old(self.facts, "YSort")[0]["godot"]["placeholder"], "two alternatives: not a stand-in")

    def test_every_span_is_in_the_guide(self):
        self.assertGreater(len(self.facts), 60)
        lines = {ln.rstrip() for ln in self.rst.splitlines()}
        rows = 0
        for f in self.facts:
            self.assertIsNone(span_problem(f["source"]["span"], self.rst), f["source"]["span"])
            self.assertEqual(f["kind"], "update")
            if f["source"]["span"].startswith("|"):
                rows += 1
                self.assertTrue(f["source"]["span"] in lines,
                                f"a table row is quoted verbatim, found by a plain search: {f['source']['span']!r}")
        self.assertGreater(rows, 10)
        self.assertEqual(len({fact_key(f) for f in self.facts}), len(self.facts), "no duplicates")

    def test_sentences_not_understood_are_recorded(self):
        items = [d["item"] for d in self.rep["dropped"] if d["reason"] == "rename sentence not understood"]
        self.assertTrue(any("button_up" in i for i in items), items)
        self.assertTrue(all(d["stage"].startswith("migration") for d in self.rep["dropped"]))

    def test_minor_version_change_tables(self):
        rep = {}
        rst = fix("upgrading_to_godot_4.3.rst")
        facts = G.facts_from_migration(rst, page=GUIDE_43, report=rep)
        self.assertEqual([(f["godot"]["owner"], f["godot"]["old"], f["godot"]["new"]) for f in facts],
                         [("Skeleton3D", "bone_pose_changed", "skeleton_updated"),
                          ("BoneAttachment3D", "on_bone_pose_update", "on_skeleton_update"),
                          (None, "EditorSceneFormatImporterFBX", "EditorSceneFormatImporterFBX2GLTF")])
        sig = facts[0]
        self.assertEqual(sig["statement"], "In Godot 4.3, Skeleton3D's signal `bone_pose_changed` from Godot 4.2 is "
                                           "now `skeleton_updated`.")
        for f in facts:
            self.assertIsNone(span_problem(f["source"]["span"], rst), f["source"]["span"])
        # "**EditorSceneFormatImporterFBX**" then "Type renamed to ``…FBX2GLTF``": a class rename, not a dropped row.
        fbx = facts[2]
        self.assertEqual(fbx["statement"], "In Godot 4.3, `EditorSceneFormatImporterFBX2GLTF` replaces Godot 4.2's "
                                           "`EditorSceneFormatImporterFBX`.")
        self.assertEqual(fbx["source"]["span"], "**EditorSceneFormatImporterFBX** Type renamed to "
                                                "``EditorSceneFormatImporterFBX2GLTF``")
        self.assertEqual(rep["counts"]["change rows that aren't renames (upgrading_to_godot_4.3)"], 9)

    def test_long_paragraphs_stay_fast(self):
        # Many rename pairs in one sentence used to take quadratic time (6 s for 2,000 pairs).
        rst = "Upgrading from Godot 3 to Godot 4\n=================================\n\n- Foo's ``a`` is now ``b``" + \
              " and ``a`` is now ``b``" * 5000 + "\n"
        start = time.monotonic()
        facts = G.facts_from_migration(rst, page=GUIDE, report={})
        self.assertLess(time.monotonic() - start, 5.0)
        self.assertEqual([(f["godot"]["owner"], f["godot"]["old"], f["godot"]["new"]) for f in facts],
                         [("Foo", "a", "b")])

    def test_rst_helpers(self):
        self.assertEqual(G.clean_rst(":ref:`class_AABB`'s ``has_no_surface()`` is **gone**, see "
                                     ":ref:`the docs <doc_x>` and `this <https://x>`__."),
                         "AABB's `has_no_surface()` is gone, see the docs and this.")
        self.assertEqual(G.rst_title(self.rst), "Upgrading from Godot 3 to Godot 4")
        self.assertEqual(G.clean_rst(":ref:`class_Camera3D`"), "Camera3D")
        secs = G.rst_sections(fix("using_transforms.rst"))
        self.assertEqual([s["heading"] for s in secs], ["Obtaining information"],
                         "a preamble of labels only, and a title with no text of its own, make no section")
        self.assertIn("Keep in mind that -Z is forward.", secs[0]["text"])


class UpgradeToolTest(unittest.TestCase):
    def test_renames_map(self):
        rep = {}
        cpp = fix("renames_map_3_to_4.cpp")
        facts = G.facts_from_renames_map(cpp, report=rep)
        news = {f["godot"]["old"]: f["godot"]["new"] for f in facts}
        for old, new in [("Area", "Area3D"), ("MeshInstance", "MeshInstance3D"), ("RayCast", "RayCast3D"),
                         ("Transform", "Transform3D"), ("PoolStringArray", "PackedStringArray"),
                         ("WORLD_MATRIX", "MODEL_MATRIX"), ("translation", "position"), ("deg2rad", "deg_to_rad"),
                         ("set_autowrap", "set_autowrap_mode")]:
            self.assertEqual(news.get(old), new, old)
        self.assertNotIn("Particles", news, "a line commented out in the tool isn't used")
        self.assertNotIn("zfar", news)
        tr = next(f for f in facts if f["godot"]["old"] == "translation")
        self.assertEqual(tr["statement"], "In Godot 4, Node3D's property `translation` from Godot 3 is now `position`.")
        self.assertEqual(tr["source"]["span"], '{ "translation", "position" }, // Node3D')
        self.assertEqual(tr["source"]["ref"], "Godot 4.8 project upgrade tool (MIT)")
        self.assertIn(tr["source"]["span"], cpp)
        d2r = next(f for f in facts if f["godot"]["old"] == "deg2rad")
        self.assertEqual(d2r["statement"], "In Godot 4, @GlobalScope's function `deg2rad` from Godot 3 is now `deg_to_rad`.")
        self.assertEqual(rep["counts"]["upgrade-tool renames not used (project_settings_renames)"], 1)
        self.assertGreaterEqual(rep["counts"]["upgrade-tool renames not used (disabled in the tool)"], 3)
        only_node3d = G.facts_from_renames_map(cpp, classes=["Node3D"], report={})
        self.assertNotIn("set_autowrap", {f["godot"]["old"] for f in only_node3d}, "Label isn't in that set")

    def test_stand_ins_and_known_mistakes_in_the_tool(self):
        rep = {}
        facts = G.facts_from_renames_map(fix("renames_map_3_to_4.cpp"), report=rep)
        olds = {f["godot"]["old"]: f for f in facts}
        # A class "renamed" to a base type was removed: said so, not taught as a rename.
        for old, stand_in in (("TextFile", "Node3D"), ("ARVRInterfaceGDNative", "Node3D"), ("LargeTexture", "ImageTexture")):
            f = olds[old]
            self.assertTrue(f["godot"]["removed"] and f["godot"]["placeholder"], old)
            self.assertEqual(f["statement"], f"In Godot 4, Godot 3's `{old}` was removed: upgrading an old project "
                                             f"turns it into a plain `{stand_in}`, a stand-in rather than a real "
                                             f"replacement.")
        for old in ("Spatial", "Reference"):
            self.assertFalse(olds[old]["godot"]["removed"], "real renames to a base type stay renames")
        self.assertEqual(olds["Spatial"]["statement"], "In Godot 4, `Node3D` replaces Godot 3's `Spatial`.")
        # Known mistakes in the table are left out, with the reason.
        for old in ("get_reverb_bus", "VisualShaderNodeTransformMult", "GradientTexture"):
            self.assertNotIn(old, olds)
        self.assertEqual(olds["set_reverb_bus"]["godot"]["new"], "set_reverb_bus_name", "its correct twin is kept")
        why = [d["item"] for d in rep["dropped"] if d["reason"] == "upgrade-tool line known to be wrong"]
        self.assertEqual(len(why), 3, why)
        self.assertTrue(any("get_reverb_bus" in w["line"] and "getter renamed to a setter" in w["why"] for w in why), why)
        self.assertEqual({w["statement"] for w in rep["withdrawn_facts"]},
                         {"get_reverb_bus → set_reverb_bus_name (Area3D)", "VisualShaderNodeTransformMult → "
                          "VisualShaderNode", "GradientTexture → GradientTexture2D"})
        # A getter "renamed" to a setter is caught even when it isn't listed.
        cpp = fix("renames_map_3_to_4.cpp").replace('{ "set_autowrap", "set_autowrap_mode" }, // Label',
                                                    '{ "get_autowrap", "set_autowrap_mode" }, // Label')
        self.assertNotIn("get_autowrap", {f["godot"]["old"] for f in G.facts_from_renames_map(cpp, report={})})

    def test_guide_wins_when_the_tool_disagrees(self):
        rep = {}
        facts = G.build_facts(fixture_data(), report=rep)
        groups = collections.defaultdict(set)
        origins = collections.defaultdict(set)
        for f in facts:
            g = f["godot"]
            if g["type"] == "rename" and g["from"] == "Godot 3":
                groups[(g.get("owner"), g["old"].rstrip("()"))].add(g["new"].rstrip("()"))
                origins[(g.get("owner"), g["old"].rstrip("()"))].add(g["origin"])
        # Only the guide itself may give one old name several names (its "X or Y" bullets); the tool never
        # contradicts it.
        clash = {k: (v, origins[k]) for k, v in groups.items() if len(v) > 1 and origins[k] != {"guide"}}
        self.assertEqual(clash, {})
        self.assertEqual(groups[(None, "GradientTexture")], {"GradientTexture1D"})
        self.assertEqual(groups[(None, "ClippedCamera")], {"Camera2D or Camera3D"})
        self.assertEqual(groups[(None, "Occluder")], {"Node3D"})
        self.assertEqual(groups[(None, "YSort")], {"Node2D or Control"})
        self.assertEqual([(c["old"], c["guide"], c["tool"]) for c in rep["conflicts"]],
                         [("Occluder", ["Node3D"], "OccluderInstance3D")])
        covered = [d["item"]["old"] for d in rep["dropped"]
                   if d["reason"].startswith("upgrade tool gives one of the guide's alternatives")]
        self.assertEqual(sorted(covered), ["ClippedCamera", "InterpolatedCamera", "YSort"])
        tool_clipped = G.rename_fact("ClippedCamera", "Camera3D", "class")
        self.assertIn(tool_clipped["id"], {w["id"] for w in rep["withdrawn_facts"]})
        self.assertNotIn(tool_clipped["id"], {f["id"] for f in facts})
        # The probes accept the right answers for removed classes.
        probes = G.probes_from_facts(facts, report={})
        by_q = {p["question"]: p for p in probes}
        occ = by_q["In Godot 4, what is the closest equivalent of Godot 3's removed class `Occluder`?"]
        self.assertEqual(occ["expect"], ["OccluderInstance3D"], "the comment's class, not the Node3D stand-in")
        self.assertIs(E.grade(occ, "Use an OccluderInstance3D node.")[0], True)
        clip = by_q["In Godot 4, what is the closest equivalent of Godot 3's removed class `ClippedCamera`?"]
        self.assertIs(E.grade(clip, "It was removed; use Camera3D.")[0], True)
        self.assertNotIn("In Godot 4, what is the closest equivalent of Godot 3's removed class `Navigation2D`?", by_q)

    def test_same_rename_from_guide_and_tool_is_one_fact(self):
        guide = G.facts_from_migration(fix("upgrading_to_godot_4.rst"), page=GUIDE)
        tool = G.facts_from_renames_map(fix("renames_map_3_to_4.cpp"))
        kb = [f for f in guide + tool if f["godot"].get("old") == "KinematicBody"]
        self.assertEqual(len(kb), 2)
        self.assertEqual(fact_key(kb[0]), fact_key(kb[1]))
        self.assertEqual(kb[0]["id"], kb[1]["id"])

    def test_later_renames_supersede_and_deprecations_are_noted(self):
        src = {"kind": "doc", "span": "x"}
        old = G.rename_fact("set_animation_process_mode", "set_process_callback", "method", "AnimationPlayer", source=src)
        new = G.rename_fact("set_process_callback", "set_callback_mode_process", "method", "AnimationPlayer",
                            vfrom="Godot 4.1", vto="Godot 4.2", source=src)
        other = G.rename_fact("translation", "position", "property", "Node3D", source=src)
        cls = {"name": "Node3D", "methods": [], "signals": [], "constants": [], "annotations": [],
               "properties": [{"name": "position", "deprecated": "Use [member global_position] instead.",
                               "setter": "set_position", "getter": "get_position"}]}
        rep = {}
        G._link_renames([old, new, other], {"Node3D": cls}, "4.8-stable", rep)
        self.assertEqual(new["supersedes"], [old["id"]])
        self.assertNotIn("supersedes", other)
        self.assertTrue(other["statement"].endswith("In Godot 4.8, `position` is itself deprecated: "
                                                    "Use global_position instead."))
        self.assertEqual(other["godot"]["new_use_instead"], ["global_position"])
        p = G.probes_from_facts([other], n_abstain=0, n_neutral=0, report={})[0]
        self.assertIn("global_position", p["expect"])
        self.assertIs(E.grade(p, "Use global_position now.")[0], True, "what to use in 4.8 is right too")
        store = PackStore([tempfile.mkdtemp(prefix="gd-link-")])
        pack = store.create("Links")
        pack.add_facts([old, new, other], by="godot-docs")
        self.assertEqual({f["id"] for f in pack.facts()}, {new["id"], other["id"]},
                         "the superseded rename is kept but no longer shown, tested or trained on")

    def test_gdscript_changes_need_their_quote(self):
        texts = {G.TOOL_FILES[1]: fix("project_converter_3_to_4.cpp"), BASICS: fix("gdscript_basics.rst")}
        rep = {}
        facts = G.facts_from_converter(texts, report=rep)
        news = {f["godot"]["old"]: f["godot"]["new"] for f in facts}
        self.assertEqual(news["onready"], "@onready")
        self.assertEqual(news["export"], "@export")
        self.assertEqual(news["yield"], "await")
        self.assertEqual(news["tool"], "@tool")
        self.assertEqual(len([f for f in facts if f["godot"]["old"] == "yield"]), 1, "backed twice, kept once")
        for f in facts:
            text = texts[G.TOOL_FILES[1]] if "upgrade tool" in f["source"]["ref"] else texts[BASICS]
            self.assertIn(f["source"]["span"], " ".join(text.split()))
            self.assertEqual(f["kind"], "update")
        setget = next(f for f in facts if f["godot"]["new"] == "set/get (always called)")
        self.assertEqual(setget["source"]["ref"], "Godot docs: GDScript reference (CC BY 3.0)")
        # Without the converter file, its changes are recorded as not backed (the manual's are still found).
        rep = {}
        only_manual = G.facts_from_converter({BASICS: fix("gdscript_basics.rst")}, report=rep)
        self.assertEqual({f["godot"]["old"] for f in only_manual}, {"yield", "setget (sometimes skipped)"})
        self.assertEqual(rep["dropped_by_reason"]["source file not fetched"], len(G.CONVERTER_CHANGES) - 2)
        # A quote that isn't in the file (a moved or reworded line) drops that change.
        rep = {}
        edited = fix("project_converter_3_to_4.cpp").replace('"onready", "@onready"', '"onready", "@ready"')
        facts = G.facts_from_converter({G.TOOL_FILES[1]: edited, BASICS: fix("gdscript_basics.rst")}, report=rep)
        self.assertNotIn("onready", {f["godot"]["old"] for f in facts})
        self.assertEqual(rep["dropped_by_reason"]["quote not found in the official text"], 1)


# ====================================================================================== probes


class ProbeTest(unittest.TestCase):
    def setUp(self):
        self.facts = G.build_facts(fixture_data(), report={})

    def test_probe_shapes(self):
        rep = {}
        probes = G.probes_from_facts(self.facts, seed=1, report=rep)
        self.assertEqual(len({p["id"] for p in probes}), len(probes))
        by_fact = {f["id"]: f for f in self.facts}
        for p in probes:
            self.assertEqual(set(p) >= {"id", "fact_id", "family", "question", "expect", "reject", "control", "recipe",
                                        "seed"}, True, p)
            self.assertFalse(E._malformed(p), p)
            if p["fact_id"]:
                self.assertIn(p["fact_id"], by_fact)
            for e in p["expect"]:
                if not p["reject"] and p["family"] != "abstain":
                    self.assertFalse(E.match(p["question"], [e]), f"answer in the question: {p}")
        fams = {p["family"] for p in probes}
        self.assertTrue({"direct", "reverse", "cloze", "abstain", "locality"} <= fams, fams)
        self.assertEqual(sum(p["family"] == "abstain" for p in probes), G.N_ABSTAIN)
        self.assertEqual(sum(p["family"] == "locality" for p in probes), G.N_NEUTRAL)

        def find(pred):
            return [p for p in probes if pred(p)]
        mas = find(lambda p: p["family"] == "cloze" and p["expect"] == ["move_and_slide"])
        self.assertEqual(len(mas), 1)
        self.assertTrue(mas[0]["question"].startswith("Fill in the blank (Godot 4.8): the CharacterBody3D method "
                                                      "`____() -> bool`"), mas[0]["question"])
        kb = find(lambda p: "`KinematicBody`?" in p["question"])
        self.assertEqual(kb[0]["question"], "In Godot 4, what replaced Godot 3's class `KinematicBody`?")
        self.assertEqual(kb[0]["expect"], ["CharacterBody3D"])
        fwd = find(lambda p: p["question"] == "In Godot 4.8, what is the value of `Vector3.FORWARD`?")
        self.assertEqual(fwd[0]["expect"], ["Vector3(0, 0, -1)", "(0, 0, -1)"])
        inh = find(lambda p: p["question"] == "In Godot 4.8, which class does `CharacterBody3D` directly inherit from?")
        self.assertEqual(inh[0]["expect"], ["PhysicsBody3D"])
        onready = find(lambda p: p["expect"] == ["@onready"])
        self.assertTrue(onready, "'onready' in a question doesn't give away '@onready'")
        dep = find(lambda p: "deprecated `@GDScript.Color8()`" in p["question"])
        self.assertEqual(dep[0]["expect"], ["Color.from_rgba8()", "from_rgba8()"])

    def test_deterministic_and_controls_follow_the_seed(self):
        a = G.probes_from_facts(self.facts, seed=1, report={})
        b = G.probes_from_facts(self.facts, seed=1, report={})
        self.assertEqual(a, b)
        rep1, rep2 = {}, {}
        G.probes_from_facts(self.facts, seed=1, control_frac=0.3, report=rep1)
        G.probes_from_facts(self.facts, seed=2, control_frac=0.3, report=rep2)
        self.assertNotEqual(rep1["controls"], rep2["controls"])
        c = G.probes_from_facts(self.facts, seed=1, control_frac=0.3, report={})
        self.assertTrue(all(p["control"] == (p["fact_id"] in rep1["controls"]) for p in c if p["fact_id"]))

    def test_given_away_answers(self):
        # rect_position → position: "position" is inside the old name, so the old name is rejected instead.
        f = G.rename_fact("rect_position", "position", "property", "Control", source={"kind": "doc", "span": "x"})
        p = G.probes_from_facts([f], n_abstain=0, n_neutral=0, report={})[0]
        self.assertEqual((p["expect"], p["reject"]), (["position"], ["rect_position"]))
        self.assertEqual(E.grade(p, "In Godot 4 it is called position.")[0], True)
        self.assertIsNot(E.grade(p, "It's rect_position.")[0], True, "echoing the old name doesn't pass")
        # Names that differ only by case or underscores can't be told apart by strings: recorded, not asked.
        rep = {}
        g = G.rename_fact("ShortCut", "Shortcut", "class", source={"kind": "doc", "span": "x"})
        self.assertEqual(G.probes_from_facts([g], n_abstain=0, n_neutral=0, report=rep), [])
        self.assertEqual(rep["dropped_by_reason"], {"the right answer contains the rejected one": 1})
        # A member whose name is in its own description gets it blanked there too.
        n3d = G.facts_from_class(G.parse_class(fix("Node3D.xml")))
        rot = next(f for f in n3d if f["subject"] == "Node3D.rotate_y")
        p = G.probes_from_facts([rot], n_abstain=0, n_neutral=0, report={})
        self.assertEqual(p[0]["expect"], ["rotate_y"])
        self.assertFalse(E.match(p[0]["question"], ["rotate_y"]))

    def test_probes_are_scored_by_evaluate(self):
        store = PackStore([tempfile.mkdtemp(prefix="gd-score-")])
        pack = G.seed_pack(store, data=fixture_data())
        answers = {p["question"]: (p["expect"][0] if p["fact_id"] else "I don't know.") for p in pack.probes()}

        def handler(body):
            q = body["messages"][-1]["content"]
            return answers.get(q, "Hello there.")
        with StubOpenAI(handler) as srv:
            card = E.score(pack, E.Target(base_url=srv.url, model="target"), conditions=("closed",), save=False,
                           parallel=8)
        self.assertEqual((card["skipped"]["malformed"], card["skipped"]["inactive_fact"]), (0, 0))
        closed = card["conditions"]["closed"]
        self.assertEqual(closed["errors"], 0)
        self.assertEqual(closed["accuracy"], 1.0, [i for i in card["items"] if i.get("correct") is False][:3])


# ====================================================================================== fetching and seeding


class FetchTest(unittest.TestCase):
    def setUp(self):
        self.cache = Path(tempfile.mkdtemp(prefix="gd-cache-"))

    def tearDown(self):
        shutil.rmtree(self.cache, ignore_errors=True)

    def test_fetch_records_what_was_found(self):
        f = FixtureFetcher()
        data = G.fetch(classes=list(CLASSES) + ["Camera3D"], cache_dir=self.cache, fetcher=f)
        self.assertEqual(sorted(data["classes"]), sorted(CLASSES))
        self.assertEqual(data["missing_classes"], ["Camera3D"])
        self.assertEqual(data["branch"], "4.8")
        self.assertIn(GUIDE, data["manual"])
        self.assertIn("tutorials/2d/2d_movement.rst", data["manual_missing"])
        self.assertIn("tutorials/migrating/upgrading_to_godot_4.8.rst", data["manual_missing"])
        self.assertEqual(sorted(data["tools"]), sorted(G.TOOL_FILES))
        self.assertEqual(data["errors"], [])
        self.assertIn("modules/gdscript/doc_classes/%40GDScript.xml", data["urls"]["class:@GDScript"])
        self.assertTrue(any("/godot-docs/4.8/" in u for u in f.calls))
        # Second time: everything found before comes from the cache, and a fetcher that would fail isn't asked.
        def broken(url):
            raise AssertionError(f"asked for {url}")
        again = G.fetch(classes=list(CLASSES), cache_dir=self.cache, fetcher=broken, manual_pages=[GUIDE], tools=True)
        self.assertEqual(sorted(again["classes"]), sorted(CLASSES))
        self.assertEqual(again["downloaded"], 0)

    @unittest.skipIf(os.name == "nt", "POSIX permissions")
    def test_files_written_keep_the_usual_permissions(self):
        # mkstemp makes 0600 files; a cached page or a rewritten file must look like any other file.
        umask = os.umask(0o022)
        os.umask(umask)
        G.fetch(classes=["Timer"], cache_dir=self.cache, fetcher=FixtureFetcher(), manual_pages=[GUIDE], tools=False)
        cached = [p for p in self.cache.rglob("*") if p.is_file()]
        self.assertEqual(len(cached), 2)
        for p in cached:
            self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o666 & ~umask, p)
        self.assertEqual(G._umask(), umask)
        page = self.cache / "kept.txt"
        page.write_text("old", encoding="utf-8")
        os.chmod(page, 0o640)
        G._atomic_write_text(page, "new")
        self.assertEqual((page.read_text(encoding="utf-8"), stat.S_IMODE(page.stat().st_mode)), ("new", 0o640),
                         "a file that's there keeps its permissions")
        self.assertEqual([p.name for p in self.cache.iterdir() if p.name.startswith(".")], [], "no temp file left")

    def test_classes_moved_into_modules_are_found(self):
        f = FixtureFetcher(extra={"/4.8-stable/modules/gridmap/doc_classes/MovedNode.xml":
                                  fix("Timer.xml").replace('name="Timer"', 'name="MovedNode"')})
        data = G.fetch(classes=["MovedNode"], cache_dir=self.cache, fetcher=f, manual_pages=[], tools=False)
        self.assertIn("MovedNode", data["classes"])
        self.assertIn("/modules/gridmap/doc_classes/MovedNode.xml", data["urls"]["class:MovedNode"])
        facts = G.build_facts(data, report={})
        self.assertIn("/modules/gridmap/", facts[0]["source"]["file"])

    def test_network_down_raises_instead_of_looking_empty(self):
        def down(url):
            raise urllib.error.URLError("proxy refused")
        with self.assertRaises(urllib.error.URLError):
            G.fetch(classes=["Timer"], cache_dir=self.cache, fetcher=down, manual_pages=[GUIDE], tools=False)
        # Some files missing and some errors: the errors are recorded, the rest is returned.
        def flaky(url):
            if "Timer" in url:
                return fix("Timer.xml")
            raise urllib.error.URLError("timeout")
        data = G.fetch(classes=["Timer", "Node3D"], cache_dir=self.cache, fetcher=flaky, manual_pages=[], tools=False)
        self.assertEqual(list(data["classes"]), ["Timer"])
        self.assertEqual([e["what"] for e in data["errors"]], ["class Node3D"])

    def test_all_classes_through_a_clone(self):
        def cloner(version, dest):
            self.assertEqual(version, "4.8-stable")
            for sub, names in (("doc/classes", ["Timer", "Node3D"]), ("modules/gdscript/doc_classes", ["@GDScript"])):
                d = Path(dest) / sub
                d.mkdir(parents=True)
                for n in names:
                    shutil.copyfile(FIX / f"{n}.xml", d / f"{n}.xml")
            return Path(dest)
        data = G.fetch(classes="all", cache_dir=self.cache, fetcher=FixtureFetcher(), cloner=cloner, manual_pages=[],
                       tools=False)
        self.assertEqual(sorted(data["classes"]), ["@GDScript", "Node3D", "Timer"])
        again = G.fetch(classes="all", cache_dir=self.cache, fetcher=FixtureFetcher(),
                        cloner=lambda *a: self.fail("cloned twice"), manual_pages=[], tools=False)
        self.assertEqual(sorted(again["classes"]), ["@GDScript", "Node3D", "Timer"])
        # Each class's link points where its file really is, from the clone and from the cache alike.
        for d in (data, again):
            self.assertTrue(d["urls"]["class:@GDScript"].endswith("/4.8-stable/modules/gdscript/doc_classes/%40GDScript.xml"),
                            d["urls"]["class:@GDScript"])
            self.assertTrue(d["urls"]["class:Timer"].endswith("/4.8-stable/doc/classes/Timer.xml"))
        facts = G.build_facts(again, report={})
        gd = next(f for f in facts if f["subject"] == "@GDScript")
        self.assertIn("/modules/gdscript/doc_classes/", gd["source"]["file"])

    def test_a_captive_portal_page_is_never_cached(self):
        portal = "<!DOCTYPE html><html><body>Please log in to the hotel Wi-Fi</body></html>"
        with self.assertRaises(ValueError) as cm:
            G.fetch(classes=["Timer"], cache_dir=self.cache, fetcher=lambda url: portal, manual_pages=[GUIDE])
        self.assertIn("HTML page", str(cm.exception))
        self.assertEqual([p for p in self.cache.rglob("*") if p.is_file()], [], "nothing was cached")
        # Some files fine, one replaced by a portal page: that one is an error (not missing), the rest is kept.
        f = FixtureFetcher(extra={"/doc/classes/Node3D.xml": portal, GUIDE: portal})
        data = G.fetch(classes=["Timer", "Node3D"], cache_dir=self.cache, fetcher=f, manual_pages=[GUIDE, BASICS],
                       tools=True)
        self.assertEqual(sorted(data["classes"]), ["Timer"])
        self.assertEqual((data["failed_classes"], data["missing_classes"]), (["Node3D"], []))
        self.assertEqual((data["manual_failed"], sorted(data["manual"])), ([GUIDE], [BASICS]))
        self.assertTrue(all("HTML page" in e["error"] for e in data["errors"]), data["errors"])
        # The network is fine again: the files that failed are downloaded, not read from a poisoned cache.
        again = G.fetch(classes=["Timer", "Node3D"], cache_dir=self.cache, fetcher=FixtureFetcher(),
                        manual_pages=[GUIDE, BASICS], tools=True)
        self.assertEqual(sorted(again["classes"]), ["Node3D", "Timer"])
        self.assertIn(GUIDE, again["manual"])
        self.assertEqual(again["errors"], [])
        self.assertEqual(list(self.cache.rglob("*.tmp")), [], "writes are atomic: no temporary files left")

    def test_other_wrong_content_is_rejected(self):
        wrong = {"/doc/classes/Timer.xml": fix("Node3D.xml"),                 # another class's page
                 "/doc/classes/Vector3.xml": "<Error><Code>AccessDenied</Code></Error>",
                 G.TOOL_FILES[0]: "Rate limit exceeded. Try again later.",
                 BASICS: ""}
        data = G.fetch(classes=["Timer", "Vector3", "Node3D"], cache_dir=self.cache, fetcher=FixtureFetcher(wrong),
                       manual_pages=[BASICS, GUIDE], tools=True)
        self.assertEqual(sorted(data["classes"]), ["Node3D"])
        self.assertEqual(sorted(data["failed_classes"]), ["Timer", "Vector3"])
        self.assertEqual(data["tools_failed"], [G.TOOL_FILES[0]])
        self.assertEqual(data["manual_failed"], [BASICS])
        errors = " | ".join(e["error"] for e in data["errors"])
        for bit in ("for 'Node3D', not 'Timer'", "root element <Error>", "no 'RenamesMap3To4'", "empty file"):
            self.assertIn(bit, errors)

    def test_a_bad_cached_file_is_dropped_and_refresh_downloads_again(self):
        G.fetch(classes=["Timer"], cache_dir=self.cache, fetcher=FixtureFetcher(), manual_pages=[GUIDE], tools=False)
        cached = self.cache / "4.8-stable" / "classes" / "Timer.xml"
        cached.write_text("<html><body>junk from before the fix</body></html>")
        f = FixtureFetcher()
        data = G.fetch(classes=["Timer"], cache_dir=self.cache, fetcher=f, manual_pages=[GUIDE], tools=False)
        self.assertEqual(G.parse_class(data["classes"]["Timer"])["name"], "Timer")
        self.assertEqual([d["what"] for d in data["cache_dropped"]], ["class Timer"])
        self.assertEqual((data["downloaded"], data["from_cache"]), (1, 1))
        self.assertIn("<class", cached.read_text())
        # refresh=True asks for every file again, and overwrites the cache.
        f = FixtureFetcher()
        data = G.fetch(classes=["Timer"], cache_dir=self.cache, fetcher=f, manual_pages=[GUIDE], tools=False,
                       refresh=True)
        self.assertEqual((data["downloaded"], data["from_cache"], len(f.calls)), (2, 0, 2))
        # refresh with the network down falls back to the good cached copies, and says so.
        def down(url):
            raise urllib.error.URLError("offline")
        data = G.fetch(classes=["Timer"], cache_dir=self.cache, fetcher=down, manual_pages=[GUIDE], tools=False,
                       refresh=True)
        self.assertEqual((sorted(data["classes"]), sorted(data["manual"])), (["Timer"], [GUIDE]))
        self.assertEqual(len(data["errors"]), 2)
        # seed_pack passes refresh on.
        store = PackStore([self.cache.parent / (self.cache.name + "-packs")])
        f = FixtureFetcher()
        G.seed_pack(store, classes=["Timer"], fetcher=f, cache_dir=self.cache, refresh=True, report={})
        self.assertTrue(any(u.endswith("/doc/classes/Timer.xml") for u in f.calls))

    def test_names_and_paths_cannot_leave_the_cache(self):
        outside = self.cache.parent / f"{self.cache.name}-secret.txt"
        outside.write_text("TOP SECRET API KEY=abc123")
        rel = os.path.relpath(outside, self.cache / "4.8-stable" / "manual")
        f = FixtureFetcher()
        data = G.fetch(classes=["Timer", "../../../written_outside", "Camera 3D"], cache_dir=self.cache, fetcher=f,
                       manual_pages=[GUIDE, rel, "/etc/passwd", "tutorials/../../x.rst"], tools=False)
        self.assertEqual(sorted(data["classes"]), ["Timer"])
        self.assertEqual(data["failed_classes"], ["../../../written_outside", "Camera 3D"])
        self.assertEqual(sorted(data["manual_failed"]), sorted([rel, "/etc/passwd", "tutorials/../../x.rst"]))
        self.assertNotIn("TOP SECRET", json.dumps(data))
        self.assertFalse(any("written_outside" in u or "secret" in u or "passwd" in u for u in f.calls), f.calls)
        self.assertFalse(list(self.cache.parent.glob("written_outside*")))
        self.assertTrue(any("Not a class name" in e["error"] for e in data["errors"]))
        self.assertTrue(any("Not a manual page path" in e["error"] for e in data["errors"]))

    def test_a_single_class_name_as_a_string(self):
        f = FixtureFetcher()
        data = G.fetch(classes="Timer", cache_dir=self.cache, fetcher=f, manual_pages=[], tools=False)
        self.assertEqual(list(data["classes"]), ["Timer"])
        self.assertEqual(data["missing_classes"], [])
        self.assertEqual(len(f.calls), 1, f.calls)
        data = G.fetch(classes="Timer, Node3D Timer", cache_dir=self.cache, fetcher=FixtureFetcher(), manual_pages=[],
                       tools=False)
        self.assertEqual(sorted(data["classes"]), ["Node3D", "Timer"], "split at commas and spaces, once each")

    def test_download_errors_are_not_missing_pages(self):
        def flaky(url):
            if "Timer" in url:
                return fix("Timer.xml")
            raise urllib.error.URLError("timed out")
        data = G.fetch(classes=["Timer", "Node3D"], cache_dir=self.cache, fetcher=flaky, manual_pages=[], tools=False)
        self.assertEqual((data["missing_classes"], data["failed_classes"]), ([], ["Node3D"]))
        store = PackStore([self.cache.parent / (self.cache.name + "-packs")])
        rep = {}
        pack = G.seed_pack(store, data=data, report=rep)
        self.assertTrue(any("couldn't be downloaded" in n and "Node3D" in n for n in rep["notes"]), rep["notes"])
        self.assertFalse(any("not found" in n for n in rep["notes"]), rep["notes"])
        info = pack.meta["godot_docs"]
        self.assertEqual((info["missing_classes"], info["failed_classes"]), ([], ["Node3D"]))
        self.assertTrue(info["errors"] and "timed out" in info["errors"][0]["error"])

    def test_docs_branch(self):
        self.assertEqual(G.docs_branch("4.8-stable"), "4.8")
        self.assertEqual(G.docs_branch("4.8.1-stable", heads=["4.7", "4.8", "stable"]), "4.8")
        self.assertEqual(G.docs_branch("4.9-stable", heads=["4.8", "stable", "master"]), "stable")
        with self.assertRaises(ValueError):
            G.minor("stable")


class SeedPackTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="gd-seed-"))
        self.store = PackStore([self.tmp / "packs"])
        self.cache = self.tmp / "cache"

    def tearDown(self):
        shutil.rmtree(self.tmp, ignore_errors=True)

    def seed(self, **kw):
        rep = {}
        kw.setdefault("classes", list(CLASSES))
        pack = G.seed_pack(self.store, fetcher=FixtureFetcher(), cache_dir=self.cache, report=rep, **kw)
        return pack, rep

    def snapshot(self, pack):
        return {str(p.relative_to(pack.path)): hashlib.sha1(p.read_bytes()).hexdigest()
                for p in sorted(pack.path.rglob("*")) if p.is_file()}

    def test_seed_writes_facts_sources_attribution_and_tests(self):
        pack, rep = self.seed()
        self.assertEqual(pack.name, "Godot 4.8 (official docs)")
        self.assertEqual(pack.meta["attribution"], {"class reference": "MIT, Godot Engine contributors",
                                                    "manual": "CC BY 3.0, Juan Linietsky, Ariel Manzur and the Godot community"})
        self.assertEqual(pack.meta["license"], "MIT / CC BY 3.0 (attribution in pack.json)")
        self.assertNotIn("personal-copy", pack.meta["license"])
        info = pack.meta["godot_docs"]
        self.assertEqual(info["version"], "4.8-stable")
        self.assertEqual(rep["fetch"]["missing_classes"], [])
        self.assertEqual(rep["fetch"]["classes"], sorted(CLASSES))
        self.assertGreater(rep["facts_read_twice"], 0, "KinematicBody → CharacterBody3D is in the guide and the tool")
        self.assertIn(GUIDE, info["manual_pages"])
        self.assertIn("tutorials/2d/2d_movement.rst", info["manual_missing"])
        facts = pack.facts()
        self.assertEqual(len(facts), rep["facts_added"])
        self.assertTrue(all(f["status"] == "confirmed" and f["source"]["kind"] == "doc" for f in facts))
        self.assertTrue(all(f["tags"][:2] == ["godot", "4.8"] for f in facts))
        subjects = {f["subject"] for f in facts}
        for s in ("CharacterBody3D", "CharacterBody3D.move_and_slide", "Vector3.FORWARD", "@onready", "Area3D",
                  "Node3D.position", "Camera3D.far"):
            self.assertIn(s, subjects)
        sources = pack.sources()
        names = {recs[0]["name"] for recs in sources.values()}
        self.assertIn(f"Godot docs 4.8: {TRANSFORMS}", names)
        rec = next(r for recs in sources.values() for r in recs if r.get("page_path") == TRANSFORMS and r["part"] == 1)
        self.assertEqual((rec["heading"], rec["license"]), ("Obtaining information", "CC BY 3.0"))
        probes = pack.probes()
        self.assertEqual(len(probes), rep["probes"])
        self.assertTrue(pack.regression(), "the built-in regression set is written too")
        self.assertEqual(pack.meta["controls"]["seed"], 1)
        self.assertTrue(set(pack.meta["controls"]["fact_ids"]) <= pack_controls(pack))

    def test_rerun_is_idempotent_and_keeps_rejections(self):
        pack, rep = self.seed()
        before, version = self.snapshot(pack), pack.version
        pack2, rep2 = self.seed()
        self.assertEqual(pack2.path, pack.path, "the same pack is updated, not a second one made")
        self.assertEqual(rep2["facts_added"], 0)
        self.assertEqual(rep2["facts_already_there"], rep["facts_added"])
        self.assertEqual(pack2.version, version, "nothing changed, so nothing was written")
        self.assertEqual(self.snapshot(pack2), before)
        self.assertEqual(len(self.store.list()), 1)
        # A fact you reject stays rejected, and its probe goes (only confirmed facts are tested).
        victim = next(f for f in pack.facts() if f["subject"] == "CharacterBody3D.velocity")
        pack.reject([victim["id"]], by="user")
        pack3, rep3 = self.seed()
        self.assertEqual(rep3["facts_added"], 0)
        self.assertEqual(pack3.fact(victim["id"])["status"], "rejected")
        self.assertNotIn(victim["id"], {p["fact_id"] for p in pack3.probes()})

    def test_rerun_adds_only_new_facts(self):
        _, rep1 = self.seed(classes=["CharacterBody3D"])
        pack, rep2 = self.seed(classes=["CharacterBody3D", "Timer"])
        timer = G.facts_from_class(G.parse_class(fix("Timer.xml")))
        self.assertEqual(rep2["facts_added"], len(timer))
        self.assertGreater(rep2["facts_already_there"], 0)
        self.assertTrue(any(p["fact_id"] == timer[0]["id"] for p in pack.probes()), "probes cover the new facts")

    def manual_seed(self, **kw):
        from periscope.packs import godot_manual as M
        style = "tutorials/scripting/gdscript/gdscript_styleguide.rst"
        page = (HERE / "fixtures" / "godot_manual" / "gdscript_styleguide.rst").read_text(encoding="utf-8")
        data = {"version": "4.8-stable", "branch": "4.8", "pages": {style: page}, "missing": [], "errors": [],
                "urls": {}, "discovered": [], "from_cache": 0, "downloaded": 0}
        return M.seed_manual(self.store, data=data, checker=False, **kw)

    def docs_controls_agree(self, pack, seed, control_frac):
        """godot_docs' own record matches the controls of its probes and the picks for that seed."""
        own = pack.meta["godot_docs"]["controls"]
        self.assertEqual((own["seed"], own["control_frac"]), (seed, control_frac))
        flagged = {p["fact_id"] for p in pack.probes() if p.get("recipe") == G.PROBE_RECIPE and p.get("control")}
        self.assertLessEqual(flagged, set(own["fact_ids"]), "every control probe is a recorded control")
        ours = [f for f in pack.facts() if f.get("added_by") == G.ADDED_BY and isinstance(f.get("godot"), dict)]
        rep = {}
        G.probes_from_facts(ours, seed=seed, control_frac=control_frac, report=rep)
        self.assertEqual(sorted(own["fact_ids"]), sorted(rep["controls"]), "drawn with this seed, as a fresh run is")
        return set(own["fact_ids"])

    def test_reseeding_with_another_seed_keeps_other_seeders_controls(self):
        pack, _ = self.seed(seed=1, control_frac=0.1)
        docs1 = set(pack.meta["controls"]["fact_ids"])          # only the docs have seeded: all theirs
        self.assertTrue(docs1)
        pack = self.manual_seed(seed=3, control_frac=0.5)
        manual = set(pack.meta["godot_manual"]["controls"]["fact_ids"])
        self.assertTrue(manual)
        # A control another seeder recorded with no probe at all (as tests_build.build_tests can).
        ctl = pack.meta["controls"]
        pack.set_meta(by="user", controls={**ctl, "fact_ids": sorted(set(ctl["fact_ids"]) | {"fx-other-module"})})
        self.assertEqual(set(pack.meta["controls"]["fact_ids"]), docs1 | manual | {"fx-other-module"})
        manual_probes = sorted((p for p in pack.probes() if p.get("recipe") == "godot-manual-v1"),
                               key=lambda p: p["id"])

        pack, rep = self.seed(seed=2, control_frac=0.5)
        self.assertEqual((manual | {"fx-other-module"}) - set(pack.meta["controls"]["fact_ids"]), set(),
                         "the manual's and the other module's controls survive in pack.json")
        docs2 = self.docs_controls_agree(pack, 2, 0.5)
        self.assertNotEqual(docs2, docs1, "the docs' own controls were drawn again")
        self.assertEqual(set(pack.meta["controls"]["fact_ids"]), docs2 | manual | {"fx-other-module"},
                         "nothing else is there: the docs' old picks are gone")
        self.assertTrue(manual | {"fx-other-module"} <= pack_controls(pack))
        self.assertEqual(sorted((p for p in pack.probes() if p.get("recipe") == "godot-manual-v1"),
                                key=lambda p: p["id"]), manual_probes, "the manual's probes are untouched")
        # pack.json's seed was the docs' own (they seeded first), so it follows the docs.
        self.assertEqual((pack.meta["controls"]["seed"], pack.meta["controls"]["control_frac"]), (2, 0.5))
        self.assertTrue(any("drawn again with seed 2" in n for n in rep["notes"]), rep["notes"])
        self.assertEqual(pack.meta["godot_manual"]["controls"]["fact_ids"], sorted(manual))

        # Reruns of both, with their own seeds, leave the pack alone.
        version = pack.version
        self.assertEqual(self.seed(seed=2, control_frac=0.5)[0].version, version)
        self.assertEqual(self.manual_seed(seed=3, control_frac=0.5).version, version)
        self.assertEqual(self.seed(seed=2, control_frac=0.5)[0].version, version)

    def test_a_seed_another_seeder_recorded_is_kept(self):
        pack = self.manual_seed(seed=3, control_frac=0.5)
        manual = set(pack.meta["godot_manual"]["controls"]["fact_ids"])
        pack, _ = self.seed(seed=1, control_frac=0.1)
        self.assertEqual(manual - set(pack.meta["controls"]["fact_ids"]), set(), "the manual's controls survive")
        self.assertEqual((pack.meta["controls"]["seed"], pack.meta["controls"]["control_frac"]), (3, 0.5),
                         "the manual seeded first: pack.json keeps its seed")
        docs1 = self.docs_controls_agree(pack, 1, 0.1)
        self.assertEqual(set(pack.meta["controls"]["fact_ids"]), manual | docs1)
        pack, _ = self.seed(seed=2, control_frac=0.3)
        docs2 = self.docs_controls_agree(pack, 2, 0.3)
        self.assertEqual((pack.meta["controls"]["seed"], pack.meta["controls"]["control_frac"]), (3, 0.5))
        self.assertEqual(set(pack.meta["controls"]["fact_ids"]), manual | docs2)

    def test_a_pack_seeded_before_the_docs_recorded_their_own_controls(self):
        pack = self.manual_seed(seed=3, control_frac=0.5)
        manual = set(pack.meta["godot_manual"]["controls"]["fact_ids"])
        pack, _ = self.seed(seed=1, control_frac=0.1)
        docs1 = self.docs_controls_agree(pack, 1, 0.1)
        # As an earlier version left it: no godot_docs.controls, the docs' seed at the top of pack.json.
        info = {k: v for k, v in pack.meta["godot_docs"].items() if k != "controls"}
        pack.set_meta(by="user", godot_docs=info, controls={**pack.meta["controls"], "seed": 1, "control_frac": 0.1})
        pack, _ = self.seed(seed=2, control_frac=0.5)
        docs2 = self.docs_controls_agree(pack, 2, 0.5)
        self.assertEqual(set(pack.meta["controls"]["fact_ids"]), manual | docs2,
                         "the docs' own facts' controls are told apart by who wrote the fact")
        self.assertTrue(docs1 - docs2, "some of the old picks were dropped")

    def seed_with(self, extra: dict[str, str], **kw):
        """seed_pack with the fixtures plus `extra` ({url path suffix: text}), downloading afresh."""
        rep = {}
        pack = G.seed_pack(self.store, fetcher=FixtureFetcher(extra), cache_dir=self.cache, report=rep,
                           classes=list(CLASSES), refresh=True, **kw)
        return pack, rep

    def source_names(self, pack):
        return {recs[0]["name"] for recs in pack.sources().values() if recs}

    def test_a_page_the_manual_holds_cleaned_is_not_stored_raw_again(self):
        from periscope.packs import godot_manual as M
        style = "tutorials/scripting/gdscript/gdscript_styleguide.rst"
        style_text = (HERE / "fixtures" / "godot_manual" / "gdscript_styleguide.rst").read_text(encoding="utf-8")
        pack = self.manual_seed()
        self.assertIn(M.manual_source_name(style), self.source_names(pack))
        # Cleaned copies of the GDScript reference and of the upgrade guide (which docs facts quote).
        for path in (BASICS, GUIDE):
            pack.add_source(M.manual_source_name(path), [{"part": 0, "heading": "", "text": "cleaned"}],
                            by=M.ADDED_BY)
        pack, rep = self.seed_with({"/" + style: style_text})
        self.assertIn(style, pack.meta["godot_docs"]["manual_pages"], "the page was fetched")
        names = self.source_names(pack)
        self.assertNotIn(f"Godot docs 4.8: {style}", names, "the manual's cleaned copy is enough")
        self.assertEqual(rep["counts"]["manual pages godot_manual holds cleaned and no docs fact quotes (raw copy "
                                       "not stored)"], 1)
        for path in (BASICS, GUIDE, TRANSFORMS):
            self.assertIn(f"Godot docs 4.8: {path}", names, path)
        self.assertTrue(any((f.get("source") or {}).get("file") == G.manual_url(GUIDE, "4.8") for f in pack.facts()),
                        "docs facts quote the guide")
        version = pack.version
        self.assertEqual(self.seed_with({"/" + style: style_text})[0].version, version, "a rerun changes nothing")

    def test_a_raw_copy_stored_before_is_kept_up_to_date(self):
        from periscope.packs import godot_manual as M
        pack, _ = self.seed()
        pack.add_source(M.manual_source_name(TRANSFORMS), [{"part": 0, "heading": "", "text": "cleaned"}],
                        by=M.ADDED_BY)
        changed = fix("using_transforms.rst") + "\nA new closing paragraph about transforms.\n"
        pack, _ = self.seed_with({"/" + TRANSFORMS: changed})
        raw = next(recs for recs in pack.sources().values() if recs[0]["name"] == f"Godot docs 4.8: {TRANSFORMS}")
        self.assertIn("A new closing paragraph about transforms.", " ".join(r["text"] for r in raw))

    def test_other_probes_are_kept(self):
        pack, _ = self.seed()
        mine = {"id": "p-mine", "fact_id": None, "family": "locality", "question": "Name a colour.", "expect": [],
                "reject": [], "control": False, "recipe": "probe-v1", "seed": 7}
        pack.write_tests(pack.probes() + [mine], pack.regression(), by="user")
        pack2, _ = self.seed()
        self.assertIn("p-mine", {p["id"] for p in pack2.probes()})
        self.assertEqual(sum(p["id"] == "p-mine" for p in pack2.probes()), 1)

    def test_export_is_allowed_for_official_docs(self):
        pack, _ = self.seed()
        out = self.store.export(pack.slug, self.tmp / "out")
        self.assertTrue(Path(out).is_file())

    def test_a_fact_you_edited_is_left_as_you_have_it(self):
        pack, _ = self.seed()
        f = next(x for x in pack.facts() if x["subject"] == "CharacterBody3D.move_and_slide")
        pack.update_fact(f["id"], by="user", object="move_and_slide() -> bool  # call once per physics frame")
        g = next(x for x in pack.facts() if x["subject"] == "Timer.timeout")
        pack.update_fact(g["id"], by="user", statement="Timer's timeout signal fires when the countdown ends.")
        pack2, rep = self.seed()
        ids = collections.Counter(x["id"] for x in pack2.all_facts())
        self.assertEqual([k for k, v in ids.items() if v > 1], [], "no second fact under the same id")
        self.assertEqual(rep["facts_added"], 0)
        self.assertEqual(sorted(rep["facts_edited_kept"]), sorted([f["id"], g["id"]]))
        self.assertEqual(pack2.fact(f["id"])["object"], "move_and_slide() -> bool  # call once per physics frame")
        self.assertEqual(pack2.fact(g["id"])["statement"], "Timer's timeout signal fires when the countdown ends.")
        self.assertFalse({f["id"], g["id"]} & {p["fact_id"] for p in pack2.probes()},
                         "no rule-made question for a fact you changed")
        self.assertEqual(pack2.reject([f["id"]], by="user"), 1, "rejecting it rejects one fact")

    def test_personal_copy_packs_keep_their_licence(self):
        # A pack marked the way books.mark_personal_copy marks it.
        books = self.store.create("My Godot books")
        books.set_meta(by="books", license="personal-copy", contains_personal_copies=True,
                       personal_copies=[{"title": "Some Book"}], attribution={"Some Book": "personal copy"})
        with self.assertRaises(ValueError) as cm:
            G.seed_pack(self.store, name="My Godot books", data=fixture_data())
        self.assertIn("into_existing=True", str(cm.exception))
        self.assertEqual(self.store.get(books.slug).facts(), [], "nothing was written into it")
        rep = {}
        G.seed_pack(self.store, name="My Godot books", data=fixture_data(), into_existing=True, report=rep)
        books = self.store.get(books.slug)
        self.assertEqual(books.meta["license"], "personal-copy")
        self.assertTrue(books.meta["contains_personal_copies"])
        self.assertEqual(books.meta["attribution"]["Some Book"], "personal copy", "attribution is added to, not replaced")
        self.assertEqual(books.meta["attribution"]["manual"], G.ATTRIBUTION["manual"])
        self.assertTrue(any("personal copies" in n for n in rep["notes"]))
        with self.assertRaises(PermissionError):
            self.store.export(books.slug, self.tmp / "out")
        self.assertTrue(Path(self.store.export(books.slug, self.tmp / "out", force=True)).is_file())
        # A pack marked by its licence only: still refused after seeding, and now says so explicitly too.
        hand = self.store.create("Hand-marked")
        hand.set_meta(by="user", license="personal-copy")
        G.seed_pack(self.store, name="Hand-marked", data=fixture_data(), into_existing=True)
        hand = self.store.get(hand.slug)
        self.assertEqual((hand.meta["license"], hand.meta["contains_personal_copies"]), ("personal-copy", True))
        with self.assertRaises(PermissionError):
            self.store.export(hand.slug, self.tmp / "out")
        # Another licence you chose is kept as well.
        mine = self.store.create("Mine")
        mine.set_meta(by="user", license="CC0")
        G.seed_pack(self.store, name="Mine", data=fixture_data(), into_existing=True)
        self.assertEqual(self.store.get(mine.slug).meta["license"], "CC0")
        # Books added to the docs pack later: a rerun doesn't take the mark away.
        pack, _ = self.seed()
        pack.set_meta(by="books", contains_personal_copies=True)
        pack, _ = self.seed()
        self.assertTrue(pack.meta["contains_personal_copies"])
        with self.assertRaises(PermissionError):
            self.store.export(pack.slug, self.tmp / "out")

    def test_a_pack_of_your_own_with_the_same_name_is_not_seeded_into(self):
        own = self.store.create(G.PACK_NAME, description="my notes")
        own.add_facts([{"subject": "me", "relation": "likes", "object": "Godot", "statement": "I like Godot."}])
        with self.assertRaises(ValueError):
            self.seed()
        self.assertEqual(len(self.store.get(own.slug).all_facts()), 1)
        self.assertEqual(len(self.store.list()), 1)

    def test_two_runs_at_once_make_one_pack(self):
        errors = []

        def run():
            try:
                G.seed_pack(self.store, data=fixture_data(), report={})
            except Exception as e:      # noqa: BLE001
                errors.append(e)
        threads = [threading.Thread(target=run) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(120)
        self.assertEqual(errors, [])
        self.assertEqual([p.name for p in self.store.list()], [G.PACK_NAME])
        pack = self.store.list()[0]
        ids = [f["id"] for f in pack.all_facts()]
        self.assertEqual(len(ids), len(set(ids)))

    def test_a_pack_from_an_earlier_version_is_brought_up_to_date(self):
        pack, _ = self.seed()
        allf = pack.all_facts()
        for f in allf:                       # no fingerprints yet, as an earlier version wrote them
            f["godot"].pop("made", None)
            f["godot"].pop("origin", None)
        y = next(f for f in allf if f["godot"].get("old") == "yield")
        y["statement"] = ("In Godot 4 GDScript, `await` replaces Godot 3's `yield`: `yield(this, \"timeout\")` becomes "
                          "`await this.timeout` (you await the signal itself).")
        mine = next(f for f in allf if f["subject"] == "Node3D.look_at")
        mine["statement"] = "look_at turns the node so its -Z axis faces the target (my wording)."
        legacy = {"subject": "Transform3D.IDENTITY", "relation": "constant",
                  "object": "IDENTITY = Transform3D(1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0)",
                  "statement": "In Godot 4.8, the Transform3D constant `IDENTITY = Transform3D(1, 0, 0, 0, 1, 0, 0, 0, "
                               "1, 0, 0, 0)`: The identity Transform3D.", "kind": "new", "status": "confirmed",
                  "added_by": "godot-docs", "godot": {"type": "constant", "class": "Transform3D"}}
        legacy["id"] = G._fact_id(legacy)
        tool = G.rename_fact("GradientTexture", "GradientTexture2D", "class")
        tool.update(status="confirmed", added_by="godot-docs")
        tool["godot"].pop("made", None)
        pack._write_jsonl("facts.jsonl", allf + [legacy, tool])
        pack.meta.setdefault("history", []).append({"at": "2026-12-01T00:00:00Z", "by": "user",
                                                    "what": f"changed fact {mine['id']}: statement"})
        pack.touch("test", "as an earlier version left it")
        pack2, rep = self.seed()
        self.assertEqual(sorted(rep["facts_withdrawn"]), sorted([legacy["id"], tool["id"]]))
        self.assertEqual(pack2.fact(legacy["id"])["status"], "rejected")
        self.assertEqual(pack2.fact(tool["id"])["status"], "rejected")
        self.assertIn("now written as GDScript", pack2.fact(legacy["id"])["godot"]["withdrawn"])
        self.assertIn("`await $Timer.timeout`", pack2.fact(y["id"])["statement"], "wording brought up to date")
        self.assertEqual(pack2.fact(mine["id"])["statement"], mine["statement"], "your edit is kept")
        self.assertGreater(rep["facts_refreshed"], 0)
        self.assertIn(legacy["id"], pack2.meta["godot_docs"]["withdrawn"])
        # A rerun changes nothing, and a withdrawn fact you confirm again stays confirmed.
        version = pack2.version
        pack3, rep3 = self.seed()
        self.assertEqual((rep3["facts_added"], rep3["facts_refreshed"], rep3["facts_withdrawn"]), (0, 0, []))
        self.assertEqual(pack3.version, version)
        pack3.confirm([legacy["id"]], by="user")
        pack4, _ = self.seed()
        self.assertEqual(pack4.fact(legacy["id"])["status"], "confirmed")

    def test_reseeding_rewords_facts_in_place(self):
        """A pack seeded by an earlier version (a statement ending on "…in three ways:", a table row's span with its
        padding evened out) is brought up to date by a reseed: the same facts, reworded, not new ones beside them."""
        pack, _ = self.seed()
        allf = pack.all_facts()
        rng = next(f for f in allf if f["subject"] == "@GDScript.range")
        new_statement = rng["statement"]
        self.assertTrue(new_statement.endswith("`range(b: int, n: int, s: int)`."), new_statement)
        rng["statement"] = ("In Godot 4.8, the @GDScript method `range(...) -> Array`: Returns an array with the given "
                            "range. range() can be called in three ways:")
        kb = next(f for f in allf if f["godot"].get("old") == "KinematicBody" and f["godot"].get("origin") == "guide")
        good_span = kb["source"]["span"]
        kb["source"] = {**kb["source"], "span": "| KinematicBody | CharacterBody3D |"}
        for f in (rng, kb):              # fingerprinted as the earlier version wrote them (not edited by you)
            f["godot"]["made"] = G._made(f)
        pack._write_jsonl("facts.jsonl", allf)
        n = len(pack.all_facts())
        pack2, rep = self.seed()
        self.assertEqual(rep["facts_added"], 0, "nothing added beside the old wording")
        self.assertEqual(rep["facts_refreshed"], 2)
        self.assertEqual(len(pack2.all_facts()), n)
        self.assertEqual(pack2.fact(rng["id"])["statement"], new_statement)
        self.assertEqual(pack2.fact(kb["id"])["source"]["span"], good_span)
        self.assertEqual(len([f for f in pack2.all_facts() if f["subject"] == "@GDScript.range"]), 1)

    def test_works_offline_from_the_cache(self):
        self.seed()

        def down(url):
            raise urllib.error.URLError("offline")
        rep = {}
        pack = G.seed_pack(self.store, classes=list(CLASSES), fetcher=down, cache_dir=self.cache, report=rep)
        self.assertEqual(rep["facts_added"], 0)
        self.assertGreater(len(pack.facts()), 50)


# ====================================================================================== the real engine


def godot_bin() -> str | None:
    p = os.environ.get("GODOT_BIN")
    return p if p and Path(p).is_file() and os.access(p, os.X_OK) else None


# Declarations the Godot 4 snippets in CONVERTER_CHANGES' statements refer to, and the places a snippet can sit: a
# class member, a statement in a function, a statement in a child class's method, a member of a child class.
_PRELUDE = """extends CharacterBody3D
signal A
var abc: Node
var B: Object
var C := "m"
var a := true
func get_function(): return Vector2()
func set_function(_v): pass
func _on_pressed(): pass
class Base:
\tfunc jump(): pass
\tfunc _init(_p_x: int = 0): pass
"""
_CONTEXTS = (lambda c: _PRELUDE + c + "\n",
             lambda c: _PRELUDE + "func _t():\n\t" + c + "\n",
             lambda c: _PRELUDE + "class Child extends Base:\n\tfunc jump():\n\t\t" + c + "\n",
             lambda c: _PRELUDE + "class Child2 extends Base:\n\t" + c + "\n")


# Godot 3 code that still parses in Godot 4 but calls something Godot 4 doesn't have: checked through ClassDB.
GODOT3_API_GONE = {"get_tree().set_input_as_handled()": ("SceneTree", "set_input_as_handled")}


def snippets(statement: str) -> list[str]:
    """The code in a statement's backticks, leaving out bare names (`await`, `@tool`, `velocity`) and bare method
    references (`connect()`, `JSON.stringify()`): those are names, not code to parse."""
    return [c for c in re.findall(r"`([^`]+)`", statement)
            if not re.fullmatch(r"@?\w+", c) and not re.fullmatch(r"[\w.]+\(\)", c)]


@unittest.skipUnless(godot_bin(), "set GODOT_BIN to a Godot 4.x binary to run these")
class GodotEngineTest(unittest.TestCase):
    """The rendered signatures and the Godot 4 code in the facts, checked by Godot itself (--check-only)."""

    def setUp(self):
        self.proj = Path(tempfile.mkdtemp(prefix="gd-proj-"))
        (self.proj / "project.godot").write_text('config_version=5\n\n[application]\nconfig/name="docs-test"\n')
        self.n = 0

    def tearDown(self):
        shutil.rmtree(self.proj, ignore_errors=True)

    def check(self, name: str, code: str) -> subprocess.CompletedProcess:
        (self.proj / name).write_text(code)
        return subprocess.run([godot_bin(), "--headless", "--path", str(self.proj), "--check-only", "--script",
                               f"res://{name}"], capture_output=True, text=True, timeout=120)

    def parses(self, code: str) -> bool:
        """Whether `code` parses in one of the contexts."""
        for ctx in _CONTEXTS:
            self.n += 1
            if self.check(f"s{self.n}.gd", ctx(code)).returncode == 0:
                return True
        return False

    def test_signatures_are_valid_gdscript(self):
        lines = ["extends Node", ""]
        n = 0
        for cname in CLASSES:
            for m in G.parse_class(fix(f"{cname}.xml"))["methods"]:
                if "vararg" in m["qualifiers"] or m.get("deprecated") is not None:
                    continue
                n += 1
                sig = G.signature(m, "method", name=f"f{n}_{m['name'].lstrip('_')}")
                ret = m["return"]
                body = ["pass"] if ret == "void" else [f"var r: {ret}", "return r"]
                lines += [f"func {sig}:"] + [f"\t{b}" for b in body] + [""]
        r = self.check("sigs.gd", "\n".join(lines))
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])

    def test_property_and_constant_signatures_are_valid_gdscript(self):
        # Every property and constant of the fixture classes as Godot 4 declares them, as the facts show them
        # (Transform3D's basis and IDENTITY among them: the class reference's flat notation would fail here).
        lines, n = ["extends Node", ""], 0
        for cname in CLASSES:
            cls = G.parse_class(fix(f"{cname}.xml"))
            for prop in cls["properties"]:
                n += 1
                lines.append(f"var p{n}_{G.signature(prop, 'property')}")
            for k in cls["constants"]:
                n += 1
                lines.append(f"const k{n}_{G.signature(k, 'constant')}")
        self.assertGreater(n, 20)
        r = self.check("members.gd", "\n".join(lines) + "\n")
        self.assertEqual(r.returncode, 0, r.stdout[-2000:] + r.stderr[-2000:])
        # ...and the signatures in the facts' statements are exactly these.
        facts = [f for c in CLASSES for f in G.facts_from_class(G.parse_class(fix(f"{c}.xml")))]
        for f in facts:
            if f["godot"]["type"] in ("property", "constant", "method"):
                self.assertIn(f"`{f['godot']['signature']}`", f["statement"])
        # The check would catch the docs' notation.
        r = self.check("flat.gd", "extends Node\nconst T = Transform3D(1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0)\n")
        self.assertNotEqual(r.returncode, 0)

    def test_godot4_code_in_the_facts_parses_and_godot3_code_does_not(self):
        texts = {G.TOOL_FILES[1]: fix("project_converter_3_to_4.cpp"), BASICS: fix("gdscript_basics.rst")}
        built = {f["statement"] for f in G.facts_from_converter(texts, report={})}
        self.assertTrue(built <= {ch["statement"] for ch in G.CONVERTER_CHANGES})
        godot3 = {c for ch in G.CONVERTER_CHANGES for c in ch["godot3_code"]}
        checked, failed = 0, []
        for ch in G.CONVERTER_CHANGES:
            for code in snippets(ch["statement"]):
                if code in ch["godot3_code"]:
                    continue
                self.assertNotIn(code, godot3, f"{code!r} is called Godot 3 code elsewhere")
                checked += 1
                if not self.parses(code):
                    failed.append(code)
            for code in ch["godot3_code"]:
                self.assertIn(f"`{code}`", ch["statement"], "a listed Godot 3 form is one the statement shows")
                if self.parses(code) and code not in GODOT3_API_GONE:
                    failed.append(f"Godot 3 code that Godot 4 accepts: {code}")
        self.assertEqual(failed, [])
        self.assertGreaterEqual(checked, 10)
        # The Godot 3 calls that still parse name methods Godot 4.8 doesn't have (and their replacements it has).
        pairs = list(GODOT3_API_GONE.values()) + [("Viewport", "set_input_as_handled"), ("Window", "mode")]
        script = "extends SceneTree\nfunc _initialize():\n" + "".join(
            f"\tprint(\"HAS {c}.{m} \", ClassDB.class_has_method(\"{c}\", \"{m}\") or \"{m}\" in "
            f"ClassDB.class_get_property_list(\"{c}\").map(func(p): return p.name))\n" for c, m in pairs) + "\tquit()\n"
        (self.proj / "api.gd").write_text(script)
        r = subprocess.run([godot_bin(), "--headless", "--path", str(self.proj), "--script", "res://api.gd"],
                           capture_output=True, text=True, timeout=120)
        has = dict(re.findall(r"HAS (\S+) (true|false)", r.stdout))
        self.assertEqual(has, {"SceneTree.set_input_as_handled": "false", "Viewport.set_input_as_handled": "true",
                               "Window.mode": "true"}, r.stdout[-1000:] + r.stderr[-1000:])
        # The forms the upgrade tool's own comments use are not valid GDScript (which is why they aren't copied).
        for bad in ("await this.timeout", "super.func()"):
            self.assertFalse(self.parses(bad), bad)
        r = self.check("old.gd", "extends Node\nonready var label = $Label\n")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn('The "onready" keyword was removed in Godot 4', r.stdout + r.stderr)


# ====================================================================================== live (optional)


@unittest.skipUnless(os.environ.get("PERISCOPE_NET_TESTS") == "1", "set PERISCOPE_NET_TESTS=1 to fetch from GitHub")
class LiveFetchTest(unittest.TestCase):
    def test_fetch_a_real_class_and_the_guide(self):
        cache = tempfile.mkdtemp(prefix="gd-live-")
        try:
            data = G.fetch(classes=["CharacterBody3D", "TileMapLayer"], cache_dir=cache, manual_pages=[GUIDE],
                           tools=False)
            self.assertEqual(data["errors"], [])
            cls = G.parse_class(data["classes"]["CharacterBody3D"])
            self.assertIn("move_and_slide() -> bool", [m["signature"] for m in cls["methods"]])
            self.assertIn("TileMapLayer", data["classes"], "found even though it moved into a module")
            facts = G.facts_from_migration(data["manual"][GUIDE], page=GUIDE)
            self.assertEqual(by_old(facts, "KinematicBody")[0]["godot"]["new"], "CharacterBody3D")
        finally:
            shutil.rmtree(cache, ignore_errors=True)


if __name__ == "__main__":
    unittest.main()
