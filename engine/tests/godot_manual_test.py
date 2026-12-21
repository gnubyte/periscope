"""The Godot manual's best practices (periscope/packs/godot_manual.py), offline: verbatim excerpts of four Godot 4.8
manual pages live in tests/fixtures/godot_manual/ (see ATTRIBUTION.txt there), served by a stand-in fetcher.

    cd engine && .venv/bin/python -W ignore -m unittest tests/godot_manual_test.py -v

Optional:
- GODOT_BIN=/path/to/Godot_v4.8-stable_linux.x86_64: also check the code samples with the real engine (as
  fragments). Skipped, with the reason, when it's not set or not there.
- PERISCOPE_NET_TESTS=1: also ask the godot-docs repository which pages are under tutorials/best_practices/ and
  compare with the module's list.
"""
from __future__ import annotations

import collections
import json
import os
import shutil
import sys
import tempfile
import threading
import time
import unittest
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from periscope.packs import PackStore, Teacher  # noqa: E402
from periscope.packs import evaluate as E  # noqa: E402
from periscope.packs import godot as GD  # noqa: E402
from periscope.packs import godot_docs as G  # noqa: E402
from periscope.packs import godot_manual as M  # noqa: E402
from periscope.packs.extract import span_problem  # noqa: E402
from periscope.packs.pack import holds_personal_copies  # noqa: E402
from periscope.packs.teacher import TeacherError  # noqa: E402
from periscope.packs.tests_build import pack_controls  # noqa: E402
from stub_openai import StubOpenAI  # noqa: E402

FIX = HERE / "fixtures" / "godot_manual"
DOCS_FIX = HERE / "fixtures" / "godot_docs"
SCENES = "tutorials/best_practices/scene_organization.rst"
STYLE = "tutorials/scripting/gdscript/gdscript_styleguide.rst"
BODY = "tutorials/physics/using_character_body_2d.rst"
PHYSICS = "tutorials/physics/physics_introduction.rst"
TRANSFORMS = "tutorials/3d/using_transforms.rst"
FILES = {SCENES: "scene_organization.rst", STYLE: "gdscript_styleguide.rst", BODY: "using_character_body_2d.rst",
         PHYSICS: "physics_introduction.rst"}
PAGES = list(FILES)


def fix(path_or_name: str) -> str:
    return (FIX / FILES.get(path_or_name, path_or_name)).read_text(encoding="utf-8")


def godot_bin() -> str | None:
    b = os.environ.get("GODOT_BIN")
    return b if b and Path(b).is_file() else None


class FixtureFetcher:
    """Serves the fixture pages at the URLs `fetch_pages` asks for; anything else is a 404."""

    def __init__(self):
        self.calls: list[str] = []

    def __call__(self, url: str):
        self.calls.append(url)
        path = urllib.parse.unquote(urllib.parse.urlparse(url).path)
        assert "/godot-docs/4.8/" in path, url
        for page, name in FILES.items():
            if path.endswith("/" + page):
                return (FIX / name).read_bytes()
        raise G.NotFound(url)


def data(pages=PAGES) -> dict:
    """What `fetch_pages` would return for the fixtures."""
    return {"version": "4.8-stable", "branch": "4.8", "pages": {p: fix(p) for p in pages}, "missing": [],
            "errors": [], "urls": {}, "discovered": [], "from_cache": 0, "downloaded": 0}


def facts_of(path: str, report=None, **kw) -> list[dict]:
    return M.facts_from_page(path, fix(path), report=report if report is not None else {}, **kw)


def by_statement(facts, start: str) -> dict:
    hits = [f for f in facts if f["statement"].startswith(start)]
    assert len(hits) == 1, (start, [f["statement"][:60] for f in facts])
    return hits[0]


# ====================================================================================== cleaning markup


class CleanInlineTest(unittest.TestCase):
    def test_roles(self):
        c = M.clean_inline
        self.assertEqual(c("Initialize a :ref:`Callable <class_Callable>` property."), "Initialize a Callable property.")
        self.assertEqual(c("See :ref:`class_Node3D`."), "See Node3D.")
        self.assertEqual(c("Call :ref:`class_Node_method_get_node` here."), "Call Node.get_node here.")
        self.assertEqual(c(":ref:`_physics_process <class_Node_private_method__physics_process>`"), "_physics_process")
        self.assertEqual(c("Please read :ref:`doc_physics_introduction` first"), "Please read physics introduction first")
        self.assertEqual(c("pressing the :kbd:`F6` key"), "pressing the F6 key")
        self.assertEqual(c("open :menu:`Project > Project Settings`"), "open Project > Project Settings")
        self.assertEqual(c("click :button:`Add` then :ui:`Stretch to Fit`"), "click Add then Stretch to Fit")
        self.assertEqual(c("an :abbr:`API (Application Programming Interface)` call"), "an API call")
        self.assertEqual(c("see :doc:`../scripting/gdscript_basics`"), "see gdscript basics")

    def test_escapes_literals_links_and_emphasis(self):
        c = M.clean_inline
        self.assertEqual(c(r"Use snake\_case to name functions"), "Use snake_case to name functions")
        self.assertEqual(c(r"Prepend a single underscore (\_) to"), "Prepend a single underscore (_) to")
        self.assertEqual(c(r'``print("a\nb")`` stays as written'), r'`print("a\nb")` stays as written')
        self.assertEqual(c("Use **Tabs** instead of spaces for indentation. *(editor default)*"),
                         "Use Tabs instead of spaces for indentation. (editor default)")
        self.assertEqual(c("inspired by Python's\n`PEP 8 <https://www.python.org/dev/peps/pep-0008/>`__ style"),
                         "inspired by Python's PEP 8 style")
        self.assertEqual(c("a `byte order mark <https://en.wikipedia.org/wiki/Byte_order_mark>`_."),
                         "a byte order mark.")
        self.assertEqual(c("Look |image0| here [#]_ now"), "Look here now")
        self.assertEqual(c("x  *  y and 2 * 3"), "x * y and 2 * 3", "a lone * is not emphasis")


# ====================================================================================== parsing pages


class ParsePageTest(unittest.TestCase):
    def test_admonitions_and_headings(self):
        p = M.parse_page(fix(BODY))
        self.assertEqual(p["title"], "Using CharacterBody2D/3D")
        adm = [b for b in p["blocks"] if b["kind"] == "admonition"]
        self.assertEqual([(b["admonition"], b["heading"]) for b in adm[:4]],
                         [("note", "Introduction"), ("note", "What is a character body?"),
                          ("tip", "What is a character body?"), ("warning", "Movement and collision")])
        # ".. note:: text" with its continuation lined up under the text, and a body on the next lines.
        self.assertEqual(adm[0]["text"], "While this document uses `CharacterBody2D` in its examples, the same "
                                         "concepts apply in 3D as well.")
        self.assertEqual(adm[2]["text"], "A `CharacterBody2D` can be affected by gravity and other forces, but you "
                                         "must calculate the movement in code. The physics engine will not move a "
                                         "`CharacterBody2D`.")
        self.assertEqual(adm[1]["text"], "This document assumes you're familiar with Godot's various physics bodies. "
                                         "Please read physics introduction first, for an overview of the physics "
                                         "options.")
        self.assertEqual(p["skipped"], {"labels and comments": 1, "image directives": 1})

    def test_code_tabs_by_language_with_indentation_kept(self):
        p = M.parse_page(fix(BODY))
        code = [b for b in p["blocks"] if b["kind"] == "code"]
        self.assertEqual([b["lang"] for b in code], ["gdscript", "csharp"] * 3)
        walls = next(b for b in code if b["lang"] == "gdscript" and b["heading"] == "Movement and walls")
        self.assertTrue(walls["code"].startswith("extends CharacterBody2D\n\nvar speed = 300\n"))
        lines = walls["code"].split("\n")
        body = lines[lines.index("func get_input():") + 1]
        self.assertTrue(body.startswith(("\t", "    ")) and body.strip(), "the function body stays indented")
        self.assertNotIn("public partial class", walls["code"])

    def test_code_in_list_items_and_inside_notes(self):
        p = M.parse_page(fix(SCENES))
        code = [b for b in p["blocks"] if b["kind"] == "code" and b["lang"] == "gdscript"]
        self.assertEqual(len(code), 4)
        self.assertEqual(sum("bullet" in b["ctx"] for b in code), 3, "the code tabs under the numbered list items")
        in_note = [b for b in code if "admonition:note" in b["ctx"]]
        self.assertEqual(len(in_note), 1)
        note = next(b for b in p["blocks"] if b["kind"] == "admonition" and b["text"].startswith("Although"))
        self.assertNotIn("$Left", note["text"], "a note's code is a sample, not part of its text")
        bullets = [b["text"] for b in p["blocks"] if b["kind"] == "bullet" and b.get("marker") == "1."]
        self.assertTrue(bullets[0].startswith("Connect to a signal. Extremely safe"))

    def test_style_guide_examples_and_literal_blocks(self):
        p = M.parse_page(fix(STYLE))
        code = [b for b in p["blocks"] if b["kind"] == "code"]
        self.assertTrue(all(b["lang"] == "gdscript" for b in code))
        self.assertTrue(code[0]["code"].startswith("class_name StateMachine\nextends Node\n"))
        self.assertIsNone(code[0]["example"])
        ind = [(b["example"], b["code"].split("\n")[1]) for b in code if b["heading"] == "Indentation"][:2]
        self.assertEqual(ind, [("good", '    print("hello")'), ("bad", '  print("hello")')])
        ops = {b["example"]: b["code"] for b in code if b["heading"] == "Boolean operators"}
        self.assertIn("foo && bar", ops["bad"])
        self.assertIn("(foo and bar) or not baz", ops["good"])
        table = next(b for b in p["blocks"] if b["kind"] == "table")
        self.assertEqual(table["header"], ["Type", "Convention", "Example"])
        self.assertEqual(table["rows"][0], ["File names", "snake_case", "`yaml_parser.gd`"])
        self.assertEqual(len(table["rows"]), 9)

    def test_edge_cases(self):
        rst = """.. _doc_x:

Title
=====

:article_outdated: True

Section
-------

.. Note:: Capitalised, with text on the first line
   and more below.

.. tip::
   :class: wide

   :ref:`Node <class_Node>` comes first.

.. seealso:: Somewhere else.

.. image:: a.png

.. tabs::
 .. code-tab :: gdscript GDScript

    func _ready():
    \tpass

 .. code-tab:: csharp

    public override void _Ready() {}

.. code-block::

    var untagged = 1

.. code-block:: glsl

    void fragment() {}

.. mystery:: thing

A paragraph that ends with a literal block::

    git lfs install

- Item one
  continues here.

  .. warning:: Inside a list item.
"""
        p = M.parse_page(rst)
        self.assertEqual(p["title"], "Title")
        adm = [(b["admonition"], b["text"], b["heading"]) for b in p["blocks"] if b["kind"] == "admonition"]
        self.assertEqual(adm, [("note", "Capitalised, with text on the first line and more below.", "Section"),
                               ("tip", "Node comes first.", "Section"),
                               ("warning", "Inside a list item.", "Section")])
        code = [(b["lang"], b["code"]) for b in p["blocks"] if b["kind"] == "code"]
        self.assertEqual(code[0], ("gdscript", "func _ready():\n\tpass"), "'code-tab ::' with a space is read too")
        self.assertEqual([lang for lang, _ in code], ["gdscript", "csharp", "gdscript", "glsl", "shell"])
        self.assertEqual(code[2], ("gdscript", "var untagged = 1"), "an untagged code-block is the docs' default")
        self.assertEqual(code[4], ("shell", "git lfs install"), "a literal block of shell commands isn't GDScript")
        self.assertEqual(p["skipped"], {"labels and comments": 1, "page fields": 1, "seealso blocks": 1,
                                        "image directives": 1, "directives not understood (mystery)": 1})
        para = [b["text"] for b in p["blocks"] if b["kind"] == "para"]
        self.assertIn("A paragraph that ends with a literal block:", para)
        bullet = next(b for b in p["blocks"] if b["kind"] == "bullet")
        self.assertEqual(bullet["text"], "Item one continues here.")

    def test_page_text_and_sections(self):
        p = M.parse_page(fix(PHYSICS))
        text = M.page_text(p)
        self.assertTrue(text.startswith("# Physics introduction\n"))
        self.assertIn("\n## Collision layers and masks\n", text)
        self.assertIn("Important: Be careful to never scale your collision shapes in the editor.", text)
        self.assertIn("```gdscript\n@export_flags_2d_physics var layers_2d_physics\n```", text)
        self.assertNotIn("public partial class", text, "C# is left out of the page text")
        self.assertNotIn(":ref:", text)
        self.assertNotRegex(text, r"(?<!`)``(?!`)", "no RST ``literals`` left (``` fences are code)")
        secs = M.page_sections(p)
        self.assertEqual(secs[0]["heading"], "Physics introduction")
        self.assertIn("move_and_slide", [s["heading"] for s in secs])
        self.assertEqual([s["part"] for s in secs], list(range(1, len(secs) + 1)))


# ====================================================================================== facts


class AdmonitionFactsTest(unittest.TestCase):
    def test_note_facts(self):
        rep = {}
        facts = facts_of(PHYSICS, rep)
        self.assertEqual(len(facts), 6, [f["statement"][:50] for f in facts])
        f = by_statement(facts, "Be careful to never scale your collision shapes")
        self.assertEqual((f["subject"], f["relation"], f["kind"], f["status"], f["added_by"]),
                         ("Collision shapes", "important", "new", "confirmed", "godot-manual"))
        self.assertEqual(f["source"]["span"], f["statement"])
        self.assertEqual(f["source"]["ref"], "Godot docs: Physics introduction › Collision shapes (CC BY 3.0)")
        self.assertEqual(f["source"]["url"],
                         "https://docs.godotengine.org/en/4.8/tutorials/physics/physics_introduction.html"
                         "#collision-shapes")
        self.assertEqual(f["source"]["license"], "CC BY 3.0")
        self.assertNotIn("page", f["source"], "retrieval would print source.page as a page number")
        self.assertEqual(f["tags"], ["godot", "4.8", "manual", "physics_introduction", "important", "physics"])
        self.assertEqual(f["manual"]["type"], "manual-note")
        self.assertIn("Physics introduction", f["aliases"])
        w = by_statement(facts, "`move_and_slide()` automatically includes the timestep")
        self.assertEqual((w["subject"], w["relation"]), ("move_and_slide", "warning"))
        self.assertEqual(rep["counts"]["admonition facts: note"], 3)

    def test_spans_are_found_in_the_cleaned_page_and_ids_are_stable(self):
        for path in PAGES:
            text = M.page_text(M.parse_page(fix(path)))
            facts = facts_of(path)
            for f in facts:
                self.assertIsNone(span_problem(f["source"]["span"], text), (path, f["source"]["span"]))
            self.assertEqual([f["id"] for f in facts], [f["id"] for f in facts_of(path)])
            self.assertEqual(len({f["id"] for f in facts}), len(facts))

    def test_best_practice_pages_are_tagged(self):
        f = facts_of(SCENES)[0]
        self.assertIn("best-practice", f["tags"])
        self.assertTrue(f["manual"]["best_practice"])
        self.assertNotIn("best-practice", facts_of(BODY)[0]["tags"])

    def test_pointer_notes_are_dropped_with_the_reason(self):
        rep = {}
        facts = facts_of(BODY, rep)
        self.assertFalse(any(f["statement"].startswith("See ") for f in facts))
        self.assertEqual(rep["dropped_by_reason"]["only points to another page"], 1)

    def test_notes_that_only_point_elsewhere_are_dropped_wherever_the_pointer_is(self):
        notes = ["Documentation about exports has been moved to gdscript exports.",
                 "If this is your first time encountering GDScript, please read scripting before continuing.",
                 "For a detailed overview of how Godot's input event system works, see inputevent.",
                 "If you've never used vector math before, you can see an explanation of vector usage at vector math.",
                 "When using C#, Godot will create the events automatically for all signals ending with "
                 "``EventHandler``, see C# Signals."]
        rst = "Title\n=====\n\nPart\n----\n\n" + "".join(f".. note:: {n}\n\n" for n in notes)
        rep = {}
        facts = M.admonition_facts("tutorials/x/y.rst", M.parse_page(rst), report=rep)
        self.assertEqual([f["statement"] for f in facts], [notes[-1].replace("``", "`")],
                         "a note that says something is kept")
        self.assertEqual(rep["dropped_by_reason"]["only points to another page"], 4)

    def test_sentences_that_introduce_a_notes_code_are_left_out(self):
        rst = """Title
=====

Casting
-------

.. warning::

    **Lighting and shadow resolution in pixel-art games**

    You can check that a value is not null by using the ``is not`` operator:

    .. code-block:: gdscript

        if value is not null:
            pass

    Alternatively, you can use the ``assert()`` statement:

    ::

        assert(value != null)

.. note::

    A setter that sets its own property calls itself. For example, the following code will cause an infinite
    recursion:

    ::

        var x: set = set_x

.. tip::

    For example:

    ::

        var y = 1

.. note::

    Use one of the following:

    - ``@onready`` variables.
    - ``get_node()`` in ``_ready()``.
"""
        parsed = M.parse_page(rst)
        text = M.page_text(parsed)
        rep = {}
        facts = M.admonition_facts("tutorials/x/y.rst", parsed, report=rep)
        st = [f["statement"] for f in facts]
        self.assertEqual(st[0], "Lighting and shadow resolution in pixel-art games. You can check that a value is "
                                "not null by using the `is not` operator. Alternatively, you can use the `assert()` "
                                "statement.")
        self.assertEqual(st[1], "A setter that sets its own property calls itself.")
        self.assertEqual(st[2], "Use one of the following: `@onready` variables. `get_node()` in `_ready()`.",
                         "a colon before a list stays")
        self.assertEqual(len(facts), 3, "a note that only says 'For example:' makes no fact")
        self.assertEqual(rep["dropped_by_reason"]["only introduces code (the code is a sample)"], 1)
        for f in facts:
            self.assertIsNone(span_problem(f["source"]["span"], text), f["source"]["span"])
        self.assertTrue(facts[1]["source"]["span"].endswith("infinite recursion:"), "the span is the page's text")

    def test_long_admonitions_are_split_not_cut(self):
        paras = [("Paragraph %d says something about physics bodies and why they matter. " % i) * 3
                 for i in range(1, 5)]
        rst = "Title\n=====\n\nPart\n----\n\n.. note::\n\n" + "\n\n".join("   " + p.strip() for p in paras) + "\n"
        rep = {}
        facts = M.admonition_facts("tutorials/x/y.rst", M.parse_page(rst), report=rep, max_chars=500)
        self.assertGreater(len(facts), 1)
        self.assertTrue(all(len(f["statement"]) <= 500 for f in facts))
        self.assertEqual(" ".join(f["statement"] for f in facts), " ".join(p.strip() for p in paras))
        self.assertEqual([f["manual"]["part"] for f in facts], [f"{k}/{len(facts)}" for k in range(1, len(facts) + 1)])
        self.assertEqual(rep["counts"]["admonitions longer than 500 characters split into parts"], 1)


class RuleFactsTest(unittest.TestCase):
    def setUp(self):
        self.rep = {}
        self.facts = facts_of(STYLE, self.rep)
        self.rules = [f for f in self.facts if f["manual"]["type"] == "manual-rule"]

    def test_style_rules(self):
        st = [f["statement"] for f in self.rules]
        for want in ("Use Tabs instead of spaces for indentation. (editor default)",
                     "Use 2 indent levels to distinguish continuation lines from regular code blocks.",
                     "Keep individual lines of code under 100 characters.",
                     "Use `and` instead of `&&`.",
                     "Use the past tense to name signals.",
                     "Use snake_case to name functions and variables.",
                     "Write constants with CONSTANT_CASE, that is to say in all caps with an underscore (_) to "
                     "separate words."):
            self.assertIn(want, st)
        self.assertNotIn("Style guides aren't meant as hard rulebooks.", st, "no rule word, not an imperative")
        f = by_statement(self.rules, "Use Tabs instead")
        self.assertEqual((f["subject"], f["relation"], f["manual"]["from"]),
                         ("Encoding and special characters", "rule", "bullet"))
        self.assertIn("rule", f["tags"])
        self.assertEqual(f["source"]["ref"], "Godot docs: GDScript style guide › Encoding and special characters "
                                             "(CC BY 3.0)")

    def test_colon_becomes_full_stop_and_span_keeps_it(self):
        f = by_statement(self.rules, "Surround functions and class definitions with two blank lines")
        self.assertEqual(f["statement"], "Surround functions and class definitions with two blank lines.")
        self.assertEqual(f["source"]["span"], "Surround functions and class definitions with two blank lines:")

    def test_an_exception_travels_with_its_rule(self):
        f = by_statement(self.rules, "Exceptions to this rule are arrays")
        self.assertEqual(f["statement"], "Exceptions to this rule are arrays, dictionaries, and enums. Use a single "
                                         "indentation level to distinguish continuation lines.")

    def test_sentences_that_cannot_stand_alone_are_dropped_with_reasons(self):
        rep = {}
        facts = facts_of(SCENES, rep)
        st = [f["statement"] for f in facts]
        self.assertIn("If at all possible, you should design scenes to have no dependencies.", st)
        dropped = {d["item"] if isinstance(d["item"], str) else "": d["reason"] for d in rep["dropped"]}
        self.assertEqual(dropped["Which nodes should you use?"], "a question, not a rule")
        self.assertEqual(dropped["If not, then it should have its own place in the hierarchy as a sibling or some "
                                 "other relation."], "starts with a word that needs the sentence before it")
        self.assertNotIn("Which nodes should you use?", st)

    def test_no_rules_from_pages_that_are_not_rule_pages(self):
        self.assertFalse([f for f in facts_of(PHYSICS) if f["manual"]["type"] == "manual-rule"])

    def test_cap_is_recorded(self):
        rep = {}
        parsed = M.parse_page(fix(STYLE))
        all_rules = M.rule_facts(STYLE, parsed, report={})
        capped = M.rule_facts(STYLE, parsed, report=rep, max_rules=5)
        self.assertEqual(len(capped), 5)
        self.assertEqual(len(rep["rules_over_cap"][STYLE]), len(all_rules) - 5)
        self.assertEqual(rep["counts"]["rule sentences over the cap of 5 per page (listed in rules_over_cap)"],
                         len(all_rules) - 5)
        lines = [f["manual"]["line"] for f in capped]
        self.assertEqual(lines, sorted(lines), "kept rules come out in page order")
        self.assertTrue(all(M._STRONG.search(f["source"]["span"]) or M._IMPERATIVE.match(f["source"]["span"])
                            for f in capped), "the strongest rules are kept first")

    def test_near_duplicates_are_dropped(self):
        rst = ("Title\n=====\n\nRules\n-----\n\n- You should always use typed variables in GDScript code.\n"
               "- You should always use typed variables in your GDScript code.\n"
               "- Avoid calling get_node() every frame in your scripts.\n")
        rep = {}
        facts = M.facts_from_page("tutorials/best_practices/z.rst", rst, report=rep)
        self.assertEqual([f["statement"] for f in facts],
                         ["You should always use typed variables in GDScript code.",
                          "Avoid calling get_node() every frame in your scripts."])
        self.assertEqual(rep["dropped_by_reason"]["near-duplicate of a fact already kept"], 1)

    def test_is_rule(self):
        self.assertTrue(M.is_rule("You should handle movement in _physics_process()."))
        self.assertTrue(M.is_rule("Never scale collision shapes."))
        self.assertTrue(M.is_rule("Try to avoid global state."))
        self.assertTrue(M.is_rule("Use `and` instead of `&&`."))
        self.assertFalse(M.is_rule("The scene is always an extension of the script attached to its root node."))
        self.assertFalse(M.is_rule("Games often implement these strategies to avoid wasting memory."))
        self.assertFalse(M.is_rule("Engine developers must add support for languages manually."))


class NamingFactsTest(unittest.TestCase):
    def test_naming_table(self):
        facts = [f for f in facts_of(STYLE) if f["manual"]["type"] == "manual-naming"]
        self.assertEqual(len(facts), 9)
        f = facts[0]
        self.assertEqual(f["statement"], "In GDScript, file names use snake_case (for example `yaml_parser.gd`).")
        self.assertEqual((f["subject"], f["relation"], f["object"]), ("GDScript file names", "naming convention",
                                                                      "snake_case"))
        self.assertEqual(f["source"]["span"], "File names | snake_case | `yaml_parser.gd`")
        consts = next(x for x in facts if x["manual"]["what"] == "Constants")
        self.assertEqual(consts["object"], "CONSTANT_CASE")
        self.assertIn("naming", f["tags"])


# ====================================================================================== code samples


class SamplesTest(unittest.TestCase):
    def test_samples_from_a_page(self):
        rep = {}
        s = M.samples_from_page(BODY, M.parse_page(fix(BODY)), report=rep)
        self.assertEqual(len(s), 3)
        self.assertTrue(all(x["lang"] == "gdscript" and x["status"] == "unchecked" for x in s))
        self.assertEqual(rep["counts"]["code blocks skipped: csharp"], 3)
        x = s[2]
        self.assertEqual((x["page"], x["section"], x["title"], x["origin"], x["license"]),
                         (BODY, "Movement and walls", "Using CharacterBody2D/3D", "godot-manual", "CC BY 3.0"))
        self.assertTrue(x["url"].endswith("using_character_body_2d.html#movement-and-walls"))
        self.assertEqual(x["id"], M.samples_from_page(BODY, M.parse_page(fix(BODY)))[2]["id"])

    def test_good_and_bad_examples_are_marked(self):
        s = M.samples_from_page(STYLE, M.parse_page(fix(STYLE)), report={})
        bad = [x for x in s if x["example"] == "bad"]
        self.assertTrue(bad and all("bad-example" in x["tags"] for x in bad))
        self.assertIn("enum Element { EARTH, WATER, AIR, FIRE }", [x["code"] for x in bad])

    def test_repeated_blocks_are_kept_once(self):
        rst = "T\n=\n\n::\n\n    var a = 1\n\nAgain::\n\n    var a = 1\n"
        rep = {}
        s = M.samples_from_page("tutorials/x.rst", M.parse_page(rst), report=rep)
        self.assertEqual(len(s), 1)
        self.assertEqual(rep["counts"]["code blocks repeated on the same page (kept once)"], 1)

    def test_check_samples_with_a_checker(self):
        s = M.samples_from_page(BODY, M.parse_page(fix(BODY)), report={})

        def checker(codes):
            return [{"ok": i != 1, "errors": [] if i != 1 else [{"line": 2, "message": "boom", "kind": "parse"}],
                     "unresolved": [], "godot3": []} for i in range(len(codes))]
        checker.version = "fake 1.0"
        rep = {}
        self.assertEqual(M.check_samples(s, checker, rep), 3)
        self.assertEqual([x["status"] for x in s], ["ok", "error", "ok"])
        self.assertEqual(s[1]["errors"], [{"line": 2, "message": "boom", "kind": "parse", "block": 0}])
        self.assertEqual(s[0]["godot"]["version"], "fake 1.0")
        self.assertEqual(rep["counts"]["code samples checked: error"], 1)


    def test_godot3_calls_are_flagged_whatever_the_check_says(self):
        s = M.samples_from_page(STYLE, M.parse_page(fix(STYLE)), report={})
        g3 = [x for x in s if "godot3" in x["tags"]]
        self.assertEqual(len(g3), 2)
        good = next(x for x in g3 if x["example"] == "good")
        self.assertIn("good-example", good["tags"], "the docs' marking (of style) is kept")
        self.assertEqual(good["status"], "unchecked")
        self.assertIn("interpolate_property", good["godot3"][0])

        def lenient_ok(codes):
            return [{"ok": True, "errors": [], "unresolved": [{"line": 1, "name": "effect"}], "godot3": []}
                    for _ in codes]
        lenient_ok.version = "fake 4.8"
        rep = {}
        M.check_samples(s, lenient_ok, rep)
        self.assertEqual(good["status"], "error")
        self.assertEqual(good["errors"][0]["kind"], "godot3")
        self.assertFalse(good["godot"]["ok"])
        self.assertTrue(good["godot"]["godot3"])
        self.assertEqual(rep["counts"]["code samples Godot accepted that use Godot 3 calls (made errors)"], 2)
        other = next(x for x in s if x not in g3)
        self.assertEqual(other["status"], "ok")
        self.assertIn("1 name it uses but doesn't define weren't checked: effect", other["note"])

    def test_godot3_calls(self):
        hits = M.godot3_calls("var t = 0\nt = rand_range(0, 1)  # stepify(1, 2)\nvar s = \"deg2rad(3)\"\n"
                              "tween.interpolate_property(a, 'x', 0, 1, 1.0)\nvar n = scene.instance()\n")
        self.assertEqual([(h["line"], h["found"]) for h in hits],
                         [(2, "rand_range("), (4, ".interpolate_property("), (5, ".instance()")])
        self.assertEqual(M.godot3_calls("func rand_range(a, b):\n\treturn a\n\nvar x = rand_range(1, 2)\n"), [],
                         "a name the snippet declares itself doesn't count")
        self.assertEqual(M.godot3_calls("var d = t.basis_xform(v)\nvar r = randf_range(0, 1)\n"), [])

    def test_base_hint(self):
        self.assertEqual(M.base_hint("# On CharacterBody3D.\nvelocity = Vector3.ZERO"), "CharacterBody3D")
        self.assertEqual(M.base_hint("\n    # On a RigidBody3D.\n"), "RigidBody3D")
        self.assertIsNone(M.base_hint("# Only one line.\nvar x = 1"))
        self.assertIsNone(M.base_hint("var x = 1\n# On Node2D."))


@unittest.skipUnless(godot_bin(), "GODOT_BIN is not set to a Godot 4 binary: code samples aren't checked with Godot")
class GodotSamplesTest(unittest.TestCase):
    def test_fragments_are_checked_by_the_real_engine(self):
        checker = M.godot_checker(godot_bin())
        self.assertTrue(checker.version.startswith("4."), checker.version)
        samples = []
        for path in (BODY, STYLE, PHYSICS):
            samples += M.samples_from_page(path, M.parse_page(fix(path)), report={})
        M.check_samples(samples, checker, {})
        by_code = {x["code"]: x for x in samples}
        walls = next(x for x in samples if x["section"] == "Movement and walls")
        self.assertEqual(walls["status"], "ok", walls.get("errors"))
        partial = by_code["var particle_effect\nfunc load_level():"]       # the style guide's two-line excerpt
        self.assertEqual(partial["status"], "error")
        self.assertIn("indented block", partial["errors"][0]["message"])
        # A top-level statement is wrapped in a function before Godot reads it; names the snippet uses but doesn't
        # define are listed, not failed.
        good_ops = next(x for x in samples if x["example"] == "good" and x["section"] == "Boolean operators")
        self.assertEqual(good_ops["status"], "ok", good_ops.get("errors"))
        self.assertEqual({u["name"] for u in good_ops["godot"]["unresolved"]}, {"foo", "bar", "baz"})
        self.assertTrue(good_ops["godot"]["version"].startswith("4."))
        # A snippet with statements and no function is one function's body: its `var collider = $CollisionObject2D`
        # is a local there (fine), not a member (where Godot would refuse $ without @onready).
        mask = next(x for x in samples if x["code"].startswith("# Example: Setting mask value to enable"))
        self.assertEqual(mask["status"], "ok", mask.get("errors"))
        member = GD.check_script("extends Node2D\nvar collider: CollisionObject2D = $CollisionObject2D\n",
                                godot_bin(), extends_hint="auto", fragment="auto", lenient=True)
        self.assertFalse(member["ok"], "a real member's `var x = $Node` is still what Godot says it is: an error")
        self.assertIn("@onready", member["errors"][0]["message"])
        oks = sum(x["status"] == "ok" for x in samples)
        self.assertGreater(oks, len(samples) * 0.8, [(x["code"][:40], x["errors"][:1]) for x in samples
                                                     if x["status"] != "ok"])

    def test_godot3_code_fails(self):
        checker = M.godot_checker(godot_bin())
        s = [{"code": "extends KinematicBody2D\nonready var sprite = $Sprite\n"},
             {"code": "effect.interpolate_property(sprite, \"scale\", Vector2.ONE, Vector2(2, 2), 0.3)\n"}]
        M.check_samples(s, checker, {})
        self.assertEqual(s[0]["status"], "error")
        self.assertEqual(s[1]["status"], "error", "Godot can't see a Godot 3 call on an unresolved name; the pattern does")
        self.assertIn("godot3", s[1]["tags"])

    def test_the_class_a_snippet_says_it_is_for_is_its_base(self):
        checker = M.godot_checker(godot_bin())
        code = "# On CharacterBody3D.\nvelocity = -transform.basis.x * 5.0\nmove_and_slide()\n"
        s = [{"code": code}]
        M.check_samples(s, checker, {})
        self.assertEqual(s[0]["status"], "ok", s[0].get("errors"))
        self.assertEqual(checker([code, "var a := 1\n"])[1]["ok"], True, "snippets with and without a hint together")


# ====================================================================================== probes


class ProbesTest(unittest.TestCase):
    def test_style_probes(self):
        facts = facts_of(STYLE)
        rep = {}
        probes = M.manual_probes(facts, report=rep)
        self.assertEqual(len(probes), 16)
        q = {p["question"]: p for p in probes}
        files = q["Fill in the blank (GDScript style guide, Godot 4.8): in GDScript, file names are written in ____."]
        self.assertEqual(files["expect"], ["snake_case", "snake case"])
        self.assertIn("SCREAMING_SNAKE_CASE", files["reject"])
        length = next(p for p in probes if "how many characters" in p["question"])
        self.assertEqual(length["expect"], ["100"], "the answer is read from the page")
        tense = next(p for p in probes if "tense" in p["question"])
        self.assertEqual(tense["expect"], ["past tense", "past-tense"])
        for p in probes:
            self.assertEqual(p["recipe"], "godot-manual-v1")
            self.assertIn(p["fact_id"], {f["id"] for f in facts})
            self.assertFalse(E.match(p["question"], p["expect"], p["reject"]), p["question"])
            self.assertTrue(E.match(p["expect"][0], p["expect"], p["reject"]), p["expect"])
        self.assertFalse(E.match("SCREAMING_SNAKE_CASE", files["expect"], files["reject"]))

    def test_wrong_answers_that_name_the_right_one_are_rejected(self):
        probes = M.manual_probes(facts_of(STYLE), report={})

        def probe(words):
            return next(p for p in probes if words in p["question"])
        cases = [
            ("indented with", ["Spaces, not tabs.", "Use 4 spaces instead of tabs.", "Tabs or spaces, either works.",
                               "Spaces over tabs."],
             ["Tabs.", "Tabs, not spaces.", "Tabs (the editor default), never spaces."]),
            ("tense", ["Present tense, not past tense.", "Present tense, not past.", "Past or present tense."],
             ["Past tense, e.g. door_opened.", "Past tense, not present tense."]),
            ("how many characters", ["80 characters (some teams allow 100).", "120 characters, not 100", "80 or 100"],
             ["100.", "Under 100 characters, not 80."]),
            ("blank lines", ["One blank line (two in the class reference).", "One or two."],
             ["Two.", "Two blank lines, not one.", "2"]),
            ("quotes", ["Single quotes, not double quotes.", "Single quotes rather than double."],
             ["Double quotes.", "Double quotes, not single quotes."]),
            ("grammatical number", ["Plural, not singular."], ["Singular.", "Singular, not plural."]),
            ("private variable", ["A double underscore, not a single underscore."],
             ["An underscore.", "A single underscore (_)."]),
            ("file names", ["PascalCase (not snake_case).", "snake_case or PascalCase"],
             ["snake_case", "snake_case, not PascalCase"]),
            ("constants are", ["snake_case, never CONSTANT_CASE"], ["CONSTANT_CASE", "CONSTANT_CASE, not snake_case"]),
            ("class names", ["snake_case, not PascalCase"], ["PascalCase", "PascalCase, not snake_case"]),
        ]
        for words, wrong, right in cases:
            p = probe(words)
            for a in wrong:
                self.assertFalse(E.match(a, p["expect"], p["reject"]), (words, a))
            for a in right:
                self.assertTrue(E.match(a, p["expect"], p["reject"]), (words, a))

    def test_a_probe_whose_sentence_is_missing_is_recorded(self):
        facts = [f for f in facts_of(STYLE) if "past tense" not in f["statement"]]
        rep = {}
        probes = M.manual_probes(facts, report=rep)
        self.assertEqual(len(probes), 15)
        self.assertIn({"probe": "signal-tense"}, [d["item"] for d in rep["dropped"]])

    def test_controls(self):
        facts = facts_of(STYLE)
        none = M.manual_probes(facts, seed=1, control_frac=0.0, report={})
        self.assertFalse(any(p["control"] for p in none))
        rep = {}
        half = M.manual_probes(facts, seed=1, control_frac=0.5, report=rep)
        ctl = {p["fact_id"] for p in half if p["control"]}
        self.assertTrue(ctl)
        self.assertEqual(ctl, set(rep["controls"]))
        self.assertEqual(half, M.manual_probes(facts, seed=1, control_frac=0.5, report={}), "deterministic")
        rep0 = {}
        M.manual_probes(facts, seed=1, control_frac=0.0, report=rep0)
        self.assertTrue(any("none of the 16 facts with probes was picked as a control" in n for n in rep0["notes"]))


# ====================================================================================== seeding the pack


class SeedTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="gm-store-"))
        self.cache = Path(tempfile.mkdtemp(prefix="gm-cache-"))
        self.store = PackStore([self.root])

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)
        shutil.rmtree(self.cache, ignore_errors=True)

    def seed(self, **kw):
        kw.setdefault("checker", False)
        kw.setdefault("cache_dir", self.cache)
        rep = kw.pop("report", {})
        pages = kw.pop("pages", PAGES + ["tutorials/best_practices/not_a_page.rst"])
        return M.seed_manual(self.store, pages=pages, fetcher=kw.pop("fetcher", FixtureFetcher()), report=rep,
                             **kw), rep

    def test_seed_creates_the_docs_pack_with_attribution(self):
        pack, rep = self.seed()
        self.assertEqual(pack.name, G.PACK_NAME)
        self.assertEqual(pack.meta["attribution"], G.ATTRIBUTION)
        self.assertIn("CC BY 3.0", pack.meta["attribution"]["manual"])
        self.assertEqual(pack.meta["license"], G.LICENSE)
        info = pack.meta["godot_manual"]
        self.assertEqual((info["version"], info["branch"]), ("4.8-stable", "4.8"))
        self.assertEqual(info["pages"], sorted(PAGES))
        self.assertEqual(info["missing"], ["tutorials/best_practices/not_a_page.rst"])
        self.assertEqual(rep["fetch"]["missing"], ["tutorials/best_practices/not_a_page.rst"])
        self.assertTrue(any("1 page(s) not found" in n for n in rep["notes"]))
        facts = [f for f in pack.facts() if f["added_by"] == "godot-manual"]
        self.assertEqual(len(facts), rep["facts_added"])
        self.assertTrue(all(f["status"] == "confirmed" and f["source"]["license"] == "CC BY 3.0" for f in facts))
        self.assertEqual(rep["pages"][STYLE]["naming"], 9)
        self.assertEqual(rep["pages"][SCENES]["admonitions"], 6)

    def test_samples_sources_and_probes(self):
        pack, rep = self.seed()
        samples = [s for s in pack._read_jsonl("samples.jsonl") if s.get("origin") == "godot-manual"]
        self.assertEqual(len(samples), rep["samples_added"])
        self.assertTrue(all(s["status"] == "unchecked" for s in samples))
        srcs = pack.sources()
        self.assertEqual(len(srcs), 4)
        recs = next(r for r in srcs.values() if r[0]["page_path"] == PHYSICS)
        self.assertEqual(recs[0]["name"], "Godot manual 4.8: " + PHYSICS)
        self.assertTrue(all(r["license"] == "CC BY 3.0" and r["cleaned"] for r in recs))
        text = "\n\n".join(r["text"] for r in recs)
        for f in pack.facts():
            if f.get("manual", {}).get("page") == PHYSICS:
                self.assertIsNone(span_problem(f["source"]["span"], text))
        probes = [p for p in pack.probes() if p.get("recipe") == "godot-manual-v1"]
        self.assertEqual(len(probes), 16)
        self.assertTrue(pack.regression(), "the regression set is written too")

    def test_no_godot_found_is_noted(self):
        saved = GD.find_godot
        GD.find_godot = lambda *a, **k: None
        try:
            pack, rep = self.seed(checker=None)
        finally:
            GD.find_godot = saved
        self.assertTrue(any("no Godot binary found" in n for n in rep["notes"]))
        self.assertEqual(rep["samples_checked"], 0)

    def test_rerun_is_idempotent(self):
        pack, _ = self.seed()
        v, facts, samples, probes = pack.version, pack.all_facts(), pack._read_jsonl("samples.jsonl"), pack.probes()

        def offline(url):
            if url.endswith("/not_a_page.rst"):       # a 404 isn't cached: it is asked again, and is still a 404
                raise G.NotFound(url)
            raise AssertionError(f"asked for {url}: the cache should have it")
        pack2, rep2 = self.seed(fetcher=offline)
        self.assertEqual(pack2.path, pack.path)
        self.assertEqual(pack2.version, v, "nothing changed, nothing written")
        self.assertEqual((rep2["facts_added"], rep2["samples_added"], rep2["sources_stored"]), (0, 0, 0))
        self.assertEqual(rep2["facts_already_there"], len({f["id"] for f in facts if f["added_by"] == "godot-manual"}))
        self.assertEqual(pack2.all_facts(), facts)
        self.assertEqual(pack2._read_jsonl("samples.jsonl"), samples)
        self.assertEqual(pack2.probes(), probes)
        self.assertEqual(len(self.store.list()), 1)

    def test_rejected_facts_stay_rejected(self):
        pack, _ = self.seed()
        f = next(x for x in pack.facts() if x["statement"].startswith("Use the past tense to name signals"))
        pack.reject([f["id"]])
        pack2, rep2 = self.seed()
        self.assertEqual(pack2.fact(f["id"])["status"], "rejected")
        self.assertEqual(rep2["facts_added"], 0)
        self.assertFalse(any("tense" in p["question"] for p in pack2.probes() if p.get("recipe") == "godot-manual-v1"),
                         "a rejected fact gets no probe")

    def test_unchecked_samples_are_checked_on_a_later_run(self):
        pack, _ = self.seed()

        def checker(codes):
            return [{"ok": True, "errors": [], "unresolved": [], "godot3": []} for _ in codes]
        checker.version = "fake 4.8"
        pack2, rep2 = self.seed(checker=checker)
        samples = [s for s in pack2._read_jsonl("samples.jsonl") if s.get("origin") == "godot-manual"]
        self.assertEqual(rep2["samples_checked"], len(samples))
        self.assertTrue(all(s["godot"]["version"] == "fake 4.8" for s in samples))
        g3 = [s for s in samples if "godot3" in s["tags"]]
        self.assertEqual(len(g3), 2, "the style guide's two Tween.interpolate_property() samples")
        self.assertTrue(all(s["status"] == "ok" for s in samples if s not in g3))
        self.assertTrue(all(s["status"] == "error" and s["errors"][-1]["kind"] == "godot3" for s in g3))
        v = pack2.version
        pack3, rep3 = self.seed(checker=checker)
        self.assertEqual((rep3["samples_checked"], pack3.version), (0, v), "checked samples aren't checked again")

    def test_other_samples_are_kept(self):
        pack = self.store.create(G.PACK_NAME)
        pack._write_jsonl("samples.jsonl", [{"id": "s-book", "book": "My book", "lang": "gdscript",
                                             "code": "var x = 1", "status": "unchecked"}])
        pack2, _ = self.seed(into_existing=True)
        self.assertEqual(pack2.path, pack.path)
        self.assertEqual(pack2._read_jsonl("samples.jsonl")[0]["id"], "s-book")

    def test_a_pack_of_your_own_is_only_seeded_into_when_asked_and_keeps_its_licence(self):
        mine = self.store.create(G.PACK_NAME, description="mine")
        mine.set_meta(license="personal-copy", contains_personal_copies=False,
                      attribution={"demo projects": "MIT, Godot demo projects contributors", "My book": "(c) Someone"})
        v = mine.version
        with self.assertRaises(ValueError) as cm:
            self.seed()
        self.assertIn("into_existing=True", str(cm.exception))
        self.assertEqual(self.store.list()[0].version, v, "nothing written")
        self.assertEqual(len(self.store.list()), 1)
        pack, rep = self.seed(into_existing=True)
        self.assertEqual(pack.path, mine.path)
        self.assertEqual(pack.meta["license"], "personal-copy")
        self.assertTrue(pack.meta["contains_personal_copies"])
        self.assertTrue(holds_personal_copies(pack.meta), "PackStore.export still refuses it")
        self.assertEqual(set(pack.meta["attribution"]), {"demo projects", "My book", "class reference", "manual"})
        self.assertTrue(any("personal copies" in n for n in rep["notes"]))

    def test_attribution_is_added_to_and_a_licence_you_chose_is_kept(self):
        gdata = {"version": "4.8-stable", "branch": "4.8",
                 "classes": {"Timer": (DOCS_FIX / "Timer.xml").read_text(encoding="utf-8")}, "manual": {},
                 "tools": {}, "urls": {}, "missing_classes": [], "manual_missing": [], "tools_missing": [],
                 "errors": []}
        pack = G.seed_pack(self.store, data=gdata)
        att = dict(pack.meta["attribution"])
        att["demo projects"] = "MIT, Godot demo projects contributors"
        pack.set_meta(attribution=att, license="CC0 (my choice)")
        pack2, rep = self.seed()
        self.assertEqual(pack2.path, pack.path)
        self.assertEqual(pack2.meta["attribution"]["demo projects"], "MIT, Godot demo projects contributors")
        self.assertEqual(pack2.meta["attribution"]["manual"], G.ATTRIBUTION["manual"])
        self.assertEqual(pack2.meta["license"], "CC0 (my choice)")
        self.assertTrue(any("keeps the licence you set" in n for n in rep["notes"]))
        v = pack2.version
        self.assertEqual(G.seed_pack(self.store, data=gdata).version, v, "the two seeders agree on pack.json")

    def test_an_edited_fact_is_kept_once(self):
        pack, _ = self.seed()
        f = next(x for x in pack.facts() if x["statement"].startswith("Keep individual lines of code under 100"))
        pack.update_fact(f["id"], statement="Keep each line of GDScript under 100 characters.")
        n = next(x for x in pack.facts() if x["manual"].get("type") == "manual-naming")
        pack.update_fact(n["id"], statement="Name your files in snake_case, like `yaml_parser.gd`.")
        pack2, rep = self.seed()
        counts = collections.Counter(x["id"] for x in pack2.all_facts())
        self.assertEqual([i for i, c in counts.items() if c > 1], [], "one record per id")
        self.assertEqual(pack2.fact(f["id"])["statement"], "Keep each line of GDScript under 100 characters.")
        self.assertEqual(pack2.fact(n["id"])["statement"], "Name your files in snake_case, like `yaml_parser.gd`.")
        self.assertEqual(rep["facts_added"], 0)
        self.assertEqual(sorted(rep["facts_edited_kept"]), sorted([f["id"], n["id"]]))
        self.assertTrue(any("you edited" in x for x in rep["notes"]))
        probes = [p for p in pack2.probes() if p.get("recipe") == M.PROBE_RECIPE]
        self.assertNotIn(f["id"], {p["fact_id"] for p in probes}, "an edited fact gets no rule-made probe")
        self.assertNotIn(n["id"], {p["fact_id"] for p in probes})
        self.assertEqual(pack2.reject([f["id"]]), 1)
        v = pack2.version
        pack3, rep3 = self.seed()
        self.assertEqual((pack3.version, rep3["facts_added"]), (v, 0), "a rerun changes nothing")

    def test_a_changed_page_withdraws_the_stale_fact_and_the_probe_follows_it(self):
        old = fix(STYLE)
        self.assertIn("under 100 characters", old)
        p1 = M.seed_manual(self.store, data=data([STYLE]), checker=False)
        stale = next(x for x in p1.facts() if x["statement"].startswith("Keep individual lines of code under 100"))
        changed = data([STYLE])
        changed["pages"][STYLE] = old.replace("under 100 characters", "under 120 characters")
        rep = {}
        pack = M.seed_manual(self.store, data=changed, checker=False, report=rep)
        live = [x["statement"] for x in pack.facts() if "Keep individual lines of code under" in x["statement"]]
        self.assertEqual(live, ["Keep individual lines of code under 120 characters."])
        gone = pack.fact(stale["id"])
        self.assertEqual(gone["status"], "rejected")
        self.assertIn("no longer on the page", gone["manual"]["withdrawn"])
        self.assertEqual(rep["facts_withdrawn"], [stale["id"]])
        self.assertEqual(rep["withdrawn_facts"][0]["page"], STYLE)
        probe = next(p for p in pack.probes() if "how many characters" in p["question"])
        self.assertEqual(probe["expect"], ["120"])
        srcs = next(r for r in pack.sources().values() if r[0]["name"] == M.manual_source_name(STYLE))
        text = "\n\n".join(r["text"] for r in srcs)
        new = next(x for x in pack.facts() if x["statement"].startswith("Keep individual lines of code under 120"))
        self.assertIsNone(span_problem(new["source"]["span"], text))
        # The page says it again: the withdrawn fact comes back, the other one goes.
        rep2 = {}
        pack = M.seed_manual(self.store, data=data([STYLE]), checker=False, report=rep2)
        self.assertEqual(rep2["facts_restored"], [stale["id"]])
        self.assertEqual(rep2["facts_withdrawn"], [new["id"]])
        self.assertEqual(pack.fact(stale["id"])["status"], "confirmed")
        self.assertNotIn("withdrawn", pack.fact(stale["id"])["manual"])
        self.assertEqual(next(p for p in pack.probes() if "how many characters" in p["question"])["expect"], ["100"])

    def test_a_fact_you_rejected_stays_rejected_when_its_page_changes(self):
        pack = M.seed_manual(self.store, data=data([STYLE]), checker=False)
        f = next(x for x in pack.facts() if x["statement"].startswith("Keep individual lines of code under 100"))
        pack.reject([f["id"]])
        changed = data([STYLE])
        changed["pages"][STYLE] = fix(STYLE).replace("under 100 characters", "under 120 characters")
        rep = {}
        M.seed_manual(self.store, data=changed, checker=False, report=rep)
        self.assertEqual(rep["facts_withdrawn"], [])
        rep2 = {}
        pack = M.seed_manual(self.store, data=data([STYLE]), checker=False, report=rep2)
        self.assertEqual(pack.fact(f["id"])["status"], "rejected", "your rejection is not undone")
        self.assertEqual(rep2["facts_restored"], [])

    def test_a_fact_this_module_now_words_differently_is_replaced(self):
        pack, _ = self.seed()
        f = next(x for x in pack.facts() if x["manual"]["type"] == "manual-note")
        old = json.loads(json.dumps(f))            # as an older version of this module wrote it, for the same text
        old["statement"] = f["statement"] + " (An older wording.)"
        old["id"] = M._fact_id(old)
        old["manual"]["made"] = M._made(old)
        pack._write_jsonl("facts.jsonl", pack.all_facts() + [old])
        pack2, rep = self.seed()
        self.assertEqual(rep["facts_withdrawn"], [old["id"]])
        self.assertTrue(pack2.fact(old["id"])["manual"]["withdrawn"].startswith("reworded"))
        self.assertEqual(pack2.fact(f["id"])["status"], "confirmed")

    def test_a_fact_the_rules_no_longer_make_is_withdrawn(self):
        pack, rep = self.seed()
        pointer = next(d["item"] for d in rep["dropped"] if d["reason"] == "only points to another page")
        f = next(x for x in pack.facts() if x["manual"]["page"] == BODY and x["manual"]["type"] == "manual-note")
        old = json.loads(json.dumps(f))            # an older version kept the pointer note as a fact
        old["statement"] = old["source"]["span"] = pointer
        old["id"] = M._fact_id(old)
        old["manual"]["made"] = M._made(old)
        pack._write_jsonl("facts.jsonl", pack.all_facts() + [old])
        pack2, rep2 = self.seed()
        self.assertEqual(rep2["facts_withdrawn"], [old["id"]])
        self.assertIn("no longer made from the page by this module's rules", pack2.fact(old["id"])["manual"]["withdrawn"])

    def test_facts_written_before_fingerprints_are_refreshed_unless_the_history_says_you_changed_them(self):
        pack, _ = self.seed()
        allf = pack.all_facts()
        target = next(x for x in allf if x["manual"]["type"] == "manual-naming")
        for x in allf:
            x["manual"].pop("made", None)
            if x["id"] == target["id"]:
                x["tags"] = x["tags"] + ["mine"]
        pack._write_jsonl("facts.jsonl", allf)
        pack.touch("user", f"changed fact {target['id']}: tags")
        pack2, rep = self.seed()
        self.assertEqual(rep["facts_edited_kept"], [target["id"]])
        self.assertEqual(rep["facts_refreshed"], len(allf) - 1)
        self.assertIn("mine", pack2.fact(target["id"])["tags"])
        self.assertTrue(all(x["manual"].get("made") for x in pack2.all_facts() if x["id"] != target["id"]))

    def test_rules_left_out_by_a_smaller_cap_are_kept(self):
        pack, _ = self.seed()
        n = len(pack.facts())
        pack2, rep = self.seed(max_rules=5)
        self.assertEqual(rep["facts_withdrawn"], [], "their text is still on the page")
        self.assertEqual(len(pack2.facts()), n)

    def test_controls_are_recorded_in_pack_json(self):
        pack, rep = self.seed(control_frac=0.5)
        ctl = {p["fact_id"] for p in pack.probes() if p.get("control")}
        self.assertTrue(ctl)
        self.assertEqual(set(pack.meta["controls"]["fact_ids"]), ctl)
        self.assertTrue(ctl <= pack_controls(pack))

    def test_probes_are_scored_by_evaluate(self):
        pack, _ = self.seed()
        answers = {p["question"]: p["expect"][0] for p in pack.probes() if p.get("recipe") == "godot-manual-v1"}

        def handler(body):
            return answers.get(body["messages"][-1]["content"], "Hello there.")
        with StubOpenAI(handler) as srv:
            card = E.score(pack, E.Target(base_url=srv.url, model="target"), conditions=("closed",), save=False,
                           parallel=8)
        closed = card["conditions"]["closed"]
        self.assertEqual(closed["errors"], 0)
        self.assertEqual(closed["accuracy"], 1.0, [i for i in card["items"] if i.get("correct") is False][:3])

    def test_works_alongside_the_class_reference_seeder(self):
        gdata = {"version": "4.8-stable", "branch": "4.8",
                 "classes": {"Timer": (DOCS_FIX / "Timer.xml").read_text(encoding="utf-8")},
                 "manual": {TRANSFORMS: (DOCS_FIX / "using_transforms.rst").read_text(encoding="utf-8")},
                 "tools": {}, "urls": {}, "missing_classes": [], "manual_missing": [], "tools_missing": [],
                 "errors": []}
        pack = G.seed_pack(self.store, data=gdata)
        docs_probes = [p for p in pack.probes() if p.get("recipe") == G.PROBE_RECIPE]
        mdata = data([STYLE])
        mdata["pages"][TRANSFORMS] = gdata["manual"][TRANSFORMS]
        rep = {}
        pack = M.seed_manual(self.store, data=mdata, checker=False, report=rep)
        self.assertEqual(len(self.store.list()), 1, "one official-docs pack")
        self.assertEqual([p for p in pack.probes() if p.get("recipe") == G.PROBE_RECIPE], docs_probes)
        self.assertEqual(rep["counts"]["pages godot_docs also holds as raw RST (the cleaned copy, which the facts "
                                       "quote, is stored too)"], 1)
        names = sorted(r[0]["name"] for r in pack.sources().values())
        self.assertEqual(names, ["Godot docs 4.8: " + TRANSFORMS, "Godot manual 4.8: " + TRANSFORMS,
                                 "Godot manual 4.8: " + STYLE])
        self.assertTrue(M.has_manual_source(pack, TRANSFORMS) and M.has_manual_source(pack, STYLE))
        # Every manual fact's span is found in the cleaned copy stored under the manual's name for its page.
        stored = {r[0]["name"]: "\n\n".join(x["text"] for x in r) for r in pack.sources().values()}
        manual_facts = [f for f in pack.facts() if f["added_by"] == M.ADDED_BY]
        for f in manual_facts:
            text = stored[M.manual_source_name(f["manual"]["page"])]
            self.assertIsNone(span_problem(f["source"]["span"], text), f["source"]["span"])
        # A teacher reads the cleaned copy where both are stored.
        secs = M.manual_sections(pack, [TRANSFORMS])
        self.assertTrue(secs and all(sec["ref"].startswith("Godot docs: Using 3D transforms") for sec in secs))
        self.assertEqual(secs, [x for x in M.manual_sections(pack) if x["path"] == TRANSFORMS])
        self.assertEqual(M.manual_sections(pack, version="4.7-stable"), [], "only the version asked for")
        v = pack.version
        self.assertEqual(G.seed_pack(self.store, data=gdata).version, v, "the docs seeder leaves the manual's work")
        self.assertEqual(M.seed_manual(self.store, data=mdata, checker=False).version, v)
        recipes = {p.get("recipe") for p in self.store.list()[0].probes()}
        self.assertTrue({G.PROBE_RECIPE, M.PROBE_RECIPE} <= recipes)

    def test_spans_quote_the_cleaned_copy_when_godot_docs_stored_the_raw_page_first(self):
        gdata = {"version": "4.8-stable", "branch": "4.8", "classes": {}, "manual": {STYLE: fix(STYLE)},
                 "tools": {}, "urls": {}, "missing_classes": [], "manual_missing": [], "tools_missing": [],
                 "errors": []}
        G.seed_pack(self.store, data=gdata)
        pack = M.seed_manual(self.store, data=data([STYLE]), checker=False)
        stored = {r[0]["name"]: "\n\n".join(x["text"] for x in r) for r in pack.sources().values()}
        raw, cleaned = stored[M.docs_source_name(STYLE)], stored[M.manual_source_name(STYLE)]
        facts = [f for f in pack.facts() if f["added_by"] == M.ADDED_BY]
        self.assertTrue(facts)
        self.assertEqual([f["source"]["span"] for f in facts if span_problem(f["source"]["span"], cleaned)], [])
        self.assertTrue(any(span_problem(f["source"]["span"], raw) for f in facts),
                        "the raw RST alone couldn't back them (markup), which is why the cleaned copy is stored")

    def test_notes_only_pages_are_stored_so_every_span_can_be_checked(self):
        basics = "tutorials/scripting/gdscript/gdscript_basics.rst"
        self.assertEqual(M.page_info(basics)["mode"], "notes")
        rst = ("GDScript reference\n==================\n\nArrays\n------\n\nSome text about arrays.\n\n"
               ".. note:: Arrays are passed by reference, so a function that changes one changes the caller's too.\n\n"
               "::\n\n    var a = [1, 2]\n")
        d = data([STYLE])
        d["pages"][basics] = rst
        rep = {}
        pack = M.seed_manual(self.store, data=d, checker=False, report=rep)
        self.assertEqual(rep["pages"][basics]["samples"], 0, "notes only: its code isn't read")
        stored = {r[0]["name"]: "\n\n".join(x["text"] for x in r) for r in pack.sources().values()}
        self.assertIn(M.manual_source_name(basics), stored)
        facts = [f for f in pack.facts() if f["added_by"] == M.ADDED_BY]
        self.assertTrue(any(f["manual"]["page"] == basics for f in facts))
        for f in facts:
            self.assertIsNone(span_problem(f["source"]["span"], stored[M.manual_source_name(f["manual"]["page"])]))

    def test_samples_an_earlier_version_did_not_flag_are_flagged_and_refused_ones_are_skipped(self):
        pack, _ = self.seed()
        stored = pack._read_jsonl("samples.jsonl")
        for x in stored:                       # as an earlier version wrote them: checked ok, no godot3 tag
            x["tags"] = [t for t in x["tags"] if t != "godot3"]
            x.pop("godot3", None)
            x["status"] = "ok"
        pack._write_jsonl("samples.jsonl", stored)
        pack2, rep = self.seed()
        self.assertEqual(rep["samples_flagged_godot3"], 2)
        g3 = [x for x in pack2._read_jsonl("samples.jsonl") if "godot3" in x["tags"]]
        self.assertEqual({x["status"] for x in g3}, {"error"})
        v = pack2.version
        self.assertEqual(self.seed()[0].version, v, "flagged once")
        # Godot refusing to load a snippet is "skipped", and it isn't asked again.
        root2 = Path(tempfile.mkdtemp(prefix="gm-store2-"))
        try:
            store2 = PackStore([root2])

            def refusing(codes):
                return [{"ok": False, "errors": [{"line": 1, "kind": "refused",
                                                   "message": "refused: FileAccess.open in load-time code"}],
                         "unresolved": [], "godot3": []} for _ in codes]
            refusing.version = "fake 4.8"
            rep2 = {}
            p = M.seed_manual(store2, data=data([BODY]), checker=refusing, report=rep2)
            xs = p._read_jsonl("samples.jsonl")
            self.assertEqual({x["status"] for x in xs}, {"skipped"})
            self.assertIn("FileAccess.open", xs[0]["skipped"])
            self.assertEqual(rep2["counts"]["code samples checked: skipped"], len(xs))
            v2 = p.version
            rep3 = {}
            p = M.seed_manual(store2, data=data([BODY]), checker=refusing, report=rep3)
            self.assertEqual((rep3["samples_checked"], p.version), (0, v2))
        finally:
            shutil.rmtree(root2, ignore_errors=True)

    def test_seeders_running_at_once_make_one_pack(self):
        gdata = {"version": "4.8-stable", "branch": "4.8",
                 "classes": {"Timer": (DOCS_FIX / "Timer.xml").read_text(encoding="utf-8")}, "manual": {},
                 "tools": {}, "urls": {}, "missing_classes": [], "manual_missing": [], "tools_missing": [],
                 "errors": []}

        class SlowStore(PackStore):            # widens the window between "no pack yet" and "created"
            def create(self, *a, **k):
                time.sleep(0.3)
                return super().create(*a, **k)
        store = SlowStore([self.root])
        errors = []

        def run(fn):
            try:
                fn()
            except Exception as e:        # noqa: BLE001
                errors.append(e)
        threads = [threading.Thread(target=run, args=(lambda: G.seed_pack(store, data=gdata),)),
                   threading.Thread(target=run, args=(lambda: M.seed_manual(store, data=data([STYLE]),
                                                                           checker=False),)),
                   threading.Thread(target=run, args=(lambda: M.seed_manual(store, data=data([BODY]),
                                                                           checker=False),))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        self.assertEqual(errors, [])
        packs = store.list()
        self.assertEqual([x.name for x in packs], [G.PACK_NAME], "one pack")
        pk = packs[0]
        pages = {f["manual"]["page"] for f in pk.facts() if f.get("added_by") == M.ADDED_BY}
        self.assertEqual(pages, {STYLE, BODY}, "neither manual run wrote over the other")
        self.assertTrue(any(f.get("added_by") == G.ADDED_BY for f in pk.facts()))

    def test_another_seed_does_not_make_the_seeders_rewrite_the_pack(self):
        gdata = {"version": "4.8-stable", "branch": "4.8",
                 "classes": {"Timer": (DOCS_FIX / "Timer.xml").read_text(encoding="utf-8")}, "manual": {},
                 "tools": {}, "urls": {}, "missing_classes": [], "manual_missing": [], "tools_missing": [],
                 "errors": []}
        versions = []
        for _ in range(3):
            versions.append(G.seed_pack(self.store, data=gdata).version)
            versions.append(M.seed_manual(self.store, data=data([STYLE]), checker=False, seed=3,
                                          control_frac=0.5).version)
        self.assertEqual(len(set(versions[2:])), 1, versions)
        pack = self.store.list()[0]
        own = pack.meta["godot_manual"]["controls"]
        self.assertEqual((own["seed"], own["control_frac"]), (3, 0.5))
        self.assertTrue(own["fact_ids"])
        self.assertEqual((pack.meta["controls"]["seed"], pack.meta["controls"]["control_frac"]), (1, 0.1))
        self.assertTrue(set(own["fact_ids"]) <= pack_controls(pack), "the manual's controls stay held out")

    def test_nothing_fetched_raises(self):
        with self.assertRaises(ValueError):
            self.seed(pages=["tutorials/best_practices/not_a_page.rst"])


class FetchTest(unittest.TestCase):
    def setUp(self):
        self.cache = Path(tempfile.mkdtemp(prefix="gm-cache-"))

    def tearDown(self):
        shutil.rmtree(self.cache, ignore_errors=True)

    def test_fetch_pages(self):
        f = FixtureFetcher()
        d = M.fetch_pages(pages=PAGES + ["tutorials/2d/missing.rst"], fetcher=f, cache_dir=self.cache)
        self.assertEqual(sorted(d["pages"]), sorted(PAGES))
        self.assertEqual(d["missing"], ["tutorials/2d/missing.rst"])
        self.assertEqual(d["branch"], "4.8")
        self.assertEqual(d["urls"][STYLE], "https://raw.githubusercontent.com/godotengine/godot-docs/4.8/" + STYLE)
        self.assertEqual(d["downloaded"], 4)
        again = M.fetch_pages(pages=PAGES, fetcher=lambda u: (_ for _ in ()).throw(AssertionError(u)),
                              cache_dir=self.cache)
        self.assertEqual((again["from_cache"], again["downloaded"]), (4, 0))
        fresh = M.fetch_pages(pages=PAGES, fetcher=f, cache_dir=self.cache, refresh=True)
        self.assertEqual(fresh["downloaded"], 4, "refresh downloads again")

    def test_a_page_that_fails_to_download_is_not_called_missing(self):
        def flaky(url):
            if url.endswith(STYLE):
                raise ConnectionResetError("connection reset by peer")
            return FixtureFetcher()(url)
        d = M.fetch_pages(pages=PAGES, fetcher=flaky, cache_dir=self.cache)
        self.assertEqual((d["failed"], d["missing"]), ([STYLE], []))
        self.assertIn("ConnectionResetError", d["errors"][0]["error"])
        rep = {}
        M.seed_manual(PackStore([self.cache / "store"]), data=d, checker=False, report=rep)
        self.assertEqual(rep["fetch"]["failed"], [STYLE])
        self.assertTrue(any("couldn't be downloaded" in n for n in rep["notes"]))

    def test_discover_adds_unlisted_pages(self):
        d = M.fetch_pages(pages=[SCENES], fetcher=FixtureFetcher(), cache_dir=self.cache, discover=True,
                          lister=lambda branch: [SCENES, "tutorials/best_practices/new_page.rst"])
        self.assertEqual(d["discovered"], ["tutorials/best_practices/new_page.rst"])
        self.assertEqual(d["missing"], ["tutorials/best_practices/new_page.rst"])

    def test_default_pages(self):
        pages = M.default_pages()
        self.assertEqual(len(pages), len(set(pages)))
        self.assertTrue(set(M.BEST_PRACTICES) <= set(pages))
        for p in ("tutorials/scripting/gdscript/gdscript_styleguide.rst", "tutorials/rendering/multiple_resolutions.rst",
                  "getting_started/first_3d_game/03.player_movement_code.rst",
                  "tutorials/physics/interpolation/using_physics_interpolation.rst"):
            self.assertIn(p, pages)
        self.assertEqual(M.page_info("tutorials/scripting/gdscript/gdscript_basics.rst")["mode"], "notes")
        self.assertEqual(M.page_info("getting_started/first_2d_game/03.coding_the_player.rst")["slug"],
                         "first_2d_game-coding_the_player")
        self.assertTrue(M.page_info("tutorials/best_practices/anything.rst")["rules"])


@unittest.skipUnless(os.environ.get("PERISCOPE_NET_TESTS") == "1", "PERISCOPE_NET_TESTS=1 is not set (no network)")
class NetworkTest(unittest.TestCase):
    def test_best_practices_list_matches_the_repository(self):
        self.assertEqual(sorted(M.list_best_practices("4.8")), sorted(M.BEST_PRACTICES))


# ====================================================================================== the teacher pass


class ProposeMoreTest(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="gm-teach-"))
        self.store = PackStore([self.root])
        self.pack = M.seed_manual(self.store, data=data([BODY, STYLE]), checker=False)

    def tearDown(self):
        shutil.rmtree(self.root, ignore_errors=True)

    @staticmethod
    def handler(body):
        text = StubOpenAI.last_user(body)
        if "does the QUOTE support the CLAIM" in text:
            return '["yes"]' if text.count("QUOTE:") == 1 else str(["yes"] * text.count("QUOTE:")).replace("'", '"')
        section = text.split("<<<", 1)[1].rsplit(">>>", 1)[0]
        sentence = next((s for s in G._sentences(" ".join(section.split())) if len(s) > 40 and "`" not in s), None)
        items = [{"subject": "made up", "relation": "is", "object": "nothing", "statement": "A claim with no quote.",
                  "span": "this sentence is not in the section at all", "kind": "new"}]
        if sentence:
            items.append({"subject": "section", "relation": "says", "object": sentence[:30],
                          "statement": sentence, "span": sentence, "kind": "new", "confidence": 0.9})
        import json
        return json.dumps(items)

    def test_propose_more(self):
        with StubOpenAI(self.handler) as srv:
            teacher = Teacher(base_url=srv.url, model="teacher", retries=0)
            rep = {}
            out = M.propose_more(self.pack, teacher, pages=[BODY], report=rep)
            n_sections = len(M.manual_sections(self.pack, [BODY]))
            self.assertEqual((out["sections"], out["asked"], out["already_read"]), (n_sections, n_sections, 0))
            self.assertGreater(out["facts_added"], 0)
            self.assertGreater(rep["dropped_by_reason"]["span not in text"], 0)
            proposed = [f for f in self.pack.all_facts() if "teacher-proposed" in f.get("tags", [])]
            self.assertEqual(len(proposed), out["facts_added"])
            f = proposed[0]
            self.assertEqual(f["status"], "proposed")
            self.assertEqual(f["source"]["path"], BODY)
            self.assertEqual(f["source"]["license"], "CC BY 3.0")
            self.assertIn("manual", f["tags"])
            self.assertEqual(f["manual"]["type"], "manual-proposed")
            asked = len(srv.requests)
            again = M.propose_more(self.pack, teacher, pages=[BODY])
            self.assertEqual((again["asked"], again["already_read"]), (0, n_sections))
            self.assertEqual(len(srv.requests), asked, "sections already read aren't sent again")
            style = M.propose_more(self.pack, teacher, pages=["tutorials/scripting/"], verify=False)
            self.assertGreater(style["asked"], 0)

    def test_no_teacher_and_unreachable_teacher(self):
        with self.assertRaises(ValueError):
            M.propose_more(self.pack, None)
        v = self.pack.version
        with self.assertRaises(TeacherError), self.assertLogs("periscope.packs", "WARNING"):
            M.propose_more(self.pack, Teacher(base_url="http://127.0.0.1:9/v1", model="t", retries=0, timeout=2),
                           pages=[BODY])
        self.assertEqual(self.pack.version, v, "nothing marked as read when every call failed")

    def test_a_section_the_teacher_did_not_answer_is_not_marked_read(self):
        mode = {"m": "garbage"}

        def handler(body):
            if mode["m"] == "garbage":
                return "I'm sorry, the server is overloaded. Please try again later."
            if mode["m"] == "cut":
                return '[{"subject": "x", "relation": "y", "object": "z", "statement": "A claim", "span": "'
            return self.handler(body)
        n = len(M.manual_sections(self.pack, [BODY]))
        with StubOpenAI(handler) as srv:
            teacher = Teacher(base_url=srv.url, model="teacher", retries=0)
            for m in ("garbage", "cut"):
                mode["m"] = m
                rep = {}
                if m == "garbage":
                    with self.assertLogs("periscope.packs", "WARNING"):
                        out = M.propose_more(self.pack, teacher, pages=[BODY], report=rep)
                else:
                    out = M.propose_more(self.pack, teacher, pages=[BODY], report=rep)
                self.assertEqual((out["asked"], out["failed"], out["facts_added"]), (n, n, 0), m)
                self.assertEqual(len(rep["sections_failed"]), n)
                self.assertFalse(self.pack.meta.get("godot_manual_proposed"), f"{m}: nothing marked as read")
                self.assertTrue(any("asked again next time" in x for x in rep["notes"]))
            self.assertIn("cut off", rep["sections_failed"][0]["why"])
            mode["m"] = "good"
            out = M.propose_more(self.pack, teacher, pages=[BODY])
            self.assertEqual((out["asked"], out["already_read"], out["failed"]), (n, 0, 0))
            self.assertEqual(len(self.pack.meta["godot_manual_proposed"]), n)

    def test_sections_from_the_docs_seeder_are_read_too(self):
        gdata = {"version": "4.8-stable", "branch": "4.8", "classes": {},
                 "manual": {TRANSFORMS: (DOCS_FIX / "using_transforms.rst").read_text(encoding="utf-8")},
                 "tools": {}, "urls": {}, "missing_classes": [], "manual_missing": [], "tools_missing": [],
                 "errors": []}
        G.seed_pack(self.store, data=gdata)
        secs = M.manual_sections(self.store.list()[0], [TRANSFORMS])
        self.assertTrue(secs)
        for sec in secs:
            self.assertNotIn(":ref:", sec["text"])
            self.assertNotRegex(sec["text"], r"(?<!`)``(?!`)")


if __name__ == "__main__":
    unittest.main()
