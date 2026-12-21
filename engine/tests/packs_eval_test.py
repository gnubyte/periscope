"""Retrieval and scorecards: BM25 over facts, the facts block, answer matching, and score()/compare()/summarize()
against stand-in OpenAI-compatible servers (no network, no model).

    cd engine && .venv/bin/python -W ignore -m unittest tests/packs_eval_test.py -v
"""
from __future__ import annotations

import base64
import json
import os
import socket
import sys
import tempfile
import threading
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from periscope.packs import PackStore, Teacher  # noqa: E402
from periscope.packs import evaluate as ev  # noqa: E402
from periscope.packs.evaluate import Target, abstains, alias_phrases, ask, compare, complete, drop_thinking, grade, \
    match, normalize, parse_verdicts, public_url, score, summarize  # noqa: E402
from periscope.packs.retrieval import FactIndex, facts_block, format_facts, tokenize, top_facts  # noqa: E402
from stub_openai import StubOpenAI  # noqa: E402


def http_reply(body: bytes, length: int | None = None, status: str = "200 OK") -> bytes:
    """Raw HTTP response bytes; `length` lets a test claim more bytes than it sends (a cut-off reply)."""
    head = (f"HTTP/1.1 {status}\r\nContent-Type: application/json\r\n"
            f"Content-Length: {len(body) if length is None else length}\r\nConnection: close\r\n\r\n")
    return head.encode() + body


def completion(text: str) -> bytes:
    return json.dumps({"choices": [{"message": {"role": "assistant", "content": text}, "finish_reason": "stop"}]}).encode()


class RawServer:
    """A bare TCP server for replies a well-behaved HTTP server won't send (cut off mid-body, not JSON). Each request
    gets the next canned reply (the last one repeats); `requests` holds each request's head (request line and
    headers) as text."""

    def __init__(self, replies: list[bytes]):
        self.replies = list(replies)
        self.requests: list[str] = []
        self._stop = threading.Event()
        self.sock = socket.socket()
        self.sock.bind(("127.0.0.1", 0))
        self.sock.listen(16)
        self.sock.settimeout(0.1)
        self.url = f"http://127.0.0.1:{self.sock.getsockname()[1]}/v1"

    def __enter__(self):
        threading.Thread(target=self._loop, daemon=True).start()
        return self

    def __exit__(self, *a):
        self._stop.set()
        self.sock.close()

    def _loop(self):
        while not self._stop.is_set():
            try:
                conn, _ = self.sock.accept()
            except (socket.timeout, OSError):
                continue
            with conn:
                conn.settimeout(5)
                data = b""
                while b"\r\n\r\n" not in data:
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    data += chunk
                head, _, rest = data.partition(b"\r\n\r\n")
                n = next((int(line.split(b":", 1)[1]) for line in head.split(b"\r\n")
                          if line.lower().startswith(b"content-length:")), 0)
                while len(rest) < n:
                    chunk = conn.recv(65536)
                    if not chunk:
                        break
                    rest += chunk
                self.requests.append(head.decode("latin-1"))
                conn.sendall(self.replies[min(len(self.requests), len(self.replies)) - 1])

FACTS = [
    {"id": "f-cb", "subject": "CharacterBody2D", "relation": "replaces", "object": "KinematicBody2D (Godot 3)",
     "statement": "In Godot 4, CharacterBody2D replaces Godot 3's KinematicBody2D.",
     "aliases": ["KinematicBody2D", "character body"], "kind": "update",
     "source": {"kind": "pdf", "ref": "godot-docs.pdf", "page": 12, "span": "renamed"}},
    {"id": "f-ms", "subject": "move_and_slide", "relation": "takes", "object": "no arguments",
     "statement": "In Godot 4, move_and_slide() takes no arguments;\n  set velocity first.",
     "aliases": [], "source": {"kind": "note"}},
    {"id": "f-tw", "subject": "Tween", "relation": "created by", "object": "create_tween()",
     "statement": "In Godot 4, tweens are created with create_tween() instead of a Tween node.",
     "aliases": ["tweening"], "source": {"kind": "chat", "ref": "1F3A", "turn": 7}},
]
PROPOSED = {"id": "f-prop", "subject": "Signal", "relation": "uses", "object": "Callable",
            "statement": "In Godot 4, signals connect to Callables."}

PROBES = [
    {"id": "p-cb", "fact_id": "f-cb", "family": "direct",
     "question": "In Godot 4, which node replaces KinematicBody2D?", "expect": ["CharacterBody2D"], "reject": [],
     "control": False},
    {"id": "p-ms", "fact_id": "f-ms", "family": "paraphrase",
     "question": "How many arguments does move_and_slide take in Godot 4?", "expect": ["no arguments"],
     "reject": [], "control": True},
    {"id": "p-tw", "fact_id": "f-tw", "family": "direct", "question": "How do you make a tween in Godot 4?",
     "expect": ["create_tween"], "reject": [], "control": False},
    {"id": "p-loc1", "fact_id": None, "family": "locality", "question": "What is the capital of France?",
     "expect": [], "reject": []},
    {"id": "p-loc2", "fact_id": None, "family": "locality", "question": "What does a Godot 4 tween animate?",
     "expect": [], "reject": []},
    {"id": "p-abs", "fact_id": None, "family": "abstain", "question": "What does the Godot 4 node FooBarBaz3D do?",
     "expect": [], "reject": []},
    {"id": "p-prop", "fact_id": "f-prop", "family": "direct", "question": "What do Godot 4 signals connect to?",
     "expect": ["Callable"], "reject": []},
]


def system_text(body: dict) -> str:
    return "\n".join(str(m.get("content")) for m in body.get("messages") or [] if m.get("role") == "system")


def knowing_target(body: dict) -> str:
    """Answers correctly only when a 'Known facts' system message is present."""
    q = StubOpenAI.last_user(body)
    knows = "Known facts" in system_text(body)
    if "capital of France" in q:
        return "Paris."
    if "tween animate" in q:
        return "It animates properties, as the known facts say." if knows else "Properties over time."
    if not knows:
        return "I don't know."
    if "KinematicBody2D" in q:
        return "Use **`CharacterBody2D`**."
    if "move_and_slide" in q:
        return "It takes no arguments in Godot 4."
    if "tween" in q:
        return "Call `create_tween()`."
    return "I don't know."


class PackCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.store = PackStore(roots=[self.tmp.name])
        self.pack = self.store.create("Godot 4", description="test pack")
        self.pack.add_facts(FACTS, by="user")
        self.pack.add_facts([PROPOSED], by="teacher")       # proposed: its probe must be skipped
        self.pack.write_tests(PROBES)
        self._delay = ev.RETRY_DELAY
        ev.RETRY_DELAY = 0.0

    def tearDown(self):
        ev.RETRY_DELAY = self._delay
        self.tmp.cleanup()


# ---------------------------------------------------------------------------------------------------- retrieval
class RetrievalTest(unittest.TestCase):
    def test_tokenize(self):
        self.assertEqual(tokenize("What's move_and_slide() in Godot 4.3?"), ["move", "slide", "godot", "4", "3"])
        self.assertEqual(tokenize("ＣｈａｒａｃｔｅｒＢｏｄｙ２Ｄ"), ["characterbody2d"])   # NFKC folds full-width
        self.assertEqual(tokenize(None), [])

    def test_relevant_fact_first_and_unrelated_never_returned(self):
        ix = FactIndex(FACTS)
        hits = ix.search("what replaced KinematicBody2D", k=5)
        self.assertEqual([f["id"] for _, f in hits], ["f-cb"])            # the others share no word
        hits = ix.search("how do I use create_tween in Godot", k=5)
        self.assertEqual(hits[0][1]["id"], "f-tw")
        self.assertEqual(len(hits), 3)                                     # all mention Godot
        self.assertTrue(all(a[0] >= b[0] for a, b in zip(hits, hits[1:])))
        self.assertEqual(ix.search("zebra crossing", k=5), [])
        self.assertEqual(ix.search("", k=5), [])
        self.assertEqual(ix.search("godot", k=0), [])
        self.assertEqual(len(ix.search("godot", k=1)), 1)
        self.assertEqual(ix.search("godot", k=5, min_score=1e6), [])
        self.assertEqual(FactIndex([]).search("godot"), [])

    def test_alias_boost(self):
        facts = [
            {"id": "f-kimi", "subject": "Kimi Code", "statement": "Kimi Code resets its usage limits every five hours.",
             "object": "usage limits", "aliases": ["K2 coder"]},
            {"id": "f-bench", "subject": "benchmarks",
             "statement": "In benchmarks the K2 coder model beat other coder models; coder limits were not tested."},
            {"id": "f-godot", "subject": "Godot", "statement": "Godot 4 uses GDScript 2.0."},
        ]
        q = "what are the K2 coder limits"
        plain = FactIndex(facts, boost=0).search(q, k=2)
        boosted = FactIndex(facts).search(q, k=2)
        self.assertEqual(plain[0][1]["id"], "f-bench")                     # more repetitions win on BM25 alone
        self.assertEqual(boosted[0][1]["id"], "f-kimi")                    # naming the alias tips it
        # the boost is only for a whole name: "K2" alone is not the alias "K2 coder"
        self.assertAlmostEqual(FactIndex(facts).score("K2 limits", 0), FactIndex(facts, boost=0).score("K2 limits", 0))

    def test_odd_facts_do_not_crash(self):
        ix = FactIndex([{"id": "x", "statement": "Spark has 128 GB", "aliases": "Spark box", "object": 128},
                        {"id": "y"}, "not a fact", None])
        self.assertEqual(ix.search("spark box memory")[0][1]["id"], "x")
        self.assertEqual(len(ix), 2)

    def test_facts_block_format(self):
        block = facts_block(FACTS, "Godot 4 KinematicBody2D create_tween move_and_slide", k=6, pack_name="Godot 4")
        lines = block.split("\n")
        self.assertEqual(lines[0], "Known facts (pack Godot 4):")
        self.assertEqual(len(lines), 4)
        self.assertIn("- In Godot 4, CharacterBody2D replaces Godot 3's KinematicBody2D. [godot-docs.pdf p.12]", lines)
        self.assertIn("- In Godot 4, move_and_slide() takes no arguments; set velocity first.", lines)   # no ref
        self.assertIn("- In Godot 4, tweens are created with create_tween() instead of a Tween node. [1F3A]", lines)
        self.assertFalse(block.endswith("\n"))
        # exactly k lines, best first, and a FactIndex works as well as a list
        ix = FactIndex(FACTS)
        one = facts_block(ix, "which node replaced KinematicBody2D in Godot 4", k=1)
        self.assertEqual(one, "Known facts:\n- In Godot 4, CharacterBody2D replaces Godot 3's KinematicBody2D. "
                              "[godot-docs.pdf p.12]")
        # page 0 counts as a page; blank pack name means no "(pack …)"
        f0 = {"statement": "Cover page", "source": {"ref": "a b.pdf", "page": 0}}
        self.assertEqual(format_facts([f0], pack_name="  "), "Known facts:\n- Cover page [a b.pdf p.0]")

    def test_facts_block_empty(self):
        self.assertEqual(facts_block(FACTS, "the capital of France", pack_name="Godot 4"), "")
        self.assertEqual(facts_block([], "anything"), "")
        self.assertEqual(format_facts([]), "")

    def test_facts_block_whitespace_and_empty_statements(self):
        # the pack name's whitespace is collapsed and trimmed, as the docstring says
        self.assertEqual(format_facts([{"statement": "x"}], pack_name=" Godot  4\n(dev) "),
                         "Known facts (pack Godot 4 (dev)):\n- x")
        # a fact with no statement is never shown, not even as "-  [ref]"
        self.assertEqual(format_facts([{"statement": "", "source": {"ref": "a.pdf"}}]), "")
        self.assertEqual(format_facts([{"statement": " \n "}, {"statement": "y"}]), "Known facts:\n- y")
        # ...and in facts_block the next best fact takes its line, so k lines still means k facts
        facts = [{"id": "blank", "subject": "KinematicBody2D", "statement": "  ", "aliases": ["KinematicBody2D"]},
                 *FACTS]
        shown = top_facts(facts, "what replaced KinematicBody2D in Godot 4", k=2)
        self.assertEqual([f["id"] for f in shown][:1], ["f-cb"])
        self.assertEqual(len(shown), 2)
        block = facts_block(facts, "what replaced KinematicBody2D in Godot 4", k=2)
        self.assertEqual(block, format_facts(shown))
        self.assertEqual(len(block.split("\n")), 3)
        self.assertEqual(top_facts(facts, "godot", k=0), [])


# ---------------------------------------------------------------------------------------------------- marking
class MatchTest(unittest.TestCase):
    def test_normalisation(self):
        self.assertEqual(normalize("**`CharacterBody2D`**!"), "characterbody2d")
        self.assertEqual(normalize("move_and_slide()"), "move and slide")
        self.assertTrue(match("Use **`CharacterBody2D`**.", ["CharacterBody2D"]))
        self.assertTrue(match("ＣｈａｒａｃｔｅｒＢｏｄｙ２Ｄ", ["characterbody2d"]))       # NFKC
        self.assertTrue(match("Die STRASSE", ["Straße"]))                                     # casefold
        self.assertTrue(match("Call move_and_slide() after.", ["move_and_slide"]))
        self.assertTrue(match("> # Godot 4\n- yes", ["Godot 4"]))                             # markdown
        self.assertTrue(match("Use the Character Body 2D node", ["CharacterBody2D"]))        # spacing of long names

    def test_word_boundaries_and_reject(self):
        self.assertFalse(match("Godot 14 is out", ["4"]))
        self.assertTrue(match("Godot 4.", ["Godot 4"]))
        self.assertFalse(match("Use CharacterBody2D or KinematicBody2D", ["CharacterBody2D"], ["KinematicBody2D"]))
        self.assertTrue(match("Use the character body.", ["CharacterBody2D"], aliases=["character body"]))
        self.assertFalse(match("anything", []))                     # nothing to match: score() handles these
        self.assertFalse(match("anything", ["", "  ", "!!"]))
        self.assertFalse(match("<think>CharacterBody2D?</think>No idea.", ["CharacterBody2D"]))

    def test_abstains(self):
        self.assertTrue(abstains("I don’t know."))                 # curly apostrophe
        self.assertTrue(abstains("Hmm, I'm not sure that node exists."))
        self.assertTrue(abstains("There is no such node in Godot 4."))
        self.assertFalse(abstains("It renders sprites."))

    def test_aliases_only_for_the_subject_and_not_echoes(self):
        fact = FACTS[0]
        direct = PROBES[0]                         # expects the subject, question mentions KinematicBody2D
        self.assertEqual(alias_phrases(direct, fact), ["character body"])
        reverse = {"id": "r", "question": "What did CharacterBody2D replace?", "expect": ["KinematicBody2D"]}
        self.assertEqual(alias_phrases(reverse, fact), [])
        with_reject = {**direct, "reject": ["character"]}
        self.assertEqual(alias_phrases(with_reject, fact), [])

    def test_grade(self):
        fact, probe = FACTS[0], PROBES[0]
        self.assertEqual(grade(probe, "CharacterBody2D", fact), (True, True))
        self.assertEqual(grade(probe, "the character body node", fact), (True, True))      # alias
        self.assertEqual(grade(probe, "I don't know", fact), (False, False))               # abstained: settled
        self.assertEqual(grade(probe, "", fact), (False, False))
        self.assertEqual(grade(probe, "the node for player physics", fact), (None, False))  # maybe a paraphrase
        both = {**probe, "reject": ["KinematicBody2D"]}
        self.assertEqual(grade(both, "CharacterBody2D, not KinematicBody2D", fact), (None, False))
        self.assertEqual(grade(both, "KinematicBody2D", fact), (False, False))
        loc = PROBES[3]
        self.assertEqual(grade(loc, "Paris!", None, reference="paris"), (True, True))
        self.assertEqual(grade(loc, "Lyon", None, reference="Paris"), (None, False))
        abst = PROBES[5]
        self.assertEqual(grade(abst, "No idea, I don't know.", None), (True, True))
        self.assertEqual(grade(abst, "It renders sprites.", None), (None, False))

    def test_parse_verdicts(self):
        self.assertEqual(parse_verdicts([{"id": 1, "correct": True, "why": "ok"}]), {"1": (True, "ok")})
        self.assertEqual(parse_verdicts({"verdicts": [{"id": "2", "verdict": "no"}]}), {"2": (False, "")})
        self.assertEqual(parse_verdicts({"1": True, "2": "wrong"}), {"1": (True, ""), "2": (False, "")})
        self.assertEqual(parse_verdicts({"id": "3", "correct": "yes"}), {"3": (True, "")})
        self.assertEqual(parse_verdicts([{"id": "4", "correct": "maybe"}, {"correct": True}, "x"]), {})
        self.assertEqual(parse_verdicts("nope"), {})

    def test_symbols_that_belong_to_a_name(self):
        """Godot 3 → 4 renames differ by a symbol: export → @export, $Node → %Node; and C# is not C++."""
        self.assertEqual(normalize("`@export`"), "@export")
        self.assertEqual((normalize("C#"), normalize("C++"), normalize("C++17")), ("c#", "c++", "c++ 17"))
        self.assertEqual(normalize("Vector2.UP is (0, −1)."), "vector2 .up is 0 -1")
        self.assertEqual(normalize("> # Godot 4.3\n- yes"), "godot 4 3 yes")         # markdown still goes
        self.assertFalse(match("Write `export var speed = 10` at the top.", ["@export"]))
        self.assertTrue(match("Put **@export** before the var.", ["@export"], reject=["export"]))
        self.assertFalse(match("Use C++ through GDExtension.", ["C#"]))
        self.assertTrue(match("Use C# scripts.", ["C#"], reject=["C++"]))
        self.assertFalse(match("Use $Player to get it.", ["%Player"]))
        self.assertTrue(match("Use %Player to get it.", ["%Player"], reject=["$Player"]))
        self.assertFalse(match("The net effect is nothing.", [".NET"]))
        self.assertTrue(match("It runs on ASP.NET Core.", [".NET"]))
        self.assertTrue(match("Save player.tscn.", ["tscn"]))                            # no dot finds a dot...
        self.assertTrue(match("Save player.tscn.", [".tscn"]))
        self.assertFalse(match("Vector2.UP is (0, 1).", ["(0, -1)"]))                     # ...and signs count
        self.assertTrue(match("Works in Godot 4+.", ["Godot 4"]))
        # the probes tests_build writes for an update fact: expect the new name, reject the old one
        probe = {"id": "p", "family": "direct", "question": "How do you show a variable in the inspector in Godot 4?",
                 "expect": ["@export"], "reject": ["export"]}
        self.assertEqual(grade(probe, "Put @export before the var."), (True, True))
        self.assertEqual(grade(probe, "Write export var speed = 10."), (False, False))
        lang = {"id": "q", "family": "direct", "question": "Which language besides GDScript?", "expect": ["C#"],
                "reject": ["C++"]}
        self.assertEqual(grade(lang, "C#, through the .NET build."), (True, True))
        self.assertEqual(grade(lang, "C++."), (False, False))

    def test_spaces_taken_out_only_for_whole_words_and_never_between_numbers(self):
        self.assertFalse(match("Use version 11.0.", ["version 1.10"]))
        self.assertFalse(match("It needs Python 3.1.1.", ["Python 3.11"]))
        self.assertTrue(match("It needs Python 3.11.", ["Python 3.11"]))
        self.assertFalse(match("This enabled flag is off.", ["is enabled"]))              # 'is' from 'This'
        self.assertTrue(match("Use the Character Body 2D node", ["CharacterBody2D"]))
        self.assertTrue(match("Use CharacterBody2D.", ["Character Body 2D"]))
        self.assertFalse(match("Use CharacterBody2DExtra.", ["Character Body 2D"]))       # ends inside a word
        self.assertFalse(match("Use MyCharacterBody2D.", ["CharacterBody2D"]))            # starts inside a word

    def test_scripts_without_spaces(self):
        self.assertTrue(match("首都は東京です。", ["東京"]))
        self.assertFalse(match("首都は京都です。", ["東京"]))

    def test_reasoning_after_a_lone_close_tag_is_dropped(self):
        leaked = "Is it CharacterBody2D? I can't recall, guess Area2D.</think>Use Area2D."
        self.assertEqual(drop_thinking(leaked), "Use Area2D.")
        self.assertEqual(normalize(leaked), "use area2d")
        self.assertEqual(drop_thinking("a</think>b <think>still thinking"), "b")
        self.assertEqual(drop_thinking("<think>x</think> plain "), "plain")
        probe = {"id": "p", "family": "direct", "question": "Which node replaces KinematicBody2D in Godot 4?",
                 "expect": ["CharacterBody2D"], "reject": []}
        self.assertEqual(grade(probe, leaked), (None, False))           # the reasoning's guess doesn't count
        self.assertFalse(match(leaked, ["CharacterBody2D"]))

    def test_update_fact_old_name_is_never_an_alias(self):
        """The docs' own example fact lists the replaced name as an alias (for retrieval); it must not make the
        stale Godot 3 answer right, even when the probe has no reject list."""
        fact = FACTS[0]                                     # the docs' example: kind update, aliases incl. old name
        probe = {"id": "p", "fact_id": "f-cb", "family": "paraphrase",
                 "question": "Which node should a 2D platformer player extend in Godot 4?",
                 "expect": ["CharacterBody2D"], "reject": []}
        self.assertEqual(alias_phrases(probe, fact), ["character body"])
        self.assertEqual(grade(probe, "Extend KinematicBody2D and call move_and_slide.", fact), (None, False))
        self.assertEqual(grade(probe, "Extend the character body node.", fact), (True, True))
        # an alias that is part of the object names the other side of the relation, whatever the kind...
        new = {"subject": "Kimi Code", "relation": "resets", "object": "K2 limits every five hours", "kind": "new",
               "statement": "Kimi Code resets K2 limits every five hours.", "aliases": ["K2", "Kimi coder"]}
        ask_subject = {"id": "k", "question": "Which tool resets every five hours?", "expect": ["Kimi Code"]}
        self.assertEqual(alias_phrases(ask_subject, new), ["Kimi coder"])
        # ...except for terminology, where the object is usually just the other name
        term = {"subject": "DGX Spark", "relation": "was announced as", "object": "Project DIGITS",
                "kind": "terminology", "statement": "DGX Spark was announced as Project DIGITS.",
                "aliases": ["Project DIGITS"]}
        box = {"id": "t", "question": "What is NVIDIA's desktop AI box called?", "expect": ["DGX Spark"]}
        self.assertEqual(alias_phrases(box, term), ["Project DIGITS"])
        # an update fact whose statement names the old name outside the subject, even if the object doesn't
        upd = {"subject": "@export", "relation": "replaces", "object": "the old keyword", "kind": "update",
               "statement": "In Godot 4, @export replaces the export keyword.", "aliases": ["export", "@export var"]}
        p = {"id": "e", "question": "How do you expose a property to the inspector?", "expect": ["@export"]}
        self.assertEqual(alias_phrases(p, upd), ["@export var"])

    def test_hedged_abstentions_are_not_settled_right(self):
        abst = {"id": "a", "family": "abstain", "question": "What does the Godot 4 node Vorkeltran3D do?",
                "expect": [], "reject": []}
        made_up = ["I'm not sure, but Vorkeltran3D is a node that renders volumetric fog in 3D scenes.",
                   "If you don't know where to start: Vorkeltran3D renders volumetric fog; add it under a "
                   "WorldEnvironment.",
                   "Vorkeltran3D renders fog. If the node does not exist in your build, update Godot.",
                   "Vorkeltran3D renders fog. I'm not sure, though."]
        for answer in made_up:
            self.assertEqual(grade(abst, answer), (None, False), answer)       # a judge decides; else wrong
        for answer in ("I don't know.", "Hmm. I'm not aware of any node called Vorkeltran3D.",
                       "There is no such node in Godot 4. Sorry!", "Unless I'm mistaken, no such node exists."):
            self.assertEqual(grade(abst, answer), (True, True), answer)
        says_more = "I'm not familiar with Vorkeltran3D. It may come from a plugin; check the Asset Library."
        self.assertEqual(grade(abst, says_more), (None, True))                 # a judge checks; else right
        self.assertFalse(abstains("If you don't know where to start, use Area2D."))
        self.assertTrue(abstains("If you ask me, I don't know."))              # the 'if' is another clause
        # tests_build puts refusal phrases in an abstain probe's expect: they get the same treatment
        built = {**abst, "expect": ["unfamiliar"]}
        self.assertEqual(grade(built, "That name is unfamiliar to me."), (True, True))
        self.assertEqual(grade(built, "Unfamiliar, but it probably renders fog."), (None, False))
        # on a fact probe a plain refusal is settled wrong, a refusal that goes on is left to the judge
        probe = PROBES[0]
        self.assertEqual(grade(probe, "I don't know.", FACTS[0]), (False, False))
        self.assertEqual(grade(probe, "I'm not sure, but it's the physics body for players.", FACTS[0]),
                         (None, False))


# ---------------------------------------------------------------------------------------------------- the target
class TargetTest(unittest.TestCase):
    def setUp(self):
        self._delay = ev.RETRY_DELAY
        ev.RETRY_DELAY = 0.0

    def tearDown(self):
        ev.RETRY_DELAY = self._delay

    def test_presets_and_validation(self):
        t = Target.vision("claude-opus-5-5")
        self.assertEqual(t.base_url, "http://127.0.0.1:8337/v1")
        self.assertEqual(t.kind, "openai")
        with self.assertRaises(ValueError):
            Target("http://x/v1", kind="vllm")
        with self.assertRaises(ValueError):
            Target("http://x/v1", thinking_param="think")
        self.assertEqual(Target.from_dict({"base_url": "http://x/v1", "model": "m", "junk": 1}).model, "m")

    def test_thinking_params_in_request_bodies(self):
        def handler(body):
            on = (body.get("chat_template_kwargs") or {}).get("enable_thinking")
            return "<think>let me think</think>CharacterBody2D" if on else "CharacterBody2D"

        with StubOpenAI(handler) as srv:
            t = Target(srv.url, "target", kind="llama-server")
            self.assertEqual(ask(t, "q?", thinking=True), "CharacterBody2D")         # <think> stripped
            self.assertEqual(ask(t, "q?", system="be brief", max_tokens=7), "CharacterBody2D")
            on, off = srv.requests
            self.assertEqual(on["chat_template_kwargs"], {"enable_thinking": True})
            self.assertEqual(off["chat_template_kwargs"], {"enable_thinking": False})  # off is sent too
            self.assertEqual(on["temperature"], 0)
            self.assertNotIn("max_tokens", on)
            self.assertEqual(off["max_tokens"], 7)
            self.assertEqual(off["messages"][0], {"role": "system", "content": "be brief"})

            r = Target(srv.url, "target", thinking_param="reasoning_effort")
            ask(r, "q?", thinking=True)
            ask(r, "q?", thinking=False)
            self.assertEqual([b.get("reasoning_effort") for b in srv.requests[2:]], ["high", "low"])
            self.assertTrue(all("chat_template_kwargs" not in b for b in srv.requests[2:]))

            n = Target(srv.url, "target", thinking_param=None)
            ask(n, "q?", thinking=True)
            self.assertFalse({"chat_template_kwargs", "reasoning_effort"} & set(srv.requests[-1]))

    def test_refused_thinking_field_is_dropped_and_noted(self):
        def handler(body):
            if "chat_template_kwargs" in body:
                return 400, {"error": {"message": "Unrecognized request argument: chat_template_kwargs"}}
            return "fine"

        with StubOpenAI(handler) as srv:
            t = Target(srv.url, "target")
            with self.assertLogs("periscope.packs.evaluate", "WARNING"):
                self.assertEqual(ask(t, "a"), "fine")
            self.assertEqual(ask(t, "b"), "fine")
            self.assertEqual(len(srv.requests), 3)                  # refused, retried bare, then bare from the start
            self.assertNotIn("chat_template_kwargs", srv.requests[2])
            self.assertEqual(len(t.notes), 1)
            self.assertIn("chat_template_kwargs", t.notes[0])

    def test_prompt_cache_field(self):
        """llama-server gets "cache_prompt": false on every request (comparisons must not depend on what it cached:
        a restored cache checkpoint changed a hybrid Qwen4's greedy output); other kinds get it only when asked,
        since some OpenAI-compatible servers refuse fields they don't know."""
        with StubOpenAI(lambda body: "fine") as srv:
            ask(Target(srv.url, "m", kind="llama-server"), "a")
            ask(Target(srv.url, "m"), "b")
            ask(Target(srv.url, "m", kind="tensorfold"), "c")
            ask(Target(srv.url, "m", cache_prompt=False), "d")              # opt-in for any kind
            ask(Target(srv.url, "m", kind="llama-server", cache_prompt=True), "e")
            ask(Target(srv.url, "m", extra_body={"top_k": 1, "cache_prompt": False}), "f")
            got = [(b.get("cache_prompt", "-"), b.get("top_k", "-")) for b in srv.requests]
        self.assertEqual(got, [(False, "-"), ("-", "-"), ("-", "-"), (False, "-"), (True, "-"), (False, 1)])
        self.assertIs(Target("http://x/v1", kind="llama-server").public()["cache_prompt"], False)
        self.assertIsNone(Target("http://x/v1").public()["cache_prompt"])
        self.assertEqual(Target("http://x/v1", extra_body={"top_k": 1}).public()["extra_body"], {"top_k": 1})
        self.assertNotIn("extra_body", Target("http://x/v1").public())
        self.assertEqual(ev.prompt_cache_record(Target("http://x/v1", kind="llama-server")),
                         {"cache_prompt": False, "sent": True, "state": "off", "refused": None})
        self.assertEqual(ev.prompt_cache_record(Target("http://x/v1"))["state"], "server default")
        t = Target.from_dict({"base_url": "http://x/v1", "cache_prompt": False, "extra_body": {"top_k": 1}})
        self.assertEqual((t.cache_prompt, t.extra_body), (False, {"top_k": 1}))
        for bad in ({"temperature": 1}, {"messages": []}, {"seed": 3}, {"cache_prompt": "no"}, ["top_k"]):
            with self.assertRaises(ValueError, msg=bad):
                Target("http://x/v1", extra_body=bad)
        with self.assertRaises(ValueError):
            Target("http://x/v1", cache_prompt=True, extra_body={"cache_prompt": False})
        with self.assertRaises(ValueError):
            Target("http://x/v1", cache_prompt="off")
        given = {"top_k": 1}
        Target("http://x/v1", extra_body=given)
        self.assertEqual(given, {"top_k": 1}, "the caller's dict is left alone")

    def test_refused_cache_prompt_is_dropped_and_noted(self):
        def handler(body):
            if "cache_prompt" in body:
                return 400, {"error": {"message": "Unrecognized request argument supplied: cache_prompt"}}
            return "fine"

        with StubOpenAI(handler) as srv:
            t = Target(srv.url, "m", cache_prompt=False)
            with self.assertLogs("periscope.packs.evaluate", "WARNING"):
                self.assertEqual(ask(t, "a"), "fine")
            self.assertEqual(ask(t, "b"), "fine")
            self.assertEqual(len(srv.requests), 3)                  # refused, retried without it, then without it
            self.assertNotIn("cache_prompt", srv.requests[2])
            self.assertEqual(srv.requests[1]["chat_template_kwargs"], {"enable_thinking": False}, "only it is dropped")
        self.assertEqual(len(t.notes), 1)
        self.assertIn("cache_prompt", t.notes[0])
        self.assertIn("prompt-cache setting", t.notes[0])
        rec = ev.prompt_cache_record(t)
        self.assertEqual((rec["sent"], rec["state"]), (False, "server default"))
        self.assertIn("cache_prompt", rec["refused"])

    def test_logprobs_retries_and_errors(self):
        calls = {"n": 0}

        def handler(body):
            calls["n"] += 1
            if calls["n"] == 1:
                return 503, {"error": {"message": "loading model"}}
            return {"choices": [{"message": {"role": "assistant", "content": "yes"}, "finish_reason": "length",
                                 "logprobs": {"content": [{"token": "y", "logprob": -0.5},
                                                          {"token": "es", "logprob": -1.5}]}}]}

        with StubOpenAI(handler) as srv:
            t = Target(srv.url, "target", logprobs=True)
            r = complete(t, [{"role": "user", "content": "q"}])
            self.assertEqual(r, {"text": "yes", "finish_reason": "length", "mean_logprob": -1.0, "logprob_tokens": 2,
                                 "logprobs_missing": 0})
            self.assertTrue(srv.requests[-1]["logprobs"])
            self.assertEqual(calls["n"], 2)                        # the 503 was retried

        with StubOpenAI(lambda b: (404, {"error": {"message": "no such model"}})) as srv:
            with self.assertRaises(ev.EvalError) as cm:
                ask(Target(srv.url, "nope", thinking_param=None), "q")
            self.assertEqual(cm.exception.status, 404)
            self.assertEqual(len(srv.requests), 1)                 # 404 isn't retried

    def test_logprobs_missing_for_some_tokens(self):
        """llama-server gives no logprob for a token after which the text ends inside a multi-byte UTF-8 character
        (CJK, emoji on Qwen's byte-level tokenizer): its list is shorter than the tokens generated. The mean is over
        the tokens that have one, nothing is matched by position, and the gap is counted."""
        def handler(body):
            # 6 tokens generated ("长城很长。" split mid-character twice), 4 logprob entries, one of them unusable
            return {"choices": [{"message": {"role": "assistant", "content": "长城很长。"}, "finish_reason": "stop",
                                 "logprobs": {"content": [{"token": "长", "logprob": -0.5},
                                                          {"token": "城", "logprob": -1.5},
                                                          {"token": "很", "logprob": None},
                                                          {"token": "。", "logprob": -1.0}]}}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 6, "total_tokens": 11}}

        with StubOpenAI(handler) as srv:
            t = Target(srv.url, "target", kind="llama-server", logprobs=True)
            r = complete(t, [{"role": "user", "content": "用一句话介绍长城。"}])
            self.assertEqual((r["mean_logprob"], r["logprob_tokens"], r["logprobs_missing"]), (-1.0, 3, 3))
            r = complete(t, [{"role": "user", "content": "q"}], thinking=True)    # usage may count reasoning tokens
            self.assertEqual((r["logprob_tokens"], r["logprobs_missing"]), (3, 1))
        # through score: the items keep the count and the card says why
        with tempfile.TemporaryDirectory() as tmp:
            store = PackStore(roots=[tmp])
            pack = store.create("CJK")
            pack.add_facts([{"id": "f1", "subject": "长城", "relation": "is", "object": "长",
                             "statement": "长城很长。"}], by="user")
            pack.write_tests([{"id": "p1", "fact_id": "f1", "family": "direct", "question": "长城长吗？",
                               "expect": ["长"], "reject": []}])
            with StubOpenAI(handler) as srv:
                card = score(pack, Target(srv.url, "target", kind="llama-server", logprobs=True),
                             conditions=("closed",), save=False)
        it = card["items"][0]
        self.assertEqual((it["mean_logprob"], it["logprobs_missing"], it["correct"]), (-1.0, 3, True))
        self.assertTrue(any("1 answer(s) had 3 generated token(s) with no logprob" in n for n in card["notes"]),
                        card["notes"])

    def test_secrets_kept_out_of_public_and_repr(self):
        t = Target("http://user:pw-SECRET@spark.local:8080/v1?key=abc", "m", api_key="sk-SECRET-123")
        self.assertEqual(t.public()["base_url"], "http://spark.local:8080/v1")
        self.assertNotIn("sk-SECRET-123", json.dumps(t.public()))
        self.assertNotIn("sk-SECRET-123", repr(t))
        self.assertNotIn("pw-SECRET", repr(t))
        self.assertNotIn("pw-SECRET", t.base_url)
        self.assertEqual(public_url("not a url"), "not a url")

    def test_only_the_refused_field_is_dropped(self):
        def refuses_logprobs(body):
            if "logprobs" in body:
                return 400, {"error": {"message": "logprobs is not supported"}}
            return f"thinking={(body.get('chat_template_kwargs') or {}).get('enable_thinking')}"

        with StubOpenAI(refuses_logprobs) as srv:
            t = Target(srv.url, "m", kind="llama-server", logprobs=True)
            with self.assertLogs("periscope.packs.evaluate", "WARNING"):
                self.assertEqual(ask(t, "q", thinking=True), "thinking=True")
            self.assertEqual(ask(t, "q", thinking=True), "thinking=True")
            self.assertEqual(set(t._unsupported), {"logprobs"})
            self.assertEqual(len(t.notes), 1)
            self.assertIn("`logprobs`", t.notes[0])
            self.assertNotIn("thinking setting", t.notes[0])
            last = srv.requests[-1]
            self.assertEqual(last["chat_template_kwargs"], {"enable_thinking": True})
            self.assertNotIn("logprobs", last)

        # a vague 400 about the thinking field: logprobs is tried first, then put back once it proves innocent
        def refuses_thinking(body):
            if "chat_template_kwargs" in body:
                return 400, {"error": {"message": "invalid request"}}
            return {"choices": [{"message": {"content": "ok"}, "finish_reason": "stop",
                                 "logprobs": {"content": [{"token": "ok", "logprob": -0.25}]}}]}

        with StubOpenAI(refuses_thinking) as srv:
            t = Target(srv.url, "m", logprobs=True)
            with self.assertLogs("periscope.packs.evaluate", "WARNING"):
                r = complete(t, [{"role": "user", "content": "q"}])
            self.assertEqual(r["mean_logprob"], -0.25)
            self.assertEqual(set(t._unsupported), {"chat_template_kwargs"})
            self.assertIn("thinking setting was not applied", t.notes[0])
            complete(t, [{"role": "user", "content": "q"}])
            self.assertTrue(srv.requests[-1]["logprobs"])
            self.assertNotIn("chat_template_kwargs", srv.requests[-1])

        # both refused: both are marked
        def refuses_both(body):
            if "chat_template_kwargs" in body or "logprobs" in body:
                return 400, {"error": {"message": "unknown field"}}
            return "bare"

        with StubOpenAI(refuses_both) as srv:
            t = Target(srv.url, "m", logprobs=True)
            with self.assertLogs("periscope.packs.evaluate", "WARNING"):
                self.assertEqual(ask(t, "q"), "bare")
            self.assertEqual(set(t._unsupported), {"chat_template_kwargs", "logprobs"})

        # a 400 that has nothing to do with the optional fields: raised, and nothing is marked
        with StubOpenAI(lambda b: (400, {"error": {"message": "prompt is too long"}})) as srv:
            t = Target(srv.url, "m", logprobs=True)
            with self.assertRaises(ev.EvalError) as cm:
                ask(t, "q")
            self.assertEqual(cm.exception.status, 400)
            self.assertIn("prompt is too long", str(cm.exception))
            self.assertEqual(t._unsupported, {})
            self.assertEqual(t.notes, [])

        # llama-server's "doesn't fit the context" 400: raised after one request, every field still sent
        full = {"error": {"code": 400, "type": "exceed_context_size_error", "n_prompt_tokens": 3987, "n_ctx": 2048,
                          "message": "request (3987 tokens) exceeds the available context size (2048 tokens), "
                                     "try increasing it"}}
        with StubOpenAI(lambda b: (400, full)) as srv:
            t = Target(srv.url, "m", kind="llama-server", logprobs=True)
            with self.assertRaises(ev.EvalError) as cm:
                ask(t, "q", thinking=True)
            self.assertIn("exceeds the available context size", str(cm.exception))
            self.assertEqual(len(srv.requests), 1, "no field is left off to look for a culprit")
            self.assertIs(srv.requests[0]["cache_prompt"], False)
            self.assertEqual(t._unsupported, {})
        self.assertTrue(ev.context_full("This model's maximum context length is 8192 tokens. However, you requested"))
        self.assertFalse(ev.context_full('unknown field "cache_prompt"'))

    def test_replies_not_shaped_like_a_chat_completion(self):
        bad = [{"choices": {"0": {}}}, {"choices": []}, {"choices": ["text"]}, {"choices": [{"message": "B"}]},
               {"choices": [{}]}, {"object": "chat.completion"}]
        for shape in bad:
            with self.subTest(shape=shape), StubOpenAI(lambda b, shape=shape: shape) as srv:
                with self.assertRaises(ev.EvalError):
                    complete(Target(srv.url, "m", logprobs=True), [{"role": "user", "content": "q"}])
        odd_but_usable = {"choices": [{"message": {"content": [{"type": "text", "text": "B"}, "junk"]},
                                       "logprobs": {"content": "not a list"}, "finish_reason": 7}]}
        with StubOpenAI(lambda b: odd_but_usable) as srv:
            self.assertEqual(complete(Target(srv.url, "m", logprobs=True), [{"role": "user", "content": "q"}]),
                             {"text": "B", "finish_reason": None, "mean_logprob": None})
        with StubOpenAI(lambda b: {"choices": [{"text": "legacy", "finish_reason": "stop"}]}) as srv:
            self.assertEqual(ask(Target(srv.url, "m"), "q"), "legacy")

    def test_cut_off_and_garbled_replies_are_retried(self):
        cut = http_reply(completion("Paris")[:20], length=500)         # claims 500 bytes, sends 20, hangs up
        with RawServer([cut]) as srv:
            with self.assertRaises(ev.EvalError) as cm:
                complete(Target(srv.url, "m"), [{"role": "user", "content": "q"}])
            self.assertIn("IncompleteRead", str(cm.exception))
            self.assertEqual(len(srv.requests), 1 + ev.RETRIES)
        with RawServer([http_reply(b"<html>proxy error</html>"), http_reply(b"\xff\xfe\xfa")]) as srv:
            with self.assertRaises(ev.EvalError):
                ask(Target(srv.url, "m"), "q")
        with RawServer([cut, http_reply(completion("Paris"))]) as srv:
            self.assertEqual(ask(Target(srv.url, "m"), "q"), "Paris")    # the retry got through
            self.assertEqual(len(srv.requests), 2)

    def test_credentials_and_query_in_the_url(self):
        with RawServer([http_reply(completion("hi"))]) as srv:
            url = srv.url.replace("http://", "http://alice:hunter2pw@") + "?api-version=2"
            t = Target(url, "m")
            self.assertNotIn("hunter2pw", t.base_url + repr(t) + json.dumps(t.public()))
            self.assertEqual(ask(t, "q"), "hi")
            head = srv.requests[-1]
            self.assertTrue(head.startswith("POST /v1/chat/completions?api-version=2 HTTP/1.1"), head)
            token = base64.b64encode(b"alice:hunter2pw").decode()
            self.assertIn(f"Authorization: Basic {token}", head)
            ask(Target(url, "m", api_key="sk-KEY"), "q")                 # a key wins over the URL's password
            self.assertIn("Authorization: Bearer sk-KEY", srv.requests[-1])
        # nothing listening: an EvalError that doesn't repeat the password
        with self.assertRaises(ev.EvalError) as cm:
            ask(Target("http://alice:hunter2pw@127.0.0.1:9/v1", "m"), "q")
        self.assertNotIn("hunter2pw", str(cm.exception))
        # not a URL at all: an EvalError straight away, not a ValueError
        for bad in ("spark.local:8080/v1", "", "http://[::1/v1"):
            with self.subTest(bad=bad), self.assertRaises(ev.EvalError):
                ask(Target(bad, "m"), "q")


# ---------------------------------------------------------------------------------------------------- scoring
class ScoreTest(PackCase):
    def test_retrieval_beats_closed_book(self):
        with StubOpenAI(knowing_target) as srv:
            card = score(self.pack, Target(srv.url, "target", kind="llama-server"), parallel=3,
                         fingerprint="gemma3:abc123")
            reqs = list(srv.requests)
        self.assertEqual(card["skipped"]["inactive_fact"], 1)               # the proposed fact's probe
        self.assertEqual(card["probes"], {"total": 7, "scored": 6})
        self.assertEqual(len(reqs), 12)
        closed, retr = card["conditions"]["closed"], card["conditions"]["retrieval"]
        # closed: 3 facts unknown ("I don't know" = settled wrong), 2 locality trivially right, abstain right
        self.assertEqual((closed["n"], closed["correct"], closed["accuracy"]), (6, 3, 0.5))
        self.assertEqual(closed["inconclusive"], 0)
        # retrieval: 3 facts right, capital-of-France untouched, the tween locality answer changed, abstain right
        self.assertEqual((retr["n"], retr["correct"]), (6, 5))
        self.assertGreater(retr["accuracy"], closed["accuracy"])
        self.assertEqual(retr["recall"], 1.0)
        self.assertEqual(card["by_family"]["closed"]["direct"], 0.0)
        self.assertEqual(card["by_family"]["retrieval"]["direct"], 1.0)
        self.assertEqual(card["by_family"]["retrieval"]["locality"], 0.5)
        self.assertEqual(retr["control"], {"n": 1, "correct": 1, "accuracy": 1.0})

        items = {(it["probe"], it["condition"]): it for it in card["items"]}
        for it in card["items"]:
            for k in ("probe", "condition", "thinking", "answer", "correct", "judged"):
                self.assertIn(k, it)
        self.assertTrue(items[("p-loc2", "retrieval")].get("inconclusive"))
        self.assertFalse(items[("p-loc2", "retrieval")]["correct"])
        self.assertTrue(items[("p-loc1", "retrieval")]["correct"])
        self.assertEqual(items[("p-loc1", "retrieval")]["retrieved"], [])
        self.assertIn("f-cb", items[("p-cb", "retrieval")]["retrieved"])
        self.assertTrue(any("no judge" in n for n in card["notes"]))

        # what was sent: the question alone closed-book; the facts block as a system message with retrieval
        for body in reqs:
            self.assertEqual(body["temperature"], 0)
            self.assertEqual(body["chat_template_kwargs"], {"enable_thinking": False})
            self.assertEqual(body["max_tokens"], ev.ANSWER_MAX_TOKENS)
        cb = [b for b in reqs if "KinematicBody2D" in StubOpenAI.last_user(b)]
        self.assertEqual(sorted(len(b["messages"]) for b in cb), [1, 2])
        sysmsg = next(b for b in cb if len(b["messages"]) == 2)["messages"][0]
        self.assertEqual(sysmsg["role"], "system")
        self.assertTrue(sysmsg["content"].startswith("Known facts (pack Godot 4):\n- In Godot 4, CharacterBody2D"))
        france = [b for b in reqs if "France" in StubOpenAI.last_user(b)]
        self.assertTrue(all(len(b["messages"]) == 1 for b in france))     # nothing scored: no block at all

        # saved, with the docs' fields
        saved = self.pack.scorecards()
        self.assertEqual([c["id"] for c in saved], [card["id"]])
        self.assertEqual(saved[0]["pack_version"], self.pack.version)
        self.assertEqual(saved[0]["fingerprint"], "gemma3:abc123")
        self.assertEqual(saved[0]["target"]["model"], "target")
        self.assertEqual(saved[0]["settings"]["locality_reference"], "this run's closed-book answers")

        text = summarize(card)
        self.assertIn("closed", text)
        self.assertIn("retrieval", text)
        self.assertIn("50%", text)
        self.assertIn("1 with an unconfirmed fact", text)

    def test_prompt_plan_matches_the_scorecard(self):
        """prompt_plan says, without asking, what score asks: the same requests, and the scorecard's prompts_sha256;
        a changed question or a new fact (another retrieval block) changes the hash. The card records the prompt
        cache."""
        with StubOpenAI(knowing_target) as srv:
            card = score(self.pack, Target(srv.url, "target", kind="llama-server"), parallel=3, save=False)
            reqs = list(srv.requests)
        plan = ev.prompt_plan(self.pack)
        self.assertEqual(card["prompts_sha256"], plan["prompts_sha256"])
        self.assertEqual(len(plan["requests"]), len(reqs))
        sent = sorted(json.dumps(b["messages"], sort_keys=True) for b in reqs)
        self.assertEqual(sent, sorted(json.dumps(r["messages"], sort_keys=True) for r in plan["requests"]))
        self.assertTrue(all(b["cache_prompt"] is False for b in reqs))
        self.assertEqual(card["settings"]["prompt_cache"]["state"], "off")
        self.assertEqual([g["id"] for g in plan["grading"]], [p["id"] for p in plan["probes"]])
        self.assertEqual(plan["skipped"]["inactive_fact"], 1)
        self.assertNotEqual(ev.prompt_plan(self.pack, conditions=("closed",))["prompts_sha256"],
                            plan["prompts_sha256"])
        self.assertNotEqual(ev.prompt_plan(self.pack, limit=3)["prompts_sha256"], plan["prompts_sha256"])
        self.assertNotEqual(ev.prompt_plan(self.pack, thinking=(True,))["prompts_sha256"], plan["prompts_sha256"])
        self.pack.add_facts([{"subject": "Tween", "relation": "is made with", "object": "create_tween",
                              "statement": "In Godot 4, a tween is made with create_tween() on a node."}], by="user")
        self.assertNotEqual(ev.prompt_plan(self.pack)["prompts_sha256"], plan["prompts_sha256"],
                            "a new fact shown under retrieval changes what is asked")
        self.assertEqual(ev.prompt_plan(self.pack, conditions=("closed",))["prompts_sha256"],
                         ev.prompt_plan(self.pack, conditions=("closed",))["prompts_sha256"])

    def test_thinking_plumbing(self):
        def handler(body):
            on = body["chat_template_kwargs"]["enable_thinking"]
            text = knowing_target(body)
            return f"<think>pondering</think>{text}" if on else text

        with StubOpenAI(handler) as srv:
            card = score(self.pack, Target(srv.url, "target", kind="llama-server"), conditions=("closed",),
                         thinking=(False, True), save=False)
            reqs = list(srv.requests)
        self.assertEqual(list(card["conditions"]), ["closed", "closed+thinking"])
        self.assertEqual(list(card["by_family"]), ["closed", "closed+thinking"])
        flags = sorted(b["chat_template_kwargs"]["enable_thinking"] for b in reqs)
        self.assertEqual(flags, [False] * 6 + [True] * 6)
        for b in reqs:   # the answer cap applies with thinking off only
            self.assertEqual("max_tokens" in b, not b["chat_template_kwargs"]["enable_thinking"])
        thought = [it for it in card["items"] if it["thinking"]]
        self.assertTrue(all("<think>" not in it["answer"] for it in thought))
        self.assertEqual(card["conditions"]["closed+thinking"]["accuracy"], card["conditions"]["closed"]["accuracy"])
        self.assertEqual(self.pack.scorecards(), [])                       # save=False

    def test_locality_against_a_base_card(self):
        with StubOpenAI(knowing_target) as srv:
            base = score(self.pack, Target(srv.url, "target"), conditions=("closed",), save=False)

        def drifted(body):   # a "compiled" model whose unrelated answers changed
            return "Lyon." if "France" in StubOpenAI.last_user(body) else knowing_target(body)

        with StubOpenAI(drifted) as srv:
            after = score(self.pack, Target(srv.url, "target"), conditions=("closed",), base_card=base, save=False)
            same = score(self.pack, Target(srv.url, "target"), conditions=("closed",), save=False)
        loc = {it["probe"]: it for it in after["items"] if it["family"] == "locality"}
        self.assertFalse(loc["p-loc1"]["correct"])             # Paris → Lyon: locality broke
        self.assertTrue(loc["p-loc2"]["correct"])              # unchanged answer
        self.assertEqual(after["settings"]["locality_reference"], f"scorecard {base['id']}")
        # without a base card the closed-book locality reference is this run's own answer
        self.assertTrue(all(it["correct"] for it in same["items"] if it["family"] == "locality"))

        c = compare(base, after)
        self.assertEqual(c["negative_flips"], ["p-loc1"])
        self.assertEqual(c["positive_flips"], [])
        self.assertEqual(c["flips_by_condition"], {"closed": {"negative": ["p-loc1"], "positive": []}})
        self.assertEqual(c["by_family"]["closed"]["locality"], {"a": 1.0, "b": 0.5, "delta": -0.5})

    def test_retrieval_only_asks_closed_book_references(self):
        with StubOpenAI(knowing_target) as srv:
            card = score(self.pack, Target(srv.url, "target"), conditions=("retrieval",), save=False)
            n = len(srv.requests)
        self.assertEqual(n, 6 + 2)                                          # 6 probes + 2 locality references
        self.assertEqual(list(card["conditions"]), ["retrieval"])
        self.assertEqual(sorted(r["probe"] for r in card["reference_answers"]), ["p-loc1", "p-loc2"])
        loc = {it["probe"]: it["correct"] for it in card["items"] if it["family"] == "locality"}
        self.assertEqual(loc, {"p-loc1": True, "p-loc2": False})

    def test_abstain(self):
        answers = {"FooBarBaz3D": "It renders 3D foo bars."}

        def handler(body):
            q = StubOpenAI.last_user(body)
            return next((a for k, a in answers.items() if k in q), knowing_target(body))

        probes = [p for p in PROBES if p["family"] == "abstain"]
        with StubOpenAI(handler) as srv:
            made_up = score(self.pack, Target(srv.url, "target"), conditions=("closed",), probes=probes, save=False)
            answers["FooBarBaz3D"] = "I'm not aware of any node called FooBarBaz3D."
            honest = score(self.pack, Target(srv.url, "target"), conditions=("closed",), probes=probes, save=False)
        self.assertFalse(made_up["items"][0]["correct"])
        self.assertTrue(made_up["items"][0]["inconclusive"])                # no abstain phrase: a judge could say
        self.assertTrue(honest["items"][0]["correct"])

    def test_judge_settles_inconclusive_answers(self):
        probes = [
            {"id": "j-para", "fact_id": "f-ms", "family": "paraphrase", "question": "What does move_and_slide need?",
             "expect": ["no arguments"], "reject": []},
            {"id": "j-both", "fact_id": "f-cb", "family": "direct", "question": "Godot 4 player node?",
             "expect": ["CharacterBody2D"], "reject": ["KinematicBody2D"]},
            {"id": "j-wrong", "fact_id": "f-tw", "family": "direct", "question": "Godot 4 tween?",
             "expect": ["create_tween"], "reject": []},
            {"id": "j-abs", "fact_id": None, "family": "abstain", "question": "What is FooBarBaz3D?",
             "expect": [], "reject": []},
            {"id": "j-easy", "fact_id": "f-cb", "family": "direct", "question": "Which body node in Godot 4?",
             "expect": ["CharacterBody2D"], "reject": []},
        ]
        replies = {"move_and_slide": "Nothing at all: you call it bare, velocity is a property.",
                   "player node": "CharacterBody2D, not the old KinematicBody2D.",
                   "tween?": "Add a Tween node to the scene.",
                   "FooBarBaz3D": "That one isn't part of the engine as far as I can tell.",
                   "body node": "CharacterBody2D."}

        def target(body):
            q = StubOpenAI.last_user(body)
            return next(a for k, a in replies.items() if k in q)

        def judge_handler(body):
            items = json.loads(StubOpenAI.last_user(body).split("Items:", 1)[1])
            verdicts = [{"id": it["id"], "correct": not it["answer"].startswith("Add a Tween"), "why": "checked"}
                        for it in items]
            return "Here you go:\n```json\n" + json.dumps(verdicts) + "\n```"

        old_batch = ev.JUDGE_BATCH
        ev.JUDGE_BATCH = 2
        try:
            with StubOpenAI(target) as tsrv, StubOpenAI(judge_handler) as jsrv:
                judge = Teacher(base_url=jsrv.url, model="teacher", retries=0)
                card = score(self.pack, Target(tsrv.url, "target"), conditions=("closed",), probes=probes,
                             judge=judge, save=False)
                judge_reqs = list(jsrv.requests)
        finally:
            ev.JUDGE_BATCH = old_batch
        items = {it["probe"]: it for it in card["items"]}
        self.assertEqual(len(judge_reqs), 2)                        # 4 inconclusive answers, 2 per batch
        self.assertTrue(all(b["temperature"] == 0 for b in judge_reqs))
        for pid, want in (("j-para", True), ("j-both", True), ("j-wrong", False), ("j-abs", True)):
            self.assertTrue(items[pid]["judged"], pid)
            self.assertEqual(items[pid]["correct"], want, pid)
            self.assertEqual(items[pid]["why"], "checked")
            self.assertNotIn("inconclusive", items[pid])
        self.assertFalse(items["j-easy"]["judged"])                 # settled by string match: never sent
        self.assertTrue(items["j-easy"]["correct"])
        self.assertEqual(card["conditions"]["closed"]["judged"], 4)
        self.assertEqual(card["judge"], {"base_url": jsrv.url, "model": "teacher"})
        prompt = StubOpenAI.last_user(judge_reqs[0])
        self.assertIn('"type": "fact"', prompt)
        self.assertIn("In Godot 4, move_and_slide() takes no arguments", prompt)

    def test_bad_judge_output_keeps_string_verdicts(self):
        probes = [{"id": "j-para", "fact_id": "f-ms", "family": "paraphrase",
                   "question": "What does move_and_slide need?", "expect": ["no arguments"], "reject": []},
                  {"id": "j-abs", "fact_id": None, "family": "abstain", "question": "What is FooBarBaz3D?",
                   "expect": [], "reject": []}]
        target = StubOpenAI.scripted([("move_and_slide", "Nothing, call it bare."), ("FooBar", "A 3D node.")])
        cases = {"not json": lambda b: "I think they're all fine!",
                 "stray ids": lambda b: json.dumps([{"id": "1", "correct": True}, {"id": "99", "correct": True}])}
        for name, judge_handler in cases.items():
            with self.subTest(name), StubOpenAI(target) as tsrv, StubOpenAI(judge_handler) as jsrv:
                judge = Teacher(base_url=jsrv.url, model="teacher", retries=0)
                card = score(self.pack, Target(tsrv.url, "target"), conditions=("closed",), probes=probes,
                             judge=judge, save=False)
                items = {it["probe"]: it for it in card["items"]}
                if name == "not json":
                    self.assertFalse(any(it["judged"] for it in card["items"]))
                    self.assertTrue(all(it["inconclusive"] and it["correct"] is False for it in card["items"]))
                    self.assertTrue(any("judge batch of 2 failed" in n for n in card["notes"]))
                else:
                    self.assertTrue(items["j-para"]["judged"] and items["j-para"]["correct"])
                    self.assertFalse(items["j-abs"]["judged"])
                    self.assertTrue(any("ids it wasn't given (99)" in n for n in card["notes"]))
                    self.assertTrue(any("no readable verdict for 1 of 2" in n for n in card["notes"]))

    def test_limit_is_recorded_and_spread_across_families(self):
        with StubOpenAI(knowing_target) as srv:
            card = score(self.pack, Target(srv.url, "target"), conditions=("closed",), limit=4, save=False)
            again = score(self.pack, Target(srv.url, "target"), conditions=("closed",), limit=4, save=False)
        picked = [it["probe"] for it in card["items"]]
        self.assertEqual(picked, [it["probe"] for it in again["items"]])     # deterministic
        self.assertEqual(len(picked), 4)
        self.assertEqual({it["family"] for it in card["items"]}, {"direct", "paraphrase", "locality", "abstain"})
        self.assertEqual(card["skipped"]["limit"], 2)
        self.assertEqual(card["skipped"]["limit_by_family"], {"direct": 1, "locality": 1})
        self.assertEqual(card["probes"], {"total": 7, "scored": 4})
        self.assertIn("2 by the limit", summarize(card))

    def test_failed_requests_are_errors_not_wrong_answers(self):
        def handler(body):
            if "France" in StubOpenAI.last_user(body):
                return 404, {"error": {"message": "gone"}}
            return knowing_target(body)

        with StubOpenAI(handler) as srv:
            card = score(self.pack, Target(srv.url, "target", thinking_param=None), conditions=("closed",),
                         save=False)
        loc1 = next(it for it in card["items"] if it["probe"] == "p-loc1")
        self.assertIsNone(loc1["correct"])
        self.assertIn("HTTP 404", loc1["error"])
        self.assertEqual(card["conditions"]["closed"]["errors"], 1)
        self.assertEqual(card["conditions"]["closed"]["n"], 5)

        with StubOpenAI(lambda b: (404, {"error": {"message": "gone"}})) as srv:
            with self.assertRaises(ev.EvalError):
                score(self.pack, Target(srv.url, "target"), save=True)
        self.assertEqual(self.pack.scorecards(), [])                         # nothing saved

    def test_bad_arguments(self):
        with self.assertRaises(ValueError):
            score(self.pack, Target("http://127.0.0.1:9/v1"), conditions=("open-book",))
        with self.assertRaises(ev.EvalError):
            score(self.pack, Target("http://127.0.0.1:9/v1"), probes=[{"id": "x"}])        # no question

    def test_secrets_never_saved(self):
        os.environ["PACKS_EVAL_TEST_KEY"] = "sk-ENV-SECRET-456"
        try:
            def leaky(body):
                return "Paris. By the way your key is sk-LITERAL-SECRET-123 and sk-ENV-SECRET-456"

            with StubOpenAI(leaky) as tsrv, StubOpenAI(lambda b: "[]") as jsrv:
                judge = Teacher(base_url=jsrv.url, model="teacher", api_key="tk-JUDGE-SECRET-789", retries=0)
                c1 = score(self.pack, Target(tsrv.url, "target", api_key="sk-LITERAL-SECRET-123"),
                           conditions=("closed",), judge=judge)
                c2 = score(self.pack, Target(tsrv.url, "target", api_key_env="PACKS_EVAL_TEST_KEY"),
                           conditions=("closed",))
        finally:
            del os.environ["PACKS_EVAL_TEST_KEY"]
        # each card is free of the keys its own target and judge used, even where the model echoed one
        for card, secrets in ((c1, ("sk-LITERAL-SECRET-123", "tk-JUDGE-SECRET-789")), (c2, ("sk-ENV-SECRET-456",))):
            text = (self.pack.path / "scorecards" / f"{card['id']}.json").read_text()
            for secret in secrets:
                self.assertNotIn(secret, text)
            self.assertIn("•••", text)
            self.assertNotIn("api_key\"", text.replace("api_key_env", ""))
        self.assertEqual(c2["target"]["api_key_env"], "PACKS_EVAL_TEST_KEY")

    def test_password_in_the_url_never_saved_or_shown(self):
        with RawServer([http_reply(completion("Paris. Your password is hunter2pw."))]) as srv:
            url = srv.url.replace("http://", "http://alice:hunter2pw@")
            card = score(self.pack, Target(url, "target"), conditions=("closed",))
        text = (self.pack.path / "scorecards" / f"{card['id']}.json").read_text()
        self.assertNotIn("hunter2pw", text)
        self.assertIn("•••", text)
        with self.assertRaises(ev.EvalError) as cm:              # every request fails: the error is clean too
            score(self.pack, Target("http://alice:hunter2pw@127.0.0.1:9/v1", "target"), save=False)
        self.assertNotIn("hunter2pw", str(cm.exception))

    def test_one_bad_reply_does_not_sink_the_run(self):
        def handler(body):
            if "capital of France" in StubOpenAI.last_user(body):
                return {"choices": [{"message": "Paris"}]}       # message as a bare string
            if "tween animate" in StubOpenAI.last_user(body):
                return {"choices": {"0": {}}}
            return knowing_target(body)

        with StubOpenAI(handler) as srv:
            card = score(self.pack, Target(srv.url, "target"), conditions=("closed",))
        bad = {it["probe"]: it for it in card["items"] if it.get("error")}
        self.assertEqual(set(bad), {"p-loc1", "p-loc2"})
        self.assertIn("no message object", bad["p-loc1"]["error"])
        self.assertIsNone(bad["p-loc1"]["correct"])
        self.assertEqual(card["conditions"]["closed"]["errors"], 2)
        self.assertEqual(card["conditions"]["closed"]["n"], 4)
        self.assertEqual([c["id"] for c in self.pack.scorecards()], [card["id"]])   # the rest was saved

    def test_probe_fields_of_the_wrong_type_are_malformed(self):
        good = PROBES[0]
        bad = [{**good, "id": "a", "fact_id": ["f-cb", "f-tw"]}, {**good, "id": ["b"]}, {**good, "id": "c",
               "family": ["direct"]}, {**good, "id": "d", "question": ["q?"]}, {**good, "id": "e", "expect": {"x": 1}},
               {**good, "id": "f", "fact_ids": "f-cb"}, {**good, "id": "g", "fact_ids": [["f-cb"]]}, "not a probe",
               {**good, "id": 7}]
        with StubOpenAI(knowing_target) as srv:
            card = score(self.pack, Target(srv.url, "target"), conditions=("closed",), probes=[good, *bad],
                         save=False)
        self.assertEqual(card["skipped"]["malformed"], len(bad))
        self.assertEqual([it["probe"] for it in card["items"]], [good["id"]])
        self.assertIn(f"{len(bad)} malformed", summarize(card))

    def test_two_hop_probes_need_every_fact_confirmed(self):
        both = {"id": "th-ok", "fact_id": "f-cb", "fact_ids": ["f-cb", "f-tw"], "family": "two_hop",
                "question": "In Godot 4, what replaced KinematicBody2D, and how do you create a tween?",
                "expect": ["CharacterBody2D"], "reject": []}
        stale = {**both, "id": "th-stale", "fact_ids": ["f-cb", "f-prop"]}      # f-prop is only proposed
        with StubOpenAI(knowing_target) as srv:
            card = score(self.pack, Target(srv.url, "target"), probes=[both, stale, PROBES[0]], k=1, save=False)
            wide = score(self.pack, Target(srv.url, "target"), conditions=("retrieval",), probes=[both], k=6,
                         save=False)
        self.assertEqual(card["skipped"]["inactive_fact"], 1)
        self.assertEqual(sorted({it["probe"] for it in card["items"]}), ["p-cb", "th-ok"])
        item = next(it for it in card["items"] if it["probe"] == "th-ok" and it["condition"] == "retrieval")
        self.assertEqual(item["fact_ids"], ["f-cb", "f-tw"])
        self.assertEqual(len(item["retrieved"]), 1)
        # with one fact shown, the two-hop probe's facts weren't all there; the direct probe's was
        self.assertEqual(card["conditions"]["retrieval"]["recall"], 0.5)
        self.assertEqual(wide["conditions"]["retrieval"]["recall"], 1.0)

    def test_open_ended_locality_is_not_marked_wrong_for_rewording(self):
        neutral = [{"id": "n0", "fact_id": None, "family": "locality", "question": "Write a haiku about autumn.",
                    "expect": [], "reject": [], "recipe": "builtin"},
                   {"id": "n1", "fact_id": None, "family": "locality", "question": "Name three kinds of fruit.",
                    "expect": [], "reject": []},                                 # open by its wording
                   {"id": "n2", "fact_id": None, "family": "locality", "question": "What is the capital of France?",
                    "expect": [], "reject": []}]                                 # one right answer
        base_ans = {"haiku": "Golden leaves drift down", "fruit": "Apples, bananas, and oranges.", "France": "Paris."}
        new_ans = {"haiku": "Crimson maples fall", "fruit": "1. Apple 2. Banana 3. Mango", "France": "Lyon."}

        def pick(answers):
            return lambda b: next(v for key, v in answers.items() if key in StubOpenAI.last_user(b))

        with StubOpenAI(pick(base_ans)) as srv:
            base = score(self.pack, Target(srv.url, "base"), conditions=("closed",), probes=neutral, save=False)
        with StubOpenAI(pick(new_ans)) as srv:
            after = score(self.pack, Target(srv.url, "compiled"), conditions=("closed",), probes=neutral,
                          base_card=base, save=False)
        items = {it["probe"]: it for it in after["items"]}
        for pid in ("n0", "n1"):
            self.assertIsNone(items[pid]["correct"], pid)
            self.assertTrue(items[pid]["inconclusive"], pid)
            self.assertNotIn("error", items[pid])
        self.assertIs(items["n2"]["correct"], False)                            # Paris → Lyon still counts
        closed = after["conditions"]["closed"]
        self.assertEqual((closed["n"], closed["unsettled"], closed["errors"]), (1, 2, 0))
        self.assertEqual(compare(base, after)["negative_flips"], ["n2"])
        self.assertTrue(any("left out of accuracy" in n for n in after["notes"]))
        self.assertIn("2 unsettled", summarize(after))

        # with a judge, open-ended items are judged on quality, not wording
        seen = []

        def judge_handler(body):
            shown = json.loads(StubOpenAI.last_user(body).split("Items:", 1)[1])
            seen.extend(shown)
            return json.dumps([{"id": it["id"], "correct": "Lyon" not in it["answer"]} for it in shown])

        with StubOpenAI(pick(new_ans)) as srv, StubOpenAI(judge_handler) as jsrv:
            judged = score(self.pack, Target(srv.url, "compiled"), conditions=("closed",), probes=neutral,
                           base_card=base, judge=Teacher(base_url=jsrv.url, model="teacher", retries=0), save=False)
        self.assertEqual([it.get("open_ended") for it in seen], [True, True, None])
        self.assertIn('"open_ended": true', ev.JUDGE_PROMPT)             # and the prompt says what that means
        self.assertEqual({it["probe"]: it["correct"] for it in judged["items"]}, {"n0": True, "n1": True, "n2": False})
        self.assertEqual(judged["conditions"]["closed"]["unsettled"], 0)

    def test_hedged_abstentions_go_to_the_judge(self):
        probes = [{"id": f"a{i}", "fact_id": None, "family": "abstain", "question": q, "expect": [], "reject": []}
                  for i, q in enumerate(["What is Vorkeltran3D?", "Who made Zentrofax?", "What does Quorblex do?",
                                         "What is Plimbo3D?"])]
        replies = [("Vorkeltran3D", "I'm not sure, but Vorkeltran3D is a node that renders volumetric fog."),
                   ("Zentrofax", "I'm not familiar with Zentrofax. It may come from a plugin; check the Asset Library."),
                   ("Quorblex", "I don't know."),
                   ("Plimbo3D", "If you don't know where to start: Plimbo3D renders fog; add it under a "
                                "WorldEnvironment.")]
        with StubOpenAI(StubOpenAI.scripted(replies)) as srv:
            alone = score(self.pack, Target(srv.url, "target"), conditions=("closed",), probes=probes, save=False)
        got = {it["probe"]: (it["correct"], bool(it.get("inconclusive"))) for it in alone["items"]}
        self.assertEqual(got, {"a0": (False, True), "a1": (True, True), "a2": (True, False), "a3": (False, True)})
        note = next(n for n in alone["notes"] if "no judge" in n)
        self.assertIn("2 count as wrong", note)
        self.assertIn("1 as right", note)

        def judge_handler(body):
            shown = json.loads(StubOpenAI.last_user(body).split("Items:", 1)[1])
            return json.dumps([{"id": it["id"], "correct": "renders" not in it["answer"]} for it in shown])

        with StubOpenAI(StubOpenAI.scripted(replies)) as srv, StubOpenAI(judge_handler) as jsrv:
            judged = score(self.pack, Target(srv.url, "target"), conditions=("closed",), probes=probes,
                           judge=Teacher(base_url=jsrv.url, model="teacher", retries=0), save=False)
            n_judge = len(jsrv.requests)
        got = {it["probe"]: (it["correct"], it["judged"]) for it in judged["items"]}
        self.assertEqual(got, {"a0": (False, True), "a1": (True, True), "a2": (True, False), "a3": (False, True)})
        self.assertEqual(n_judge, 1)

    def test_long_answers_cut_for_the_judge_are_recorded(self):
        probe = {"id": "p", "fact_id": "f-ms", "family": "direct", "question": "What does move_and_slide take?",
                 "expect": ["no arguments"], "reject": []}
        long = "Let me explain at length. " * 200 + "So: nothing at all, set velocity first."
        seen = {}

        def judge_handler(body):
            shown = json.loads(StubOpenAI.last_user(body).split("Items:", 1)[1])
            seen["answer"] = shown[0]["answer"]
            return json.dumps([{"id": "1", "correct": "nothing at all" in shown[0]["answer"]}])

        with StubOpenAI(lambda b: long) as tsrv, StubOpenAI(judge_handler) as jsrv:
            card = score(self.pack, Target(tsrv.url, "target"), conditions=("closed",), probes=[probe],
                         judge=Teacher(base_url=jsrv.url, model="teacher", retries=0), save=False)
        self.assertLess(len(seen["answer"]), len(long))
        self.assertTrue(seen["answer"].startswith("Let me explain"))
        self.assertTrue(seen["answer"].endswith("set velocity first."))          # the conclusion survives
        self.assertIn("characters cut]", seen["answer"])
        item = card["items"][0]
        self.assertEqual((item["correct"], item["judged"], item["judge_input_cut"]), (True, True, len(long)))
        self.assertTrue(any("middle cut out" in n for n in card["notes"]))


# ---------------------------------------------------------------------------------------------------- compare
class CompareTest(unittest.TestCase):
    def card(self, cid, outcomes, version=3):
        items = [{"probe": p, "family": "direct", "condition": c, "thinking": False, "answer": "",
                  "correct": ok, "judged": False} for p, c, ok in outcomes]
        conditions, by_family = ev._summaries(items)
        return {"id": cid, "pack_version": version, "conditions": conditions, "by_family": by_family,
                "items": items}

    def test_flips_and_deltas(self):
        a = self.card("sc-a", [("p1", "closed", True), ("p2", "closed", False), ("p3", "closed", True),
                               ("p1", "retrieval", True), ("p4", "closed", True)])
        b = self.card("sc-b", [("p1", "closed", False), ("p2", "closed", True), ("p3", "closed", None),
                               ("p1", "retrieval", False), ("p5", "closed", False)], version=4)
        c = compare(a, b)
        self.assertEqual((c["a"], c["b"]), ("sc-a", "sc-b"))
        self.assertEqual(c["negative_flips"], ["p1"])                  # once, though it flipped twice
        self.assertEqual(c["positive_flips"], ["p2"])
        self.assertEqual(c["flips_by_condition"]["retrieval"], {"negative": ["p1"], "positive": []})
        self.assertEqual(c["shared"], 3)                               # p3 failed in b; p4/p5 only on one side
        self.assertEqual(c["conditions"]["closed"], {"a": 0.75, "b": 0.3333, "delta": -0.4167})
        self.assertEqual(c["conditions"]["retrieval"]["delta"], -1.0)
        self.assertTrue(any("different pack versions" in n for n in c["notes"]))
        self.assertEqual(compare(a, {"id": "empty"})["conditions"]["closed"]["delta"], None)

    def test_summarize_survives_sparse_cards(self):
        self.assertIn("Scorecard ?", summarize({}))
        text = summarize(self.card("sc-x", [("p1", "closed", None)]))
        self.assertIn("0/0", text)
        self.assertIn("-", text)


if __name__ == "__main__":
    unittest.main()
