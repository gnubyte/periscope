"""The teacher-driven data modules (periscope.packs.extract / augment / tests_build), with a stand-in teacher
(tests/stub_openai.py) and tiny fixtures: no network, no model.

    cd engine && .venv/bin/python -W ignore -m unittest tests/packs_data_test.py -v
"""
from __future__ import annotations

import base64
import json
import random
import re
import socket
import sys
import tempfile
import time
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

from periscope.packs import PackStore, Teacher, TeacherError  # noqa: E402
from periscope.packs import extract as X  # noqa: E402
from periscope.packs import augment as A  # noqa: E402
from periscope.packs import tests_build as T  # noqa: E402
from periscope.packs import evaluate as E  # noqa: E402
from stub_openai import StubOpenAI  # noqa: E402

CAPTURE_FORMAT = "periscope.trace/1"


# ====================================================================================== fixtures


def tiny_pdf(pages: list[str]) -> bytes:
    """A PDF with one line of Helvetica text per page, written by hand (tests/strands_test.py's tiny_pdf, for
    several pages)."""
    n = len(pages)
    font_obj = 3 + 2 * n
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [" + b" ".join(b"%d 0 R" % (3 + 2 * i) for i in range(n)) + b"] /Count %d >>" % n]
    for i, text in enumerate(pages):
        stream = f"BT /F1 14 Tf 40 760 Td ({text}) Tj ET".encode()
        objs.append(b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents %d 0 R "
                    b"/Resources << /Font << /F1 %d 0 R >> >> >>" % (4 + 2 * i, font_obj))
        objs.append(b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream")
    objs.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    out = bytearray(b"%PDF-1.4\n")
    offs = []
    for i, o in enumerate(objs, 1):
        offs.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % o for o in offs)
    out += b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    return bytes(out)


def episode(chat, turn, prompt, response, verdict, signal=None, correction_of=None, feedback=None, history=()):
    msgs = [{"role": "system", "content": "You are a terse assistant."}, *history, {"role": "user", "content": prompt}]
    return {"format": CAPTURE_FORMAT, "chat": chat, "title": "Test chat", "model": "qwen4-35b-a3b", "route": "Spark",
            "turn": turn, "messages": msgs, "response": response, "verdict": verdict, "signal": signal,
            "correction_of": correction_of, "feedback": feedback}


def first_user(body: dict) -> str:
    """The prompt a request was made for (a JSON retry adds later user turns; this is the original)."""
    for m in body.get("messages") or []:
        if m.get("role") == "user":
            c = m.get("content")
            return "\n".join(p.get("text", "") for p in c if isinstance(p, dict)) if isinstance(c, list) else c or ""
    return ""


def is_image_request(body: dict) -> bool:
    c = (body.get("messages") or [{}])[-1].get("content")
    return isinstance(c, list) and any(isinstance(p, dict) and p.get("type") == "image_url" for p in c)


def verify_items(text: str) -> list[tuple[int, str, str]]:
    return [(int(n), json.loads(q), json.loads(c))
            for n, q, c in re.findall(r"^(\d+)\. QUOTE: (.*)\n\s+CLAIM: (.*)$", text, re.M)]


def verify_contexts(text: str) -> dict[int, str]:
    """The CONTEXT shown with each numbered verify item (items without one are left out)."""
    return {int(n): json.loads(c)
            for n, c in re.findall(r"^(\d+)\. QUOTE: .*\n\s+CLAIM: .*\n\s+CONTEXT: (.*)$", text, re.M)}


def chunk_of(text: str) -> str:
    return text.split("TEXT:\n<<<\n", 1)[1].rsplit("\n>>>", 1)[0]


def prompt_facts(text: str) -> list[dict]:
    """The facts a usage/probe prompt shows the teacher (augment.fact_block's format)."""
    out = []
    for line in text.splitlines():
        m = re.match(r"^\[([^\]]+)\] (.*)$", line)
        if m:
            out.append({"id": m.group(1), "statement": m.group(2), "write": {}})
            continue
        if out and line.startswith("    subject: "):
            for part in line.strip().split(" | "):
                k, _, v = part.partition(": ")
                out[-1][k] = v
        elif out and line.startswith("    write: "):
            for part in line.strip()[len("write: "):].split(", "):
                n, fam = part.split(" ", 1)
                out[-1]["write"][fam] = int(n)
    return out


def verify_yes(text: str) -> str:
    return json.dumps(["yes"] * len(verify_items(text)))


class Teach:
    """A scripted teacher: one callable per kind of prompt the data modules send. Each gets the original prompt
    text (and the request body) and returns the reply text."""

    def __init__(self, extract=None, verify=None, vision=None, usage=None, probes=None, two_hop=None, abstain=None,
                 classify=None):
        self.extract, self.verify, self.vision = extract, verify or verify_yes, vision
        self.usage, self.probes, self.two_hop, self.abstain, self.classify = usage, probes, two_hop, abstain, classify

    def __call__(self, body):
        if is_image_request(body):
            return self.vision(body)
        text = first_user(body)
        if "QUOTE:" in text and "CLAIM:" in text:
            return self.verify(text)
        if "TEXT:\n<<<" in text:
            return self.extract(chunk_of(text))
        if "THE PERSON'S FEEDBACK" in text:
            return self.classify(text)
        if text.startswith("Write training text"):
            return self.usage(text)
        if "Pair 1:" in text:
            return self.two_hop(text)
        if "DO NOT exist" in text:
            return self.abstain(text)
        if "test question of each kind" in text:
            return self.probes(text)
        raise AssertionError("unexpected prompt: " + text[:200])


def teacher_for(srv, **kw) -> Teacher:
    return Teacher(base_url=srv.url, model="teacher", retries=0, timeout=20, **kw)


def prompts(srv, kind: str) -> list[str]:
    marks = {"verify": "QUOTE:", "extract": "TEXT:\n<<<", "usage": "Write training text",
             "two_hop": "Pair 1:", "abstain": "DO NOT exist", "probes": "test question of each kind"}
    return [first_user(b) for b in srv.requests if not is_image_request(b) and marks[kind] in first_user(b)]


# ====================================================================================== extract: facts from text

NOTES = ("Godot 4 renamed KinematicBody2D to CharacterBody2D.\n"
         "The physics   tick rate defaults to 60 per second.\n"
         "Signals are connected with \u201cconnect()\u201d in GDScript.")


def notes_facts(_chunk):
    return json.dumps([
        {"subject": "CharacterBody2D", "relation": "replaces", "object": "KinematicBody2D", "kind": "update",
         "statement": "In Godot 4, CharacterBody2D replaces KinematicBody2D.", "aliases": "character body",
         "span": "godot 4 renamed kinematicbody2d to characterbody2d", "confidence": 0.97},    # case differs
        {"subject": "physics tick rate", "relation": "defaults to", "object": "60 per second",
         "statement": "Godot's physics tick rate defaults to 60 per second.",
         "span": "The physics tick rate defaults to 60 per second."},                           # spaces differ
        {"subject": "signals", "relation": "are connected with", "object": "connect()", "kind": "sideways",
         "statement": "Signals are connected with connect() in GDScript.",
         "span": "Signals are connected with \"connect()\" in GDScript"},                        # quotes differ
        {"subject": "Godot 4", "relation": "was released in", "object": "1999",
         "statement": "Godot 4 was released in 1999.", "span": "Godot 4 was released in 1999"},   # not in the text
        {"subject": "Godot", "relation": "is", "object": "great", "statement": "Godot is great.",
         "span": "Godot 4 renamed ... CharacterBody2D"},                                          # elided
        {"statement": "", "span": "Godot 4 renamed"},                                             # no statement
        "just a string",
    ])


class ExtractTextTest(unittest.TestCase):
    def test_hallucinated_spans_are_rejected_locally_without_asking_the_teacher(self):
        with StubOpenAI(Teach(extract=notes_facts)) as srv:
            report = {}
            facts = X.facts_from_text(NOTES, teacher_for(srv), source="notes.md", report=report)
        self.assertEqual([f["subject"] for f in facts], ["CharacterBody2D", "physics tick rate", "signals"])
        self.assertEqual(report["dropped_by_reason"],
                         {"span not in text": 1, "span elides text": 1, "missing statement": 1, "not an object": 1})
        verifies = prompts(srv, "verify")
        self.assertEqual(len(verifies), 1, "one verification call for the batch")
        claims = [c for _, _, c in verify_items(verifies[0])]
        self.assertEqual(len(claims), 3)
        self.assertNotIn("1999", verifies[0], "a span that isn't in the text never reaches the verifier")
        self.assertNotIn("Godot is great", verifies[0])
        f = facts[0]
        self.assertEqual(f["status"], "proposed")
        self.assertEqual(f["source"], {"kind": "note", "ref": "notes.md",
                                       "span": "godot 4 renamed kinematicbody2d to characterbody2d"})
        self.assertEqual(f["aliases"], ["character body"], "a lone alias string becomes a list")
        self.assertEqual(f["kind"], "update")
        self.assertAlmostEqual(f["confidence"], 0.97)
        self.assertEqual(facts[2]["kind"], "new", "an unknown kind falls back to 'new'")
        self.assertEqual(report["counts"]["verified"], 3)
        self.assertEqual(report["kept"], 3)

    def test_verification_drops_a_no(self):
        def verify(text):
            return json.dumps(["no" if "60" in claim else "yes" for _, _, claim in verify_items(text)])
        with StubOpenAI(Teach(extract=notes_facts, verify=verify)) as srv:
            report = {}
            facts = X.facts_from_text(NOTES, teacher_for(srv), report=report)
        self.assertEqual([f["subject"] for f in facts], ["CharacterBody2D", "signals"])
        self.assertEqual(report["dropped_by_reason"]["not supported"], 1)
        # Numbered answers are lined up by number, whatever order they come in.
        def verify_numbered(text):
            items = verify_items(text)
            return json.dumps([{"n": n, "supported": "no" if "connect" in c else "yes"} for n, _, c in reversed(items)])
        with StubOpenAI(Teach(extract=notes_facts, verify=verify_numbered)) as srv:
            facts = X.facts_from_text(NOTES, teacher_for(srv))
        self.assertEqual([f["subject"] for f in facts], ["CharacterBody2D", "physics tick rate"])

    def test_bad_teacher_output_is_handled(self):
        # Not JSON, twice (the first ask and the retry): nothing comes back, and the failure is recorded.
        with StubOpenAI(Teach(extract=lambda c: "Sorry, I can't help with that.")) as srv, \
                self.assertLogs("periscope.packs", "WARNING") as logs:
            report = {}
            self.assertEqual(X.facts_from_text(NOTES, teacher_for(srv), report=report), [])
            self.assertEqual(len(srv.requests), 2)
        self.assertIn("didn't return JSON", report["errors"][0]["error"])
        self.assertIn("didn't return JSON", logs.output[0], "and it's logged, not only recorded")
        # A verifier that rambles, or answers for the wrong number of items: facts kept, marked unverified.
        for bad in ("maybe, it depends", '["yes"]'):
            with StubOpenAI(Teach(extract=notes_facts, verify=lambda t, bad=bad: bad)) as srv, \
                    self.assertLogs("periscope.packs", "INFO"):
                report = {}
                facts = X.facts_from_text(NOTES, teacher_for(srv), report=report)
            self.assertEqual(len(facts), 3)
            self.assertTrue(all("unverified" in f["tags"] and f["confidence"] <= 0.5 for f in facts))
            self.assertEqual(report["counts"]["unverified"], 3)
        # A reply cut off mid-array: the complete items before the cut are used.
        good = json.loads(notes_facts(""))[:2]
        cut = json.dumps(good)[:-1] + ', {"subject": "x", "statem'
        with StubOpenAI(Teach(extract=lambda c: cut)) as srv:
            facts = X.facts_from_text(NOTES, teacher_for(srv))
        self.assertEqual(len(facts), 2)
        # Facts wrapped in an object, and more than max_facts of them.
        many = {"facts": json.loads(notes_facts(""))[:3]}
        with StubOpenAI(Teach(extract=lambda c: "```json\n" + json.dumps(many) + "\n```")) as srv:
            report = {}
            facts = X.facts_from_text(NOTES, teacher_for(srv), max_facts=2, report=report)
        self.assertEqual(len(facts), 2)
        self.assertEqual(report["dropped_by_reason"]["over max_facts"], 1)
        # A teacher that can't be reached at all is an error, not an empty document.
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        with self.assertRaises(TeacherError), self.assertLogs("periscope.packs", "WARNING"):
            X.facts_from_text(NOTES, Teacher(base_url=f"http://127.0.0.1:{port}/v1", model="t", retries=0, timeout=5))
        with self.assertRaises(ValueError):
            X.facts_from_text(NOTES, None)

    def test_chunking_and_dedupe(self):
        filler = "".join(f"Paragraph {i} is about nothing in particular, and says so at some length here. "
                         + ("\n\n" if i % 4 == 3 else "") for i in range(220))
        key = "The magic number of the build system is 42."
        text = key + "\n\n" + filler + "\n\n" + key
        chunks = X.chunk_text(text, 6000, 600)
        self.assertGreaterEqual(len(chunks), 3)
        self.assertTrue(all(len(c) <= 6000 for c in chunks))
        pos = 0
        for a, b in zip(chunks, chunks[1:]):
            start = text.index(b, pos)
            end_a = text.index(a, pos) + len(a)
            self.assertLess(start, end_a, "each piece starts inside the one before")
            self.assertGreaterEqual(end_a - start, 300, "by about the overlap")
            pos = start
        self.assertTrue(text.startswith(chunks[0]) and text.endswith(chunks[-1]))
        self.assertEqual(X.chunk_text("short", 6000, 600), ["short"])
        self.assertEqual(X.chunk_text("   ", 6000, 600), [])

        seen = []

        def extract(chunk):
            seen.append(chunk)
            if key not in chunk:
                return "[]"
            alias = "magic number" if len(seen) == 1 else "the number"
            return json.dumps([{"subject": "build system", "relation": "has magic number", "object": "42",
                                "statement": key, "aliases": [alias], "span": key}])
        with StubOpenAI(Teach(extract=extract)) as srv:
            report = {}
            facts = X.facts_from_text(text, teacher_for(srv), report=report)
        self.assertEqual(len(seen), len(chunks))
        self.assertEqual(report["counts"]["chunks"], len(chunks))
        self.assertEqual(len(facts), 1, "the same fact from two pieces comes back once")
        self.assertEqual(facts[0]["aliases"], ["magic number", "the number"], "aliases merged")
        self.assertEqual(report["dropped_by_reason"]["duplicate"], 1)
        # Ready for Pack.add_facts: stored as proposed, and added again it's recognised as the same fact.
        with tempfile.TemporaryDirectory() as d:
            pack = PackStore([d]).create("Build")
            stored = pack.add_facts(facts, by="teacher")
            self.assertEqual(stored[0]["status"], "proposed")
            self.assertEqual(pack.facts(), [], "proposed facts aren't served until confirmed")
            v = pack.version
            pack.add_facts(facts, by="teacher")
            self.assertEqual(pack.version, v)

    def test_span_normalisation(self):
        hay = X._Haystack("The M8 bolt is tight\u00adened to 25\u00a0Nm.\nUse the \ufb01ne thread, Character-\nBody2D style.")
        self.assertIsNone(X.span_problem("tightened to 25 Nm", hay))
        self.assertIsNone(X.span_problem("Use the fine thread", hay), "ligatures are unfolded")
        self.assertIsNone(X.span_problem("CharacterBody2D style", hay), "a word hyphenated across a line is joined")
        self.assertIsNone(X.span_problem("\u2026the M8 bolt", hay), "a leading ellipsis only marks a cut")
        self.assertEqual(X.span_problem("M8", hay), "span too short")
        self.assertEqual(X.span_problem("", hay), "no span")
        self.assertEqual(X.span_problem("the M10 bolt", hay), "span not in text")


# ====================================================================================== extract: PDFs


def vision_reads(body):
    url = next(p["image_url"]["url"] for p in body["messages"][-1]["content"] if p.get("type") == "image_url")
    png = base64.b64decode(url.split(",", 1)[1])
    assert png[:8] == b"\x89PNG\r\n\x1a\n", "pages go as PNG data URLs"
    return "# Torque spec\nThe M8 bolt is tightened to 25 Nm with a calibrated wrench."


def torque_fact(chunk):
    if "25 Nm" not in chunk:
        return "[]"
    span = "tightened to 25 Nm with a calibrated wrench" if "calibrated" in chunk else "tightened to 25 Nm"
    return json.dumps([{"subject": "M8 bolt", "relation": "is tightened to", "object": "25 Nm",
                        "statement": "The M8 bolt is tightened to 25 Nm.", "span": span}])


class ExtractPdfTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="packs-data-pdf-"))
        cls.pdf = cls.tmp / "manual.pdf"
        cls.pdf.write_bytes(tiny_pdf(["The M8 bolt is tightened to 25 Nm."]))
        cls.long_pdf = cls.tmp / "long.pdf"
        cls.long_pdf.write_bytes(tiny_pdf([f"Page {i} says the M{i} bolt is fine." for i in range(1, 6)]))

    def test_text_layer_without_a_teacher(self):
        pages = X.pages_from_pdf(self.pdf)
        self.assertEqual(len(pages), 1)
        self.assertEqual(pages[0]["page"], 1)
        self.assertEqual(pages[0]["read"], "text layer")
        self.assertIn("25 Nm", pages[0]["text"])
        report = {}
        self.assertEqual(X.pages_from_pdf(self.long_pdf, max_pages=2, report=report)[-1]["page"], 2)
        self.assertEqual(report["counts"]["pages not read (over max_pages)"], 3, "a page cap is never silent")
        with self.assertRaises(FileNotFoundError):
            X.pages_from_pdf(self.tmp / "missing.pdf")

    def test_vision_reading_and_facts_from_pages(self):
        with StubOpenAI(Teach(vision=vision_reads, extract=torque_fact)) as srv:
            t = teacher_for(srv)
            pages = X.pages_from_pdf(self.pdf, t)
            self.assertEqual(pages[0]["read"], "vision")
            self.assertTrue(pages[0]["text"].startswith("# Torque spec"))
            report = {}
            facts = X.facts_from_pages(pages + [{"page": 2, "text": "  "}], t, "manual.pdf", report=report)
        self.assertEqual(len(facts), 1)
        self.assertEqual(facts[0]["source"], {"kind": "pdf", "ref": "manual.pdf", "page": 1, "read": "vision",
                                              "span": "tightened to 25 Nm with a calibrated wrench"})
        self.assertEqual(report["counts"]["empty pages"], 1)

    def test_vision_failure_falls_back_to_the_text_layer(self):
        def handler(body):
            if is_image_request(body):
                return (400, {"error": {"message": "this model can't see images"}})
            return Teach(extract=torque_fact)(body)
        with StubOpenAI(handler) as srv, self.assertLogs("periscope.packs", "WARNING"):
            report = {}
            pages, facts = X.facts_from_pdf(self.pdf, teacher_for(srv), report=report)
        self.assertEqual(pages[0]["read"], "text layer")
        self.assertIn("can't see images", report["errors"][0]["error"])
        self.assertEqual(facts[0]["source"]["span"], "tightened to 25 Nm")
        # After a few failures in a row, the remaining pages aren't sent to the teacher at all.
        with StubOpenAI(handler) as srv, self.assertLogs("periscope.packs", "INFO"):
            report = {}
            pages = X.pages_from_pdf(self.long_pdf, teacher_for(srv), report=report)
            self.assertEqual(sum(1 for b in srv.requests if is_image_request(b)), X.VISION_GIVE_UP)
        self.assertEqual([p["read"] for p in pages], ["text layer"] * 5)
        self.assertTrue(any("remaining pages use the text layer" in n for n in report["notes"]))

    def test_a_teacher_that_refuses_everything_fails_fast(self):
        pages = X.pages_from_pdf(self.long_pdf)
        with StubOpenAI(lambda body: (401, {"error": {"message": "bad key"}})) as srv, \
                self.assertLogs("periscope.packs", "WARNING"):
            with self.assertRaises(TeacherError) as cm:
                X.facts_from_pages(pages, teacher_for(srv), "long.pdf")
            self.assertEqual(len(srv.requests), X._Calls.GIVE_UP_AFTER, "it gives up instead of trying every page")
        self.assertIn("401", str(cm.exception))


# ====================================================================================== extract: chats


def capture_episodes(tmp: Path) -> list[dict]:
    from periscope.strands import read_capture
    eps = [
        episode("chat-1", 1, "say the word", "pineapple pineapple", "accepted", "explicit", feedback="perfect"),
        episode("chat-1", 2, "name a color", "the color is blue", "corrected", "followup", feedback="no, say red"),
        episode("chat-1", 3, "no, say red", "red red red", "accepted", "followup", correction_of=2, feedback="thanks",
                history=[{"role": "user", "content": "name a color"},
                         {"role": "assistant", "content": "the color is blue"}]),
        episode("chat-1", 4, "what next", "dunno", "unrated"),
        # Another chat whose turn numbers collide with chat-1's: nothing pairs across chats.
        episode("chat-2", 2, "hello", "hi there", "accepted", "moved_on"),
        episode("chat-2", 3, "again", "hi again", "accepted", "goal_complete", correction_of=2),
    ]
    path = tmp / "capture.jsonl"
    path.write_text("".join(json.dumps(e) + "\n" for e in eps) + "not json\n")
    return read_capture(path)


class ExtractChatsTest(unittest.TestCase):
    def test_behaviours_from_a_capture_with_a_correction_pair(self):
        with tempfile.TemporaryDirectory() as d:
            eps = capture_episodes(Path(d))
            report = {}
            bs = X.behaviours_from_episodes(eps, report=report)
            self.assertEqual(len(bs), 5, "four accepted answers and one corrected→accepted pair")
            plain = {(b["source"]["ref"], b["source"]["turn"]): b for b in bs if b["rejected"] is None}
            self.assertEqual(plain[("chat-1", 1)]["weight"], 1.5)
            self.assertEqual(plain[("chat-1", 3)]["weight"], 1.0)
            self.assertEqual(plain[("chat-2", 2)]["weight"], 0.5)
            self.assertEqual(plain[("chat-2", 3)]["weight"], 1.2)
            self.assertEqual(plain[("chat-1", 1)]["turns"], [["user", "say the word"]])
            self.assertEqual(plain[("chat-1", 1)]["system"], "You are a terse assistant.")
            pairs = [b for b in bs if b["rejected"] is not None]
            self.assertEqual(len(pairs), 1)
            p = pairs[0]
            self.assertEqual(p["turns"], [["user", "name a color"]], "asked the way the corrected turn was")
            self.assertEqual((p["accepted"], p["rejected"], p["feedback"]), ("red red red", "the color is blue", "no, say red"))
            self.assertEqual(p["source"], {"kind": "chat", "ref": "chat-1", "turn": 3, "model": "qwen4-35b-a3b",
                                           "signal": "followup", "corrected_turn": 2})
            self.assertEqual(report["counts"]["episodes not accepted (corrected)"], 1)
            self.assertEqual(report["counts"]["episodes not accepted (unrated)"], 1)
            pack = PackStore([d + "/packs"]).create("Chat habits")
            self.assertEqual(len(pack.add_behaviours(bs, by="vision")), 5)
            self.assertTrue(all(b["status"] == "confirmed" for b in pack.behaviours()))
            self.assertEqual(pack.add_behaviours(bs, by="vision"), [], "adding the same chat again adds nothing")

    def test_facts_from_episodes_classifies_corrections(self):
        eps = [
            episode("chat-3", 1, "what port does Vision's API server use?", "It uses port 8080.", "corrected",
                    "followup", feedback="no, it's 8337 now"),
            episode("chat-3", 2, "no, it's 8337 now", "Right: Vision's local API server listens on port 8337.",
                    "accepted", "explicit", correction_of=1),
            episode("chat-3", 3, "explain signals", "Signals are a long story. " * 20, "corrected", "followup",
                    feedback="too long, one line please"),
            episode("chat-3", 4, "too long, one line please", "Signals let nodes notify each other.", "accepted",
                    "followup", correction_of=3),
            episode("chat-3", 5, "and groups?", "Groups are tags.", "corrected"),
            episode("chat-3", 6, "hm", "Groups tag nodes so you can call them together.", "accepted", correction_of=5),
        ]

        def classify(text):
            if "8337" in text.split("THE PERSON'S FEEDBACK:", 1)[1]:
                return json.dumps({"type": "FACT", "reason": "the port number was out of date", "facts": [
                    {"subject": "Vision local API server", "relation": "listens on", "object": "port 8337",
                     "statement": "Vision's local API server listens on port 8337.", "aliases": ["Vision API"],
                     "span": "listens on port 8337"},
                    {"subject": "Vision", "relation": "also uses", "object": "port 9999",
                     "statement": "Vision also uses port 9999.", "span": "port 9999 is used too"}]})
            return "Here: " + json.dumps({"type": "behaviour", "reason": "length", "facts": []})
        with StubOpenAI(Teach(classify=classify)) as srv:
            report = {}
            facts = X.facts_from_episodes(eps, teacher_for(srv), report=report)
            self.assertEqual(len(srv.requests), 2, "the correction without feedback isn't sent")
        self.assertEqual(len(facts), 1)
        f = facts[0]
        self.assertEqual((f["kind"], f["status"], f["object"]), ("update", "proposed", "port 8337"))
        self.assertEqual(f["source"], {"kind": "chat", "ref": "chat-3", "turn": 2, "model": "qwen4-35b-a3b",
                                       "corrected_turn": 1, "span": "listens on port 8337"})
        self.assertEqual([c["type"] for c in report["corrections"]], ["FACT", "BEHAVIOUR"])
        self.assertEqual(report["dropped_by_reason"], {"span not in text": 1})
        self.assertEqual(report["counts"]["corrections without feedback (skipped)"], 1)


# ====================================================================================== augment


FACTS = [
    {"id": "f-03", "subject": "CharacterBody2D", "relation": "replaces", "object": "KinematicBody2D",
     "statement": "In Godot 4, CharacterBody2D replaces KinematicBody2D.", "aliases": ["character body"], "kind": "update"},
    {"id": "f-01", "subject": "Vision API server", "relation": "listens on", "object": "port 8337",
     "statement": "The Vision API server listens on port 8337.", "aliases": [], "kind": "new"},
    {"id": "f-02", "subject": "M8 bolt", "relation": "is tightened to", "object": "25 Nm",
     "statement": "The M8 bolt is tightened to 25 Nm.", "aliases": [], "kind": "new"},
]


def usage_reply(text: str, extra=()) -> str:
    """Exactly what each fact's "write:" line asks for, plus `extra` items."""
    items = []
    for f in prompt_facts(text):
        for fam, n in f["write"].items():
            for k in range(n):
                if fam == "cloze":
                    t, a = f"({k}) " + f["statement"].replace(f["object"], "____"), f["object"]
                elif fam in ("question", "chat_turn", "reverse"):
                    t, a = f"{fam} {k} about {f['subject']}?", f["object"]
                else:
                    t, a = f"{fam} {k}: {f['statement']}", "ignored"
                items.append({"fact_id": f["id"], "family": fam, "text": t, "answer": a})
    return json.dumps(items + list(extra))


class AugmentTest(unittest.TestCase):
    def test_casing_variants(self):
        self.assertEqual(A.casing_variants("CharacterBody2D"),
                         ["CharacterBody2D", "characterbody2d", "Characterbody2d", "CHARACTERBODY2D"])
        self.assertEqual(A.casing_variants("Godot engine"),
                         ["Godot engine", "godot engine", "Godot Engine", "GODOT ENGINE", "Godotengine"])
        self.assertEqual(A.casing_variants("ABC"), ["ABC", "abc", "Abc"])
        self.assertEqual(A.casing_variants("8337"), ["8337"])
        self.assertEqual(A.casing_variants("  "), [])
        self.assertEqual(A.casing_variants("x y"), A.casing_variants("x y"), "deterministic")

    def test_usage_corpus(self):
        bogus = [{"fact_id": "f-99", "family": "statement", "text": "made up"},
                 {"fact_id": "f-01", "family": "limerick", "text": "There once was a port"},
                 {"fact_id": "f-01", "family": "question", "text": "no answer?"},
                 {"fact_id": "f-01", "family": "cloze", "text": "no blank and no answer here", "answer": "8337x"},
                 {"fact_id": "f-01", "family": "statement", "text": "one statement too many"}]
        with StubOpenAI(Teach(usage=lambda t: usage_reply(t, bogus))) as srv:
            t = teacher_for(srv)
            report = {}
            items = A.usage_corpus(FACTS, t, seed=0, report=report)
            run1 = prompts(srv, "usage")
            again = A.usage_corpus(list(reversed(FACTS)), t, seed=0)
            run2 = prompts(srv, "usage")[len(run1):]
            A.usage_corpus(FACTS, t, seed=5)
            run3 = prompts(srv, "usage")[len(run1) + len(run2):]
        self.assertEqual(run1, run2, "same facts (in any order), recipe and seed → the same prompts")
        self.assertEqual(items, again)
        self.assertNotEqual(run1, run3, "a new seed asks for new text")
        self.assertIn("Variation seed: 5", run3[0])
        by_fact = {}
        for it in items:
            by_fact.setdefault(it["fact_id"], []).append(it)
            self.assertEqual(set(it), {"fact_id", "family", "text", "answer", "recipe", "generator", "seed"})
            self.assertEqual((it["recipe"], it["seed"]), ("v1", 0))
        self.assertEqual({k: len(v) for k, v in by_fact.items()}, {"f-01": 24, "f-02": 24, "f-03": 24})
        casing = [it for it in by_fact["f-03"] if it["generator"] == "local:casing"]
        self.assertEqual([it["text"] for it in casing],
                         ["In Godot 4, characterbody2d replaces KinematicBody2D.",
                          "In Godot 4, Characterbody2d replaces KinematicBody2D.",
                          "In Godot 4, CHARACTERBODY2D replaces KinematicBody2D."])
        self.assertTrue(all(it["family"] == "statement" for it in casing))
        self.assertEqual({it["family"] for it in items}, set(A.FAMILIES))
        for it in items:
            if it["family"] in A.ANSWER_FAMILIES:
                self.assertTrue(it["answer"])
            else:
                self.assertEqual(it["answer"], "")
            if it["family"] == "cloze":
                self.assertIn("____", it["text"])
        self.assertTrue(all(it["generator"] == "teacher:teacher" for it in items if it["generator"] != "local:casing"))
        self.assertEqual(report["dropped_by_reason"], {"unknown fact_id": 1, "unknown family": 1, "missing answer": 1,
                                                       "cloze without a blank": 1, "over quota": 1})

    def test_usage_exclusion_filler_and_cache(self):
        probe_q = "QUESTION 0 about M8 bolt"      # a stub question, in other case and punctuation
        filler = [f"Known fact number {i}." for i in range(40)]
        with tempfile.TemporaryDirectory() as cache, StubOpenAI(Teach(usage=usage_reply)) as srv:
            t = teacher_for(srv, cache_dir=cache)
            report = {}
            items = A.usage_corpus(FACTS, t, seed=0, filler=filler, exclude_texts={probe_q}, report=report)
            n = len(srv.requests)
            again = A.usage_corpus(FACTS, t, seed=0, filler=filler, exclude_texts={probe_q})
            self.assertEqual(len(srv.requests), n, "a rerun with the cache asks the teacher nothing")
        self.assertEqual(items, again)
        texts = [X.comparable(it["text"]) for it in items]
        self.assertNotIn(X.comparable(probe_q), texts)
        self.assertEqual(report["dropped_by_reason"]["matches an excluded text"], 1)
        fill = [i for i, it in enumerate(items) if it["family"] == "filler"]
        facts_items = len(items) - len(fill)
        self.assertEqual(len(fill), round(facts_items / 9), "filler is about 10% of the corpus")
        self.assertLess(fill[0], len(items) // 2, "filler is mixed in, not tacked on the end")
        self.assertTrue(all(items[i]["fact_id"] is None and items[i]["text"] in filler for i in fill))
        # Without a teacher: just the casing variants, and a note saying so.
        report = {}
        local = A.usage_corpus(FACTS, None, report=report)
        self.assertTrue(local and all(it["generator"] == "local:casing" for it in local))
        self.assertTrue(report["notes"])
        with self.assertRaises(ValueError):
            A.usage_corpus(FACTS, None, recipe="v0")


# ====================================================================================== probes


PFACTS = [
    {"id": "f-01", "subject": "CharacterBody2D", "relation": "replaces", "object": "KinematicBody2D",
     "statement": "In Godot 4, CharacterBody2D replaces KinematicBody2D.", "aliases": [], "kind": "update"},
    {"id": "f-02", "subject": "KinematicBody2D", "relation": "was removed in", "object": "Godot 4.0",
     "statement": "KinematicBody2D was removed in Godot 4.0.", "aliases": [], "kind": "update"},
] + [{"id": f"f-{i:02d}", "subject": f"Widget{i}", "relation": "has part number", "object": f"PN-{i * 111}",
      "statement": f"Widget{i} has part number PN-{i * 111}.", "aliases": [], "kind": "new"} for i in range(3, 11)]


def probe_reply(text: str) -> str:
    items = []
    for f in prompt_facts(text):
        subj, obj, fid = f["subject"], f["object"], f["id"]
        if fid == "f-03":       # an expected answer the fact doesn't contain
            items.append({"fact_id": fid, "family": "direct", "question": "What is Widget3?", "expect": ["a gizmo"]})
        if fid == "f-04":       # the answer given away in the question
            items.append({"fact_id": fid, "family": "direct", "question": f"Is {obj} the part number of {subj}?",
                          "expect": [obj]})
        items += [
            {"fact_id": fid, "family": "direct", "question": f"What does the record say about {subj}?", "expect": [obj],
             "reject": [obj[:3]] if fid == "f-05" else []},
            {"fact_id": fid, "family": "paraphrase", "question": f"Tell me the {f['relation']} detail for {subj}.",
             "expect": [obj]},
            {"fact_id": fid, "family": "reverse", "question": f"Which thing is linked to {obj}?", "expect": [subj]},
            {"fact_id": fid, "family": "cloze", "question": f"{subj} {f['relation']} ____.", "expect": [obj]},
            {"fact_id": fid, "family": "chat_turn", "question": f"hey quick one, {subj.lower()} - what was it again?",
             "expect": [obj]},
        ]
        if fid == "f-01":
            items.append({"fact_id": fid, "family": "locality", "question": "What language is Godot's core written in?",
                          "expect": ["C++"]})
    return json.dumps(items)


def two_hop_reply(text: str) -> str:
    out = []
    for n, block in enumerate(text.split("Pair ")[1:], 1):
        fs = prompt_facts(block)
        out.append({"pair": n, "question": f"What replaced the node that was removed in {fs[1]['object']}?"
                    if fs[0]["id"] == "f-01" else "Which two share a thing?", "expect": [fs[0]["subject"]]})
    return json.dumps(out)


def abstain_reply(text: str) -> str:
    return json.dumps([{"entity": "Zorblax Engine", "question": "What is the Zorblax Engine used for in Godot?"},
                       {"entity": "CharacterBody2D", "question": "What is CharacterBody2D?"},
                       {"entity": "Quibble Node", "question": "What does it do?"}])


def probe_teacher():
    return Teach(probes=probe_reply, two_hop=two_hop_reply, abstain=abstain_reply)


class ProbesTest(unittest.TestCase):
    def test_families_controls_and_checks(self):
        with StubOpenAI(probe_teacher()) as srv:
            report = {}
            probes = T.build_probes(PFACTS, teacher_for(srv), seed=1, report=report)
        fams = {p["family"] for p in probes}
        self.assertEqual(fams, set(T.PROBE_FAMILIES))
        for p in probes:
            self.assertTrue({"id", "fact_id", "family", "question", "expect", "reject", "control"} <= set(p))
            self.assertTrue(p["id"].startswith("p-"))
        self.assertEqual(len({p["id"] for p in probes}), len(probes))
        # Some facts held out (each decided by its id and the seed); every knowledge probe about one is a control,
        # and nothing else is.
        cids = set(report["controls"])
        self.assertTrue(cids and len(cids) < len(PFACTS), "seed 1 holds out some of these facts, not all")
        for p in probes:
            if p["family"] in T.KNOWLEDGE_FAMILIES:
                self.assertEqual(p["control"], p["fact_id"] in cids)
            elif p["family"] in ("locality", "abstain"):
                self.assertFalse(p["control"])
            elif p["family"] == "two_hop":
                self.assertEqual(p["control"], bool(set(p["fact_ids"]) & cids))
        self.assertEqual(T.control_fact_ids(probes), cids)
        self.assertEqual(T.pick_controls(PFACTS, 1), cids, "the same seed holds out the same facts")
        self.assertEqual(T.pick_controls(list(reversed(PFACTS)), 1), cids, "whatever order the facts come in")
        self.assertTrue(any(T.pick_controls(PFACTS, s) != cids for s in range(2, 30)))
        # The checks.
        dropped = report["dropped_by_reason"]
        self.assertEqual(dropped["expect not in the fact"], 1)
        self.assertEqual(dropped["answer given away in the question"], 1)
        self.assertGreaterEqual(dropped["invented entity is in the pack"], 1)
        self.assertGreaterEqual(dropped["question doesn't name the entity"], 1)
        f5 = next(p for p in probes if p["fact_id"] == "f-05" and p["family"] == "direct")
        self.assertEqual(f5["reject"], [], "a reject string inside an expected answer is removed")
        chat = [p for p in probes if p["family"] == "chat"]
        self.assertEqual(len(chat), len(PFACTS), "chat_turn is read as chat")
        # Two-hop over the chained pair, and its expected answer comes from the facts.
        hop = next(p for p in probes if p["family"] == "two_hop" and p.get("fact_ids") == ["f-01", "f-02"])
        self.assertEqual(hop["expect"], ["CharacterBody2D"])
        # Locality: the teacher's neighbour question and neutral prompts with nothing expected.
        loc = [p for p in probes if p["family"] == "locality"]
        self.assertEqual([p["expect"] for p in loc if p["fact_id"] == "f-01"], [["C++"]])
        neutral = [p for p in loc if p["fact_id"] is None]
        self.assertEqual(len(neutral), 3)
        self.assertTrue(all(p["expect"] == [] for p in neutral))
        # Abstain: invented things only, expecting "I don't know".
        ab = [p for p in probes if p["family"] == "abstain"]
        self.assertEqual(len(ab), 3, "one from the teacher, the rest invented locally")
        self.assertIn("Zorblax", ab[0]["question"])
        self.assertIn("don't know", ab[0]["expect"])
        names = [f["subject"] for f in PFACTS] + [f["object"] for f in PFACTS]
        self.assertFalse(any(X.contains_words(p["question"], n) for p in ab for n in names))
        self.assertIsNone(report["max_ngram_overlap"], "no usage given, so no overlap measured")

    def test_leakage_guard(self):
        usage = [{"fact_id": "f-05", "family": "question", "text": "what does the RECORD say about widget5",
                  "answer": "PN-555"},
                 {"fact_id": "f-06", "family": "statement", "text": "Tell me the has part number detail for Widget6 now.",
                  "answer": ""}]
        with StubOpenAI(probe_teacher()) as srv:
            report = {}
            probes = T.build_probes(PFACTS, teacher_for(srv), seed=1, usage=usage, report=report)
        self.assertFalse(any(p["question"] == "What does the record say about Widget5?" for p in probes))
        self.assertEqual(report["dropped_by_reason"]["same as a training text"], 1)
        self.assertTrue(all(0.0 <= p["overlap"] <= 1.0 for p in probes))
        para6 = next(p for p in probes if p["fact_id"] == "f-06" and p["family"] == "paraphrase")
        self.assertEqual(para6["overlap"], 1.0, "every 4-gram of it is in a training text")
        self.assertEqual(report["max_ngram_overlap"], 1.0)
        self.assertEqual(report["ngram"], 4)

    def test_no_two_hop_without_shared_entities_and_no_teacher(self):
        facts = PFACTS[2:6]
        with StubOpenAI(probe_teacher()) as srv:
            report = {}
            probes = T.build_probes(facts, teacher_for(srv), seed=3, report=report)
            self.assertEqual(prompts(srv, "two_hop"), [], "no pairs, no two-hop call")
        self.assertNotIn("two_hop", {p["family"] for p in probes})
        self.assertEqual(report["two_hop_pairs"], 0)
        self.assertEqual(set(report["controls"]), T.pick_controls(PFACTS, 3) & {f["id"] for f in facts},
                         "a fact's control status doesn't depend on which other facts are there")
        # Without a teacher: fill-in-the-blank from each statement, invented abstain questions, neutral prompts.
        report = {}
        local = T.build_probes(facts, None, seed=3, report=report)
        cloze = [p for p in local if p["family"] == "cloze"]
        self.assertEqual(len(cloze), 4)
        self.assertEqual(cloze[0]["question"], "Fill in the blank: Widget3 has part number ____.")
        self.assertEqual(cloze[0]["expect"], ["PN-333"])
        self.assertEqual(sum(p["family"] == "abstain" for p in local), 3)
        self.assertEqual(local, T.build_probes(facts, None, seed=3), "deterministic for a seed")

    def test_unreachable_teacher_raises(self):
        with StubOpenAI(lambda body: (401, {"error": {"message": "bad key"}})) as srv, \
                self.assertLogs("periscope.packs", "WARNING"):
            with self.assertRaises(TeacherError):
                T.build_probes(PFACTS, teacher_for(srv), facts_per_call=2)
            self.assertEqual(len(srv.requests), 3, "three failed calls in a row and nothing worked: it stops")
        with StubOpenAI(lambda body: (401, {"error": {"message": "bad key"}})) as srv, \
                self.assertLogs("periscope.packs", "WARNING"), self.assertRaises(TeacherError):
            A.usage_corpus(FACTS, teacher_for(srv), facts_per_call=1)


class BuildTestsTest(unittest.TestCase):
    def test_default_regression(self):
        reg = T.default_regression()
        self.assertTrue(18 <= len(reg) <= 24)
        self.assertEqual(len({r["id"] for r in reg}), len(reg))
        self.assertEqual({r["category"] for r in reg}, {"arithmetic", "general", "code"})
        self.assertTrue(all(r["expect"] and r["question"] and r["family"] == "regression" for r in reg))

    def test_build_tests_writes_files(self):
        with tempfile.TemporaryDirectory() as d:
            store = PackStore([d])
            pack = store.create("Godot 4")
            with self.assertRaises(ValueError):
                T.build_tests(pack, None)
            pack.add_facts([{k: v for k, v in f.items() if k != "id"} for f in PFACTS], by="user")
            pack.write_usage([{"fact_id": None, "family": "statement", "text": "Unrelated training text.", "answer": "",
                               "recipe": "v1", "generator": "test", "seed": 0}])
            v = pack.version
            with StubOpenAI(probe_teacher()) as srv:
                report = {}
                probes, regression = T.build_tests(pack, teacher_for(srv), seed=1, report=report)
            self.assertTrue((pack.path / "tests" / "probes.jsonl").exists())
            self.assertTrue((pack.path / "tests" / "regression.jsonl").exists())
            self.assertEqual(store.get("godot-4").probes(), json.loads(json.dumps(probes)))
            self.assertEqual(pack.regression(), T.default_regression())
            self.assertEqual(regression, T.default_regression())
            self.assertGreater(pack.version, v)
            self.assertIsNotNone(report["max_ngram_overlap"], "the pack's own usage was checked for leakage")
            ids = {f["id"] for f in pack.facts()}
            self.assertTrue(all(p["fact_id"] in ids for p in probes if p["fact_id"]))
            # Your own regression items are kept on a rebuild.
            mine = [{"id": "r-mine", "family": "regression", "category": "mine", "question": "2+2?", "expect": ["4"],
                     "reject": []}]
            pack.write_tests(pack.probes(), mine)
            _, regression = T.build_tests(pack, None, seed=1)
            self.assertEqual(regression, mine)
            self.assertEqual(pack.regression(), mine)


# ====================================================================================== review fixes: extract


LONE = {"subject": "CharacterBody2D", "relation": "replaces", "object": "KinematicBody2D",
        "statement": "In Godot 4, CharacterBody2D replaces KinematicBody2D.", "aliases": [], "kind": "update",
        "span": "renamed KinematicBody2D to CharacterBody2D", "confidence": 0.9}


class ExtractReviewFixesTest(unittest.TestCase):
    def extract_with(self, reply: str, text: str = NOTES, **kw):
        with StubOpenAI(Teach(extract=lambda c: reply)) as srv:
            report = {}
            facts = X.facts_from_text(text, teacher_for(srv), report=report, **kw)
        return facts, report, srv

    def test_a_lone_fact_object_is_one_fact_not_its_aliases(self):
        for lone in (LONE, {**LONE, "aliases": ["character body"]}):
            facts, report, _ = self.extract_with(json.dumps(lone))
            self.assertEqual([f["subject"] for f in facts], ["CharacterBody2D"])
            self.assertEqual(report["dropped_by_reason"], {})
            self.assertEqual(facts[0]["aliases"], lone["aliases"])
        facts, _, _ = self.extract_with(json.dumps({"facts": LONE}))
        self.assertEqual(len(facts), 1, "a lone object under the 'facts' key is one fact")

    def test_cut_off_object_wrapped_replies_keep_their_complete_facts(self):
        f1, f2 = json.loads(notes_facts(""))[:2]
        cut = '{"facts": [' + json.dumps(f1) + ", " + json.dumps(f2) + ', {"subject": "x", "statem'
        facts, report, _ = self.extract_with(cut)
        self.assertEqual([f["subject"] for f in facts], ["CharacterBody2D", "physics tick rate"])
        self.assertEqual(report["counts"]["teacher replies cut off (complete items kept)"], 1)
        self.assertTrue(any("cut off" in n for n in report["notes"]), "a cut-off reply is never silent")
        # Cut off before any fact was complete: nothing comes back, but the cut is recorded.
        facts, report, _ = self.extract_with('{"facts": [{"subject": "CharacterBo')
        self.assertEqual(facts, [])
        self.assertEqual(report["counts"]["teacher replies cut off (complete items kept)"], 1)
        # Prose with a citation before the real array.
        facts, _, _ = self.extract_with("From the text [1], the facts are:\n" + json.dumps([f1]))
        self.assertEqual([f["subject"] for f in facts], ["CharacterBody2D"])

    def test_parse_json_reply_and_as_list(self):
        p = X.parse_json_reply
        self.assertEqual(p("[1]"), [1])
        self.assertEqual(p('See [the docs]. {"a": 1}'), {"a": 1})
        self.assertEqual(p('From [1] and [2]: ["yes", "no", "yes"]'), ["yes", "no", "yes"], "the longest wins")
        self.assertEqual(p('[{"a": 1}, {"b": 2},]'), [{"a": 1}, {"b": 2}], "a trailing comma is forgiven")
        self.assertEqual(p('{"type": "FACT", "reason": "x", "facts": [{"subject": "s"}, {"subj'),
                         {"type": "FACT", "reason": "x", "facts": [{"subject": "s"}]}, "the wrapper's fields survive")
        self.assertEqual(p('[{"a": 1, "b": "two"}, {"a": 2, "b": "th'), [{"a": 1, "b": "two"}],
                         "a half-written item is left out, not kept with fields missing")
        self.assertEqual(p('[{"a": 1, "aliases": ["x", "y'), [])
        self.assertEqual(p('[{"q": "say \\"hi\\" [ok]"}, {"q": "cut'), [{"q": 'say "hi" [ok]'}])
        self.assertEqual(p('[{"n": 1}, {"n": 22'), [{"n": 1}], "a number at the very end may be cut off")
        self.assertEqual(p('```json\n{"facts": []}\n```'), {"facts": []})
        for bad in ("no json here", "see [the docs]", ""):
            with self.assertRaises(ValueError):
                p(bad)
        a, b = {"subject": "a"}, {"subject": "b"}
        self.assertEqual(X.as_list(LONE, "facts", "items"), [LONE])
        self.assertEqual(X.as_list({"facts": LONE}, "facts"), [LONE])
        self.assertEqual(X.as_list({"facts": [a, b]}, "facts"), [a, b])
        self.assertEqual(X.as_list({"results": [a], "more": [b], "note": "x"}, "facts"), [a, b])
        self.assertEqual(X.as_list({"question": "q", "expect": ["e"]}, "probes", "questions"),
                         [{"question": "q", "expect": ["e"]}], "a lone probe's expect list isn't the items")
        for empty in ({}, {"facts": None}, {"facts": "none"}, {"facts": {}}, None, "text", 3):
            self.assertEqual(X.as_list(empty, "facts"), [], repr(empty))

    def test_spans_with_ellipses_markdown_and_hyphens(self):
        accepted = [
            ("In GDScript 4.4, func sum(...args) takes any number of arguments.",
             "func sum(...args) takes any number of arguments"),
            ("Use the spread syntax: const copy = [...items]; to copy an array.", "const copy = [...items]"),
            ("Type hints use tuple[int, ...] for variable-length tuples.",
             "tuple[int, ...] for variable-length tuples"),
            ("Godot is a well-\nknown open source engine.", "Godot is a well-known open source engine"),
            ("The move_and_slide() call is frame-\r\nrate independent.", "is frame-rate independent"),
            ("Godot 4 renamed Character-\nBody2D nodes.", "renamed CharacterBody2D nodes"),
        ]
        page = ("# Movement\n\nCall `move_and_slide()` with **no arguments** in Godot 4.\n\n"
                "| Bolt | Torque |\n|------|--------|\n| M8   | 25 Nm  |\n")
        accepted += [(page, "Call move_and_slide() with no arguments in Godot 4"),
                     (page, "Call `move_and_slide()` with **no arguments** in Godot 4"),
                     (page, "M8 25 Nm"), (page, "M8 | 25 Nm"), (page, "Movement")]
        for text, span in accepted:
            self.assertIsNone(X.span_problem(span, text), span)
        self.assertEqual(X.span_problem("func sum(...) adds numbers", accepted[0][0]), "span elides text")
        self.assertEqual(X.span_problem("Godot 4 renamed ... nodes", accepted[5][0]), "span elides text")
        self.assertEqual(X.span_problem("Call move_and_slide() with two arguments", page), "span not in text")
        self.assertEqual(X.span_problem("M8 49 Nm", page), "span not in text")

    def test_the_verifier_sees_the_text_around_each_quote(self):
        intro = "Some words about the engine and its many parts, written at length to fill space. " * 2
        text = f"# Godot 4.2 physics\n\n{intro}\nThe physics tick defaults to 60 per second.\nMore text follows here."
        fact = {"subject": "physics tick", "relation": "defaults to", "object": "60 per second",
                "statement": "In Godot 4.2, the physics tick defaults to 60 per second.",
                "span": "The physics tick defaults to 60 per second."}

        def verify(prompt):     # "yes" only if every version in the claim is in the quote or its context
            ctx = verify_contexts(prompt)
            return json.dumps(["yes" if all(v in q + ctx.get(n, "") for v in re.findall(r"\d+\.\d+", c)) else "no"
                               for n, q, c in verify_items(prompt)])
        with StubOpenAI(Teach(extract=lambda c: json.dumps([fact]), verify=verify)) as srv:
            report = {}
            facts = X.facts_from_text(text, teacher_for(srv), report=report)
            ctx = verify_contexts(prompts(srv, "verify")[0])
        self.assertEqual(len(facts), 1, "the version comes from the heading, which the verifier now sees")
        self.assertEqual(report["counts"]["verified"], 1)
        self.assertIn("Godot 4.2 physics", ctx[1])
        self.assertIn("The physics tick defaults to 60 per second.", ctx[1])
        # A heading far above the quote is named; the excerpt is cut visibly; an unknown span has no context.
        far = text.replace(intro, intro * 6)
        c = X._context_around(far, fact["span"])
        self.assertTrue(c.startswith('(under the heading "Godot 4.2 physics") …'), c[:80])
        self.assertLess(len(c), 2 * X.CONTEXT_CHARS + 120)
        self.assertEqual(X._context_around(far, "nothing like this at all"), "")
        # verify_facts on its own (no source text) sends quote and claim only.
        with StubOpenAI(Teach(verify=verify)) as srv:
            kept = X.verify_facts([{**fact, "source": {"span": fact["span"]}, "tags": []}], teacher_for(srv))
            self.assertEqual(verify_contexts(prompts(srv, "verify")[0]), {})
        self.assertEqual(kept, [], "without the heading, the version isn't supported")

    def test_extraction_asks_for_enough_reply_tokens(self):
        def tokens(srv):
            return [b["max_tokens"] for b in srv.requests if "TEXT:\n<<<" in first_user(b)]
        _, report, srv = self.extract_with("[]")
        self.assertEqual(tokens(srv), [X.EXTRACT_TOKENS_PER_FACT * 40 + 300])
        _, report, srv = self.extract_with("[]", max_facts=200)
        self.assertEqual(tokens(srv), [X.MAX_REPLY_TOKENS])
        self.assertTrue(any(n.startswith("extract: a call needs about 32300") for n in report["notes"]))
        with StubOpenAI(Teach(extract=lambda c: "[]")) as srv:
            X.facts_from_text(NOTES, teacher_for(srv, max_tokens=40000), max_facts=200)
            self.assertEqual(tokens(srv), [40000], "a larger max_tokens you set is never lowered")

    def test_classify_reads_the_leading_word(self):
        eps = [episode("c", 1, "explain signals", "Signals are a long story.", "corrected", "followup",
                       feedback="too long; and the server is on port 8337"),
               episode("c", 2, "too long", "Signals notify nodes; the server is on port 8337.", "accepted",
                       correction_of=1)]
        fact = {"subject": "server", "relation": "is on", "object": "port 8337",
                "statement": "The server is on port 8337.", "span": "the server is on port 8337"}
        cases = {"BEHAVIOUR (not a FACT)": "BEHAVIOUR", "NOT FACT": "unclear", "Behaviour, not factual": "BEHAVIOUR",
                 "behavior": "BEHAVIOUR", "FACT": "FACT", "Fact (outdated port)": "FACT", "FACTORY": "unclear"}
        for typ, want in cases.items():
            # A lone fact object under "facts" counts as one fact.
            reply = json.dumps({"type": typ, "reason": "r", "facts": fact})
            with StubOpenAI(Teach(classify=lambda t, reply=reply: reply)) as srv:
                report = {}
                out = X.facts_from_episodes(eps, teacher_for(srv), report=report)
            self.assertEqual(report["corrections"][0]["type"], want, typ)
            self.assertEqual(len(out), 1 if want == "FACT" else 0, typ)


class ExtractPdfReviewFixesTest(unittest.TestCase):
    def test_a_cut_off_page_reading_keeps_the_text_layer(self):
        layer = "Top line. The M8 bolt is tightened to 25 Nm. Bottom line: the M10 bolt is tightened to 49 Nm."
        with tempfile.TemporaryDirectory() as d:
            pdf = Path(d) / "dense.pdf"
            pdf.write_bytes(tiny_pdf([layer]))
            seen = []

            def cut_off(body):
                seen.append(body["max_tokens"])
                return {"choices": [{"index": 0, "finish_reason": "length", "message": {
                    "role": "assistant", "content": "Top line. The M8 bolt is tightened to 25 Nm. Bottom li"}}]}
            with StubOpenAI(Teach(vision=cut_off)) as srv:
                report = {}
                pages = X.pages_from_pdf(pdf, teacher_for(srv), report=report)
                X.pages_from_pdf(pdf, teacher_for(srv, max_tokens=12000))
            self.assertEqual(seen, [X.PAGE_READ_TOKENS, 12000])
            self.assertEqual(pages[0]["read"], "vision + text layer")
            self.assertTrue(pages[0]["text"].startswith("Top line. The M8 bolt"))
            self.assertIn("M10 bolt is tightened to 49 Nm", pages[0]["text"])
            self.assertTrue(any("probably cut off" in n for n in report["notes"]))
            # A full reading (with Markdown and more words than the layer) is used on its own.
            full = "## Torque\n\n| Bolt | Torque |\n|---|---|\n" + layer.replace(". ", ".\n") + "\n\nFigure: a wrench."
            with StubOpenAI(Teach(vision=lambda b: full)) as srv:
                pages = X.pages_from_pdf(pdf, teacher_for(srv))
            self.assertEqual((pages[0]["read"], pages[0]["text"]), ("vision", full.strip()))


# ====================================================================================== review fixes: augment


class AugmentReviewFixesTest(unittest.TestCase):
    def test_casing_variants_leave_other_names_and_the_answer_alone(self):
        node = {"id": "f-1", "subject": "Node", "relation": "is the base class of", "object": "Node2D",
                "statement": "In Godot 4, Node is the base class of Node2D and Node3D."}
        self.assertEqual(A._local_casing(node, 4), ["In Godot 4, node is the base class of Node2D and Node3D.",
                                                    "In Godot 4, NODE is the base class of Node2D and Node3D."])
        tree = {"id": "f-2", "subject": "Node", "relation": "is the root of", "object": "Node tree",
                "statement": "Node is the root of every Node tree."}
        self.assertEqual(A._local_casing(tree, 4), ["node is the root of every Node tree.",
                                                    "NODE is the root of every Node tree."], "the object is kept")
        inside = {"id": "f-3", "subject": "Godot Engine", "relation": "has major version", "object": "Engine 4",
                  "statement": "Every scene runs on Engine 4."}
        self.assertEqual(A._local_casing(inside, 2), ["godot engine has major version Engine 4.",
                                                      "GODOT ENGINE has major version Engine 4."],
                         "a statement that doesn't name the subject: subject, relation, object")
        items = A.usage_corpus([node, tree, inside], None)
        self.assertTrue(items)
        for it in items:
            fact = {"f-1": node, "f-2": tree, "f-3": inside}[it["fact_id"]]
            self.assertIn(fact["object"], it["text"], "the answer keeps its exact spelling")

    def test_numeric_fact_ids_are_ids_before_positions(self):
        facts = [{"id": str(i), "subject": f"Thing{i}", "relation": "is", "object": f"value {i}",
                  "statement": f"Thing{i} is value {i}."} for i in (1, 2, 3, 10)]
        reply = json.dumps([{"fact_id": "3", "family": "question", "text": "What is Thing3?", "answer": "value 3"},
                            {"fact_id": "10", "family": "question", "text": "What is Thing10?", "answer": "value 10"},
                            {"fact_id": 2, "family": "question", "text": "What is Thing2?", "answer": "value 2"}])
        with StubOpenAI(Teach(usage=lambda t: reply)) as srv:
            items = A.usage_corpus(facts, teacher_for(srv), n_per_fact=6)
        got = {it["text"]: it["fact_id"] for it in items if it["generator"] != "local:casing"}
        self.assertEqual(got, {"What is Thing3?": "3", "What is Thing10?": "10", "What is Thing2?": "2"})
        # Ids that aren't numbers: a number is a position in the batch.
        facts = [{"id": "f-a", "subject": "A", "relation": "is", "object": "a", "statement": "A is a."},
                 {"id": "f-b", "subject": "B", "relation": "is", "object": "b", "statement": "B is b."}]
        reply = json.dumps([{"fact": 2, "family": "question", "text": "What is B?", "answer": "b"}])
        with StubOpenAI(Teach(usage=lambda t: reply)) as srv:
            items = A.usage_corpus(facts, teacher_for(srv), n_per_fact=6)
        self.assertEqual([it["fact_id"] for it in items if it["text"] == "What is B?"], ["f-b"])

    def test_reply_tokens_are_never_lowered_and_a_cap_is_noted(self):
        facts = [{"id": f"f-{i:02d}", "subject": f"Thing{i}", "relation": "is", "object": f"value {i}",
                  "statement": f"Thing{i} is value {i}."} for i in range(30)]

        def asked(srv):
            return [(b["max_tokens"], sum(sum(f["write"].values()) for f in prompt_facts(first_user(b))))
                    for b in srv.requests]
        with StubOpenAI(Teach(usage=lambda t: "[]")) as srv:
            A.usage_corpus(facts, teacher_for(srv, max_tokens=32000), facts_per_call=10)
            self.assertEqual({m for m, _ in asked(srv)}, {32000})
        with StubOpenAI(Teach(usage=lambda t: "[]")) as srv:
            report = {}
            A.usage_corpus(facts, teacher_for(srv), facts_per_call=10, report=report)
            self.assertEqual({m for m, _ in asked(srv)}, {X.MAX_REPLY_TOKENS})
        self.assertEqual(report["counts"]["calls needing more reply tokens than the cap"], 3)
        self.assertEqual(sum(n.startswith("usage: a call needs about") for n in report["notes"]), 1, "noted once")
        with StubOpenAI(Teach(usage=lambda t: "[]")) as srv:
            A.usage_corpus(facts[:2], teacher_for(srv), facts_per_call=1)
            for m, n in asked(srv):
                self.assertEqual(m, max(2000, A.TOKENS_PER_ITEM * n + 300))


# ====================================================================================== review fixes: probes and tests


def chain_facts(n: int) -> list[dict]:
    return [{"id": f"f-{i:05d}", "subject": f"Thing{i}", "relation": "feeds", "object": f"Thing{i + 1}",
             "statement": f"Thing{i} feeds Thing{i + 1}.", "aliases": []} for i in range(n)]


class ProbesReviewFixesTest(unittest.TestCase):
    def test_two_hop_is_asked_in_batches_and_unanswered_pairs_are_counted(self):
        def two_hop(text):      # answers every pair, but the reply is cut off at 40%
            items = []
            for n, block in enumerate(text.split("Pair ")[1:], 1):
                first, second = prompt_facts(block)
                items.append({"pair": n, "question": f"What sits two steps upstream of {second['object']}?",
                              "expect": [first["subject"]]})
            s = json.dumps(items)
            return s[: len(s) * 2 // 5]
        with StubOpenAI(Teach(probes=lambda t: "[]", two_hop=two_hop)) as srv:
            report = {}
            probes = T.build_probes(chain_facts(60), teacher_for(srv), facts_per_call=60, n_abstain=0,
                                    report=report)
            calls = prompts(srv, "two_hop")
            bodies = [b for b in srv.requests if "Pair 1:" in first_user(b)]
        self.assertEqual(report["two_hop_pairs"], 30, "half the facts")
        self.assertEqual(len(calls), 3, "12 + 12 + 6 pairs")
        for text, body in zip(calls, bodies):
            n = text.count("Pair ")
            self.assertLessEqual(n, T.TWO_HOP_PER_CALL)
            self.assertGreaterEqual(body["max_tokens"], T.TWO_HOP_TOKENS_PER_PAIR * n + 300)
        kept = sum(p["family"] == "two_hop" for p in probes)
        self.assertGreater(kept, 0)
        self.assertEqual(kept + report["counts"]["two-hop pairs short of quota"], 30, "every lost pair is counted")
        self.assertEqual(report["counts"]["teacher replies cut off (complete items kept)"], 3)
        self.assertEqual(report["counts"]["probes short of quota"], 60 * 5)

    def test_two_hop_pairs_match_the_pairwise_rule_and_scale(self):
        rows = [("a", "CharacterBody2D", "KinematicBody2D"), ("b", "KinematicBody2D", "Godot 4.0"),
                ("c", "Godot 4", "Vulkan renderer"), ("d", "Vulkan", "a graphics API"),
                ("e", "CharacterBody2D", "move_and_slide()"), ("f", "Node", "Node2D"), ("g", "Node2D", "CanvasItem"),
                ("h", "it", "x"), ("i", "abc", "abc def"), ("j", "abc def", "zzz"), ("k", "zzz", "Vulkan")]
        by_id = {fid: {"id": fid, "subject": s, "object": o} for fid, s, o in rows}
        ids = sorted(by_id)
        want = {}
        for n, a in enumerate(ids):
            for c in ids[n + 1:]:
                how = T._shares_entity(by_id[a], by_id[c])
                if how:
                    want[(a, c)] = how
        got = T._linked_pairs(by_id, ids, 1, 10_000, {})
        chains = sorted(p for p, h in want.items() if h == "chain")
        self.assertEqual(sorted(got[:len(chains)]), chains, "chains first")
        self.assertEqual(sorted(got[len(chains):]), sorted(p for p, h in want.items() if h == "shared"))
        self.assertEqual(got, T._linked_pairs(by_id, ids, 1, 10_000, {}), "deterministic for a seed")
        # 3,000 facts: an index lookup each, not 4.5 million comparisons.
        big = {f["id"]: f for f in chain_facts(3000)}
        t0 = time.time()
        pairs = T._linked_pairs(big, sorted(big), 1, 10**6, {})
        self.assertLess(time.time() - t0, 5.0)
        self.assertEqual(len(pairs), 2999)
        # The search stops at its cap, and says so.
        report = X._report({})
        self.assertEqual(len(T._linked_pairs(big, sorted(big), 1, 100, report)), 100)
        self.assertTrue(any("stopped looking" in n for n in report["notes"]))

    def test_controls_stay_put_as_the_pack_grows(self):
        rng = random.Random(7)
        ids = [f"f-{rng.getrandbits(40):010x}" for _ in range(300)]
        facts = [{"id": i, "statement": i} for i in ids]
        full = T.pick_controls(facts, 1)
        for n in range(3, len(ids) + 1):
            self.assertEqual(T.pick_controls(facts[:n], 1), full & set(ids[:n]), f"adding fact {n} moved a control")
        many = [{"id": f"f-{rng.getrandbits(40):010x}"} for _ in range(4000)]
        share = len(T.pick_controls(many, 1)) / len(many)
        self.assertTrue(0.08 < share < 0.12, share)
        self.assertEqual(len(T.pick_controls(many, 1, control_frac=0.0)), 0)
        self.assertTrue(all(T.pick_controls([f], 1) == set() for f in many[:200]), "a one-fact pack is all training")
        self.assertNotEqual(T.pick_controls(many, 1), T.pick_controls(many, 2))

    def test_answers_made_of_punctuation(self):
        fact = {"id": "f-op", "subject": "GDScript type inference", "relation": "uses operator", "object": ":=",
                "statement": "GDScript infers a variable's type with the := operator.", "aliases": []}
        reply = json.dumps([
            {"fact_id": "f-op", "family": "direct", "question": "Which operator makes GDScript infer a type?",
             "expect": [":="]},
            {"fact_id": "f-op", "family": "reverse", "question": "Which GDScript feature does the := operator use?",
             "expect": ["type inference"]}])
        with StubOpenAI(Teach(probes=lambda t: reply, abstain=lambda t: "[]")) as srv:
            report = {}
            probes = T.build_probes([fact], teacher_for(srv), n_neutral=0, report=report)
        self.assertNotIn("expect not in the fact", report["dropped_by_reason"], "':=' is found in the fact")
        for p in probes:
            self.assertTrue(all(E.match(e, [e]) for e in p["expect"]), "every kept expected answer can be graded")
        families = {p["family"] for p in probes if p["fact_id"] == "f-op"}
        if E.match(":=", [":="]):          # (if evaluate learns to match punctuation, the probe is kept)
            self.assertEqual(families, {"direct", "reverse"})
        else:
            self.assertEqual(families, {"reverse"})
            self.assertEqual(report["dropped_by_reason"]["expect can't be graded (punctuation only)"], 1)
            p, why = T._local_cloze(fact)
            self.assertIsNone(p)
            self.assertIn("only punctuation", why)
        self.assertTrue(T._has_phrase("use the := operator", ":="))
        self.assertFalse(T._has_phrase("use = here", ":="))
        self.assertFalse(T._has_phrase("Node2D is a class", "Node"))

    def test_numeric_fact_ids_in_probes(self):
        facts = [{"id": str(i), "subject": f"Thing{i}", "relation": "is", "object": f"value {i}",
                  "statement": f"Thing{i} is value {i}.", "aliases": []} for i in (1, 2, 3, 10)]
        reply = json.dumps([{"fact_id": "3", "family": "direct", "question": "What is Thing3's value?",
                             "expect": ["value 3"]}])
        with StubOpenAI(Teach(probes=lambda t: reply, abstain=lambda t: "[]")) as srv:
            probes = T.build_probes(facts, teacher_for(srv))
        direct = [p for p in probes if p["family"] == "direct"]
        self.assertEqual([(p["fact_id"], p["question"]) for p in direct], [("3", "What is Thing3's value?")])


class TestsAndPackReviewFixesTest(unittest.TestCase):
    def test_no_default_regression_item_gives_its_answer_away(self):
        for r in T.default_regression():
            self.assertFalse(any(X.contains_words(r["question"], e) for e in r["expect"]), r["id"])
            self.assertFalse(E.match(r["question"], r["expect"]), f"{r['id']}: echoing the question passes it")
        by_id = {r["id"]: r for r in T.default_regression()}
        self.assertTrue(E.match("156 divided by 12 is 13.", by_id["r-arith-div"]["expect"]))
        self.assertFalse(E.match("156 divided by 12 is 12.", by_id["r-arith-div"]["expect"]))

    def test_build_tests_keeps_controls_out_of_training(self):
        with tempfile.TemporaryDirectory() as d:
            store = PackStore([d])
            pack = store.create("Godot 4")
            pack.add_facts([dict(f) for f in PFACTS], by="user")          # keeps the ids f-01…f-10
            usage = [{"fact_id": f["id"], "family": "statement", "text": f"Training text for {f['id']}.", "answer": "",
                      "recipe": "v1", "generator": "test", "seed": 0} for f in PFACTS]
            usage.append({"fact_id": None, "family": "filler", "text": "Water boils at 100 C.", "answer": "",
                          "recipe": "v1", "generator": "filler", "seed": 0})
            pack.write_usage(usage)
            controls = T.pick_controls(PFACTS, 1)
            report = {}
            probes, _ = T.build_tests(pack, None, seed=1, report=report)
            self.assertEqual(set(report["controls"]), controls)
            self.assertEqual(T.control_fact_ids(probes), controls)
            self.assertEqual(report["usage_control_items_removed"], len(controls))
            stored = store.get("godot-4")
            left = {u["fact_id"] for u in stored.usage()}
            self.assertFalse(left & controls, "nothing in usage/train.jsonl is about a control fact")
            self.assertIn(None, left, "filler is kept")
            self.assertEqual(len(stored.usage()), len(usage) - len(controls))
            self.assertEqual(stored.meta["controls"], {"seed": 1, "control_frac": 0.1, "fact_ids": sorted(controls)})
            self.assertEqual(T.pack_controls(stored), controls)
            self.assertEqual({f["id"] for f in T.without_controls(stored.facts(), controls)},
                             {f["id"] for f in PFACTS} - controls)
            # The same seed again: nothing moves, nothing to remove.
            report = {}
            T.build_tests(stored, None, seed=1, report=report)
            self.assertNotIn("controls_changed", report)
            self.assertEqual(report["usage_control_items_removed"], 0)
            # A new seed moves the controls, and the report says which.
            report = {}
            T.build_tests(stored, None, seed=2, report=report)
            new = T.pick_controls(PFACTS, 2)
            self.assertEqual(report["controls_changed"], {"now_controls": sorted(new - controls),
                                                          "no_longer_controls": sorted(controls - new)})
            self.assertTrue(any("control facts changed" in n for n in report["notes"]))
            # Usage passed in by hand that still has control items gets a note.
            report = {}
            T.build_tests(stored, None, seed=2, usage=usage, report=report)
            self.assertTrue(any("usage you passed" in n for n in report["notes"]))

    def test_old_built_in_regression_items_are_replaced_and_giveaways_noted(self):
        with tempfile.TemporaryDirectory() as d:
            pack = PackStore([d]).create("Godot 4")
            pack.add_facts([dict(f) for f in PFACTS[:3]], by="user")
            old = {"id": "r-arith-div", "family": "regression", "category": "arithmetic",
                   "question": "What is 144 divided by 12?", "expect": ["12"], "reject": []}
            mine = {"id": "r-mine", "family": "regression", "category": "mine", "question": "Is 4 the sum of 2 and 2?",
                    "expect": ["4"], "reject": []}
            pack.write_tests([], [old, mine])
            report = {}
            _, regression = T.build_tests(pack, None, seed=1, report=report)
        fresh = {r["id"]: r for r in T.default_regression()}
        self.assertEqual(regression, [fresh["r-arith-div"], mine], "yours are kept as they are")
        self.assertTrue(any("replaced built-in regression items" in n and "r-arith-div" in n for n in report["notes"]))
        self.assertTrue(any("r-mine has its expected answer '4' in the question" in n for n in report["notes"]))


if __name__ == "__main__":
    unittest.main()
