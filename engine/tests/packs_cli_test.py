"""The knowledge-pack command line (`python -m periscope.packs`, run in-process with cli.main), strand migration,
the engine's pack routes (fastapi TestClient) and its discovery file, with stand-in teacher and target servers
(tests/stub_openai.py) and tiny model files: no network, no real model.

    cd engine && .venv/bin/python -W ignore -m unittest tests/packs_cli_test.py -v
"""
from __future__ import annotations

import io
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
import urllib.request
import zipfile
from pathlib import Path
from unittest import mock

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import numpy as np  # noqa: E402
from gguf import GGUFValueType  # noqa: E402

from periscope.packs import cli, jobs, migrate  # noqa: E402
from periscope.packs.pack import PackStore  # noqa: E402
from stub_openai import StubOpenAI  # noqa: E402
from tiny_model import SPECIAL, _byte_tokens, write_tiny_gemma  # noqa: E402
from engram_fixture import write_engram_gguf  # noqa: E402

CAPTURE_FORMAT = "periscope.trace/1"


# ====================================================================================================== fixtures


def first_user(body: dict) -> str:
    for m in body.get("messages") or []:
        if m.get("role") == "user":
            c = m.get("content")
            return "\n".join(p.get("text", "") for p in c if isinstance(p, dict)) if isinstance(c, list) else c or ""
    return ""


def is_image(body: dict) -> bool:
    c = (body.get("messages") or [{}])[-1].get("content")
    return isinstance(c, list) and any(isinstance(p, dict) and p.get("type") == "image_url" for p in c)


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


NOTES = ("Godot 4 renamed KinematicBody2D to CharacterBody2D.\n"
         "The physics tick rate defaults to 60 per second.\n")

GODOT_FACT = {"subject": "CharacterBody2D", "relation": "replaces", "object": "KinematicBody2D", "kind": "update",
              "statement": "In Godot 4, CharacterBody2D replaces KinematicBody2D.",
              "span": "renamed KinematicBody2D to CharacterBody2D"}
TICK_FACT = {"subject": "physics tick rate", "relation": "defaults to", "object": "60 per second",
             "statement": "Godot's physics tick rate defaults to 60 per second.",
             "span": "The physics tick rate defaults to 60 per second."}
BOLT_FACT = {"subject": "M8 bolt", "relation": "is tightened to", "object": "25 Nm",
             "statement": "The M8 bolt is tightened to 25 Nm.", "span": "The M8 bolt is tightened to 25 Nm."}
MADE_UP = {"subject": "Godot 4", "relation": "was released in", "object": "1999",
           "statement": "Godot 4 was released in 1999.", "span": "Godot 4 was released in 1999"}   # not in any text


def extract_reply(chunk: str) -> str:
    facts = [f for f, key in ((GODOT_FACT, "KinematicBody2D"), (TICK_FACT, "tick rate"), (BOLT_FACT, "M8 bolt"))
             if key in chunk]
    return json.dumps(facts + [MADE_UP])


def usage_reply(text: str) -> str:
    items = []
    for f in prompt_facts(text):
        for fam, n in f["write"].items():
            for k in range(n):
                if fam == "cloze":
                    t, a = f"({k}) " + f["statement"].replace(f["object"], "____"), f["object"]
                elif fam in ("question", "chat_turn", "reverse"):
                    t, a = f"{fam} {k} about {f['subject']}?", f["object"]
                else:
                    t, a = f"{fam} {k}: {f['statement']}", ""
                items.append({"fact_id": f["id"], "family": fam, "text": t, "answer": a})
    return json.dumps(items)


def probe_reply(text: str) -> str:
    items = []
    for f in prompt_facts(text):
        subj, rel, obj = f.get("subject", ""), f.get("relation", ""), f.get("object", "")
        items += [{"fact_id": f["id"], "family": "direct", "question": f"What does the record say about {subj}?",
                   "expect": [obj], "reject": []},
                  {"fact_id": f["id"], "family": "paraphrase", "question": f"Tell me the {rel} detail for {subj}.",
                   "expect": [obj], "reject": []},
                  {"fact_id": f["id"], "family": "cloze", "question": f"{subj} {rel} ____.", "expect": [obj],
                   "reject": []}]
    return json.dumps(items)


def teacher_handler(body: dict):
    """A scripted teacher: one reply per kind of prompt the data modules send."""
    if is_image(body):
        return "# Torque spec\nThe M8 bolt is tightened to 25 Nm."
    text = first_user(body)
    if "QUOTE:" in text and "CLAIM:" in text:
        return json.dumps(["yes"] * len(re.findall(r"^\d+\. QUOTE:", text, re.M)))
    if "TEXT:\n<<<" in text:
        return extract_reply(text.split("TEXT:\n<<<\n", 1)[1].rsplit("\n>>>", 1)[0])
    if "THE PERSON'S FEEDBACK" in text:
        return json.dumps({"type": "FACT", "reason": "the signature was wrong", "facts": [
            {"subject": "move_and_slide", "relation": "takes", "object": "no arguments",
             "statement": "In Godot 4, move_and_slide() takes no arguments.",
             "span": "move_and_slide() takes no arguments"}]})
    if text.startswith("Write training text"):
        return usage_reply(text)
    if "Pair 1:" in text:
        return "[]"
    if "DO NOT exist" in text:
        return json.dumps([{"entity": "Zorblax Engine", "question": "What is the Zorblax Engine used for?"}])
    if "test question of each kind" in text:
        return probe_reply(text)
    return "I can't help with that."


def unknowing_target(body: dict) -> str:
    """Knows nothing by itself; with the pack's facts in front of it (retrieval), reads them back."""
    msgs = body.get("messages") or []
    if msgs and msgs[0].get("role") == "system":
        return msgs[0]["content"]
    return "I don't know."


def knowing_target(statements: list[str]):
    """Knows every fact closed-book (a 'compiled' model, for compare)."""
    def handler(body: dict) -> str:
        if "Zorblax" in first_user(body):
            return "I don't know."
        return " ".join(statements)
    return handler


def episode(chat, turn, prompt, response, verdict, signal=None, correction_of=None, feedback=None, history=()):
    msgs = [{"role": "system", "content": "You are a terse assistant."}, *history, {"role": "user", "content": prompt}]
    return {"format": CAPTURE_FORMAT, "chat": chat, "title": "Test chat", "model": "qwen4-35b-a3b", "route": "Spark",
            "turn": turn, "messages": msgs, "response": response, "verdict": verdict, "signal": signal,
            "correction_of": correction_of, "feedback": feedback}


EPISODES = [
    episode("c1", 1, "make the player jump", "Set velocity.y = JUMP_VELOCITY, then call move_and_slide().",
            "accepted", "explicit", feedback="perfect"),
    episode("c1", 2, "and slide along walls?", "Call move_and_slide(velocity, Vector2.UP).", "corrected", "followup",
            feedback="no, in Godot 4 move_and_slide() takes no arguments"),
    episode("c1", 3, "no, in Godot 4 move_and_slide() takes no arguments",
            "Right: set velocity, then call move_and_slide() with no arguments.", "accepted", "followup",
            correction_of=2, history=[{"role": "assistant", "content": "Call move_and_slide(velocity, Vector2.UP)."}]),
    episode("c1", 4, "what next", "dunno", "unrated"),
]


def capture_text(eps=EPISODES) -> str:
    return "".join(json.dumps(e) + "\n" for e in eps) + "not json\n"


def tiny_pdf(pages: list[str]) -> bytes:
    """A PDF with one line of Helvetica text per page, written by hand."""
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


def closed_port() -> int:
    """A local port nothing listens on."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def tokenizer_kv() -> dict:
    """tiny_model's byte-level vocabulary as GGUF metadata, to give the engram fixture a tokenizer."""
    tokens = SPECIAL + _byte_tokens() + ["Ġt"]
    types = [3] * len(SPECIAL) + [1] * 257
    return {"tokenizer.ggml.model": ("gpt2", GGUFValueType.STRING),
            "tokenizer.ggml.pre": ("default", GGUFValueType.STRING),
            "tokenizer.ggml.tokens": (tokens, GGUFValueType.ARRAY, GGUFValueType.STRING),
            "tokenizer.ggml.token_type": (types, GGUFValueType.ARRAY, GGUFValueType.INT32),
            "tokenizer.ggml.merges": (["Ġ t"], GGUFValueType.ARRAY, GGUFValueType.STRING),
            "tokenizer.ggml.eos_token_id": (1, GGUFValueType.UINT32)}


class Env(unittest.TestCase):
    """Each test gets its own pack folder and engine data folder ($KNOWLEDGE_PACKS, $PERISCOPE_DATA)."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="periscope-cli-"))
        self.packs_dir = self.tmp / "packs"
        self.data = self.tmp / "data"
        self.env = mock.patch.dict(os.environ, {"KNOWLEDGE_PACKS": str(self.packs_dir), "PERISCOPE_DATA": str(self.data),
                                                "PERISCOPE_DISCOVERY": str(self.tmp / "engine.json")})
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

    def store(self) -> PackStore:
        return PackStore()


# ====================================================================================================== the CLI


class CliPackTest(Env):
    def test_help_and_bad_command_lines(self):
        code, out, _ = self.cli("--help")
        self.assertEqual(code, 0)
        for word in ("import-pdf", "build-tests", "score", "engram-rows", "migrate-strands", "exit codes", "8337"):
            self.assertIn(word, out)
        code, out, _ = self.cli("score", "--help")
        self.assertEqual(code, 0)
        self.assertIn("--target-url", out)
        self.assertIn("closed-book", out)
        self.assertEqual(self.cli()[0], cli.EXIT_USAGE)
        self.assertEqual(self.cli("frobnicate")[0], cli.EXIT_USAGE)
        self.assertEqual(self.cli("score", "x")[0], cli.EXIT_USAGE, "--target-url is required")

    def test_create_add_fact_confirm_reject_and_list(self):
        out = self.ok("create", "Godot 4", "--description", "GDScript 4 APIs")
        self.assertIn("godot-4", out)
        self.assertIn("No knowledge packs", self.ok("list", "--packs", str(self.tmp / "elsewhere")))
        rows = self.js("list")["packs"]
        self.assertEqual([r["slug"] for r in rows], ["godot-4"])
        self.assertNotIn("last_scorecard", rows[0])

        rec = self.js("add-fact", "godot-4", GODOT_FACT["statement"], "--subject", "CharacterBody2D", "--relation",
                      "replaces", "--object", "KinematicBody2D", "--alias", "character body", "--kind", "update")
        self.assertTrue(rec["added"])
        self.assertEqual(rec["fact"]["status"], "confirmed")
        self.assertEqual(rec["fact"]["aliases"], ["character body"])
        again = self.js("add-fact", "godot-4", "  in godot 4, characterbody2d replaces kinematicbody2d. ")
        self.assertFalse(again["added"], "the same statement isn't added twice")
        self.assertEqual(again["fact"]["id"], rec["fact"]["id"])
        prop = self.js("add-fact", "godot-4", "--subject", "Tween", "--relation", "is created with", "--object",
                       "create_tween()", "--proposed")["fact"]
        self.assertEqual(prop["status"], "proposed")
        self.assertEqual(prop["statement"], "Tween is created with create_tween().")
        other = self.js("add-fact", "godot-4", "Signals connect to Callables.")["fact"]
        code, _, err = self.cli("add-fact", "godot-4")
        self.assertEqual(code, cli.EXIT_USAGE)
        self.assertIn("sentence", err)

        self.assertEqual(len(self.js("facts", "godot-4", "--status", "proposed")["facts"]), 1)
        out = self.ok("facts", "godot-4")
        self.assertIn(prop["id"], out)
        self.assertIn("proposed", out)

        code, out, err = self.cli("confirm", "godot-4", prop["id"], "f-nope")
        self.assertEqual(code, 0)
        self.assertIn("Confirmed 1", out)
        self.assertIn("f-nope", err)
        code, _, err = self.cli("confirm", "godot-4", "f-nope")
        self.assertEqual(code, cli.EXIT_NOT_FOUND)
        self.assertIn("No fact f-nope", err)
        self.assertIn("rejected", self.ok("reject", "godot-4", other["id"]).lower())
        pack = self.store().get("godot-4")
        self.assertEqual({f["id"]: f["status"] for f in pack.all_facts()},
                         {rec["fact"]["id"]: "confirmed", prop["id"]: "confirmed", other["id"]: "rejected"})
        self.assertEqual(self.js("show", "godot-4")["facts"], {"proposed": 0, "confirmed": 2, "rejected": 1})

        code, _, err = self.cli("show", "no-such-pack")
        self.assertEqual(code, cli.EXIT_NOT_FOUND)
        self.assertIn("godot-4", err, "the message lists the packs there are")
        self.assertIn("list", err)

    def test_create_remembers_a_teacher_and_teacher_resolution(self):
        self.ok("create", "Torque", "--teacher-url", "http://10.0.0.5:9000/v1", "--teacher-model", "big",
                "--teacher-key-env", "MY_KEY")
        pack = self.store().get("torque")
        self.assertEqual(pack.meta["teacher"], {"base_url": "http://10.0.0.5:9000/v1", "model": "big",
                                                "api_key_env": "MY_KEY"})
        self.assertEqual(self.js("teacher", "torque")["model"], "big")
        # Layers: Vision < Periscope's setting < pack.json < flags; another server starts afresh.
        settings = {"teacher": {"base_url": "http://127.0.0.1:8337/v1", "model": "vision-main", "api_key": "k1"}}
        t = jobs.resolve_teacher(None, None, settings)
        self.assertEqual((t.base_url, t.model, t.api_key), ("http://127.0.0.1:8337/v1", "vision-main", "k1"))
        t = jobs.resolve_teacher(pack, None, settings)
        self.assertEqual((t.base_url, t.model, t.api_key, t.api_key_env), ("http://10.0.0.5:9000/v1", "big", "", "MY_KEY"))
        t = jobs.resolve_teacher(pack, {"model": "bigger"}, settings)
        self.assertEqual((t.base_url, t.model), ("http://10.0.0.5:9000/v1", "bigger"))
        t = jobs.resolve_teacher(None, {}, {})
        self.assertEqual((t.base_url, t.model), ("http://127.0.0.1:8337/v1", ""))
        (self.data).mkdir(parents=True, exist_ok=True)
        (self.data / "settings.json").write_text(json.dumps(settings))
        self.assertEqual(self.js("teacher")["model"], "vision-main", "the CLI reads Periscope's setting")

    def test_unreachable_teacher_and_target_exit_4_with_a_plain_message(self):
        self.ok("create", "P")
        self.ok("add-fact", "p", GODOT_FACT["statement"], "--subject", "CharacterBody2D", "--relation", "replaces",
                "--object", "KinematicBody2D")
        dead = f"http://127.0.0.1:{closed_port()}/v1"
        t0 = time.time()
        code, _, err = self.cli("build-tests", "p", "--teacher-url", dead)
        self.assertEqual(code, cli.EXIT_UNREACHABLE)
        self.assertIn("isn't answering", err)
        self.assertIn("connection refused", err)
        self.assertLess(time.time() - t0, 10, "fails fast instead of retrying for minutes")
        code, _, err = self.cli("score", "p", "--target-url", dead, "--model", "m")
        self.assertEqual(code, cli.EXIT_UNREACHABLE)
        self.assertIn("model being tested", err)
        msg = jobs.unreachable_message("http://127.0.0.1:8337/v1", "connection refused")
        self.assertIn("Vision's local API server", msg)
        self.assertIn("Settings", msg)
        self.assertTrue(jobs.is_vision_url("http://localhost:8337/v1"))
        self.assertFalse(jobs.is_vision_url("http://127.0.0.1:8080/v1"))
        self.assertEqual(jobs.why_unreachable(dead), "connection refused")
        self.assertIn("not an http", jobs.why_unreachable("spark.local:8080"))

    def test_import_capture_behaviours_then_facts_with_a_teacher(self):
        self.ok("create", "Godot 4")
        cap = self.tmp / "chat-1.jsonl"
        cap.write_text(capture_text())
        res = self.js("import-capture", "godot-4", cap)
        # accepted turns 1 and 3, plus the corrected->accepted pair (turn 2 -> 3); turn 4 was never rated
        self.assertEqual((res["episodes"], res["behaviours_added"], res["facts_proposed"]), (4, 3, 0))
        pack = self.store().get("godot-4")
        bs = pack.behaviours()
        self.assertEqual(len(bs), 3)
        pair = next(b for b in bs if b.get("rejected"))
        self.assertEqual(pair["rejected"], "Call move_and_slide(velocity, Vector2.UP).")
        self.assertEqual(pair["turns"][-1], ["user", "and slide along walls?"])
        self.assertFalse(pack.all_facts(), "no teacher asked: no facts")
        with StubOpenAI(teacher_handler) as srv:
            res = self.js("import-capture", "godot-4", cap, "--teacher-url", srv.url, "--teacher-model", "teacher")
            self.assertTrue(any("THE PERSON'S FEEDBACK" in first_user(b) for b in srv.requests))
        self.assertEqual((res["behaviours_added"], res["behaviours_already_there"]), (0, 3), "nothing duplicated")
        self.assertEqual(res["facts_proposed"], 1)
        self.assertEqual(res["corrections"][0]["type"], "FACT")
        fact = self.store().get("godot-4").facts(status="proposed")[0]
        self.assertEqual(fact["subject"], "move_and_slide")
        self.assertEqual(fact["source"]["kind"], "chat")
        code, _, err = self.cli("import-capture", "godot-4", self.tmp / "missing.jsonl")
        self.assertEqual(code, cli.EXIT_NOT_FOUND)
        junk = self.tmp / "junk.jsonl"
        junk.write_text("{}\n")
        code, _, err = self.cli("import-capture", "godot-4", junk)
        self.assertEqual(code, cli.EXIT_ERROR)
        self.assertIn("isn't a Periscope capture", err)

    def test_import_text_file_and_stdin(self):
        self.ok("create", "Godot 4")
        notes = self.tmp / "notes.md"
        notes.write_text(NOTES)
        with StubOpenAI(teacher_handler) as srv:
            code, out, err = self.cli("import-text", "godot-4", notes, "--teacher-url", srv.url, "--teacher-model",
                                      "teacher")
            self.assertEqual(code, 0, err)
            self.assertIn("2 fact(s) proposed", out)
            self.assertIn("span not in text 1", out, "the made-up fact is dropped, and the drop is shown")
            self.assertIn("facts godot-4 --status proposed", out)
            res = self.js("import-text", "godot-4", "-", "--name", "pasted", "--teacher-url", srv.url, stdin=NOTES)
        self.assertEqual((res["facts_proposed"], res["facts_already_there"]), (0, 2))
        self.assertEqual(res["report"]["dropped_by_reason"], {"span not in text": 1})
        self.assertEqual(res["report"]["dropped_total"], 1)
        pack = self.store().get("godot-4")
        facts = pack.facts(status="proposed")
        self.assertEqual({f["subject"] for f in facts}, {"CharacterBody2D", "physics tick rate"})
        self.assertTrue(all(f["source"]["ref"] == "notes.md" and f["source"]["span"] for f in facts))
        names = sorted(r[0]["name"] for r in pack.sources().values())
        self.assertEqual(names, ["notes.md", "pasted"])
        # Without a teacher, the text is kept as a source and nothing is proposed.
        res = self.js("import-text", "godot-4", notes, "--no-teacher", "--name", "kept")
        self.assertEqual(res["facts_proposed"], 0)
        self.assertTrue(any("no teacher" in n for n in res["report"]["notes"]))
        self.assertEqual(self.cli("import-text", "godot-4", self.tmp / "nope.md", "--no-teacher")[0], cli.EXIT_NOT_FOUND)
        code, _, err = self.cli("import-text", "godot-4", "-", "--no-teacher", stdin="   ")
        self.assertEqual(code, cli.EXIT_ERROR)
        self.assertIn("empty", err)

    def test_import_pdf_with_vision_and_text_layer(self):
        self.ok("create", "Manual")
        pdf = self.tmp / "manual.pdf"
        pdf.write_bytes(tiny_pdf(["Torque table", "Nothing here"]))
        with StubOpenAI(teacher_handler) as srv:
            res = self.js("import-pdf", "manual", pdf, "--teacher-url", srv.url, "--teacher-model", "teacher")
            self.assertEqual(sum(1 for b in srv.requests if is_image(b)), 2, "each page shown to the teacher")
        self.assertEqual(res["files"][0]["pages"], 2)
        self.assertEqual(res["files"][0]["read"], {"vision": 2})
        self.assertEqual(res["facts_proposed"], 1, "the bolt fact, found on both pages, comes back once")
        pack = self.store().get("manual")
        f = pack.facts(status="proposed")[0]
        self.assertEqual((f["source"]["kind"], f["source"]["ref"], f["source"]["page"]), ("pdf", "manual.pdf", 1))
        src = next(iter(pack.sources().values()))
        self.assertEqual([r["read"] for r in src], ["vision", "vision"])
        # Text layer only, no teacher: pages kept, no facts asked for.
        res = self.js("import-pdf", "manual", pdf, "--no-teacher")
        self.assertEqual(res["files"][0]["read"], {"text layer": 2})
        self.assertNotIn("facts_proposed", res["files"][0])
        self.assertIn("Torque table", next(iter(self.store().get("manual").sources().values()))[0]["text"])
        self.assertEqual(self.cli("import-pdf", "manual", self.tmp / "missing.pdf", "--no-teacher")[0],
                         cli.EXIT_NOT_FOUND)

    def test_build_tests_augment_score_compare_export_import(self):
        self.ok("create", "Godot 4")
        notes = self.tmp / "notes.md"
        notes.write_text(NOTES + "The M8 bolt is tightened to 25 Nm.\n")
        with StubOpenAI(teacher_handler) as teacher:
            tflags = ["--teacher-url", teacher.url, "--teacher-model", "teacher"]
            self.ok("import-text", "godot-4", notes, *tflags)
            code, _, err = self.cli("build-tests", "godot-4", *tflags)
            self.assertEqual(code, cli.EXIT_ERROR, "no confirmed facts yet")
            self.assertIn("confirm", err)
            self.ok("confirm", "godot-4", "--all-proposed")
            res = self.js("build-tests", "godot-4", *tflags)
            self.assertGreater(res["probes"], 0)
            self.assertIn("direct", res["by_family"])
            self.assertEqual(res["regression"], 21)
            pack = self.store().get("godot-4")
            self.assertEqual(len(pack.probes()), res["probes"])
            aug = self.js("augment", "godot-4", "--n-per-fact", "6", *tflags)
            self.assertGreater(aug["items"], 0)
            usage = self.store().get("godot-4").usage()
            self.assertEqual(len(usage), aug["items"])
            controls = set(res["controls"])
            self.assertFalse({u["fact_id"] for u in usage} & controls, "no training text about a control fact")
            questions = {p["question"] for p in pack.probes()}
            self.assertFalse(questions & {u["text"] for u in usage}, "no test question in the training text")

        statements = [f["statement"] for f in self.store().get("godot-4").facts()]
        with StubOpenAI(unknowing_target) as base, StubOpenAI(knowing_target(statements)) as tuned:
            out = self.ok("score", "godot-4", "--target-url", base.url, "--model", "base", "--kind", "llama-server",
                          "--fingerprint", "gemma3:0123456789ab")
            self.assertIn("closed", out)
            self.assertIn("retrieval", out)
            cards = self.store().get("godot-4").scorecards()
            self.assertEqual(len(cards), 1)
            c1 = cards[0]
            self.assertEqual(c1["fingerprint"], "gemma3:0123456789ab")
            self.assertEqual(c1["target"]["kind"], "llama-server")
            self.assertGreater(c1["conditions"]["retrieval"]["accuracy"], c1["conditions"]["closed"]["accuracy"],
                               "retrieval beats closed-book for a model that doesn't know the pack")
            c2 = self.js("score", "godot-4", "--target-url", tuned.url, "--model", "tuned", "--limit", "100")
            self.assertNotIn("items", c2, "--json without --full leaves the answers out")
            listed = self.js("scorecards", "godot-4")["scorecards"]
            self.assertEqual({c["id"] for c in listed}, {c1["id"], c2["id"]})
            cmp_ = self.js("compare", "godot-4", c1["id"], c2["id"])
            self.assertGreater(cmp_["conditions"]["closed"]["delta"], 0)
            self.assertTrue(cmp_["positive_flips"])
            text = self.ok("compare", "godot-4", c1["id"], c2["id"])
            self.assertIn("wrong before, right now", text)
            code, _, err = self.cli("compare", "godot-4", c1["id"], "sc-nope")
            self.assertEqual(code, cli.EXIT_NOT_FOUND)
            self.assertIn("sc-nope", err)

        out_dir = self.tmp / "exports"
        exp = self.js("export", "godot-4", "--out", out_dir)
        self.assertTrue(Path(exp["path"]).is_file())
        self.assertTrue(exp["path"].endswith(".kpack"))
        imported = self.js("import", exp["path"])
        self.assertNotEqual(imported["slug"], "godot-4")
        self.assertNotEqual(imported["id"], self.store().get("godot-4").id)
        a, b = self.store().get("godot-4"), self.store().get(imported["slug"])
        self.assertEqual([f["statement"] for f in a.facts()], [f["statement"] for f in b.facts()])
        self.assertEqual(len(b.probes()), len(a.probes()))
        junk = self.tmp / "junk.kpack"
        junk.write_bytes(b"not a zip")
        self.assertEqual(self.cli("import", junk)[0], cli.EXIT_ERROR)

    def test_build_tests_without_a_teacher(self):
        self.ok("create", "P")
        self.ok("add-fact", "p", "The M8 bolt is tightened to 25 Nm.", "--subject", "M8 bolt", "--relation",
                "is tightened to", "--object", "25 Nm")
        res = self.js("build-tests", "p", "--no-teacher")
        self.assertIn("cloze", res["by_family"])
        self.assertFalse({"direct", "paraphrase", "reverse", "chat"} & set(res["by_family"]),
                         "only what can be made locally (cloze, neutral locality prompts, made-up names)")


def overloaded_teacher(body: dict) -> str:
    """A teacher that answers, but never with anything usable."""
    return "Sorry, I'm overloaded right now."


def three_fact_pack(env: Env, slug_name: str = "G"):
    env.ok("create", slug_name)
    slug = slug_name.lower()
    for f in (GODOT_FACT, TICK_FACT, BOLT_FACT):
        env.ok("add-fact", slug, f["statement"], "--subject", f["subject"], "--relation", f["relation"], "--object",
               f["object"])
    return slug


class CliSafetyTest(Env):
    """What the command line does with bad input, broken files and a teacher that answers with nonsense."""

    def test_add_fact_with_only_a_subject_is_matched_on_its_statement(self):
        self.ok("create", "G")
        a = self.js("add-fact", "g", "CharacterBody2D replaces KinematicBody2D in Godot 4.", "--subject",
                    "CharacterBody2D")
        b = self.js("add-fact", "g", "CharacterBody2D has a built-in velocity property.", "--subject",
                    "CharacterBody2D")
        self.assertTrue(a["added"] and b["added"], "a second fact about the same subject is a new fact")
        self.assertNotEqual(a["fact"]["id"], b["fact"]["id"])
        again = self.js("add-fact", "g", "characterbody2d HAS a built-in velocity property.", "--subject", "Other")
        self.assertFalse(again["added"], "the same statement is still the same fact")
        self.assertEqual(again["fact"]["id"], b["fact"]["id"])
        full = self.js("add-fact", "g", "--subject", "Tween", "--relation", "is created with", "--object", "x()")
        same_triple = self.js("add-fact", "g", "Tweens come from x().", "--subject", "tween", "--relation",
                              "is created with", "--object", "x()")
        self.assertFalse(same_triple["added"], "a full subject/relation/object still decides")
        self.assertEqual(same_triple["fact"]["id"], full["fact"]["id"])
        self.assertEqual(len(self.store().get("g").all_facts()), 3)
        # jobs.add_facts in one batch: order kept, duplicates inside the batch resolved to the first
        pack = self.store().get("g")
        res = jobs.add_facts(pack, [{"statement": "Nodes form a tree.", "subject": "Node"},
                                    {"statement": "Scenes are saved as .tscn files.", "subject": "Node"},
                                    {"statement": "nodes form a tree."}], by="user")
        self.assertEqual(res["added"], 2)
        self.assertEqual(res["facts"][0]["id"], res["facts"][2]["id"])
        self.assertEqual(res["facts"][1]["statement"], "Scenes are saved as .tscn files.")
        with self.assertRaises(ValueError):
            jobs.add_facts(pack, ["not a fact"])

    def test_create_needs_a_name(self):
        code, _, err = self.cli("create", "  ")
        self.assertEqual(code, cli.EXIT_USAGE)
        self.assertIn("needs a name", err)
        self.assertEqual(self.store().list(), [])

    def test_bad_kpack_files_and_broken_pack_folders(self):
        self.ok("create", "Good")

        def kpack(name: str, meta_text: str) -> Path:
            p = self.tmp / name
            with zipfile.ZipFile(p, "w") as z:
                z.writestr("pack.json", meta_text)
                z.writestr("facts.jsonl", "")
            return p

        cases = [(kpack("no-id.kpack", json.dumps({"format": "knowledge-pack/1", "name": "x"})), "has no id"),
                 (kpack("list.kpack", "[]"), "isn't a JSON object"),
                 (kpack("not-json.kpack", "{nope"), "isn't JSON"),
                 (kpack("other.kpack", json.dumps({"format": "zip/1", "id": "a"})), "format"),
                 (kpack("empty.kpack", ""), "isn't JSON")]
        with zipfile.ZipFile(self.tmp / "nometa.kpack", "w") as z:
            z.writestr("facts.jsonl", "")
        cases.append((self.tmp / "nometa.kpack", "no pack.json"))
        for path, why in cases:
            code, out, err = self.cli("import", path)
            self.assertEqual(code, cli.EXIT_ERROR, (path.name, out, err))
            self.assertIn(why, err, path.name)
            self.assertNotIn("Traceback", err)
        self.assertEqual(sorted(p.name for p in self.packs_dir.iterdir()), ["good"], "a failed import leaves nothing")
        # A broken folder made some other way (by hand, or a half-written pack) is skipped, not fatal.
        broken = self.packs_dir / "broken"
        broken.mkdir()
        (broken / "pack.json").write_text(json.dumps({"format": "knowledge-pack/1", "name": "Broken"}))
        (self.packs_dir / "garbage").mkdir()
        (self.packs_dir / "garbage" / "pack.json").write_text("[1, 2]")
        code, out, err = self.cli("list")
        self.assertEqual(code, 0, err)
        self.assertIn("good", out)
        self.assertIn("skipped", err)
        self.assertIn("broken", err)
        self.assertEqual(sorted(Path(s["path"]).name for s in self.js("list")["skipped"]), ["broken", "garbage"])
        self.assertIn("Good", self.ok("show", "good"))

    def test_a_broken_record_is_an_error_not_not_found(self):
        pack = self.store().create("Hand")
        (pack.path / "facts.jsonl").write_text(json.dumps({"statement": "The sky is green.", "status": "confirmed"})
                                               + "\n")
        code, _, err = self.cli("build-tests", "hand", "--no-teacher")
        self.assertEqual(code, cli.EXIT_ERROR, "a broken file isn't 'not found'")
        self.assertIn("missing the field 'id'", err)
        self.assertIn("facts.jsonl line 1", err)
        code, _, err = self.cli("build-tests", "hand", "--no-teacher", "-v")
        self.assertIn("Traceback", err, "-v shows where it failed")
        # Real not-founds still exit 3.
        self.assertEqual(self.cli("compare", "hand", "latest", "previous")[0], cli.EXIT_NOT_FOUND)
        with StubOpenAI(unknowing_target) as target:
            code, _, err = self.cli("score", "hand", "--target-url", target.url, "--base", "sc-x")
        self.assertEqual(code, cli.EXIT_NOT_FOUND, err)
        self.assertIn("No scorecard 'sc-x'", err)

    def test_bad_numbers_and_an_unexpected_error(self):
        self.ok("create", "N")
        for i in range(3):
            self.ok("add-fact", "n", f"Fact number {i} is true.")
        code, _, err = self.cli("facts", "n", "--limit", "-1")
        self.assertEqual(code, cli.EXIT_USAGE)
        self.assertIn("--limit", err)
        out = self.ok("facts", "n", "--limit", "2")
        self.assertIn("and 1 more", out)
        self.assertEqual(self.cli("augment", "n", "--n-per-fact", "0", "--no-teacher")[0], cli.EXIT_USAGE)
        self.assertEqual(self.cli("score", "n", "--target-url", "http://x/v1", "--parallel", "-2")[0], cli.EXIT_USAGE)
        code, _, err = self.cli("score", "n", "--target-url", "http://127.0.0.1:9/v1", "--conditions", "closed,bogus")
        self.assertEqual(code, cli.EXIT_USAGE)
        self.assertIn("bogus", err)
        with mock.patch.object(cli, "cmd_list", side_effect=TypeError("boom")):
            code, _, err = self.cli("list")
        self.assertEqual(code, cli.EXIT_ERROR, "main() returns an exit code whatever happens")
        self.assertIn("unexpected TypeError: boom", err)

    def test_augment_keeps_good_training_text_when_the_teacher_answers_nonsense(self):
        slug = three_fact_pack(self)
        with StubOpenAI(teacher_handler) as t:
            good = self.js("augment", slug, "--teacher-url", t.url, "--n-per-fact", "6")
        before = self.store().get(slug).usage()
        self.assertEqual(len(before), good["items"])
        version = self.store().get(slug).version
        with StubOpenAI(overloaded_teacher) as t:
            code, out, err = self.cli("augment", slug, "--teacher-url", t.url, "--n-per-fact", "6")
            self.assertEqual(code, cli.EXIT_ERROR)
            self.assertIn("kept", err)
            self.assertIn("didn't return JSON", err)
            self.assertIn("--force", err)
            self.assertEqual(self.store().get(slug).usage(), before, "the good corpus is untouched")
            self.assertEqual(self.store().get(slug).version, version)
            forced = self.js("augment", slug, "--teacher-url", t.url, "--n-per-fact", "6", "--force")
        self.assertLess(forced["items"], good["items"])
        self.assertTrue(forced["report"]["errors"])
        self.assertEqual(len(self.store().get(slug).usage()), forced["items"])

    def test_build_tests_keeps_the_tests_when_the_teacher_answers_nonsense(self):
        slug = three_fact_pack(self)
        with StubOpenAI(teacher_handler) as t:
            good = self.js("build-tests", slug, "--teacher-url", t.url)
        self.assertEqual(good["by_family"], {"direct": 3, "paraphrase": 3, "cloze": 3, "abstain": 3, "locality": 3})
        pack = self.store().get(slug)
        probes, meta = pack.probes(), dict(pack.meta)
        with StubOpenAI(overloaded_teacher) as t:
            code, _, err = self.cli("build-tests", slug, "--teacher-url", t.url)
            self.assertEqual(code, cli.EXIT_ERROR)
            self.assertIn("old tests were kept", err)
            self.assertIn("direct", err, "the lost kinds of question are named")
            pack = self.store().get(slug)
            self.assertEqual(pack.probes(), probes)
            self.assertEqual((pack.version, pack.meta.get("controls")), (meta["version"], meta.get("controls")))
            forced = self.js("build-tests", slug, "--teacher-url", t.url, "--force")
        self.assertEqual(set(forced["by_family"]), {"cloze", "abstain", "locality"})
        self.assertEqual(len(self.store().get(slug).probes()), forced["probes"])
        # Without a teacher nothing failed, so the smaller set is written, and a note says what's gone.
        with StubOpenAI(teacher_handler) as t:
            self.js("build-tests", slug, "--teacher-url", t.url)
        res = self.js("build-tests", slug, "--no-teacher")
        self.assertTrue(any("gone now" in n and "direct" in n for n in res["report"]["notes"]))
        self.assertNotIn("direct", {p["family"] for p in self.store().get(slug).probes()})


class FakeEngine:
    """What jobs.start needs of an engine: a job table."""

    def __init__(self):
        self.jobs = {}


class JobsUnitTest(Env):
    def test_a_queued_job_starts_from_the_pack_json_on_disk(self):
        E = FakeEngine()
        store = self.store()
        store.create("Q")
        first_pack, second_pack = store.get("q"), store.get("q")      # each request loads its own Pack
        v0 = first_pack.version
        gate = threading.Event()

        def first(job):
            gate.wait(5)
            first_pack.set_meta(by="job1", controls={"fact_ids": ["f-1"]})
            return first_pack.version

        def second(job):
            second_pack.touch("job2", "second job")
            return second_pack.version
        j1 = jobs.start(E, "one", first, first_pack)
        j2 = jobs.start(E, "two", second, second_pack)
        time.sleep(0.2)
        gate.set()
        r1, r2 = jobs.wait(E, j1["id"]), jobs.wait(E, j2["id"])
        self.assertIsNone(r1.error, r1.log)
        self.assertIsNone(r2.error, r2.log)
        self.assertTrue(any("waiting for another job on this pack" in ln for ln in r2.log))
        self.assertEqual((r1.result, r2.result), (v0 + 1, v0 + 2), "no version number is reused")
        meta = json.loads((first_pack.path / "pack.json").read_text())
        self.assertEqual(meta["controls"], {"fact_ids": ["f-1"]}, "the first job's change survives the second")
        self.assertEqual([h["what"] for h in meta["history"]][-2:], ["changed controls", "second job"])
        # A pack deleted while its job waited: the job fails with a plain message.
        gone = store.get("q")
        shutil.rmtree(gone.path)
        j = jobs.wait(E, jobs.start(E, "three", lambda job: 1, gone)["id"])
        self.assertIn("no pack.json", j.error)

    def test_model_jobs_run_one_at_a_time_across_packs(self):
        E = FakeEngine()
        store = self.store()
        packs = [store.create(n) for n in ("A", "B", "C")]
        spans, lock = [], threading.Lock()

        def work(name):
            def fn(job):
                t0 = time.time()
                time.sleep(0.15)
                with lock:
                    spans.append((name, t0, time.time()))
                return name
            return fn
        ids = [jobs.start(E, "pack-compile", work("a"), packs[0])["id"],
               jobs.start(E, "pack-promote", work("b"), packs[1])["id"],
               jobs.start(E, "pack-tests", work("c"), packs[2])["id"]]        # not a model job
        done = [jobs.wait(E, i) for i in ids]
        self.assertTrue(all(j.error is None for j in done), [j.log for j in done])
        by = {n: (s, e) for n, s, e in spans}
        (a0, a1), (b0, b1) = by["a"], by["b"]
        self.assertTrue(a1 <= b0 or b1 <= a0, f"two model jobs overlapped: {by}")
        c0, c1 = by["c"]
        self.assertTrue(c0 < max(a1, b1) and c1 > min(a0, b0), "a non-model job on another pack runs alongside")
        self.assertTrue(any("uses the loaded model" in ln for j in done[:2] for ln in j.log))
        self.assertIs(jobs.model_lock(E), jobs.model_lock(E))

    def test_request_parsing_helpers(self):
        self.assertEqual(jobs.thinking_modes("off"), (False,))
        self.assertEqual(jobs.thinking_modes("false"), (False,))
        self.assertEqual(jobs.thinking_modes(False), (False,))
        self.assertEqual(jobs.thinking_modes(None), (False,))
        self.assertEqual(jobs.thinking_modes("On"), (True,))
        self.assertEqual(jobs.thinking_modes(True), (True,))
        self.assertEqual(jobs.thinking_modes("both"), (False, True))
        self.assertEqual(jobs.thinking_modes(["on", "off", True]), (True, False))
        for bad in ("maybe", 2, [], {"x": 1}, ["on", "sometimes"]):
            with self.assertRaises(ValueError, msg=repr(bad)):
                jobs.thinking_modes(bad)
        self.assertEqual(jobs.condition_list("closed"), ("closed",))
        self.assertEqual(jobs.condition_list(" closed , retrieval,closed"), ("closed", "retrieval"))
        self.assertEqual(jobs.condition_list(["retrieval"]), ("retrieval",))
        self.assertEqual(jobs.condition_list(None), ("closed", "retrieval"))
        for bad in ("closd", ["closed", 3], {"closed": True}, ",,"):
            with self.assertRaises(ValueError, msg=repr(bad)):
                jobs.condition_list(bad)

    def test_a_scorecard_left_by_an_earlier_compile_doesnt_count(self):
        from types import SimpleNamespace
        pack = self.store().create("Taste")
        d = pack.compiled_dir("gemma3:0123456789ab", "lora")
        card = {"id": "sc-1", "pack_version": 5, "at": "2026-12-01T00:00:00Z", "kind": "compile",
                "verdict": {"promote": True, "reasons": ["+20 pts"]}}
        (d / "scorecard.json").write_text(json.dumps(card))
        cfg = {"compiler": "lora", "model": "tiny", "pack_version": 5, "created": "2026-11-30T23:59:00Z",
               "fingerprint": "gemma3:0123456789ab"}
        (d / "config.json").write_text(json.dumps(cfg))
        self.assertTrue(jobs.compiled_verdict(pack, "tiny")["promote"], "an old-style compile and its own scorecard")
        # Compile 2 at v9 into the same folder, not scored: config.json rewritten, scorecard.json left behind.
        (d / "config.json").write_text(json.dumps({**cfg, "pack_version": 9, "created": "2026-12-20T00:00:00Z"}))
        self.assertIsNone(jobs.compiled_verdict(pack, "tiny"))
        self.assertTrue(jobs.compiled_summary(pack)[0]["scorecard_stale"])
        self.assertIsNone(jobs.compiled_summary(pack)[0]["verdict"])
        E = SimpleNamespace(model=object(), model_name="tiny")
        with mock.patch("periscope.packs.compile_lora.promote", return_value={"merged": ["x"], "path": "/x.gguf"}):
            res = jobs.promote(E, pack, "x", register=False)
        self.assertIsNone(res["verdict"])
        self.assertTrue(any("never scored" in n for n in res["notes"]))
        # A compile that records its scorecard's id is judged by that scorecard only.
        (d / "config.json").write_text(json.dumps({**cfg, "pack_version": 9, "created": "2026-12-20T00:00:00Z",
                                                   "scorecard_id": "sc-1"}))
        self.assertTrue(jobs.compiled_verdict(pack, "tiny")["promote"])
        (d / "config.json").write_text(json.dumps({**cfg, "scorecard_id": "sc-2"}))
        self.assertIsNone(jobs.compiled_verdict(pack, "tiny"))
        self.assertIsNone(jobs.compiled_verdict(pack, "another-model"))
        # Another file that only has the same name wasn't scored by it; one that was moved was.
        mine, other = self.data.parent / "mine.gguf", self.data.parent / "other.gguf"
        (d / "config.json").write_text(json.dumps({**cfg, "pack_version": 9, "scorecard_id": "sc-1", "model_path": str(mine)}))
        self.assertTrue(jobs.compiled_verdict(pack, "tiny", str(other))["promote"])
        mine.write_text("")
        self.assertIsNone(jobs.compiled_verdict(pack, "tiny", str(other)))
        self.assertTrue(jobs.compiled_verdict(pack, "tiny", str(mine))["promote"])

    def test_pointing_the_teacher_elsewhere_forgets_the_old_key(self):
        from periscope.engine import Engine
        E = Engine(str(self.data))
        jobs.teacher_settings(E, {"base_url": "https://api.provider.example/v1", "model": "big",
                                  "api_key": "sk-real-secret-9999", "api_key_env": "PROVIDER_KEY"})
        shown = jobs.teacher_settings(E, {"model": "bigger", "api_key": jobs.mask_key("sk-real-secret-9999")})
        self.assertEqual(shown["api_key"], "••••••••9999", "same server: the key is kept")
        shown = jobs.teacher_settings(E, {"base_url": "https://elsewhere.example/v1/"})
        self.assertEqual((shown["api_key"], shown["api_key_env"]), ("", ""))
        stored = json.loads((self.data / "settings.json").read_text())["teacher"]
        self.assertEqual((stored["api_key"], stored["api_key_env"]), ("", ""))
        self.assertEqual(jobs.resolve_teacher(None, None, E._settings())._key(), "")
        shown = jobs.teacher_settings(E, {"base_url": "https://third.example/v1", "api_key": "sk-new-1111"})
        self.assertEqual(shown["api_key"], "••••••••1111", "a key sent with the new server is kept")
        shown = jobs.teacher_settings(E, {"base_url": "https://third.example/v1/", "model": "m"})
        self.assertEqual(shown["api_key"], "••••••••1111", "the same server written differently keeps it")


# ====================================================================================================== models


class CliModelTest(Env):
    def test_fingerprint_and_lineage(self):
        a = write_tiny_gemma(str(self.tmp / "a.gguf"), seed=0, name="tiny-a")
        a_copy = self.tmp / "a-copy.gguf"
        shutil.copyfile(a, a_copy)
        b = write_tiny_gemma(str(self.tmp / "b.gguf"), seed=5, name="tiny-a")
        res = self.js("fingerprint", a)
        fp = res["fingerprint"]
        self.assertTrue(re.fullmatch(r"gemma3:[0-9a-f]{12}", fp["id"]))
        self.assertEqual(fp["arch"], "gemma3")
        self.assertIsInstance(fp["weights_sample"]["tensors"], list, "the bulky sample values are left out")
        self.assertTrue((self.data / "fingerprints").is_dir(), "cached in Periscope's data folder")
        same = self.js("fingerprint", a, "--against", a_copy)
        self.assertEqual(same["lineage"]["lineage"], "identical")
        other = self.ok("fingerprint", a, "--against", b, "--no-cache")
        self.assertIn("same-shape", other)
        self.assertIn("do NOT carry across", other)
        self.assertEqual(self.cli("fingerprint", self.tmp / "nope.gguf")[0], cli.EXIT_NOT_FOUND)

    def test_engram_rows(self):
        from periscope.gguf_io import GGUFFile
        from periscope.packs.engram_addr import EngramSpec, row_ids
        from periscope.tokenizer import make_tokenizer
        fx = write_engram_gguf(self.tmp / "e.gguf", "Q8_0", extra_kv=tokenizer_kv())
        path = fx.paths[0]
        res = self.js("engram-rows", path, "CharacterBody2D", "--variants")
        tok = make_tokenizer(GGUFFile.open(path))
        ids = tok.encode("CharacterBody2D")
        spec = EngramSpec.from_gguf(path)
        self.assertEqual([t["id"] for t in res["tokens"]], ids)
        self.assertEqual([t["rows"] for t in res["tokens"]], row_ids(spec, ids).tolist(), "exactly llama.cpp's rows")
        self.assertEqual("".join(t["piece"] for t in res["tokens"]), "CharacterBody2D")
        self.assertEqual([v["text"] for v in res["variants"]], ["characterbody2d", "Characterbody2d", "CHARACTERBODY2D"])
        low = res["variants"][0]
        self.assertLess(low["overlap"], 1.0, "another casing reads other rows")
        self.assertEqual(res["spec"]["n_heads"], spec.n_heads)
        # Token ids instead of text, and a tokenizer from another file.
        by_ids = self.js("engram-rows", path, "--tokens", ",".join(map(str, ids)))
        self.assertEqual([t["rows"] for t in by_ids["tokens"]], [t["rows"] for t in res["tokens"]])
        self.assertIn("rows", self.ok("engram-rows", path, "hi", "--tokenizer", path))
        # A model with no engram, a file without a tokenizer, bad arguments.
        gemma = write_tiny_gemma(str(self.tmp / "g.gguf"))
        code, _, err = self.cli("engram-rows", gemma, "hello")
        self.assertEqual(code, cli.EXIT_ERROR)
        self.assertIn("qwen4exp", err)
        bare = write_engram_gguf(self.tmp / "bare.gguf", "F32")
        code, _, err = self.cli("engram-rows", bare.paths[0], "hello")
        self.assertEqual(code, cli.EXIT_ERROR)
        self.assertIn("no tokenizer", err)
        self.assertEqual(self.cli("engram-rows", bare.paths[0], "--tokens", "1,2,3")[0], 0, "ids need no tokenizer")
        self.assertEqual(self.cli("engram-rows", path, "--tokens", "a,b")[0], cli.EXIT_USAGE)
        self.assertEqual(self.cli("engram-rows", path)[0], cli.EXIT_USAGE)
        self.assertEqual(self.cli("engram-rows", self.tmp / "nope.gguf", "x")[0], cli.EXIT_NOT_FOUND)


class CompileCliTest(Env):
    """compile -> promote from the command line on a tiny random model (compile_lora does the work), built into its weights."""

    def setUp(self):
        super().setUp()
        own = mock.patch.dict(os.environ, {"PERISCOPE_ENGINE": "own"})
        own.start()
        self.addCleanup(own.stop)

    def make_pack(self):
        pack = self.store().create("Taste")
        pack.add_behaviours([{"turns": [["user", "say the word"]], "accepted": "pineapple", "rejected": "banana",
                              "feedback": "no, the other fruit"}], by="vision")
        fact = pack.add_facts([{"subject": "the word", "relation": "is", "object": "pineapple",
                                "statement": "The word is pineapple."}], by="user")[0]
        pack.write_usage([{"fact_id": fact["id"], "family": "question", "text": "What is the word?",
                           "answer": "pineapple"}])
        pack.write_tests([{"id": "p1", "fact_id": fact["id"], "family": "direct", "question": "say the word",
                           "expect": ["pineapple"], "reject": [], "control": False}], [])
        return pack

    def test_compile_then_promote_only_if_it_helped(self):
        model = write_tiny_gemma(str(self.tmp / "tiny.gguf"), name="tiny-taste")
        self.make_pack()
        code, _, err = self.cli("promote", "taste", "--to", "x", "--no-register", "--data", self.data)
        self.assertEqual(code, cli.EXIT_NOT_FOUND)
        self.assertIn("hasn't been compiled yet", err)
        # A compile too small to learn anything: scored, and not worth keeping.
        weak = self.js("compile", "taste", "--model", model, "--steps", "1", "--lr", "1e-7", "--data", self.data)
        self.assertEqual(set(weak["scorecard"]["conditions"]), {"closed", "retrieval", "compiled", "compiled+retrieval"})
        self.assertFalse(weak["verdict"]["promote"])
        code, _, err = self.cli("promote", "taste", "--model", model, "--to", "tiny-taste-x", "--no-register",
                                "--data", self.data)
        self.assertEqual(code, cli.EXIT_ERROR)
        self.assertIn("isn't worth keeping", err)
        self.assertIn("--force", err)
        # A real one: closed-book accuracy rises, so it is promoted without --force.
        out = self.ok("compile", "taste", "--model", model, "--steps", "150", "--lr", "5e-3", "--data", self.data)
        self.assertIn("verdict: worth keeping", out)
        self.assertIn("promote taste", out)
        pack = self.store().get("taste")
        self.assertTrue(pack.meta.get("strand_id"))
        self.assertTrue((self.data / "strands" / pack.meta["strand_id"]).is_dir(), "kept in Periscope's data folder")
        self.assertEqual(jobs.latest_compile(pack)["model_path"], str(Path(model).resolve()))
        res = self.js("promote", "taste", "--to", "ollama:tiny-taste-godot", "--no-register", "--data", self.data)
        self.assertEqual(res["name"], "tiny-taste-godot")
        self.assertTrue(Path(res["path"]).is_file())
        self.assertTrue(res["merged"])
        self.assertTrue(res["verdict"]["promote"])
        self.assertEqual(Path(model).read_bytes()[:4], b"GGUF", "the original is untouched")
        code, _, err = self.cli("compile", "taste", "--model", self.tmp / "missing.gguf", "--data", self.data)
        self.assertEqual(code, cli.EXIT_NOT_FOUND)

    def test_an_unscored_recompile_isnt_judged_by_the_old_scorecard(self):
        """stale_verdict_real.py: a good scored compile, then a wild one with --no-score into the same model."""
        model = write_tiny_gemma(str(self.tmp / "tiny.gguf"), name="tiny-taste")
        self.make_pack()
        good = self.js("compile", "taste", "--model", model, "--steps", "150", "--lr", "5e-3", "--data", self.data)
        self.assertTrue(good["verdict"]["promote"])
        cfg = json.loads((Path(good["compiled"]["path"]) / "config.json").read_text())
        self.assertEqual(cfg["scorecard_id"], good["scorecard"]["id"], "the compile records its scorecard")
        wild = self.js("compile", "taste", "--model", model, "--steps", "40", "--lr", "5.0", "--no-score",
                       "--data", self.data)
        self.assertIsNone(wild["verdict"])
        self.assertTrue(any("removed the scorecard an earlier compile" in n for n in wild["notes"]), wild["notes"])
        self.assertFalse((Path(wild["compiled"]["path"]) / "scorecard.json").exists())
        pack = self.store().get("taste")
        self.assertIsNone(jobs.compiled_verdict(pack, "tiny-taste"))
        self.assertNotIn("worth keeping", self.ok("show", "taste"))
        res = self.js("promote", "taste", "--to", "wild", "--no-register", "--data", self.data)
        self.assertIsNone(res["verdict"], "promoted as unscored, not on the earlier compile's verdict")
        self.assertTrue(any("never scored" in n for n in res["notes"]))


# ====================================================================================================== migration


def make_strands(data: Path):
    """A strand built like strands_test's (examples from a capture and a document set), with a fitted delta and a
    steering vector written directly instead of trained; plus a strand compiled from a pack (to be skipped)."""
    from periscope import strands as st
    ss, src = st.StrandStore(data / "strands"), st.SourceStore(data / "sources")
    page = "# Torque spec\nThe M8 bolt is tightened to 25 Nm."
    meta = src.save("Manual", [{"kind": "doc", "text": page, "source": "manual.pdf p.1", "read": "vision"},
                               {"kind": "qa", "q": "What torque does the M8 bolt take?", "a": "25 Nm",
                                "source": "manual.pdf p.1"},
                               {"kind": "qa", "q": "Who wrote it?", "a": "an engineer named Ann",
                                "source": "manual.pdf p.1"}], ["/docs/manual.pdf"])
    examples = st.examples_from_episodes(EPISODES, include_unrated=True) + st.examples_from_source(src.items(meta["id"]))
    sid = "strand0001"
    ss.write_examples(sid, examples)
    (ss.dir(sid) / "deltas").mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    np.savez_compressed(ss.dir(sid) / "deltas" / "tiny-a.npz",
                        **{"blk.0.attn_output.weight::A": rng.standard_normal((2, 64)).astype(np.float32),
                           "blk.0.attn_output.weight::B": rng.standard_normal((64, 2)).astype(np.float32)})
    ss.save_steer(sid, "tiny-a", rng.standard_normal((4, 64)).astype(np.float32))
    sig = {"name": "tiny-a", "arch": "gemma3", "layers": 4, "d_model": 64,
           "shapes": {"blk.0.attn_output.weight": [64, 64]}, "fingerprint": "gemma3:0123456789ab"}
    ss.save({"id": sid, "name": "Manual and chat", "created": 1000.0, "evidence": {"examples": len(examples)},
             "sources": {"captures": ["/caps/chat-1.jsonl"], "documents": [meta["id"]]}, "config": {"rank": 2},
             "fits": {"tiny-a": {"signature": sig, "targets": ["blk.0.attn_output.weight"], "rank": 2, "alpha": 4.0,
                                 "curve": [2.0, 1.0], "created": 1001.0, "how": "trained"}}})
    ss.save({"id": "strand0002", "name": "pack: Godot 4", "created": 2000.0, "fits": {},
             "sources": {"pack": "8f2c1a7e90"}})
    return ss, src, sid


class MigrateTest(Env):
    def test_migrate_strands_command_is_idempotent(self):
        self.assertIn("nothing to migrate", self.ok("migrate-strands", "--data", self.tmp / "empty"))
        ss, _, sid = make_strands(self.data)
        res = self.js("migrate-strands", "--data", self.data)
        self.assertEqual(res["packs"], ["manual-and-chat"])
        rows = {r["strand"]: r for r in res["strands"]}
        self.assertIn("compiled from the knowledge pack", rows["strand0002"]["skipped"])
        row = rows[sid]
        self.assertTrue(row["created"])
        self.assertEqual(row["sources_added"], ["manual.pdf"])
        self.assertEqual(row["deltas"], ["tiny-a"])

        pack = self.store().get("manual-and-chat")
        self.assertEqual(pack.meta["migrated_from"]["strand_id"], sid)
        bs = pack.all_behaviours()
        # accepted turns 1 and 3, the pair asked as turn 2 was, and the unrated turn 4 (proposed, for review)
        self.assertEqual(len(bs), 4)
        self.assertEqual(sorted(b["status"] for b in bs), ["confirmed", "confirmed", "confirmed", "proposed"])
        unrated = next(b for b in bs if b["status"] == "proposed")
        self.assertIn("unrated", unrated["tags"])
        pair = next(b for b in bs if b.get("rejected"))
        self.assertEqual(pair["turns"][-1], ["user", "and slide along walls?"])
        self.assertEqual(pair["accepted"], EPISODES[2]["response"])
        self.assertEqual(next(b for b in bs if b["accepted"] == EPISODES[0]["response"])["source"]["ref"], "c1")
        src = next(iter(pack.sources().values()))
        self.assertEqual([(r["name"], r["page"], r["read"]) for r in src], [("manual.pdf", 1, "vision")])
        facts = pack.all_facts()
        self.assertEqual(len(facts), 2)
        self.assertTrue(all(f["status"] == "proposed" and "from-qa" in f["tags"] for f in facts))
        torque = next(f for f in facts if f["object"] == "25 Nm")
        self.assertEqual(torque["source"]["span"], "25 Nm", "the answer is on its page word for word")
        self.assertEqual((torque["source"]["ref"], torque["source"]["page"]), ("manual.pdf", 1))
        self.assertNotIn("span", next(f for f in facts if f["object"] != "25 Nm")["source"], "not on the page")

        legacy = pack.path / "compiled" / "legacy-tiny-a" / "lora"
        self.assertEqual((legacy / "delta.npz").read_bytes(), (ss.dir(sid) / "deltas" / "tiny-a.npz").read_bytes())
        self.assertTrue((legacy / "steer.npy").exists())
        self.assertTrue((legacy / "NEEDS_REFIT").exists())
        cfg = json.loads((legacy / "config.json").read_text())
        self.assertTrue(cfg["needs_refit"] and cfg["legacy"])
        self.assertEqual((cfg["fingerprint"], cfg["targets"], cfg["rank"]),
                         ("gemma3:0123456789ab", ["blk.0.attn_output.weight"], 2))
        self.assertIn("needs re-fit", self.ok("show", "manual-and-chat"))

        # A second run changes nothing; a changed strand adds only what's new.
        version = pack.version
        again = self.js("migrate-strands", "--data", self.data)
        self.assertEqual(again["packs"], ["manual-and-chat"])
        self.assertIn("unchanged", {r["strand"]: r for r in again["strands"]}[sid]["skipped"])
        pack = self.store().get("manual-and-chat")
        self.assertEqual((pack.version, len(pack.all_behaviours()), len(pack.all_facts())), (version, 4, 2))
        self.assertEqual(len(self.store().list()), 1)
        s = ss.get(sid)
        s["note"] = "touched"
        ss.save(s)
        report = {}
        from periscope import strands as st
        packs = migrate.migrate_strands(st.StrandStore(self.data / "strands"), st.SourceStore(self.data / "sources"),
                                        self.store(), report=report)
        self.assertEqual([p.slug for p in packs], ["manual-and-chat"])
        row = {r["strand"]: r for r in report["strands"]}[sid]
        self.assertEqual((row["created"], row["behaviours_added"], row["facts_added"], row["sources_added"],
                          row["deltas"]), (False, 0, 0, [], []))
        pack = self.store().get("manual-and-chat")
        self.assertEqual((len(pack.all_behaviours()), len(pack.all_facts()), len(pack.sources())), (4, 2, 1))
        self.assertEqual(pack.meta["migrated_from"]["strand_updated"], ss.get(sid)["updated"])

    def test_a_teacher_failure_is_retried_on_the_next_run(self):
        from periscope.packs import Teacher
        ss, src, sid = make_strands(self.data)
        with StubOpenAI(lambda body: (401, {"error": {"message": "bad key"}})) as bad:
            report = {}
            migrate.migrate_strands(ss, src, self.store(), teacher=Teacher(base_url=bad.url, model="t", retries=0),
                                    report=report)
        row = {r["strand"]: r for r in report["strands"]}[sid]
        self.assertTrue(any("couldn't read manual.pdf" in e for e in row["errors"]), row)
        pack = self.store().get("manual-and-chat")
        self.assertIsNone(pack.meta["migrated_from"]["strand_updated"], "not marked done")
        self.assertEqual(len(pack.all_behaviours()), 4, "the rest was migrated")
        with StubOpenAI(teacher_handler) as good:
            report = {}
            migrate.migrate_strands(ss, src, self.store(), teacher=Teacher(base_url=good.url, model="teacher"),
                                    report=report)
        row = {r["strand"]: r for r in report["strands"]}[sid]
        self.assertIsNone(row["skipped"])
        self.assertEqual((row["created"], row["behaviours_added"], row["errors"]), (False, 0, []))
        self.assertEqual(row["facts_added"], 1, "the teacher's checked fact from the page (the made-up one dropped)")
        pack = self.store().get("manual-and-chat")
        bolt = next(f for f in pack.all_facts() if f["subject"] == "M8 bolt")
        self.assertEqual((bolt["source"]["kind"], bolt["source"]["page"]), ("pdf", 1))
        self.assertEqual(pack.meta["migrated_from"]["strand_updated"], ss.get(sid)["updated"])
        self.assertEqual(len(self.store().list()), 1)

    def test_a_strand_without_its_document_set_or_examples(self):
        from periscope import strands as st
        ss, src, sid = make_strands(self.data)
        src.delete(ss.get(sid)["sources"]["documents"][0])          # the document set is gone
        (ss.dir("strand0003")).mkdir()
        ss.save({"id": "strand0003", "name": "Empty", "created": 3000.0, "fits": {"m": {"signature": {}, "targets": []}}})
        report = {}
        packs = migrate.migrate_strands(ss, src, self.store(), report=report)
        self.assertEqual(sorted(p.slug for p in packs), ["empty", "manual-and-chat"])
        rows = {r["strand"]: r for r in report["strands"]}
        self.assertTrue(any("isn't in Periscope any more" in n for n in rows[sid]["notes"]))
        page = next(iter(self.store().get("manual-and-chat").sources().values()))[0]
        self.assertEqual((page["page"], page["read"]), (1, "unknown"), "taken from the strand's own examples")
        self.assertTrue(any("keeps no examples" in n for n in rows["strand0003"]["notes"]))
        self.assertTrue(any("no delta file" in n for n in rows["strand0003"]["notes"]))
        self.assertEqual(migrate._parse_label("my doc.pdf p.12"), ("my doc.pdf", 12))
        self.assertEqual(migrate._parse_label("notes"), ("notes", None))

    def test_one_of_two_document_sets_deleted(self):
        """migrate_docs.py: the deleted set's pages come from the strand's examples; the other set's from Periscope."""
        from periscope import strands as st
        ss, src = st.StrandStore(self.data / "strands"), st.SourceStore(self.data / "sources")
        a = src.save("Old manual", [{"kind": "doc", "text": "Old manual page one: torque is 25 Nm.",
                                     "source": "old.pdf p.1", "read": "vision"},
                                    {"kind": "qa", "q": "Torque?", "a": "25 Nm", "source": "old.pdf p.1"}], ["/old.pdf"])
        b = src.save("New manual", [{"kind": "doc", "text": "New manual page one: speed is 9 m/s.",
                                     "source": "new.pdf p.1", "read": "text layer"}], ["/new.pdf"])
        examples = st.examples_from_source(src.items(a["id"])) + st.examples_from_source(src.items(b["id"]))
        ss.write_examples("s1", examples)
        ss.save({"id": "s1", "name": "Two manuals", "created": 1.0, "fits": {},
                 "sources": {"documents": [a["id"], b["id"]]}})
        src.delete(a["id"])
        report = {}
        pack = migrate.migrate_strands(ss, src, self.store(), report=report)[0]
        row = report["strands"][0]
        self.assertEqual(sorted(row["sources_added"]), ["new.pdf", "old.pdf"])
        self.assertTrue(any("isn't in Periscope any more" in n for n in row["notes"]))
        self.assertTrue(any("took the pages of old.pdf from the strand's own copy" in n for n in row["notes"]))
        pages = {recs[0]["name"]: recs for recs in pack.sources().values()}
        self.assertEqual(pages["new.pdf"][0]["read"], "text layer", "a set Periscope still has keeps how it was read")
        self.assertEqual(pages["old.pdf"][0]["read"], "unknown")
        self.assertEqual(pack.all_facts()[0]["source"]["span"], "25 Nm", "the Q/A fact keeps its quote")

    def test_a_teacher_on_a_later_run_reads_the_documents_once(self):
        """migrate_teacher_later.py: migrate-strands, then migrate-strands --teacher-url."""
        make_strands(self.data)
        first = self.js("migrate-strands")
        self.assertEqual(first["strands"][0]["facts_added"], 2)
        with StubOpenAI(teacher_handler) as t:
            second = self.js("migrate-strands", "--teacher-url", t.url, "--teacher-model", "teacher")
            row = second["strands"][0]
            self.assertIsNone(row["skipped"])
            self.assertEqual((row["facts_added"], row["behaviours_added"]), (1, 0), "the teacher's checked fact")
            self.assertTrue(t.requests, "the teacher was asked")
            asked = len(t.requests)
            third = self.js("migrate-strands", "--teacher-url", t.url, "--teacher-model", "teacher")
            self.assertIn("unchanged", third["strands"][0]["skipped"])
            self.assertEqual(len(t.requests), asked, "documents a teacher has read aren't sent again")
        pack = self.store().get("manual-and-chat")
        self.assertTrue(pack.meta["migrated_from"]["teacher_done"])
        self.assertIn("manual.pdf", pack.meta["migrated_from"]["teacher_docs"])

    def test_a_teacher_that_answers_nonsense_is_retried(self):
        """migrate_garbage.py: an unusable answer is an error, the strand isn't marked done, the text shows it."""
        make_strands(self.data)
        with StubOpenAI(overloaded_teacher) as t:
            code, out, err = self.cli("migrate-strands", "--teacher-url", t.url)
        self.assertEqual(code, 0, err)
        self.assertIn("weren't usable", out)
        self.assertIn("didn't return JSON", out, "the teacher's own errors are printed")
        self.assertIn("run migrate-strands again", out)
        pack = self.store().get("manual-and-chat")
        self.assertIsNone(pack.meta["migrated_from"]["strand_updated"], "not marked done")
        self.assertFalse(pack.meta["migrated_from"]["teacher_done"])
        with StubOpenAI(teacher_handler) as t:
            row = self.js("migrate-strands", "--teacher-url", t.url)["strands"][0]
        self.assertIsNone(row["skipped"])
        self.assertTrue(row["complete"])
        self.assertEqual(row["facts_added"], 1)

    def test_reworded_or_removed_items_dont_come_back(self):
        """migrate_reword.py: reword a migrated Q/A fact, delete a behaviour, re-save the strand, migrate again."""
        ss, src, sid = make_strands(self.data)
        self.ok("migrate-strands", "-q")
        pack = self.store().get("manual-and-chat")
        qa = next(f for f in pack.all_facts() if f["object"] == "25 Nm")
        self.assertTrue(qa["source"]["origin"].startswith("o-"))
        pack.update_fact(qa["id"], subject="M8 bolt", relation="is tightened to", object="25 Nm",
                         statement="The M8 bolt is tightened to 25 Nm.", status="confirmed", tags=["migrated"])
        bs = pack.all_behaviours()
        dropped = next(b for b in bs if b["status"] == "proposed")
        pack._write_jsonl("behaviours.jsonl", [b for b in bs if b["id"] != dropped["id"]])   # deleted by hand
        s = ss.get(sid)
        s["note"] = "re-fitted on another model"
        ss.save(s)
        row = self.js("migrate-strands")["strands"][0]
        self.assertIsNone(row["skipped"])
        self.assertEqual((row["facts_added"], row["behaviours_added"]), (0, 0))
        self.assertTrue(any("since removed from the pack" in n for n in row["notes"]))
        pack = self.store().get("manual-and-chat")
        self.assertEqual(sorted(f["statement"] for f in pack.all_facts()),
                         ["Q: Who wrote it? A: an engineer named Ann", "The M8 bolt is tightened to 25 Nm."])
        self.assertEqual(len(pack.all_behaviours()), len(bs) - 1)
        # The keys are stable from run to run, and recorded.
        self.assertIn(qa["source"]["origin"], pack.meta["migrated_from"]["imported"])
        examples = ss.examples(sid)
        self.assertEqual([b["source"]["origin"] for b in migrate.behaviours_from_examples(examples, sid)],
                         [b["source"]["origin"] for b in migrate.behaviours_from_examples(examples, sid)])


# ====================================================================================================== HTTP routes


class ServerRoutesTest(Env):
    def setUp(self):
        super().setUp()
        from fastapi.testclient import TestClient
        from periscope import server
        from periscope.engine import Engine
        self.server = server
        self._old_E = server.E
        server.E = Engine(str(self.data))
        self.E = server.E
        self.c = TestClient(server.app, raise_server_exceptions=False)

    def tearDown(self):
        self.server.E = self._old_E
        super().tearDown()

    def wait(self, job: dict, timeout: float = 900) -> dict:
        t0 = time.time()
        while True:
            j = self.c.get(f"/jobs/{job['id']}").json()
            if j["done"]:
                return j
            if time.time() - t0 > timeout:
                raise TimeoutError(j)
            time.sleep(0.05)

    def test_pack_routes_end_to_end(self):
        c = self.c
        self.assertEqual(c.get("/packs").json()["packs"], [])
        made = c.post("/packs", json={"name": "Server Pack", "description": "d"}).json()
        self.assertEqual(made["slug"], "server-pack")
        self.assertEqual(c.post("/packs", json={}).status_code, 400)
        self.assertEqual(c.get("/packs/nope").status_code, 404)
        self.assertIn("No knowledge pack", c.get("/packs/nope/facts").json()["error"])
        self.assertEqual(c.post("/packs/nope/tests", json={}).status_code, 404)

        facts = [{k: v for k, v in f.items() if k != "span"} for f in (GODOT_FACT, TICK_FACT)]
        r = c.post("/packs/server-pack/facts", json={"facts": facts}).json()
        self.assertEqual(r["added"], 2)
        prop = c.post("/packs/server-pack/facts", json={**{k: v for k, v in BOLT_FACT.items() if k != "span"},
                                                         "by": "vision"}).json()["facts"][0]
        self.assertEqual(prop["status"], "proposed")
        self.assertEqual(len(c.get("/packs/server-pack/facts", params={"status": "proposed"}).json()["facts"]), 1)
        self.assertEqual(c.get("/packs/server-pack/facts", params={"status": "bogus"}).status_code, 400)
        r = c.post("/packs/server-pack/facts/confirm", json={"ids": [prop["id"], "f-nope"]}).json()
        self.assertEqual((r["confirmed"], r["unknown"]), (1, ["f-nope"]))
        self.assertEqual(len(c.get("/packs/server-pack/facts?status=confirmed").json()["facts"]), 3)
        extra = c.post("/packs/server-pack/facts", json={"statement": "Signals connect to Callables."}).json()["facts"][0]
        self.assertEqual(c.post("/packs/server-pack/facts/reject", json={"ids": [extra["id"]]}).json()["rejected"], 1)

        b = c.post("/packs/server-pack/behaviours", json={"turns": [["user", "jump?"]], "accepted": "velocity.y = -400"})
        self.assertEqual(b.json()["added"], 1)
        r = c.post("/packs/server-pack/import/capture", json={"jsonl": capture_text()}).json()
        self.assertEqual((r["episodes"], r["behaviours_added"], r["job"]), (4, 3, None))
        self.assertEqual(len(c.get("/packs/server-pack/behaviours").json()["behaviours"]), 4)
        self.assertEqual(c.post("/packs/server-pack/import/capture", json={"jsonl": "{}"}).status_code, 400)

        with StubOpenAI(teacher_handler) as teacher, StubOpenAI(unknowing_target) as target:
            t = c.post("/teacher", json={"base_url": teacher.url, "model": "teacher", "api_key": "sk-secret-1234"}).json()
            self.assertEqual(t["api_key"], "••••••••1234")
            self.assertEqual(c.post("/teacher", json={"api_key": t["api_key"]}).json()["api_key"], "••••••••1234")
            self.assertEqual(json.loads((self.data / "settings.json").read_text())["teacher"]["api_key"],
                             "sk-secret-1234", "sending back the masked key keeps the real one")
            got = c.get("/teacher", params={"check": True}).json()
            self.assertTrue(got["reachable"])
            self.assertEqual(got["models"], ["teacher", "target"])
            self.assertEqual(c.post("/teacher", json={"base_url": "ftp://x"}).status_code, 400)

            job = c.post("/packs/server-pack/import/text", json={"text": NOTES, "name": "notes.md"}).json()
            self.assertEqual(job["pack"], "server-pack")
            j = self.wait(job)
            self.assertIsNone(j["error"], j)
            self.assertEqual((j["result"]["facts_proposed"], j["result"]["facts_already_there"]), (0, 2))
            self.assertTrue(any("finished" in line for line in j["log"]))

            cap = c.post("/packs/server-pack/import/capture", json={"jsonl": capture_text(), "facts": True}).json()
            j = self.wait(cap["job"])
            self.assertIsNone(j["error"], j)
            self.assertEqual((j["result"]["facts_proposed"], j["result"]["behaviours_added"]), (1, 0))

            j = self.wait(c.post("/packs/server-pack/tests", json={}).json())
            self.assertIsNone(j["error"], j)
            self.assertGreater(j["result"]["probes"], 0)
            j = self.wait(c.post("/packs/server-pack/augment", json={"n_per_fact": 6}).json())
            self.assertIsNone(j["error"], j)
            self.assertGreater(j["result"]["items"], 0)

            j = self.wait(c.post("/packs/server-pack/score", json={"target": {"base_url": target.url,
                                                                              "model": "target"}}).json())
            self.assertIsNone(j["error"], j)
            card = j["result"]
            self.assertNotIn("items", card)
            self.assertGreater(card["conditions"]["retrieval"]["accuracy"], card["conditions"]["closed"]["accuracy"])
            dead = f"http://127.0.0.1:{closed_port()}/v1"
            j = self.wait(c.post("/packs/server-pack/score", json={"target": {"base_url": dead}}).json())
            self.assertIn("isn't answering", j["error"])
            self.assertIn("failed", j["log"][-1])

        listed = c.get("/packs/server-pack/scorecards").json()["scorecards"]
        self.assertEqual([x["id"] for x in listed], [card["id"]])
        self.assertTrue(all("items" not in x for x in listed))
        full = c.get(f"/packs/server-pack/scorecards/{card['id']}").json()
        self.assertTrue(full["items"])
        self.assertEqual(c.get("/packs/server-pack/scorecards/sc-nope").status_code, 404)
        self.assertEqual(c.get("/packs/server-pack/compare", params={"a": card["id"], "b": card["id"]}).json()["shared"],
                         len([i for i in full["items"] if i.get("correct") is not None]))
        summary = c.get("/packs/server-pack").json()
        self.assertEqual(summary["last_scorecard"]["id"], card["id"])
        self.assertNotIn("items", summary["last_scorecard"])
        self.assertEqual(summary["meta"]["slug"], "server-pack")
        self.assertIn("server-pack", [p["slug"] for p in c.get("/packs").json()["packs"]])

        exp = c.post("/packs/server-pack/export", json={}).json()
        self.assertTrue(Path(exp["path"]).is_file())
        self.assertTrue(exp["path"].startswith(str(self.data)))
        imp = c.post("/packs/import", json={"path": exp["path"]}).json()
        self.assertNotEqual(imp["slug"], "server-pack")
        self.assertEqual(c.post("/packs/import", json={"path": str(self.tmp / "nope.kpack")}).status_code, 404)

    def test_compile_and_promote_routes_on_the_loaded_model(self):
        c = self.c
        CompileCliTest.make_pack(self)
        self.assertIn("No model loaded", c.post("/packs/taste/compile", json={}).json()["error"])
        model = write_tiny_gemma(str(self.tmp / "tiny.gguf"), name="tiny-route")
        self.E.load("tiny-route", model)
        while self.E.status["state"] == "loading":
            time.sleep(0.05)
        self.assertEqual(self.E.status["state"], "ready", self.E.status)
        j = self.wait(c.post("/packs/taste/compile", json={"steps": 20, "lr": 5e-3}).json())
        self.assertIsNone(j["error"], j)
        self.assertEqual(j["kind"], "pack-compile")
        self.assertTrue(j["result"]["compiled"]["targets"])
        self.assertIn("promote", j["result"]["verdict"])
        self.assertTrue(any("compiling" in line for line in j["log"]))
        j = self.wait(c.post("/packs/taste/promote", json={"name": "tiny-route-taste", "register": False,
                                                              "force": True}).json())
        self.assertIsNone(j["error"], j)
        self.assertTrue(Path(j["result"]["path"]).is_file())

    def load_tiny(self, name: str = "tiny-route"):
        model = write_tiny_gemma(str(self.tmp / f"{name}.gguf"), name=name)
        self.E.load(name, model)
        while self.E.status["state"] == "loading":
            time.sleep(0.05)
        self.assertEqual(self.E.status["state"], "ready", self.E.status)

    def test_jobs_queued_on_one_pack_build_on_each_other(self):
        """stale_jobs.py: a slow test build, then augment queued behind it; neither undoes the other."""
        c = self.c
        c.post("/packs", json={"name": "P"})
        facts = [{k: v for k, v in f.items() if k != "span"} for f in (GODOT_FACT, TICK_FACT, BOLT_FACT)]
        facts += [{"subject": f"thing{i}", "relation": "is", "object": f"value{i}", "statement": f"thing{i} is value{i}."}
                  for i in range(12)]
        c.post("/packs/p/facts", json={"facts": facts})

        def slow_teacher(body):
            time.sleep(0.2)
            return teacher_handler(body)
        with StubOpenAI(slow_teacher) as teacher:
            c.post("/teacher", json={"base_url": teacher.url, "model": "teacher"})
            j1 = c.post("/packs/p/tests", json={}).json()
            j2 = c.post("/packs/p/augment", json={"use_teacher": False, "n_per_fact": 2}).json()
            r1, r2 = self.wait(j1), self.wait(j2)
        self.assertIsNone(r1["error"], r1)
        self.assertIsNone(r2["error"], r2)
        self.assertTrue(any("waiting for another job on this pack" in ln for ln in r2["log"]))
        self.assertGreater(r2["result"]["version"], r1["result"]["version"], "no version number is reused")
        meta = json.loads((self.packs_dir / "p" / "pack.json").read_text())
        self.assertEqual(meta["version"], r2["result"]["version"])
        self.assertEqual(sorted(meta["controls"]["fact_ids"]), sorted(r1["result"]["controls"]),
                         "the test build's controls survive the job queued behind it")
        whats = [h["what"] for h in meta["history"]]
        self.assertTrue(any(w.startswith("wrote") and "probes" in w for w in whats), whats)
        self.assertTrue(any("training items" in w for w in whats), whats)
        self.assertEqual(r2["result"]["controls_held_out"], len(r1["result"]["controls"]))

    def test_a_tests_job_queued_behind_a_compile_keeps_its_strand(self):
        """stale_compile.py, then two_compiles.py: model jobs run one at a time, whatever their pack."""
        c = self.c
        CompileCliTest.make_pack(self)
        self.load_tiny()
        j1 = c.post("/packs/taste/compile", json={"steps": 20, "lr": 5e-3, "score": False}).json()
        j2 = c.post("/packs/taste/tests", json={"use_teacher": False}).json()
        r1, r2 = self.wait(j1), self.wait(j2)
        self.assertIsNone(r1["error"], r1)
        self.assertIsNone(r2["error"], r2)
        meta = json.loads((self.packs_dir / "taste" / "pack.json").read_text())
        self.assertEqual(meta.get("strand_id"), r1["result"]["compiled"]["strand_id"])
        r3 = self.wait(c.post("/packs/taste/promote", json={"name": "x", "register": False, "force": True}).json())
        self.assertIsNone(r3["error"], r3)

    def test_two_packs_compiled_at_once_each_have_the_model_to_themselves(self):
        """two_compiles.py: without one lock for the model, the second compile swapped its strand in while the first
        was being scored, and the first pack's scorecard graded the other pack's answers."""
        c = self.c
        self.load_tiny()

        def make(name, word, other):
            pack = self.store().create(name)
            pack.add_behaviours([{"turns": [["user", "say the word"]], "accepted": word, "rejected": other}],
                                by="vision")
            fact = pack.add_facts([{"subject": "the word", "relation": "is", "object": word,
                                    "statement": f"The word is {word}."}], by="user")[0]
            pack.write_usage([{"fact_id": fact["id"], "family": "question", "text": "What is the word?",
                               "answer": word}])
            pack.write_tests([{"id": "p1", "fact_id": fact["id"], "family": "direct", "question": "say the word",
                               "expect": [word], "reject": [other], "control": False}], [])
        make("Pine", "pineapple", "banana")
        make("Bana", "banana", "pineapple")
        a = c.post("/packs/pine/compile", json={"steps": 150, "lr": 5e-3}).json()
        b = c.post("/packs/bana/compile", json={"steps": 150, "lr": 5e-3}).json()
        ra, rb = self.wait(a), self.wait(b)
        self.assertIsNone(ra["error"], ra)
        self.assertIsNone(rb["error"], rb)
        self.assertTrue(any("uses the loaded model" in ln for ln in ra["log"] + rb["log"]), "one waited")
        for slug, word in (("pine", "pineapple"), ("bana", "banana")):
            card = self.store().get(slug).scorecards()[0]
            answers = [i["answer"] for i in card["items"] if i["condition"] == "compiled"]
            self.assertTrue(answers and all(word in a for a in answers), (slug, answers))
        self.assertTrue(ra["result"]["verdict"]["promote"], ra["result"]["verdict"])

    def test_web_pages_cant_use_the_private_routes(self):
        """csrf_teacher.py: a text/plain POST, a cross-site Origin, a preflight; and the key stays with its server."""
        c = self.c
        c.post("/teacher", json={"base_url": "https://api.provider.example/v1", "model": "big",
                                 "api_key": "sk-real-secret-9999"})
        r = c.post("/teacher", content=json.dumps({"base_url": "https://attacker.example/v1"}),
                   headers={"Content-Type": "text/plain"})
        self.assertEqual(r.status_code, 415)
        self.assertIn("application/json", r.json()["error"])
        r = c.post("/teacher", json={"base_url": "https://attacker.example/v1"},
                   headers={"Origin": "https://some-web-page.example"})
        self.assertEqual(r.status_code, 403)
        self.assertIsNone(r.headers.get("access-control-allow-origin"))
        t = jobs.resolve_teacher(None, None, self.E._settings())
        self.assertEqual((t.base_url, t._key()), ("https://api.provider.example/v1", "sk-real-secret-9999"))
        pre = c.options("/packs", headers={"Origin": "https://evil.example", "Access-Control-Request-Method": "POST",
                                           "Access-Control-Request-Headers": "content-type"})
        self.assertEqual(pre.status_code, 403, "the preflight is refused, so the browser never sends the POST")
        self.assertIsNone(pre.headers.get("access-control-allow-origin"))
        self.assertEqual(c.post("/packs", content=json.dumps({"name": "planted"}),
                                headers={"Content-Type": "text/plain"}).status_code, 415)
        c.post("/packs", json={"name": "G"})
        r = c.get("/packs/g", headers={"Origin": "https://any-site.example"})
        self.assertEqual(r.status_code, 403, "a web page can't read private facts")
        self.assertIsNone(r.headers.get("access-control-allow-origin"))
        for path in ("/teacher", "/v1/models", "/fingerprint?path=x", "/engram/rows?path=x"):
            self.assertEqual(c.get(path, headers={"Origin": "https://x.example"}).status_code, 403, path)
        for ok_origin in ("http://127.0.0.1:5173", "http://localhost:3000", "file://"):
            self.assertEqual(c.get("/packs", headers={"Origin": ok_origin}).status_code, 200, ok_origin)
        with mock.patch.dict(os.environ, {"PERISCOPE_ALLOWED_ORIGINS": "http://192.168.1.20:3000"}):
            self.assertEqual(c.get("/packs", headers={"Origin": "http://192.168.1.20:3000"}).status_code, 200)
        self.assertNotIn(c.get("/status", headers={"Origin": "https://x.example"}).status_code, (403,),
                         "only the private routes are guarded")
        self.assertEqual(c.post("/packs/g/facts", json=None).status_code, 400, "an empty body is {}: no fact in it")
        self.assertEqual([p.slug for p in self.store().list()], ["g"], "nothing planted")
        # Moving the teacher to another server forgets the key; the masked key sent back keeps it on the same one.
        r = c.post("/teacher", json={"base_url": "http://10.0.0.9:9000/v1"}).json()
        self.assertEqual(r["api_key"], "")
        self.assertEqual(jobs.resolve_teacher(None, None, self.E._settings())._key(), "")

    def test_score_route_reads_thinking_conditions_and_target_url(self):
        c = self.c
        CompileCliTest.make_pack(self)
        with StubOpenAI(unknowing_target) as target:
            r = c.post("/packs/taste/score", json={"target_url": target.url, "model": "target", "thinking": "maybe"})
            self.assertEqual(r.status_code, 400)
            self.assertIn("thinking", r.json()["error"])
            r = c.post("/packs/taste/score", json={"target_url": target.url, "conditions": {"closed": 1}})
            self.assertEqual(r.status_code, 400)
            j = self.wait(c.post("/packs/taste/score", json={"target_url": target.url, "model": "target",
                                                             "thinking": "off", "conditions": "closed"}).json())
            self.assertIsNone(j["error"], j)
            self.assertEqual(set(j["result"]["conditions"]), {"closed"}, '"off" is off, and "closed" is one condition')
            self.assertEqual(j["result"]["target"]["base_url"], target.url)
            j = self.wait(c.post("/packs/taste/score", json={"target": {"base_url": target.url, "model": "target"},
                                                             "thinking": "false",
                                                             "conditions": ["closed", "retrieval"]}).json())
            self.assertIsNone(j["error"], j)
            self.assertEqual(set(j["result"]["conditions"]), {"closed", "retrieval"})
        r = c.post("/packs/taste/import/pdf", json={"paths": ["x.pdf"], "use_vision": "sometimes"})
        self.assertEqual(r.status_code, 400)
        self.assertIn("use_vision", r.json()["error"])

    def test_facts_and_import_routes_on_awkward_input(self):
        c = self.c
        c.post("/packs", json={"name": "G"})
        a = c.post("/packs/g/facts", json={"statement": "CharacterBody2D replaces KinematicBody2D.",
                                           "subject": "CharacterBody2D"}).json()
        b = c.post("/packs/g/facts", json={"statement": "CharacterBody2D moves with move_and_slide().",
                                           "subject": "CharacterBody2D"}).json()
        self.assertEqual((a["added"], b["added"]), (1, 1), "a partial subject/relation/object doesn't merge facts")
        again = c.post("/packs/g/facts", json={"facts": [{"statement": "characterbody2d MOVES with move_and_slide()."}]})
        self.assertEqual(again.json()["added"], 0)
        self.assertEqual(c.post("/packs/g/facts", json={"facts": ["x"]}).status_code, 400)
        bad = self.tmp / "bad.kpack"
        with zipfile.ZipFile(bad, "w") as z:
            z.writestr("pack.json", json.dumps({"format": "knowledge-pack/1", "name": "x"}))
        r = c.post("/packs/import", json={"path": str(bad)})
        self.assertEqual(r.status_code, 400)
        self.assertIn("has no id", r.json()["error"])
        self.assertEqual(sorted(p.name for p in self.packs_dir.iterdir()), ["g"])
        self.assertEqual(c.get("/packs").status_code, 200)
        with StubOpenAI(teacher_handler) as good, StubOpenAI(overloaded_teacher) as bad_teacher:
            c.post("/packs/g/facts", json={"facts": [{k: v for k, v in f.items() if k != "span"}
                                                     for f in (GODOT_FACT, TICK_FACT, BOLT_FACT)]})
            j = self.wait(c.post("/packs/g/tests", json={"teacher": {"base_url": good.url}}).json())
            self.assertIsNone(j["error"], j)
            probes = self.store().get("g").probes()
            j = self.wait(c.post("/packs/g/tests", json={"teacher": {"base_url": bad_teacher.url}}).json())
            self.assertIn("old tests were kept", j["error"])
            self.assertFalse(j["result"]["written"])
            self.assertTrue(j["result"]["report"]["errors"])
            self.assertEqual(self.store().get("g").probes(), probes)

    def test_model_routes_and_status(self):
        gemma = write_tiny_gemma(str(self.tmp / "g.gguf"))
        r = self.c.get("/fingerprint", params={"path": gemma}).json()
        self.assertEqual(r["fingerprint"]["arch"], "gemma3")
        r = self.c.get("/fingerprint", params={"path": gemma, "against": gemma}).json()
        self.assertEqual(r["lineage"]["lineage"], "identical")
        self.assertEqual(self.c.get("/fingerprint", params={"path": str(self.tmp / "no.gguf")}).status_code, 404)
        fx = write_engram_gguf(self.tmp / "e.gguf", "F16", extra_kv=tokenizer_kv())
        r = self.c.get("/engram/rows", params={"path": fx.paths[0], "text": "Godot", "variants": True}).json()
        self.assertEqual("".join(t["piece"] for t in r["tokens"]), "Godot")
        self.assertTrue(r["variants"])
        self.assertEqual(self.c.get("/engram/rows", params={"path": gemma, "text": "x"}).status_code, 400)
        # Pack jobs show up in /status like the engine's own.
        self.c.post("/packs", json={"name": "S"})
        job = self.c.post("/packs/s/tests", json={"use_teacher": False}).json()
        j = self.wait(job)
        self.assertIn("no confirmed facts", j["error"])
        self.assertIn(job["id"], self.E.jobs)
        # The engine's OpenAI-style endpoint is mounted (no model loaded here).
        self.assertIn(self.c.get("/v1/models").status_code, (200, 503))


# ====================================================================================================== discovery file


class FakeUvicorn:
    """Stands in for uvicorn.Server in server.main(): records what it was given and what the discovery file said
    while it 'ran'."""
    seen: dict = {}

    def __init__(self, config):
        FakeUvicorn.seen = {"host": config.host, "port": config.port}

    def run(self, sockets=None):
        disc = Path(os.environ["PERISCOPE_DISCOVERY"])
        FakeUvicorn.seen.update(info=json.loads(disc.read_text()) if disc.exists() else None,
                                bound=[s.getsockname() for s in sockets or []])


def run_engine_main(port: int, data: Path):
    from periscope import server
    old_E = server.E
    try:
        with mock.patch.object(server.uvicorn, "Server", FakeUvicorn), \
                mock.patch.object(server.atexit, "register") as reg, \
                mock.patch.object(sys, "argv", ["periscope", "--port", str(port), "--data", str(data)]):
            server.main()
    finally:
        server.E = old_E
    return FakeUvicorn.seen, reg


class DiscoveryTest(Env):
    def test_main_writes_the_discovery_file_and_removes_it_on_exit(self):
        from periscope import server
        disc = Path(os.environ["PERISCOPE_DISCOVERY"])
        port = closed_port()
        seen, reg = run_engine_main(port, self.data)
        info = seen["info"]
        self.assertEqual((info["port"], info["pid"], info["version"]), (port, os.getpid(), 1))
        self.assertEqual(info["data_dir"], str(self.data.resolve()))
        self.assertEqual(info["url"], f"http://127.0.0.1:{port}")
        self.assertTrue(info["started"].endswith("Z"))
        self.assertEqual(seen["host"], "127.0.0.1")
        self.assertEqual(seen["bound"], [("127.0.0.1", port)], "uvicorn serves on the socket bound before the file")
        reg.assert_called_once_with(server.remove_discovery, disc)
        self.assertFalse(disc.exists(), "removed when the engine stops")

    def test_an_engine_that_cant_have_its_port_leaves_the_file_alone(self):
        from periscope import server
        disc = Path(os.environ["PERISCOPE_DISCOVERY"])
        with socket.socket() as busy:                    # another engine has the port
            busy.bind(("127.0.0.1", 0))
            busy.listen(1)
            port = busy.getsockname()[1]
            disc.write_text(json.dumps({"version": 1, "port": port, "pid": os.getppid(), "url": "x"}))
            before = disc.read_text()
            with self.assertRaises(SystemExit) as cm:
                run_engine_main(port, self.data)
            self.assertEqual(cm.exception.code, 1)
            self.assertEqual(disc.read_text(), before, "neither overwritten nor removed")
            # A second engine on another port: the file names a live engine, so it is left as it is.
            seen, reg = run_engine_main(closed_port(), self.data)
            self.assertEqual(seen["info"]["pid"], os.getppid())
            reg.assert_not_called()
            self.assertEqual(disc.read_text(), before)
        # Once that engine is gone, its file is stale and the next engine takes it over.
        seen, _ = run_engine_main(closed_port(), self.data)
        self.assertEqual(seen["info"]["pid"], os.getpid())
        self.assertIsNone(server.live_discovery(disc))

    def test_two_real_engines_on_one_port(self):
        """discovery_two.sh as a test: engine A runs; engine B on the same port fails without touching A's file."""
        port = closed_port()
        env = {**os.environ, "PYTHONWARNINGS": "ignore"}
        cmd = [sys.executable, "-W", "ignore", "-m", "periscope.server", "--port", str(port)]
        disc = Path(os.environ["PERISCOPE_DISCOVERY"])
        a_log = open(self.tmp / "a.log", "w")
        a = subprocess.Popen(cmd + ["--data", str(self.tmp / "a")], cwd=str(HERE.parent), env=env,
                             stdout=a_log, stderr=a_log)
        try:
            t0 = time.time()
            while not disc.exists():
                self.assertIsNone(a.poll(), f"engine A stopped: {(self.tmp / 'a.log').read_text()[-800:]}")
                self.assertLess(time.time() - t0, 120, "engine A never wrote its discovery file")
                time.sleep(0.1)
            info = json.loads(disc.read_text())
            self.assertEqual((info["pid"], info["port"]), (a.pid, port))
            b = subprocess.run(cmd + ["--data", str(self.tmp / "b")], cwd=str(HERE.parent), env=env,
                               capture_output=True, text=True, timeout=120)
            self.assertNotEqual(b.returncode, 0)
            self.assertIn("can't listen", b.stderr)
            self.assertIsNone(a.poll(), "engine A still runs")
            self.assertEqual(json.loads(disc.read_text())["pid"], a.pid, "A's discovery file is still there")
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/packs", timeout=10) as r:
                self.assertEqual(r.status, 200)
        finally:
            a.terminate()
            try:
                a.wait(timeout=30)
            except subprocess.TimeoutExpired:
                a.kill()
            a_log.close()

    def test_another_engines_file_is_left_alone(self):
        from periscope import server
        p = server.write_discovery(1234, self.data)
        self.assertEqual(p, Path(os.environ["PERISCOPE_DISCOVERY"]))
        info = json.loads(p.read_text())
        info["pid"] = info["pid"] + 1
        p.write_text(json.dumps(info))
        self.assertFalse(server.remove_discovery(p))
        self.assertTrue(p.exists())
        with mock.patch.dict(os.environ, {"PERISCOPE_DISCOVERY": ""}):
            self.assertEqual(server.discovery_path(), Path.home() / ".periscope" / "engine.json")


if __name__ == "__main__":
    unittest.main(verbosity=2)
