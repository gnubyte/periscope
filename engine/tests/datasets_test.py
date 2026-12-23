"""A person's own data: files of every kind read as they come, damaged ones too, looked at, saved, changed and taught.

    cd engine && .venv/bin/python -m unittest tests/datasets_test.py -v
"""
from __future__ import annotations

import gzip
import io
import json
import os
import random
import sys
import tempfile
import threading
import time
import unittest
import zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlsplit

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))

import torch  # noqa: E402

from periscope import datasets as D  # noqa: E402
from periscope import strand_jobs as SJ  # noqa: E402
from periscope import strands as st  # noqa: E402
from periscope.engine import Engine  # noqa: E402
from strands_test import load, tiny_pdf, wait  # noqa: E402
from tiny_model import write_tiny_gemma  # noqa: E402

HUND = [{"instruction": "Translate to German", "input": w, "output": g} for w, g in (("dog", "Hund"), ("cat", "Katze"), ("tree", "Baum"))]
SAW = [("Wie viel Öl braucht die Säge?", "Etwa 0,3 Liter; prüfe den Stand vor jedem Einsatz."),
       ("Darf ich nasses Holz sägen?", "Ja, aber langsam – und mit schärferer Kette."),
       ("Was kostet die Prüfung?", "49,90 €, für Mitglieder 39 €.")]


def jsonl(rows) -> str:
    return "".join(json.dumps(r) + "\n" for r in rows)


def xlsx(rows, name="Data") -> bytes:
    """An Excel file as Excel writes it: texts in a table of their own, numbers as they are."""
    texts: list[str] = []
    body = ""
    for r, row in enumerate(rows, 1):
        cells = ""
        for c, v in enumerate(row):
            at = f"{chr(65 + c)}{r}"
            if v is None:
                continue                                  # (an empty cell isn't written at all)
            if isinstance(v, str):
                texts.append(v)
                cells += f'<c r="{at}" t="s"><v>{len(texts) - 1}</v></c>'
            else:
                cells += f'<c r="{at}"><v>{v}</v></c>'
        body += f'<row r="{r}">{cells}</row>'
    esc = lambda t: t.replace("&", "&amp;").replace("<", "&lt;")  # noqa: E731
    main = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
    rel = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("xl/workbook.xml", f'<workbook xmlns="{main}" xmlns:r="{rel}"><sheets><sheet name="{name}" sheetId="1" r:id="rId1"/></sheets></workbook>')
        z.writestr("xl/_rels/workbook.xml.rels", '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                   f'<Relationship Id="rId1" Type="{rel}/worksheet" Target="worksheets/sheet1.xml"/></Relationships>')
        z.writestr("xl/sharedStrings.xml", f'<sst xmlns="{main}">' + "".join(f'<si><t xml:space="preserve">{esc(t)}</t></si>' for t in texts) + "</sst>")
        z.writestr("xl/worksheets/sheet1.xml", f'<worksheet xmlns="{main}"><sheetData>{body}</sheetData></worksheet>')
    return b.getvalue()


def docx(*parts) -> bytes:
    """A Word file: ("h", text), ("p", text), ("li", text), ("table", rows)."""
    w = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
    para = lambda t, pr="": f"<w:p><w:pPr>{pr}</w:pPr><w:r><w:t xml:space=\"preserve\">{t}</w:t></w:r></w:p>"  # noqa: E731
    body = ""
    for kind, what in parts:
        if kind == "table":
            body += "<w:tbl>" + "".join("<w:tr>" + "".join(f"<w:tc>{para(c)}</w:tc>" for c in row) + "</w:tr>" for row in what) + "</w:tbl>"
        else:
            body += para(what, {"h": '<w:pStyle w:val="berschrift1"/>', "li": '<w:numPr><w:ilvl w:val="0"/><w:numId w:val="1"/></w:numPr>', "p": ""}[kind])
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        z.writestr("word/document.xml", f'<w:document xmlns:w="{w}"><w:body>{body}</w:body></w:document>')
        z.writestr("word/styles.xml", f'<w:styles xmlns:w="{w}"><w:style w:type="paragraph" w:styleId="berschrift1"><w:name w:val="heading 1"/></w:style></w:styles>')
        z.writestr("word/numbering.xml", f'<w:numbering xmlns:w="{w}"><w:abstractNum w:abstractNumId="0"><w:lvl w:ilvl="0"><w:numFmt w:val="bullet"/></w:lvl>'
                   '</w:abstractNum><w:num w:numId="1"><w:abstractNumId w:val="0"/></w:num></w:numbering>')
    return b.getvalue()


class Reading(unittest.TestCase):
    """datasets.read on files, without a model."""

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="periscope-data-"))

    def file(self, name, data):
        p = self.tmp / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_bytes(data.encode() if isinstance(data, str) else data)
        return str(p)

    def read(self, name, data, **how):
        return D.read({"paths": [self.file(name, data)], **how})

    def qa(self, r):
        return [(it["turns"][-2][1], it["turns"][-1][1]) for it in r.items]

    def test_chat_messages_and_a_bad_line_in_the_middle(self):
        rows = [{"messages": [{"role": "system", "content": "Be short."}, {"role": "user", "content": f"Question {i}?"}, {"role": "assistant", "content": f"Answer {i}."}]}
                for i in range(20)]
        lines = jsonl(rows).splitlines(True)
        lines[7] = lines[7].replace('"role": "user"', '"role" "user"')
        lines[12] = "\n"
        lines[15] = '{"messages": []}\n'
        r = self.read("chat.jsonl", "".join(lines))
        self.assertEqual(len(r.items), 17)
        self.assertEqual([p["line"] for p in r.problems], [8, 16], "each bad line by its number, and the rest is read")
        self.assertIn("Not valid JSON", r.problems[0]["why"])
        self.assertEqual(r.items[0], {"kind": "chat", "system": "Be short.", "turns": [["user", "Question 0?"], ["assistant", "Answer 0."]], "rejected": None,
                                      "weight": 1.0, "source": "chat.jsonl:1"})
        v = r.view()
        self.assertEqual((v["format"], v["rows"], v["examples"], v["skipped"], v["kinds"]), ("messages", 19, 17, 2, {"chat": 17, "text": 0, "pair": 0}))
        self.assertEqual(len(v["preview"]), 5)
        self.assertFalse(v["exact"])
        self.assertTrue(any("estimated" in w for w in v["warnings"]), "said when lengths aren't counted")
        cut = self.read("cut.jsonl", jsonl(rows)[:-40])
        self.assertEqual((len(cut.items), cut.problems[0]["line"]), (19, 20))

    def test_the_other_ways_json_comes(self):
        want = [("Translate to German\n\ndog", "Hund"), ("Translate to German\n\ncat", "Katze"), ("Translate to German\n\ntree", "Baum")]
        for name, data in {"lines.jsonl": jsonl(HUND), "array.json": json.dumps(HUND, indent=2), "wrapped.json": json.dumps({"version": 1, "data": HUND}),
                           "pretty.jsonl": "\n".join(json.dumps(x, indent=2) for x in HUND), "python.jsonl": "\n".join(map(str, HUND)),
                           "bom.jsonl": "\ufeff" + jsonl(HUND), "train.jsonl.gz": gzip.compress(jsonl(HUND).encode()), "utf16.json": json.dumps(HUND).encode("utf-16"),
                           "columns.json": json.dumps({k: [r[k] for r in HUND] for k in HUND[0]})}.items():
            with self.subTest(name):
                r = self.read(name, data)
                self.assertEqual((self.qa(r), r.problems), (want, []))
        for data in ({"data": [["One?", "Yes."], ["Two?", "No."]]}, [{"user": "One?", "assistant": "Yes."}, {"user": "Two?", "assistant": "No."}],
                     {"train": [{"input": "One?", "output": "Yes."}], "test": [{"input": "Two?", "output": "No."}]}):
            self.assertEqual(self.qa(self.read("x.json", json.dumps(data))), [("One?", "Yes."), ("Two?", "No.")])
        r = self.read("history.json", json.dumps([{"input": "And?", "history": [["a", "b"], ["c", "d"]], "output": "So."}, {"input": "One?", "history": [], "output": "Yes."}]))
        self.assertEqual([len(it["turns"]) for it in r.items], [6, 2])
        self.assertEqual(self.read("history.json", (self.tmp / "history.json").read_bytes(), mapping=r.view()["mapping"]).items, r.items, "what was guessed can be sent back as it is")
        broken = json.dumps(HUND, indent=1).replace('"Katze"', "Katze")
        r = self.read("broken.json", broken)
        self.assertEqual([a for _, a in self.qa(r)], ["Hund", "Baum"], "the rows around a mistake are kept")
        self.assertEqual(r.problems[0]["line"], broken[:broken.index("Katze")].count("\n") + 1)

    def test_question_and_answer_under_many_names(self):
        for q, a in (("prompt", "completion"), ("prompt", "response"), ("question", "answer"), ("Frage", "Antwort"), ("query", "output"), ("问题", "答案")):
            with self.subTest(q):
                self.assertEqual(self.qa(self.read("x.jsonl", jsonl([{q: "One?", a: "Yes.", "id": 7}, {q: "Two?", a: "No.", "id": 8}]))), [("One?", "Yes."), ("Two?", "No.")])

    def test_sharegpt_with_system_turns_and_turns_out_of_order(self):
        say = lambda *t: {"conversations": [{"from": w, "value": x} for w, x in t]}  # noqa: E731
        r = self.read("sharegpt.json", json.dumps([
            say(("system", "You are a miller."), ("human", "How old?"), ("gpt", "200 years."), ("human", "Sure?"), ("gpt", "Yes.")),
            say(("gpt", "Hello, I am the mill."), ("human", "Who built it?"), ("gpt", "Ivo Marsh.")),                 # starts with an answer
            say(("human", "First"), ("human", "and second?"), ("gpt", "Both.")),                                      # two questions in a row
            say(("human", "A?"), ("gpt", ""), ("human", "B?"), ("gpt", "B.")),                                         # an empty answer in the middle
            say(("human", "Only a question")), say(("human", "X?"), ("gpt", "  ")),                                    # nothing to learn from
            say(("human", "C?"), ("system", "Answer in one word."), ("gpt", "Cee."))]))
        self.assertEqual([(it["system"], it["turns"]) for it in r.items], [
            ("You are a miller.", [["user", "How old?"], ["assistant", "200 years."], ["user", "Sure?"], ["assistant", "Yes."]]),
            (None, [["user", "Who built it?"], ["assistant", "Ivo Marsh."]]),
            (None, [["user", "First\n\nand second?"], ["assistant", "Both."]]),
            (None, [["user", "B?"], ["assistant", "B."]]),
            (r.items[4]["system"], r.items[4]["turns"])])
        self.assertIn("Answer in one word.", json.dumps(r.items[4]))
        self.assertEqual(len(r.problems), 2)
        v = r.view()
        self.assertEqual((v["format"], v["examples"]), ("sharegpt", 6), "each answer is an example of its own")
        self.assertTrue(any("start" in w and "answer" in w for w in v["warnings"]))

    def test_every_answer_is_an_example_with_what_came_before(self):
        it = {"kind": "chat", "system": "S", "turns": [["user", "a"], ["assistant", "b"], ["user", "c"], ["assistant", "d"]], "rejected": "x", "weight": 1.0, "source": "s:1"}
        got = st.examples_from_source([it])
        self.assertEqual([(e["system"], e["turns"], e["target"], "pair" in e) for e in got],
                         [("S", [("user", "a")], "b", False), ("S", [("user", "a"), ("assistant", "b"), ("user", "c")], "d", True)])
        self.assertEqual(got[1]["pair"], {"system": "S", "turns": got[1]["turns"], "rejected": "x"})
        self.assertEqual([e["target"] for e in st.examples_from_source([{**it, "skip": [1]}])], ["d"])
        self.assertEqual(D.examples_in(it), 2)

    def test_better_and_worse_answers(self):
        r = self.read("dpo.jsonl", jsonl([{"prompt": "Colour?", "chosen": "Red.", "rejected": "Blue."}, {"prompt": "Size?", "chosen": "Big.", "rejected": "Big."},
                                          {"prompt": "None?", "chosen": "", "rejected": "No."}]))
        self.assertEqual([(it["turns"][-1][1], it["rejected"]) for it in r.items], [("Red.", "Blue."), ("Big.", None)])
        self.assertEqual((r.view()["kinds"], r.problems[0]["line"]), ({"chat": 1, "text": 0, "pair": 1}, 3))
        msgs = lambda a: [{"role": "user", "content": "Colour?"}, {"role": "assistant", "content": a}]  # noqa: E731
        r = self.read("dpo2.jsonl", jsonl([{"chosen": msgs("Red."), "rejected": msgs("Blue.")}]))
        self.assertEqual((r.items[0]["turns"], r.items[0]["rejected"]), ([["user", "Colour?"], ["assistant", "Red."]], "Blue."))

    def test_tool_calls_and_pictures(self):
        rows = [{"messages": [{"role": "user", "content": "Weather in Kiel?"},
                              {"role": "assistant", "content": None, "tool_calls": [{"id": "1", "type": "function", "function": {"name": "weather", "arguments": "{\"city\": \"Kiel\"}"}}]},
                              {"role": "tool", "tool_call_id": "1", "content": "{\"temp\": 7}"}, {"role": "assistant", "content": "7 degrees."}]},
                {"messages": [{"role": "user", "content": [{"type": "text", "text": "What is it?"}, {"type": "image_url", "image_url": {"url": "data:…"}}]},
                              {"role": "assistant", "content": [{"type": "text", "text": "A mill."}]}]}]
        r = self.read("tools.jsonl", jsonl(rows))
        self.assertEqual([D.examples_in(it) for it in r.items], [1, 1], "a call is read, not taught")
        said = json.dumps(r.items[0]["turns"])
        self.assertIn("weather", said)
        self.assertIn("temp", said)
        self.assertEqual([e["target"] for e in st.examples_from_source(r.items)], ["7 degrees.", "A mill."])
        w = " ".join(r.view()["warnings"])
        self.assertIn("calls a tool", w)
        self.assertIn("picture", w)

    def test_text_that_is_written_out_talk(self):
        for text in ("<|im_start|>system\nS<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\nHello<|im_end|>\n", "### Human: Hi### Assistant: Hello",
                     "<s>[INST] <<SYS>>\nS\n<</SYS>>\n\nHi [/INST] Hello </s>", "Human: Hi\n\nAssistant: Hello"):
            with self.subTest(text[:12]):
                it = self.read("t.jsonl", jsonl([{"text": text}])).items[0]
                self.assertEqual((it["kind"], it["turns"]), ("chat", [["user", "Hi"], ["assistant", "Hello"]]))
        r = self.read("plain.jsonl", jsonl([{"text": "The mill stands by the river."}, {"text": "It turns when it rains."}]))
        self.assertEqual([it["kind"] for it in r.items], ["doc", "doc"])

    # ------------------------------------------------------------------------------------------ tables

    def test_csv_from_excel_with_semicolons_and_umlauts(self):
        text = "Frage;Antwort\r\n" + "".join(f'{q};"{a}"\r\n' for q, a in SAW)
        for enc in ("cp1252", "utf-8", "utf-8-sig", "mac_roman"):
            with self.subTest(enc):
                r = self.read("saw.csv", text.encode(enc))
                self.assertEqual((self.qa(r), r.problems), (SAW, []))
                self.assertEqual((r.files[0]["separator"], r.files[0]["header"]), (";", True))
        r = self.read("unicode.txt", text.replace(";\"", "\t\"").replace("Frage;", "Frage\t").encode("utf-16"))     # Excel's "Unicode text"
        self.assertEqual(self.qa(r), SAW)

    def test_other_alphabets(self):
        for enc, rows in {"cp1251": [("Где находится мельница?", "Мельница стоит у реки."), ("Кто её построил?", "Её построил Иван в 1820 году.")],
                          "shift_jis": [("水車はどこにありますか？", "水車は川のそばにあります。"), ("だれが作りましたか？", "大工の田中さんが作りました。")],
                          "gb18030": [("水磨在哪里？", "水磨在河边。"), ("谁建造了它？", "它是由一位木匠在一八二零年建造的，现在仍然可以使用。")],
                          "euc_kr": [("물레방아는 어디에 있습니까?", "물레방아는 강가에 있습니다."), ("누가 만들었습니까?", "목수가 만들었습니다.")]}.items():
            with self.subTest(enc):
                self.assertEqual(self.qa(self.read("x.csv", ("question,answer\n" + "".join(f"{q},{a}\n" for q, a in rows)).encode(enc))), rows)

    def test_a_table_without_names_and_one_with_strange_names(self):
        r = self.read("cities.csv", "What is the capital of Peru?,Lima is the capital of Peru.\nWhat is the capital of Chad?,N'Djamena is the capital of Chad.\n")
        self.assertEqual((len(r.items), r.files[0]["header"], r.view()["columns"]), (2, False, ["Column 1", "Column 2"]))
        rows = [{"nr": i, "ticket": f"Machine {i} makes a noise.", "reply": f"Please switch machine {i} off and send us a picture of it.", "note": "x"} for i in range(6)]
        r = self.read("tickets.jsonl", jsonl(rows))
        v = r.view()
        self.assertEqual(v["mapping"], {"question": "ticket", "answer": "reply"})
        self.assertTrue(any("ticket" in w and "wrong" in w for w in v["warnings"]), "a guess is said")
        self.assertEqual(v["samples"]["reply"], rows[0]["reply"])
        r = self.read("tickets.jsonl", jsonl(rows), mapping={"question": ["ticket", "note"], "answer": "nr"})
        self.assertEqual(self.qa(r)[1], ("Machine 1 makes a noise.\n\nx", "1"), "the person's word goes")
        with self.assertRaisesRegex(ValueError, "answer|question"):
            self.read("tickets.jsonl", jsonl(rows), mapping={"question": "ticket"})

    def test_damaged_tables(self):
        r = self.read("open.csv", "question,answer\nA?,a\n\"B?,b\nC?,c\n" + "".join(f"Q{i}?,{i}\n" for i in range(50)))
        self.assertEqual(len(r.items), 52, "a quotation mark that never closes costs its own row")
        self.assertEqual(r.problems[0]["line"], 3)
        r = self.read("more.csv", 'question,answer\nA?,a\nB?,b,and more\nC?,\n,d\n"E, and\nF?","e\nf"\n')
        self.assertEqual(self.qa(r), [("A?", "a"), ("E, and\nF?", "e\nf")])
        self.assertEqual([p["line"] for p in r.problems], [3, 4, 5])
        self.assertEqual(self.read("none.csv", "").problems[0]["why"], "This file is empty.")

    def test_excel(self):
        r = self.read("saw.xlsx", xlsx([("Nr", "Frage", "Antwort"), *((i, q, a) for i, (q, a) in enumerate(SAW)), (4, "Wie viele?", 24), (5, None, "ohne Frage"), (6, "R & D <1?", "ja")]))
        self.assertEqual(self.qa(r), [*SAW, ("Wie viele?", "24"), ("R & D <1?", "ja")])
        self.assertEqual(r.problems[0]["line"], 6)
        self.assertIn("damaged", self.read("bad.xlsx", xlsx([("a", "b")])[:200]).problems[0]["why"])

    def test_parquet_or_how_to_do_without(self):
        with mock.patch.dict(sys.modules, {"pyarrow": None, "pyarrow.parquet": None}):
            self.assertIn("JSONL", self.read("x.parquet", b"PAR1....PAR1").problems[0]["why"])
        try:
            import pyarrow as pa
            import pyarrow.parquet as pq
        except ImportError:
            return
        pq.write_table(pa.Table.from_pylist(HUND), self.tmp / "y.parquet")
        self.assertEqual([a for _, a in self.qa(D.read({"paths": [str(self.tmp / "y.parquet")]}))], ["Hund", "Katze", "Baum"])

    # ------------------------------------------------------------------------------------------ documents

    def test_word(self):
        r = self.read("mill.docx", docx(("h", "The mill"), ("p", "Built in 1820."), ("li", "the wheel"), ("li", "the shaft"), ("table", [("Part", "Year"), ("Wheel", "1820")]), ("p", "End.")))
        self.assertEqual(r.items[0]["text"], "# The mill\n\nBuilt in 1820.\n\n- the wheel\n- the shaft\n\n| Part | Year |\n| --- | --- |\n| Wheel | 1820 |\n\nEnd.")
        self.assertIn("no text", self.read("empty.docx", docx()).problems[0]["why"])
        self.assertIn("damaged", self.read("bad.docx", b"PK\x03\x04 and no more").problems[0]["why"])

    def test_pdf_and_long_text(self):
        r = self.read("bolt.pdf", tiny_pdf("The M8 bolt takes 25 Nm of torque"))
        self.assertIn("25 Nm", r.items[0]["text"])
        text = "\n\n".join(f"## Chapter {i}\n\n" + " ".join(f"Sentence {k} of chapter {i} tells of the wheel." for k in range(12)) for i in range(9))
        r = self.read("book.md", text)
        self.assertGreater(len(r.items), 3)
        self.assertEqual("".join("".join(it["text"].split()) for it in r.items), "".join(text.split()), "cut, and nothing lost")
        self.assertTrue(all(D.about_tokens(it["text"]) <= D.MAX_LEN for it in r.items))
        self.assertTrue(r.items[1]["text"].startswith("## Chapter"), "at a heading")

    def test_folders_and_archives(self):
        b = io.BytesIO()
        with zipfile.ZipFile(b, "w") as z:
            z.writestr("data/de.csv", ("Frage;Antwort\r\n" + "".join(f'{q};"{a}"\r\n' for q, a in SAW)).encode("cp1252"))
            z.writestr("data/train.jsonl", jsonl(HUND))
            z.writestr("README.md", "# About this data")
            z.writestr("__MACOSX/data/._de.csv", b"\0\5")
            z.writestr("old.xls", b"\xd0\xcf")
        r = self.read("set.zip", b.getvalue())
        self.assertEqual((len(r.items), r.about()["format"]), (6, "mixed"))
        self.assertIn(".xlsx", r.problems[0]["why"])
        self.file("notes/a.md", "# A\n\nFirst note.")
        self.file("notes/sub/b.txt", "Second note.")
        r = D.read({"paths": [str(self.tmp / "notes")]})
        self.assertEqual([it["text"] for it in r.items], ["# A\n\nFirst note.", "Second note."])
        self.assertIn("damaged", self.read("bad.zip", b"PK nothing").problems[0]["why"])

    def test_files_that_are_no_data(self):
        for name, word in {"m.gguf": "model", "a.doc": ".docx", "p.png": "doesn't read"}.items():
            self.assertIn(word, self.read(name, b"\0\1\2\3" * 9).problems[0]["why"])
        self.assertIn("isn't there", D.read({"paths": [str(self.tmp / "gone.csv")]}).problems[0]["why"])
        with self.assertRaisesRegex(ValueError, "nothing to read"):
            D.read({"text": "  "})

    # ------------------------------------------------------------------------------------------ pasted and typed

    def test_pasted(self):
        want = [("One?", "Yes.\nReally."), ("Two?", "No.")]
        for text in ("Q: One?\nA: Yes.\nReally.\n\nQ: Two?\nA: No.\n", "**Question:** One?\n**Answer:** Yes.\nReally.\n\n**Question:** Two?\n**Answer:** No.",
                     jsonl([{"question": q, "answer": a} for q, a in want]), 'question,answer\nOne?,"Yes.\nReally."\nTwo?,No.', "Frage\tAntwort\nOne?\t\"Yes.\nReally.\"\nTwo?\tNo."):
            with self.subTest(text[:14]):
                self.assertEqual(self.qa(D.read({"text": text})), want)
        r = D.read({"text": "Just a paragraph about a mill, by the river.\n\nAnd another one."})
        self.assertEqual([it["kind"] for it in r.items], ["doc"])

    def test_typed(self):
        r = D.read({"rows": [{"question": "One?", "answer": "Yes.", "system": "Short."}, {"question": "Two?", "answer": ""}, {"text": "A text."},
                             {"question": "Three?", "answer": "3", "rejected": "4"}, {"question": "One?", "answer": "Yes.", "system": "Short."}]})
        self.assertEqual([it["kind"] for it in r.items], ["chat", "doc", "chat"])
        self.assertEqual((r.duplicates, r.problems), (1, [{"file": "typed", "line": 2, "why": "The answer is empty."}]))
        self.assertTrue(any("few dozen" in w for w in r.view()["warnings"]))

    # ------------------------------------------------------------------------------------------ big

    def test_fifty_thousand_rows(self):
        rnd = random.Random(1)
        words = "the mill stands by a river and turns when it rains while old millers open gates".split()
        rows = [{"messages": [{"role": "user", "content": f"Question {i}: {' '.join(rnd.choices(words, k=9))}?"},
                              {"role": "assistant", "content": " ".join(rnd.choices(words, k=rnd.randint(5, 160)))}]} for i in range(50_000)]
        lines = jsonl(rows).splitlines(True)
        lines[31_337] = "{oops\n"
        p = self.file("big.jsonl", "".join(lines))
        t = time.monotonic()
        r = D.read({"paths": [p]})
        v = r.view()
        took = time.monotonic() - t
        self.assertEqual((v["rows"], v["examples"], [x["line"] for x in v["problems"]]), (50_000, 49_999, [31_338]))
        self.assertLess(len(json.dumps(v)), 60_000, "five rows are sent, not fifty thousand")
        self.assertLess(took, 40)                         # (3 to 5 seconds on an ordinary computer)
        first = D.read({"paths": [p], "limit": 100})
        self.assertEqual(len(first.items), 100)
        self.assertTrue(any("first 100" in w for w in first.view()["warnings"]))
        sets = D.Sets(self.tmp / "sources")
        sid = sets.keep("Big", r.items, r.about())["id"]
        t = time.monotonic()
        rows, total = sets.page(sid, 40_000, 3)
        self.assertEqual(([i for i, _ in rows], total), ([40_000, 40_001, 40_002], 49_999))
        self.assertLess(time.monotonic() - t, 5)

    def test_a_saved_set_can_be_changed(self):
        sets = D.Sets(self.tmp / "sources")
        r = D.read({"rows": [{"question": f"Q{i}?", "answer": f"A{i}"} for i in range(5)]})
        m = sets.keep("Mine", r.items, r.about())
        sid = m["id"]
        self.assertEqual((m["examples"], [x["id"] for x in sets.list()]), (5, [sid]))
        m = sets.change(sid, add=[{"question": "New?", "answer": "Yes"}], change={"1": {"question": "Q1?", "answer": "better"}}, remove=[0, 2])
        self.assertEqual(self.qa(type("R", (), {"items": sets.items(sid)})), [("Q1?", "better"), ("Q3?", "A3"), ("Q4?", "A4"), ("New?", "Yes")])
        for bad in ({"change": {"0": {"question": "Q", "answer": ""}}}, {"remove": [9]}, {"remove": [0, 1, 2, 3]}, {"change": {"x": {}}}):
            with self.assertRaises(ValueError):
                sets.change(sid, **bad)
        self.assertEqual(len(sets.items(sid)), 4, "a mistake changes nothing")
        talk = sets.keep("Talk", [{"kind": "chat", "system": "S", "turns": [["user", "a"], ["assistant", "b"], ["user", "c"], ["assistant", "d"]], "rejected": None, "weight": 1.0, "source": "s"}])["id"]
        sets.change(talk, change={"0": {"question": "C?", "answer": "D."}})
        got = sets.items(talk)[0]
        self.assertEqual((got["system"], got["turns"]), ("S", [["user", "a"], ["assistant", "b"], ["user", "C?"], ["assistant", "D."]]), "what was said before stays")
        sets.delete(talk)
        self.assertEqual(sets.rename(sid, " Yours ")["name"], "Yours")
        more = D.read({"rows": [{"question": "New?", "answer": "Yes"}, {"question": "Newer?", "answer": "Yes"}]})
        self.assertEqual(sets.extend(sid, more.items, more.about())["examples"], 5, "what is there already isn't put in twice")
        self.assertEqual(sets.page(sid, only="better")[0][0][0], 0)
        for wrong in ("../x", "a/b", ""):
            with self.assertRaises(RuntimeError):
                sets.items(wrong)
        sets.delete(sid)
        self.assertEqual((sets.list(), list((self.tmp / "sources").iterdir())), ([], []))


class Stub(BaseHTTPRequestHandler):
    """Hugging Face's rows and a model that writes questions, on this computer."""
    asked: list = []
    rows = [{"question": f"What is {i} plus {i}?", "answer": f"{2 * i}.", "mood": i % 2} for i in range(250)]
    busy = 0
    reached = threading.Event()

    def _say(self, status, what, **headers):
        data = json.dumps(what).encode()
        self.send_response(status)
        for k, v in {"Content-Type": "application/json", "Content-Length": str(len(data)), **headers}.items():
            self.send_header(k.replace("_", "-"), v)
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):  # noqa: N802
        u = urlsplit(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        Stub.asked.append((u.path, q, dict(self.headers)))
        if self.headers.get("Authorization") == "Bearer hf_oldtoken123":
            return self._say(401, {"error": "Invalid credentials"})
        if q.get("dataset") != "someone/sums":
            return self._say(404, {"error": "The dataset does not exist, or is not accessible."})
        if u.path == "/splits":
            return self._say(200, {"splits": [{"dataset": "someone/sums", "config": "main", "split": s} for s in ("test", "train")]})
        if u.path == "/size":
            return self._say(200, {"size": {"splits": [{"config": "main", "split": "train", "num_rows": 250}, {"config": "main", "split": "test", "num_rows": 9}]}})
        if Stub.busy:
            Stub.busy -= 1
            return self._say(429, {"error": "slow down"}, Retry_After="0")
        at, n = int(q["offset"]), int(q["length"])
        self._say(200, {"features": [{"name": "question", "type": {"dtype": "string", "_type": "Value"}}, {"name": "answer", "type": {"dtype": "string", "_type": "Value"}},
                                     {"name": "mood", "type": {"names": ["sad", "glad"], "_type": "ClassLabel"}}],
                        "rows": [{"row_idx": i, "row": Stub.rows[i], "truncated_cells": ["answer"] if i == 120 else []} for i in range(at, min(250, at + n))],
                        "num_rows_total": 250})

    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        Stub.asked.append((self.path, body, dict(self.headers)))
        text = body["messages"][0]["content"]
        if isinstance(text, list):                       # a page as a picture
            return self._say(200, {"choices": [{"message": {"role": "assistant", "content": "# Torque\n\nThe M8 bolt takes 25 Nm."}}]})
        if "slowly" in text:
            Stub.reached.set()
            time.sleep(0.3)
        said = '[{"q": "When was the mill built?", "a": "In 1820."}, {"q": "How many blades has it?", "a": "It has 31 blades."}]' if "1820" in text else "I can't."
        self._say(200, {"choices": [{"message": {"role": "assistant", "content": said}}]})

    def log_message(self, *a):
        pass


class OverHTTP(unittest.TestCase):
    """The routes, with a tiny model open."""

    @classmethod
    def setUpClass(cls):
        from fastapi.testclient import TestClient
        from periscope import hub, server
        torch.manual_seed(0)
        cls.tmp = Path(tempfile.mkdtemp(prefix="periscope-data-http-"))
        cls.E = Engine(str(cls.tmp / "data"))
        load(cls.E, write_tiny_gemma(str(cls.tmp / "tiny.gguf"), seed=0, name="tiny"), "tiny")
        server.E = cls.E
        cls.c = TestClient(server.app, raise_server_exceptions=False)
        cls.stub = ThreadingHTTPServer(("127.0.0.1", 0), Stub)
        threading.Thread(target=cls.stub.serve_forever, daemon=True).start()
        cls.url = f"http://127.0.0.1:{cls.stub.server_port}"
        cls.env = mock.patch.dict(os.environ, {"PERISCOPE_HF_DATASETS": cls.url, "HF_TOKEN": "hf_testtoken123", "NO_PROXY": "127.0.0.1", "HOME": str(cls.tmp),
                                               "PERISCOPE_HOME": str(cls.tmp / "home")})
        cls.env.start()
        hub.fresh_client()

    @classmethod
    def tearDownClass(cls):
        cls.stub.shutdown()
        cls.env.stop()

    def ok(self, r):
        self.assertEqual(r.status_code, 200, r.text[:500])
        return r.json()

    def post(self, path, **body):
        return self.ok(self.c.post(path, json=body))

    def job(self, path, **body):
        return wait(self.E, self.post(path, **body), 120).result

    def test_1_read_look_save_and_teach(self):
        p = self.tmp / "talk.jsonl"
        p.write_text(jsonl([{"messages": [{"role": "system", "content": "short"}, {"role": "user", "content": f"say {w}"}, {"role": "assistant", "content": f"{w} {w}"},
                                          {"role": "user", "content": "again"}, {"role": "assistant", "content": f"{w}!"}]} for w in ("red", "blue", "green", "pink")]
                           + [{"messages": [{"role": "user", "content": "no answer"}]}]))
        v = self.post("/data/read", paths=[str(p)])
        self.assertEqual((v["rows"], v["examples"], v["exact"], len(v["preview"])), (5, 8, True, 4))
        self.assertEqual([x["line"] for x in v["problems"]], [5])
        self.assertEqual(self.ok(self.c.get("/data"))["sets"], [], "looking saves nothing")
        # What is shown is what the training reads, to the letter.
        item = D.read({"paths": [str(p)]}).items[0]
        ex = st.examples_from_source([item])[-1]
        tok, arch = self.E.tok, self.E.gf.arch()
        ids, start = st.encode_example(tok, arch, ex, v["max_len"])
        one = v["preview"][0]
        self.assertEqual((one["text"], one["learned"], one["tokens"]), (tok.decode(ids[:start]) + tok.decode(ids[start:]), tok.decode(ids[start:]), len(ids)))
        self.assertIn("red!", one["learned"])
        self.assertEqual(v["longest_tokens"], max(len(st.encode_example(tok, arch, e, 1 << 20)[0]) for e in st.examples_from_source(D.read({"paths": [str(p)]}).items)))
        small = self.post("/data/read", paths=[str(p)], max_len=24)
        ids, start = st.encode_example(tok, arch, ex, 24)
        self.assertEqual((small["max_len"], small["preview"][0]["text"], small["preview"][0]["cut"]), (24, tok.decode(ids[:start]) + tok.decode(ids[start:]), True))
        self.assertGreater(small["too_long"], 0)
        self.assertGreaterEqual(small["suggested_max_len"], v["longest_tokens"])

        meta = self.post("/data", paths=[str(p)], name="Colours")
        self.assertEqual((meta["name"], meta["examples"], meta["files"], meta["kinds"]), ("Colours", 8, ["talk.jsonl"], {"chat": 8, "text": 0, "pair": 0}))
        sid = meta["id"]
        self.assertIn(sid, [x["id"] for x in self.ok(self.c.get("/strands"))["documents"]], "strands find it")
        got = self.ok(self.c.get(f"/data/{sid}?at=1&n=2&reads=1"))
        self.assertEqual(([r["row"] for r in got["rows"]], got["total"], [len(r["reads"]) for r in got["rows"]]), ([1, 2], 4, [2, 2]))
        self.post(f"/data/{sid}/rows", add=[{"question": "say gold", "answer": "gold", "rejected": "lead"}], remove=[3])
        self.assertEqual(self.ok(self.c.get(f"/data/{sid}?only=pair"))["rows"][0]["rejected"], "lead")
        self.assertEqual(self.post(f"/data/{sid}", name="Metals")["name"], "Metals")
        r = wait(self.E, SJ.build(self.E, {"name": "Colours", "sources": [sid], "steps": 4, "rank": 2, "layers": 2}), 170).result
        s = SJ._stores(self.E)[0].get(r["id"])
        self.assertEqual(s["evidence"]["pairs"], 1, s["evidence"])
        self.post(f"/data/{sid}/delete")
        self.assertEqual(self.c.get(f"/data/{sid}").status_code, 400)

    def test_2_mistakes_and_other_pages(self):
        r = self.c.post("/data", json={"text": '{"messages": [{"role": "user", "content": "x"}]}'})
        self.assertEqual(r.status_code, 400)
        self.assertIn("nothing to learn", r.json()["error"])
        for body in ({}, {"paths": 3}, {"text": "Q: a\nA: b", "mapping": "x"}, {"text": "Q: a\nA: b", "max_len": "long"}, {"rows": {"a": 1}}):
            self.assertEqual(self.c.post("/data/read", json=body).status_code, 400, body)
        self.assertEqual(self.c.post("/data/read", content='{"text": "x"}', headers={"Content-Type": "text/plain"}).status_code, 400)
        self.assertIn(self.c.get("/data/..%2Fsettings").status_code, (400, 404))
        for method, path in (("GET", "/data"), ("POST", "/data/read"), ("OPTIONS", "/data/read")):
            self.assertEqual(self.c.request(method, path, headers={"Origin": "https://evil.example"}).status_code, 403, "a person's data is no other page's business")
        self.assertEqual(self.c.get("/data", headers={"Origin": "http://127.0.0.1:5000"}).status_code, 200)

    def test_3_a_dataset_from_hugging_face(self):
        Stub.asked, Stub.busy = [], 2
        look = self.ok(self.c.get("/data/hub", params={"repo": "https://huggingface.co/datasets/someone/sums/viewer/main/test"}))
        self.assertEqual((look["repo"], look["splits"][0]), ("someone/sums", {"config": "main", "split": "test", "rows": 9}), "the part that was linked to comes first")
        got = self.job("/data/hub", repo="someone/sums", limit=150)
        self.assertEqual((got["name"], got["examples"], got["total"], got["from"]["split"]), ("someone/sums", 149, 250, "train"))
        self.assertIn("150 of 250", " ".join(got["read"]["warnings"]))
        self.assertIn("only gives its beginning", " ".join(got["read"]["warnings"]))
        self.assertTrue(D.Sets(self.E.data_dir / "sources").items(got["id"])[0]["source"].startswith("someone/sums:"))
        rows = [q for p, q, _ in Stub.asked if p == "/rows"]
        self.assertEqual([(q["offset"], q["length"]) for q in rows], [("0", "100")] * 3 + [("100", "50")], "asked again while it was busy")
        for _, _, h in Stub.asked:
            self.assertEqual((h["User-Agent"], h["Authorization"]), ("Periscope", "Bearer hf_testtoken123"))
        got = self.job("/data/hub", repo="someone/sums", limit=20, save=False, columns={"question": "question", "answer": "mood"})
        self.assertEqual([x["answer"] for x in got["read"]["preview"][:2]], ["sad", "sad"], "classes by their names")
        self.assertTrue(Path(got["path"]).is_file())
        self.assertEqual(self.post("/data", paths=[got["path"]], name="Sums")["examples"], 20)
        self.assertNotIn("hf_testtoken123", json.dumps(self.ok(self.c.get("/jobs/" + self.post("/data/hub", repo="someone/sums", limit=1)["id"]))))
        with self.assertRaisesRegex(AssertionError, "no dataset"):
            self.job("/data/hub", repo="someone/else")
        self.assertEqual(self.c.post("/data/hub", json={"repo": "not a name"}).status_code, 400)
        with mock.patch.dict(os.environ, {"HF_TOKEN": "hf_oldtoken123"}):
            self.assertEqual(self.job("/data/hub", repo="someone/sums", limit=5)["examples"], 5, "an old token doesn't keep public data away")

    def test_4_questions_about_documents(self):
        text = "The mill was built in 1820 by Ivo Marsh. It has 24 blades and stands by the river Orla, where it grinds rye."
        sid = self.post("/data", text=text, name="Mill")["id"]
        self.assertEqual(self.ok(self.c.get(f"/data/{sid}"))["rows"][0]["document"], text)
        SJ.reader_settings(self.E, {"base_url": "https://api.example.com/v1", "model": "some-model"})
        Stub.asked = []
        r = self.c.post(f"/data/{sid}/questions", json={})
        self.assertEqual(r.status_code, 403, r.text)
        self.assertIn("api.example.com", r.json()["error"])
        self.assertEqual(self.c.post(f"/data/{sid}/questions", json={"allow_hosted": "yes"}).status_code, 403, "only a clear yes is a yes")
        self.assertEqual(Stub.asked, [])
        SJ.reader_settings(self.E, {"base_url": self.url + "/v1", "model": "gemma3:4b"})
        got = self.job(f"/data/{sid}/questions", per_page=2)
        self.assertEqual((got["made"], got["doubts"], got["examples"]), (2, 1, 3))
        rows = self.ok(self.c.get(f"/data/{sid}?only=made"))["rows"]
        self.assertEqual([(r["row"], r["turns"][0][1], r["answer"], r.get("check")) for r in rows],
                         [(1, "When was the mill built?", "In 1820.", None), (2, "How many blades has it?", "It has 31 blades.", "31 isn't in the text")])
        self.post(f"/data/{sid}/rows", change={"2": {"question": "How many blades has it?", "answer": "24."}})
        self.assertNotIn("check", self.ok(self.c.get(f"/data/{sid}?at=2"))["rows"][0])
        # Stopped in the middle: what was written by then is there.
        long = "\n\n".join(f"Part {i} slowly tells of the mill of 1820. " + "It turned and turned. " * 60 for i in range(40))
        sid = self.post("/data", text=long, name="Long")["id"]
        Stub.reached.clear()
        j = self.post(f"/data/{sid}/questions", per_page=1)
        Stub.reached.wait(20)
        time.sleep(0.4)
        self.post(f"/jobs/{j['id']}/stop")
        got = wait(self.E, j, 30).result
        self.assertTrue(got["stopped"])
        self.assertEqual(self.ok(self.c.get(f"/data/{sid}?only=made"))["total"], got["made"])
        plain = self.post("/data", rows=[{"question": "a", "answer": "b"}])["id"]
        self.assertIn("no documents", self.c.post(f"/data/{plain}/questions", json={}).json()["error"])

    def test_5_pages_that_are_pictures(self):
        pdf = self.tmp / "scan.pdf"
        pdf.write_bytes(tiny_pdf(""))
        v = self.post("/data/read", paths=[str(pdf)])
        self.assertEqual((v["examples"], v["problems"][0]["file"]), (0, "scan.pdf"))
        self.assertIn("scan or a picture", v["problems"][0]["why"])
        SJ.reader_settings(self.E, {"base_url": "https://api.example.com/v1", "model": "some-model"})
        for path in ("/data/pages", "/strands/documents/pdf"):
            r = self.c.post(path, json={"paths": [str(pdf)]})
            self.assertEqual((r.status_code, "Nothing was sent" in r.text), (403, True), path)
        SJ.reader_settings(self.E, {"base_url": self.url + "/v1", "model": "gemma3:4b"})
        sid = self.job("/data/pages", paths=[str(pdf)], name="Scan")["id"]
        self.assertIn("25 Nm", self.ok(self.c.get(f"/data/{sid}"))["rows"][0]["document"])


if __name__ == "__main__":
    unittest.main()
