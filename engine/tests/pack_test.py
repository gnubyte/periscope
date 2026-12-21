"""The pack store itself (periscope/packs/pack.py): dedupe, ids, import guards.

    cd engine && .venv/bin/python -m unittest tests/pack_test.py -v
"""
from __future__ import annotations

import json
import os
import stat
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from periscope.packs import PackStore  # noqa: E402
from periscope.packs.pack import fact_key  # noqa: E402


class PackTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="pack-test-"))
        self.store = PackStore([self.tmp / "packs"])

    def test_fact_key(self):
        self.assertEqual(fact_key({"subject": "A", "relation": "is", "object": "B"}), "a|is|b")
        self.assertEqual(fact_key({"subject": "A", "statement": "A is big."}), "s:a is big.", "a partial triple falls back")
        self.assertEqual(fact_key({}), "")

    def test_partial_triples_dont_merge_different_facts(self):
        p = self.store.create("P")
        a = p.add_facts([{"subject": "Godot", "statement": "Godot 4 uses Vulkan."}], by="user")
        b = p.add_facts([{"subject": "Godot", "statement": "Godot 4 renamed KinematicBody to CharacterBody3D."}], by="user")
        self.assertNotEqual(a[0]["id"], b[0]["id"])
        same = p.add_facts([{"subject": "Godot", "statement": "  godot 4 uses   vulkan. "}], by="user")
        self.assertEqual(same[0]["id"], a[0]["id"], "the same statement is the same fact")
        self.assertEqual(len(p.all_facts()), 2)

    def test_pack_without_id_is_listed(self):
        d = self.tmp / "packs" / "no-id"
        d.mkdir(parents=True)
        (d / "pack.json").write_text(json.dumps({"format": "knowledge-pack/1", "name": "No id"}))
        self.assertIn("no-id", [p.id for p in self.store.list()])

    def test_import_rejects_non_packs_before_making_a_folder(self):
        bad = self.tmp / "bad.kpack"
        with zipfile.ZipFile(bad, "w") as z:
            z.writestr("readme.txt", "hi")
        before = sorted(p.name for p in (self.tmp / "packs").iterdir())
        with self.assertRaises(ValueError):
            self.store.import_file(bad)
        self.assertEqual(sorted(p.name for p in (self.tmp / "packs").iterdir()), before)

    @unittest.skipIf(os.name == "nt", "POSIX permission bits")
    def test_rewritten_files_keep_their_mode(self):
        """Files written through _atomic_write get the mode any new file gets (0o666 less the umask), like the ones
        PackStore.create touches (behaviours.jsonl), not tempfile.mkstemp's 0o600; a rewrite keeps a file's mode,
        including one the user changed."""
        def mode(p: Path) -> int:
            return stat.S_IMODE(p.stat().st_mode)

        for umask in (0o022, 0o027, 0o077):
            with self.subTest(umask=oct(umask)):
                old = os.umask(umask)
                try:
                    want = 0o666 & ~umask
                    p = self.store.create(f"Modes {umask:o}")
                    files = ["pack.json", "facts.jsonl", "behaviours.jsonl"]
                    self.assertEqual({f: oct(mode(p.path / f)) for f in files}, {f: oct(want) for f in files})
                    p.add_facts([{"statement": "X is Y."}], by="user")              # rewrites facts.jsonl, pack.json
                    p.write_tests([{"id": "p1", "question": "x?", "expect": ["y"]}], [])
                    written = files + [str(f.relative_to(p.path)) for f in (p.path / "tests").rglob("*") if f.is_file()]
                    self.assertGreater(len(written), len(files))
                    self.assertEqual({f: oct(mode(p.path / f)) for f in written}, {f: oct(want) for f in written})
                    (p.path / "facts.jsonl").chmod(0o640)
                    p.add_facts([{"statement": "Z is W."}], by="user")
                    self.assertEqual(oct(mode(p.path / "facts.jsonl")), oct(0o640), "a rewrite keeps the file's mode")
                    self.assertEqual([f.name for f in p.path.iterdir() if f.name.startswith(".")], [],
                                     "no temporary files left behind")
                finally:
                    os.umask(old)

    def test_active_behaviours_skip_superseded_and_rejected(self):
        """active_behaviours() leaves out a behaviour a newer one replaced (superseded_by, as a re-imported demo
        script's old behaviour gets) and rejected ones; behaviours() still returns every record of a status, for code
        that rewrites them."""
        p = self.store.create("Behaviours")
        old, new, gone, maybe = p.add_behaviours([
            {"turns": [["user", "q1"]], "accepted": "old answer"},
            {"turns": [["user", "q1"]], "accepted": "new answer"},
            {"turns": [["user", "q2"]], "accepted": "rejected answer"},
            {"turns": [["user", "q3"]], "accepted": "proposed answer", "status": "proposed"}], by="user")
        p.update_behaviour(old["id"], by="demos", superseded_by=new["id"])
        p.update_behaviour(gone["id"], by="me", status="rejected")
        self.assertEqual([b["id"] for b in p.active_behaviours()], [new["id"]])
        self.assertEqual([b["id"] for b in p.active_behaviours(status=None)], [new["id"], maybe["id"]],
                         "status=None: any status but rejected, still nothing superseded")
        self.assertEqual([b["id"] for b in p.behaviours()], [old["id"], new["id"]], "behaviours() is unchanged")
        self.assertEqual(len(p.behaviours(status=None)), 4)
        dup = p.update_behaviour(maybe["id"], by="demos", superseded_by=new["id"], status="rejected")
        self.assertEqual(p.active_behaviours(status=None), [p.all_behaviours()[1]])
        self.assertEqual((dup["rejected_by"], dup["status"]), ("demos", "rejected"))

    def test_confirm_and_reject_record_who_and_when(self):
        """Confirming or rejecting a fact (confirm, reject, or update_fact changing its status) records who did it
        and when, next to added_by and created; a fact whose status doesn't change keeps what it had."""
        iso = r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ$"
        p = self.store.create("Review")
        a, b, c = p.add_facts([{"statement": "A."}, {"statement": "B."}, {"statement": "C."}], by="teacher")
        self.assertEqual(a["status"], "proposed")
        self.assertNotIn("confirmed_by", a)
        self.assertEqual(p.confirm([a["id"], b["id"]], by="alice"), 2)
        fa, fb = p.fact(a["id"]), p.fact(b["id"])
        self.assertEqual((fa["status"], fa["confirmed_by"]), ("confirmed", "alice"))
        self.assertRegex(fa["confirmed_at"], iso)
        self.assertEqual(fa["added_by"], "teacher", "who added it is kept")
        self.assertEqual(p.meta["history"][-1]["by"], "alice")
        self.assertEqual(p.confirm([a["id"]], by="bob"), 0)
        self.assertEqual(p.fact(a["id"])["confirmed_by"], "alice", "confirming again changes nothing")
        self.assertEqual(p.reject([b["id"]], by="bob"), 1)
        fb = p.fact(b["id"])
        self.assertEqual((fb["status"], fb["rejected_by"], fb["confirmed_by"]), ("rejected", "bob", "alice"))
        self.assertRegex(fb["rejected_at"], iso)
        p.update_fact(c["id"], by="carol", status="confirmed")
        self.assertEqual(p.fact(c["id"])["confirmed_by"], "carol", "update_fact is a confirm path too")
        p.update_fact(c["id"], by="dan", statement="C, reworded.")
        self.assertEqual(p.fact(c["id"])["confirmed_by"], "carol", "an edit that keeps the status isn't a confirm")
        self.assertEqual([f["id"] for f in p.facts()], [a["id"], c["id"]])

    def test_export_import_round_trip(self):
        p = self.store.create("Round Trip")
        p.add_facts([{"statement": "X is Y."}], by="user")
        out = self.store.export(p.slug, self.tmp / "out")
        q = self.store.import_file(out)
        self.assertNotEqual(q.id, p.id)
        self.assertEqual([f["statement"] for f in q.facts()], ["X is Y."])


if __name__ == "__main__":
    unittest.main(verbosity=2)
