"""The pack store itself (periscope/packs/pack.py): dedupe, ids, import guards.

    cd engine && .venv/bin/python -m unittest tests/pack_test.py -v
"""
from __future__ import annotations

import json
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

    def test_export_import_round_trip(self):
        p = self.store.create("Round Trip")
        p.add_facts([{"statement": "X is Y."}], by="user")
        out = self.store.export(p.slug, self.tmp / "out")
        q = self.store.import_file(out)
        self.assertNotEqual(q.id, p.id)
        self.assertEqual([f["statement"] for f in q.facts()], ["X is Y."])


if __name__ == "__main__":
    unittest.main(verbosity=2)
