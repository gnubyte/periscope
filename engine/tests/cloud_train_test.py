"""Tests for packs/cloud_train.py (the provider-independent core) and the cloud_providers registry.

    cd engine && python -W ignore -m unittest tests/cloud_train_test.py -v

Everything runs offline against FakeProvider below: an in-memory "cloud" that records what it was sent. It
deliberately echoes the credential back in its job ids, status messages, logs and errors, so the tests can prove the
core scrubs secrets before anything is written or raised.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import stat
import sys
import tempfile
import textwrap
import traceback
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from periscope.packs import cloud_providers as registry  # noqa: E402
from periscope.packs import cloud_train as ct  # noqa: E402

SECRET = "sk-FAKE-very-secret-token-0123456789"
ACCOUNT = "acct-periscope"


# ============================================================================================ the fake provider


class FakeCloud:
    """The fake service's state, shared by every FakeProvider instance (the core makes a new one per call)."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.received: list[dict] = []      # one entry per submit: the files it got
        self.jobs: dict[str, dict] = {}
        self.deleted: list[str] = []
        self.fail_submit = False
        self.fail_status = False
        self.supported = True
        self.adapter_kind = "attention"     # what fetch writes: attention | experts | hosted | names-only
        self.stage_copy = None              # None | "unmarked" | "marked": plan sends a converted copy instead
        self.counter = 0
        self.stamp = None                   # a time stamp the plan puts in the destination's name (like Fireworks)
        self.generated = None               # None | "hashed" | "unhashed": plan adds a file it makes at submit time
        self.plan_echo = None               # None | "raise" | "why" | "notes": plan reads the key and echoes it
        self.home_file = None               # None | "data/manifest.json" | "data" ...: plan also uploads this
        self.home_copy = False              # plan uploads a copy made from data/heldout.json
        self.consent_warnings = None        # plan["consent_warnings"] the fake returns
        self.base_model_id = "fake/qwen4"
        self.contacts: list[tuple] = []     # (method, base_url, had credentials) for every call after submit


CLOUD = FakeCloud()


def write_safetensors(path: Path, names: list[str]) -> None:
    """A minimal valid .safetensors file: 8-byte header length, JSON header, then the tensor bytes (f32 1x1)."""
    header, offset = {}, 0
    for n in names:
        header[n] = {"dtype": "F32", "shape": [1, 1], "data_offsets": [offset, offset + 4]}
        offset += 4
    header["__metadata__"] = {"format": "pt"}
    raw = json.dumps(header).encode()
    raw += b" " * (-len(raw) % 8)
    path.write_bytes(len(raw).to_bytes(8, "little") + raw + b"\0" * offset)


@registry.register
class FakeProvider:
    name = "fake"
    title = "Fake Cloud"
    key_env = ("FAKE_API_KEY", "FAKE_ACCOUNT_ID")
    docs = ["https://example.invalid/docs"]

    def __init__(self, base_url=None, client=None, runner=None, **cfg):
        self.base_url = base_url or "https://fake.invalid/v1"
        self.cfg = cfg

    def check(self, creds):
        return {"ok": True, "problems": [], "account": f"{creds.get('FAKE_ACCOUNT_ID')} via {creds.get('FAKE_API_KEY')}"}

    def models(self, creds):
        return [{"id": "fake/qwen4", "name": "Qwen4 35B A3B", "lora": {"max_rank": 64, "targets": ["q_proj"]},
                 "context": 32768, "auth": creds.get("FAKE_API_KEY")}]

    def plan(self, recipe, recipe_dir, options):
        if CLOUD.plan_echo:                 # what the real providers do: read the saved key while planning
            key = ct.credentials(self.name).get("FAKE_API_KEY")
            if CLOUD.plan_echo == "raise":
                raise RuntimeError(f"GET {self.base_url}/models?api_key={key} -> 401")
            if CLOUD.plan_echo == "why":
                return {"supported": False, "why": f"401 Unauthorized for key {key}", "uploads": []}
        if not CLOUD.supported:
            return {"supported": False, "why": "this fake can't train GLM", "uploads": []}
        to = "private bucket you/periscope-data"
        if options.get("host"):              # like the SSH provider: the destination follows an option
            to = f"{options['host']}:~/periscope-jobs/x"
        if CLOUD.stamp:                     # like Fireworks: every plan names the dataset afresh
            to += f" as dataset pscope-x-{CLOUD.stamp}"
        if CLOUD.stage_copy:                # a provider that converts train.jsonl and uploads only the copy
            staged = Path(recipe_dir) / "cloud" / "fake" / "train.fake.jsonl"
            staged.parent.mkdir(parents=True, exist_ok=True)
            staged.write_text((Path(recipe_dir) / "data" / "train.jsonl").read_text().upper())
            up = {"path": str(staged), "bytes": staged.stat().st_size, "what": "2 chats in Fake's format", "to": to}
            if CLOUD.stage_copy == "marked":
                up["from"] = "data/train.jsonl"
            return {"supported": True, "uploads": [up], "keeps_data_until": "Fake deletes files after 30 days"}
        uploads = [{"path": "data/train.jsonl", "bytes": 0, "what": "training examples", "to": to},
                   {"path": str(Path(recipe_dir) / "data" / "prefs.jsonl"), "bytes": 0,
                    "what": "training examples", "to": to},
                   {"path": "train_lora.py", "bytes": 0, "what": "training script", "to": to}]
        if CLOUD.home_file:                 # a careless provider sending a file that must stay home
            uploads.append({"path": CLOUD.home_file, "bytes": 0, "what": "data notes", "to": to})
        if CLOUD.home_copy:                 # ... or a converted copy of one, marked with where it came from
            uploads.append({"path": "cloud/fake/heldout.fake.json", "from": "data/heldout.json", "bytes": 0,
                            "generated": True, "sha256": "0" * 64, "what": "held-out tests", "to": to})
        if CLOUD.generated:                 # like hf_jobs' periscope_job.json: made at submit, hashed here
            cfg = json.dumps({"options": options, "to": to}, sort_keys=True).encode()
            uploads.append({"path": "periscope_job.json", "bytes": len(cfg), "what": "job settings", "to": to,
                            "generated": True,
                            "sha256": hashlib.sha256(cfg).hexdigest() if CLOUD.generated == "hashed" else None})
        notes = [f"planned with {ct.credentials(self.name).get('FAKE_API_KEY')}"] if CLOUD.plan_echo == "notes" else []
        extra = {"consent_warnings": CLOUD.consent_warnings} if CLOUD.consent_warnings is not None else {}
        return {**extra, "supported": True, "why": "", "base_model_id": CLOUD.base_model_id,
                "hardware": options.get("flavor", "h100"),
                "estimate": {"gpu_hours": 1.0}, "uploads": uploads,
                "downloads": ["adapter"], "targets": ["q_proj", "v_proj"], "notes": notes,
                "keeps_data_until": "until you run forget"}

    def submit(self, recipe_dir, plan, creds, options):
        if CLOUD.fail_submit:
            raise RuntimeError(f"401 Unauthorized for key {creds['FAKE_API_KEY']}")
        CLOUD.counter += 1
        job_id = f"jobs/{CLOUD.counter}"
        files = {}
        for u in plan["uploads"]:
            if u.get("generated"):
                files[u["path"]] = u.get("sha256")
                continue
            p = Path(u["path"]) if Path(u["path"]).is_absolute() else Path(recipe_dir) / u["path"]
            files[u["path"]] = hashlib.sha256(p.read_bytes()).hexdigest()
        CLOUD.received.append({"job_id": job_id, "files": files, "consent": options.get("consent")})
        CLOUD.jobs[job_id] = {"state": "queued"}
        # A careless provider echoing the key into the record: the core must scrub it.
        return {"provider": "fake", "job_id": job_id, "created": "2026-12-21T00:00:00Z", "output_name": "fake-out",
                "remote": {"dataset": "ds-1", "account": creds["FAKE_ACCOUNT_ID"],
                           "debug_url": f"{self.base_url}/jobs?key={creds['FAKE_API_KEY']}"}}

    def status(self, job, creds):
        CLOUD.contacts.append(("status", self.base_url, bool(creds.get("FAKE_API_KEY"))))
        if CLOUD.fail_status:
            raise ConnectionError(f"GET {self.base_url}/jobs/{job['job_id']}?api_key={creds['FAKE_API_KEY']} timed out")
        st = CLOUD.jobs[job["job_id"]]
        assert job["output_name"] == "fake-out" and job["remote"]["dataset"] == "ds-1"   # what submit kept
        return {"state": st["state"], "progress": 0.5 if st["state"] == "running" else None,
                "message": f"running with token {creds['FAKE_API_KEY']}", "raw": {"auth": creds["FAKE_API_KEY"]}}

    def logs(self, job, creds, tail=200):
        CLOUD.contacts.append(("logs", self.base_url, bool(creds.get("FAKE_API_KEY"))))
        return f"step 1 loss 2.0\nusing Authorization: Bearer {creds['FAKE_API_KEY']}\nstep 2 loss 1.5\n"

    def fetch(self, job, creds, dest):
        CLOUD.contacts.append(("fetch", self.base_url, bool(creds.get("FAKE_API_KEY"))))
        kind = CLOUD.adapter_kind
        if kind == "hosted":
            return {"adapter_dir": None, "merged_dir": None, "files": [],
                    "target_modules": [],
                    "note": "This variant stays hosted at Fake Cloud; use it through their API, or train elsewhere "
                            "to keep the weights."}
        ad = Path(dest) / "adapter"
        ad.mkdir(parents=True, exist_ok=True)
        if kind == "experts":
            tm = ["q_proj", "v_proj", "gate_proj", "up_proj", "down_proj"]
            names = ["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                     "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                     "base_model.model.model.layers.0.mlp.experts.0.gate_proj.lora_A.weight",
                     "base_model.model.model.layers.0.mlp.experts.0.gate_proj.lora_B.weight"]
        else:
            tm = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z"]
            names = ["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                     "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                     "base_model.model.model.layers.1.linear_attn.in_proj_qkv.lora_A.weight",
                     "base_model.model.model.layers.1.linear_attn.in_proj_qkv.lora_B.weight",
                     "base_model.model.model.layers.1.mlp.shared_expert.gate_proj.lora_A.weight",
                     "base_model.model.model.layers.1.mlp.shared_expert.gate_proj.lora_B.weight"]
        (ad / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": 16, "lora_alpha": 32,
                                                            "target_modules": tm}))
        if kind != "names-only":
            write_safetensors(ad / "adapter_model.safetensors", names)
        return {"adapter_dir": str(ad), "merged_dir": None, "files": ["adapter/adapter_config.json"],
                "target_modules": [], "note": f"downloaded with {creds['FAKE_API_KEY']}"}

    def cancel(self, job, creds):
        CLOUD.contacts.append(("cancel", self.base_url, bool(creds.get("FAKE_API_KEY"))))
        CLOUD.jobs[job["job_id"]]["state"] = "cancelled"
        return {"state": "cancelled", "message": "cancelled"}

    def forget(self, job, creds):
        CLOUD.contacts.append(("forget", self.base_url, bool(creds.get("FAKE_API_KEY"))))
        CLOUD.deleted.append(job["job_id"])
        return {"deleted": ["dataset ds-1"], "kept": ["job log (the API has no delete)"],
                "note": f"logs stay; key {creds['FAKE_API_KEY']}"}


# ============================================================================================ fixtures


def make_recipe(root: Path, arch: str = "qwen4", private: bool = False, epochs=2, rows=None) -> Path:
    d = root / "pack" / "lora" / f"godot-{arch}"
    (d / "data").mkdir(parents=True)
    base_hf = {"qwen4": "/models/Qwen4-35B-A3B", "glm": "/models/GLM-5.3-Flash"}.get(arch, "/models/other")
    recipe = {"format": "lora-recipe/1", "slug": f"godot-{arch}", "model": arch, "base_hf": base_hf,
              "packs": ["godot-4-8-official-docs", "game-feel"], "history": []}
    if arch == "qwen4":
        recipe["base_gguf"] = "/models/Qwen4-35B-A3B-UD-Q4_K_XL.gguf"
    if epochs is not None:
        recipe["hyperparameters"] = {"epochs": epochs, "lora_r": 16}
    (d / "recipe.json").write_text(json.dumps(recipe, indent=1))
    rows = rows if rows is not None else [
        {"messages": [{"role": "user", "content": "a" * 100}, {"role": "assistant", "content": "b" * 250}]},
        {"messages": [{"role": "system", "content": "c" * 50}, {"role": "user", "content": "d" * 300},
                      {"role": "assistant", "content": "e" * 350}]},
    ]
    (d / "data" / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    (d / "data" / "prefs.jsonl").write_text(json.dumps({"prompt": [{"role": "user", "content": "p"}],
                                                       "chosen": [{"role": "assistant", "content": "c"}],
                                                       "rejected": [{"role": "assistant", "content": "r"}]}) + "\n")
    (d / "data" / "heldout.json").write_text(json.dumps({"probes": [{"q": "the held-out question"}]}))
    manifest = {"format": "training-export/1", "private": private, "local_only": "Written to this folder only; "
                "nothing was uploaded anywhere.",
                "packs": [{"key": "godot-4-8-official-docs", "personal_copy": False},
                          {"key": "game-feel", "personal_copy": private,
                           **({"books": ["The Art of Game Feel", "Juice It"]} if private else {})}]}
    (d / "data" / "manifest.json").write_text(json.dumps(manifest))
    (d / "train_lora.py").write_text("print('train')\n")
    return d


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="cloud-train-test-"))
        self.data = self.tmp / "data"
        env = {k: v for k, v in os.environ.items() if not k.startswith("FAKE_")}
        env["PERISCOPE_DATA"] = str(self.data)
        self.env = mock.patch.dict(os.environ, env, clear=True)
        self.env.start()
        CLOUD.reset()
        registry.REGISTRY["fake"] = FakeProvider
        registry.reset()
        ct._WARNED_FOREIGN.clear()

    def tearDown(self):
        self.env.stop()
        import shutil
        shutil.rmtree(self.tmp, ignore_errors=True)

    def login(self):
        os.environ["FAKE_API_KEY"] = SECRET
        os.environ["FAKE_ACCOUNT_ID"] = ACCOUNT

    def consent(self, recipe, private_ok=False, options=None):
        plan = ct.plan_job(recipe, "fake", dict(options or {}))
        return ct.consent_for(plan, uploads_ok=True, private_data_ok=private_ok)


# ============================================================================================ consent


class ConsentTest(Base):
    def test_the_checked_consent_reaches_the_provider_but_not_the_record(self):
        self.login()
        d = make_recipe(self.tmp, private=True)
        plan = ct.plan_job(d, "fake", {"flavor": "h100"})
        rec = ct.submit_job(d, "fake", {"flavor": "h100"}, ct.consent_for(plan, uploads_ok=True, private_data_ok=True))
        got = CLOUD.received[-1]["consent"]
        self.assertEqual((got["provider"], got["uploads_ok"], got["private_data_ok"]), ("fake", True, True))
        self.assertEqual(got["uploads"], plan["consent"]["uploads"])      # the files you agreed to, with sha256
        self.assertNotIn("consent", rec["options"])
        self.assertEqual(rec["options"], {"flavor": "h100"})
        stored = json.loads(Path(rec["record_path"]).read_text())
        self.assertNotIn("uploads_ok", json.dumps(stored["options"]))
        # A bare CLI consent is passed on as given, with the core's normalised answers.
        d2 = make_recipe(self.tmp / "two")
        ct.submit_job(d2, "fake", {}, {"provider": "fake", "uploads_ok": True, "private_data_ok": "yes"})
        self.assertEqual(CLOUD.received[-1]["consent"], {"provider": "fake", "uploads_ok": True,
                                                         "private_data_ok": False})

    def test_plan_has_plain_consent_sentence(self):
        d = make_recipe(self.tmp, private=True)
        plan = ct.plan_job(d, "fake", {})
        c = plan["consent"]
        self.assertEqual(c["provider"], "fake")
        self.assertTrue(c["private_data"])
        self.assertEqual(c["private_books"], ["The Art of Game Feel", "Juice It"])
        self.assertIs(c["uploads_ok"], False)
        self.assertEqual(len(c["uploads"]), 3)
        self.assertEqual({u["path"] for u in c["uploads"]}, {"data/train.jsonl", "data/prefs.jsonl", "train_lora.py"})
        text = c["text"]
        self.assertTrue(text.startswith("This uploads 3 files ("), text)
        self.assertIn("of training examples, including text from 2 books you own", text)
        self.assertIn("of training script", text)
        self.assertIn("to Fake Cloud (private bucket you/periscope-data)", text)
        self.assertIn("They stay there until you run forget.", text)
        self.assertIn("second, separate yes", text)
        data_bytes = sum((d / "data" / f).stat().st_size for f in ("train.jsonl", "prefs.jsonl"))
        self.assertIn(ct.human_bytes(data_bytes), text)
        # what stays home is said in the sentence itself, and listed
        self.assertEqual(c["kept_home"], ["data/heldout.json", "data/manifest.json"])
        self.assertIn("Kept on this machine, not sent: data/heldout.json, data/manifest.json.", text)

    def test_one_file_is_it_not_they(self):
        files = [{"path": "data/train.jsonl", "bytes": 10, "what": "x"}]
        t = ct.consent_text("Fake", files, True, [], None)
        self.assertIn("It stays there until you run forget.", t)
        self.assertIn("Because it includes text from books you own, sending it needs", t)
        t = ct.consent_text("Fake", files + [{"path": "train_lora.py", "bytes": 5, "what": "script"}], True, [],
                            "until you delete it", private_why="data/manifest.json is missing")
        self.assertIn("They stay there until you delete it.", t)
        self.assertIn("Because they may include text", t)

    def test_many_destinations_in_one_folder_read_as_that_folder(self):
        """The SSH provider names every file's path on the box; the sentence names the folder once (the binding still
        compares every destination)."""
        to = "root@gpu-box:~/periscope-jobs/godot-<UTC time of submit>/"
        files = [{"path": n, "bytes": 1, "what": "x", "to": to + n} for n in ("README.md", "data/train.jsonl",
                                                                              "train_lora.py")]
        t = ct.consent_text("Any GPU machine over SSH", files, False, [], None)
        self.assertIn(f"(3 files into {to})", t)
        self.assertNotIn("README.md", t)
        hosts = [{"path": "a", "bytes": 1, "to": f"https://{h}.example/x"} for h in "abc"]
        self.assertIn("https://a.example/x; https://b.example/x; https://c.example/x",
                      ct.consent_text("T", hosts, False, [], None))

    def test_converted_copy_outside_data_still_needs_second_yes(self):
        self.login()
        d = make_recipe(self.tmp, private=True)
        CLOUD.stage_copy = "unmarked"
        c = ct.plan_job(d, "fake", {})["consent"]
        self.assertTrue(c["private_data"])
        self.assertEqual(c["uploads"][0]["path"], "cloud/fake/train.fake.jsonl")
        self.assertRegex(c["text"], r"^This uploads 1 file \([\d.]+ (bytes|KB) of 2 chats in Fake's format\), "
                                    r"including text from 2 books you own, to Fake Cloud \(private bucket")
        self.assertIn("Fake deletes files after 30 days.", c["text"])
        with self.assertRaises(ct.ConsentError):
            ct.submit_job(d, "fake", {}, {"provider": "fake", "uploads_ok": True})
        self.assertEqual(CLOUD.received, [])
        CLOUD.stage_copy = "marked"
        c = ct.plan_job(d, "fake", {})["consent"]
        self.assertEqual(c["uploads"][0]["from"], "data/train.jsonl")
        self.assertIn("of training examples, including text from 2 books you own)", c["text"])

    def test_public_data_sentence_has_no_books(self):
        d = make_recipe(self.tmp, private=False)
        c = ct.plan_job(d, "fake", {})["consent"]
        self.assertFalse(c["private_data"])
        self.assertNotIn("books", c["text"])
        self.assertNotIn("second, separate yes", c["text"])

    def test_refusals_send_nothing(self):
        self.login()
        d = make_recipe(self.tmp, private=True)
        plan = ct.plan_job(d, "fake", {})
        cases = {
            "missing": None,
            "empty": {},
            "not exactly true": {"provider": "fake", "uploads_ok": "yes", "private_data_ok": True},
            "wrong provider": {"provider": "together", "uploads_ok": True, "private_data_ok": True},
            "no second opt-in for books": {"provider": "fake", "uploads_ok": True},
            "second opt-in not exactly true": {"provider": "fake", "uploads_ok": True, "private_data_ok": 1},
            "plan consent never answered": plan["consent"],
        }
        for why, consent in cases.items():
            with self.subTest(why):
                with self.assertRaises(ct.ConsentError) as cm:
                    ct.submit_job(d, "fake", {}, consent)
                self.assertIn("Nothing was sent", str(cm.exception))
        self.assertEqual(CLOUD.received, [])
        self.assertFalse((d / "cloud" / "uploads.json").exists())
        self.assertFalse((d / "cloud" / "jobs").exists())
        msg = ""
        try:
            ct.submit_job(d, "fake", {}, {"provider": "fake", "uploads_ok": True})
        except ct.ConsentError as e:
            msg = str(e)
        self.assertIn("The Art of Game Feel", msg)
        self.assertIn("--allow-private-data", msg)

    def test_private_data_with_both_yeses_goes(self):
        self.login()
        d = make_recipe(self.tmp, private=True)
        job = ct.submit_job(d, "fake", {}, self.consent(d, private_ok=True))
        self.assertEqual(job["job_id"], "jobs/1")
        self.assertEqual(len(CLOUD.received), 1)

    def test_changed_files_after_consent_refused(self):
        self.login()
        d = make_recipe(self.tmp)
        consent = self.consent(d)
        with open(d / "data" / "train.jsonl", "a") as fh:
            fh.write(json.dumps({"messages": [{"role": "user", "content": "new"}]}) + "\n")
        with self.assertRaises(ct.ConsentError) as cm:
            ct.submit_job(d, "fake", {}, consent)
        self.assertIn("changed since you agreed", str(cm.exception))
        self.assertEqual(CLOUD.received, [])

    def test_unsupported_plan_refused(self):
        self.login()
        CLOUD.supported = False
        d = make_recipe(self.tmp)
        plan = ct.plan_job(d, "fake", {})
        self.assertEqual(plan["consent"]["text"], "Fake Cloud can't train this recipe: this fake can't train GLM. "
                                                  "Nothing would be uploaded.")
        with self.assertRaises(ct.CloudError) as cm:
            ct.submit_job(d, "fake", {}, {"provider": "fake", "uploads_ok": True})
        self.assertIn("Nothing was sent", str(cm.exception))
        self.assertEqual(CLOUD.received, [])

    def test_missing_credentials_named_not_valued(self):
        d = make_recipe(self.tmp)
        with self.assertRaises(ct.CloudError) as cm:
            ct.submit_job(d, "fake", {}, self.consent(d))
        self.assertIn("FAKE_API_KEY", str(cm.exception))
        self.assertIn("Nothing was sent", str(cm.exception))
        self.assertEqual(CLOUD.received, [])


# ============================================================================================ ledger and records


class LedgerAndRecordTest(Base):
    def test_ledger_has_every_file_with_its_hash(self):
        self.login()
        d = make_recipe(self.tmp, private=True)
        job = ct.submit_job(d, "fake", {"flavor": "h100"}, self.consent(d, private_ok=True, options={"flavor": "h100"}))
        ledger = json.loads((d / "cloud" / "uploads.json").read_text())
        self.assertEqual(ledger["format"], ct.FORMAT_LEDGER)
        self.assertEqual(len(ledger["uploads"]), 1)
        e = ledger["uploads"][0]
        self.assertEqual((e["provider"], e["job_id"], e["status"]), ("fake", "jobs/1", "submitted"))
        self.assertTrue(e["when"].endswith("Z"))
        self.assertTrue(e["private_data"])
        self.assertTrue(e["consent"]["private_data_ok"])
        self.assertIn("This uploads 3 files", e["consent"]["text"])
        self.assertEqual(e["to"], ["private bucket you/periscope-data"])
        by_path = {f["path"]: f for f in e["files"]}
        self.assertNotIn("data/manifest.json", by_path)
        self.assertEqual(e["kept_home"], ["data/heldout.json", "data/manifest.json"])
        for rel in ("data/train.jsonl", "data/prefs.jsonl", "train_lora.py"):
            raw = (d / rel).read_bytes()
            self.assertEqual(by_path[rel]["sha256"], hashlib.sha256(raw).hexdigest(), rel)
            self.assertEqual(by_path[rel]["bytes"], len(raw))
        # The hashes recorded are those of what the fake cloud actually received.
        self.assertEqual(CLOUD.received[0]["files"]["data/train.jsonl"], by_path["data/train.jsonl"]["sha256"])
        self.assertEqual(e["record"], "cloud/jobs/fake-jobs_1.json")
        self.assertEqual(job["uploads_entry"], e["id"])

    def test_failed_submit_is_in_the_ledger(self):
        self.login()
        d = make_recipe(self.tmp)
        CLOUD.fail_submit = True
        with self.assertRaises(ct.CloudError):
            ct.submit_job(d, "fake", {}, self.consent(d))
        e = json.loads((d / "cloud" / "uploads.json").read_text())["uploads"][0]
        self.assertEqual(e["status"], "failed")
        self.assertIsNone(e["job_id"])
        self.assertIn("may already have reached the provider", e["note"])
        self.assertFalse((d / "cloud" / "jobs").exists())

    def test_job_record_round_trip(self):
        self.login()
        d = make_recipe(self.tmp)
        job = ct.submit_job(d, "fake", {"flavor": "h100"}, self.consent(d, options={"flavor": "h100"}))
        path = d / "cloud" / "jobs" / "fake-jobs_1.json"
        self.assertTrue(path.is_file())
        on_disk = json.loads(path.read_text())
        self.assertEqual(on_disk["format"], ct.FORMAT_JOB)
        self.assertEqual(on_disk["job_id"], "jobs/1")
        self.assertEqual(on_disk["remote"]["dataset"], "ds-1")
        self.assertEqual(on_disk["remote"]["account"], ACCOUNT)      # not a secret: kept so status can find the job
        self.assertEqual(on_disk["arch"], "qwen4")
        self.assertEqual(on_disk["plan"]["base_model_id"], "fake/qwen4")
        self.assertEqual(on_disk["options"], {"flavor": "h100"})
        # Found again by the record, its path, its id and '<provider>-<id>'.
        for ref in (job, str(path), "jobs/1", "fake-jobs_1", "fake-jobs/1"):
            with self.subTest(ref=str(ref)[:40]):
                rec, p = ct.load_job(ref)
                self.assertEqual((rec["job_id"], p.resolve()), ("jobs/1", path.resolve()))
        with self.assertRaises(ct.CloudError):
            ct.load_job("nope")
        # Status updates the record's state and history.
        CLOUD.jobs["jobs/1"]["state"] = "running"
        st = ct.job_status("jobs/1")
        self.assertEqual((st["state"], st["progress"]), ("running", 0.5))
        rec, _ = ct.load_job(str(path))
        self.assertEqual(rec["state"], "running")
        self.assertEqual(rec["last_status"]["state"], "running")
        self.assertIn("state running", [h["what"] for h in rec["history"]])
        # recipe.json history
        hist = json.loads((d / "recipe.json").read_text())["history"]
        self.assertEqual(hist[-1]["what"], "cloud submit")
        self.assertEqual(hist[-1]["job_id"], "jobs/1")
        # list_jobs: from the index, and by scanning a pack root
        jobs = ct.list_jobs()
        self.assertEqual([(j["provider"], j["job_id"], j["state"]) for j in jobs], [("fake", "jobs/1", "running")])
        self.assertTrue(jobs[0]["trusted"])
        self.assertFalse(jobs[0]["foreign"])
        (self.data / ct.INDEX_FILE).unlink()
        self.assertEqual(ct.list_jobs(), [])
        with self.assertLogs("periscope.packs.cloud_train", level="WARNING"):
            scanned = ct.list_jobs(store=self.tmp)
        self.assertEqual([j["job_id"] for j in scanned], ["jobs/1"])
        self.assertTrue(scanned[0]["foreign"])           # no longer in the index: listed, but not acted on
        with self.assertRaises(ct.ForeignJobError):
            ct.job_status(str(path))

    def test_fetch_cancel_forget(self):
        self.login()
        d = make_recipe(self.tmp)
        job = ct.submit_job(d, "fake", {}, self.consent(d))
        CLOUD.jobs["jobs/1"]["state"] = "succeeded"
        got = ct.fetch_job(job)
        dest = d / "cloud" / "results" / "fake-jobs_1"
        self.assertEqual(Path(got["dest"]), dest)
        self.assertEqual(Path(got["adapter_dir"]), dest / "adapter")
        self.assertEqual(got["target_modules"], sorted(["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv",
                                                        "in_proj_z"]))
        self.assertFalse(got["parts"]["touches_experts"])
        self.assertTrue(got["next_steps"])
        rec, _ = ct.load_job(job)
        self.assertEqual(rec["fetched"]["adapter_dir"], "cloud/results/fake-jobs_1/adapter")
        self.assertEqual(rec["fetched"]["files"], ["cloud/results/fake-jobs_1/adapter/adapter_config.json"])
        res = ct.cancel_job(job)
        self.assertEqual(res["state"], "cancelled")
        self.assertEqual(ct.load_job(job)[0]["state"], "cancelled")
        res = ct.forget_job(job)
        self.assertEqual(res["deleted"], ["dataset ds-1"])
        self.assertEqual(res["kept"], ["job log (the API has no delete)"])
        self.assertEqual(CLOUD.deleted, ["jobs/1"])
        e = json.loads((d / "cloud" / "uploads.json").read_text())["uploads"][0]
        self.assertEqual(e["forgotten"]["deleted"], ["dataset ds-1"])
        self.assertEqual(e["forgotten"]["kept"], ["job log (the API has no delete)"])
        self.assertEqual(ct.load_job(job)[0]["forgotten"]["kept"], ["job log (the API has no delete)"])
        whats = [h["what"] for h in json.loads((d / "recipe.json").read_text())["history"]]
        self.assertEqual(whats, ["cloud submit", "cloud fetch", "cloud forget"])

    def test_recipe_history_kept_when_other_fields_exist(self):
        self.login()
        d = make_recipe(self.tmp)
        r = json.loads((d / "recipe.json").read_text())
        r["history"] = [{"at": "2026-12-01T00:00:00Z", "what": "eval"}]
        r["custom"] = {"kept": True}
        (d / "recipe.json").write_text(json.dumps(r))
        ct.submit_job(d, "fake", {}, self.consent(d))
        r2 = json.loads((d / "recipe.json").read_text())
        self.assertEqual([h["what"] for h in r2["history"]], ["eval", "cloud submit"])
        self.assertEqual(r2["custom"], {"kept": True})


# ============================================================================================ secrets


class SecretsTest(Base):
    def scan(self, *roots) -> list[str]:
        hits = []
        for root in roots:
            for f in Path(root).rglob("*"):
                if f.is_file() and f.name != ct.CREDENTIALS_FILE and SECRET.encode() in f.read_bytes():
                    hits.append(str(f))
        return hits

    def test_credentials_never_in_records_logs_or_errors(self):
        self.login()
        d = make_recipe(self.tmp, private=True)
        job = ct.submit_job(d, "fake", {}, self.consent(d, private_ok=True))
        self.assertNotIn(SECRET, json.dumps(job))
        self.assertIn("key=***", job["remote"]["debug_url"])
        CLOUD.jobs["jobs/1"]["state"] = "running"
        st = ct.job_status(job)
        self.assertNotIn(SECRET, json.dumps(st))
        self.assertEqual(st["message"], "running with token ***")
        logs = ct.job_logs(job)
        self.assertNotIn(SECRET, logs)
        self.assertIn("Bearer ***", logs)
        got = ct.fetch_job(job)
        self.assertNotIn(SECRET, json.dumps(got))
        ct.cancel_job(job)
        self.assertNotIn(SECRET, json.dumps(ct.forget_job(job)))
        self.assertNotIn(SECRET, json.dumps(ct.check_provider("fake")))
        self.assertNotIn(SECRET, json.dumps(ct.provider_models("fake")))
        self.assertNotIn(SECRET, json.dumps(ct.providers()))
        # Errors: the provider's exception text holds the key; what reaches the caller doesn't.
        CLOUD.fail_status = True
        with self.assertRaises(ct.CloudError) as cm:
            ct.job_status(job)
        shown = "".join(traceback.format_exception(type(cm.exception), cm.exception, cm.exception.__traceback__))
        self.assertNotIn(SECRET, shown)
        self.assertIn("api_key=***", str(cm.exception))
        CLOUD.fail_submit = True
        with self.assertRaises(ct.CloudError) as cm:
            ct.submit_job(d, "fake", {}, self.consent(d, private_ok=True))
        shown = "".join(traceback.format_exception(type(cm.exception), cm.exception, cm.exception.__traceback__))
        self.assertNotIn(SECRET, shown)
        self.assertIn("401 Unauthorized for key ***", str(cm.exception))
        # Nothing written anywhere holds it: recipe folder (records, ledger, history, results) and data folder.
        self.assertEqual(self.scan(self.tmp), [])

    def test_saved_credentials_stay_in_their_file(self):
        ct.save_credentials("fake", {"FAKE_API_KEY": SECRET, "FAKE_ACCOUNT_ID": ACCOUNT})
        d = make_recipe(self.tmp)
        ct.submit_job(d, "fake", {}, self.consent(d))
        ct.job_logs("jobs/1")
        cred = self.data / ct.CREDENTIALS_FILE
        self.assertIn(SECRET, cred.read_text())
        self.assertEqual(self.scan(self.tmp), [])


class RedactorTest(unittest.TestCase):
    def test_plain_and_url_encoded_values(self):
        red = ct.Redactor(["tok+en/with=chars", "abc", None])
        self.assertEqual(red.text("a tok+en/with=chars b"), "a *** b")
        self.assertEqual(red.text("?key=tok%2Ben%2Fwith%3Dchars&x=1"), "?key=***&x=1")
        self.assertEqual(red.text("abc stays (too short to be a secret)"), "abc stays (too short to be a secret)")
        self.assertEqual(red.obj({"k": ["tok+en/with=chars", 3], "tok+en/with=chars": None}),
                         {"k": ["***", 3], "***": None})
        names = ct._secret_names("fake", {"FAKE_API_KEY": "x", "FAKE_ACCOUNT_ID": "y", "HF_TOKEN": "z",
                                          "SSH_KEY_PATH": "/k"})
        self.assertEqual(sorted(names), ["FAKE_API_KEY", "HF_TOKEN"])


class CredentialsTest(Base):
    def test_save_is_0600_and_env_wins(self):
        out = ct.save_credentials("fake", {"FAKE_API_KEY": "file-key-123456", "FAKE_ACCOUNT_ID": "file-acct"})
        self.assertEqual(out["saved"], ["FAKE_ACCOUNT_ID", "FAKE_API_KEY"])
        self.assertNotIn("file-key-123456", json.dumps(out))
        p = self.data / "credentials.json"
        self.assertEqual(Path(out["path"]), p)                       # $PERISCOPE_DATA respected
        self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o600)
        self.assertEqual(stat.S_IMODE(self.data.stat().st_mode), 0o700)   # made here, so private
        self.assertEqual(ct.credentials("fake"), {"FAKE_API_KEY": "file-key-123456", "FAKE_ACCOUNT_ID": "file-acct"})
        self.assertEqual(ct.credential_sources("fake"), {"FAKE_API_KEY": "file", "FAKE_ACCOUNT_ID": "file"})
        os.environ["FAKE_API_KEY"] = "env-key-654321"
        self.assertEqual(ct.credentials("fake")["FAKE_API_KEY"], "env-key-654321")
        self.assertEqual(ct.credential_sources("fake")["FAKE_API_KEY"], "env")
        fake = next(p for p in ct.providers() if p["name"] == "fake")
        self.assertTrue(fake["configured"])
        self.assertEqual(fake["key_env"], ["FAKE_API_KEY", "FAKE_ACCOUNT_ID"])
        # Removing a key, other providers' sections untouched.
        ct.save_credentials("together", {"TOGETHER_API_KEY": "tg-123456"})
        out = ct.save_credentials("fake", {"FAKE_ACCOUNT_ID": None})
        self.assertEqual(out["removed"], ["FAKE_ACCOUNT_ID"])
        data = json.loads(p.read_text())
        self.assertEqual(data["together"], {"TOGETHER_API_KEY": "tg-123456"})
        self.assertEqual(data["fake"], {"FAKE_API_KEY": "file-key-123456"})
        self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o600)

    def test_loose_file_is_tightened_and_unknown_provider_refused(self):
        self.data.mkdir(parents=True)
        p = self.data / "credentials.json"
        p.write_text(json.dumps({"fake": {"FAKE_API_KEY": "abcdef123"}}))
        os.chmod(p, 0o644)
        with self.assertLogs("periscope.packs.cloud_train", level="WARNING") as logs:
            self.assertEqual(ct.credentials("fake")["FAKE_API_KEY"], "abcdef123")
        self.assertEqual(stat.S_IMODE(p.stat().st_mode), 0o600)
        self.assertNotIn("abcdef123", "\n".join(logs.output))
        with self.assertRaises(ct.UnknownProvider):
            ct.save_credentials("no-such-cloud", {"X_TOKEN": "y"})

    def test_unreadable_file_error_has_no_content(self):
        self.data.mkdir(parents=True)
        (self.data / "credentials.json").write_text('{"fake": {"FAKE_API_KEY": "half-written-secret')
        os.chmod(self.data / "credentials.json", 0o600)
        with self.assertRaises(ct.CloudError) as cm:
            ct.credentials("fake")
        self.assertNotIn("half-written-secret", str(cm.exception))


# ============================================================================================ estimate


class EstimateTest(Base):
    def test_math_and_assumptions(self):
        d = make_recipe(self.tmp)            # 1,050 characters of message text, 2 rows, epochs 2 in the recipe
        est = ct.estimate(d, 56e9, 3.8e9, gpu="H100-80GB")
        self.assertEqual(est["chars"], 1050)
        self.assertEqual(est["tokens"], 300)            # 1050 / 3.5
        self.assertEqual(est["rows"], 2)
        self.assertEqual((est["epochs"], est["epochs_from"]), (2.0, "recipe.json hyperparameters.epochs"))
        flops = 6 * 3.8e9 * 300 * 2                                         # time: the 3.8B active parameters
        self.assertAlmostEqual(est["flops"], flops)
        eff = 989 * ct.UTILIZATION
        self.assertAlmostEqual(est["gpu_spec"]["effective_tflops"], round(eff, 1))
        self.assertAlmostEqual(est["gpu_hours"], flops / (round(eff, 1) * 1e12) / 3600)
        self.assertAlmostEqual(est["memory_gb"], 56e9 * 2 * 1.2 / 1e9)     # 134.4 GB: the PLE table counts
        self.assertEqual(est["min_gpus"], 2)                                # two 80 GB cards
        self.assertEqual(est["by_gpu"]["H200-141GB"]["min_gpus"], 1)
        self.assertEqual(est["by_gpu"]["A10G-24GB"]["min_gpus"], 6)
        # Qwen4's published counts, so its split is known: 35B main + 20.5B PLE table, both figures given
        self.assertEqual((est["params_main"], est["params_ple"], est["ple_offload"]), (35e9, 20.5e9, False))
        self.assertAlmostEqual(est["memory_options"]["ple_on_gpu"], 134.4)
        self.assertAlmostEqual(est["memory_options"]["ple_offload"], 84.0)
        self.assertAlmostEqual(est["wall_hours"], est["gpu_hours"] / 2)
        for gpu in ("H100-80GB", "H200-141GB", "B200-180GB", "A100-80GB", "L40S-48GB", "A10G-24GB"):
            self.assertIn(gpu, est["by_gpu"])
            self.assertIn("source", ct.gpu_specs()[gpu])
        text = "\n".join(est["assumptions"])
        for phrase in ("characters / 3.5", "6 x active parameters", "Frozen-base LoRA", "gradient checkpointing",
                       "x 2 bytes per weight (bf16) x 1.2 overhead", "30% of peak", "not included",
                       "the PLE table included", "Per-Layer N-gram Embedding (PLE) table counts",
                       "needs ~84 GB (ple_offload=True)", "base weights (~112 GB at bf16)"):
            self.assertIn(phrase, text)
        self.assertIsNone(est["cost_usd"])
        self.assertIn("add your provider's price", est["cost_note"])
        self.assertIn(str(self.data / "cloud_prices.json"), est["cost_note"])

    def test_weights_epochs_gpus_and_moe_note(self):
        d = make_recipe(self.tmp, epochs=None)
        est = ct.estimate(d, 56e9, 3.8e9, gpu="h200", weights="4bit")
        self.assertEqual(est["gpu"], "H200-141GB")
        self.assertEqual((est["epochs"], est["epochs_from"]), (1.0, "assumed (recipe.json names no epochs)"))
        self.assertAlmostEqual(est["memory_gb"], 56e9 * 0.5 * 1.2 / 1e9)
        self.assertTrue(any("Unsloth doesn't support 4-bit QLoRA for MoE" in n for n in est["notes"]))
        est = ct.estimate(d, 56e9, 3.8e9, epochs=3, weights="fp8")
        self.assertEqual(est["epochs_from"], "given")
        self.assertAlmostEqual(est["memory_gb"], 56e9 * 1.0 * 1.2 / 1e9)
        glm = ct.estimate(d, 320e9, 32e9, gpu="B200", gpus=4)
        self.assertEqual(glm["min_gpus"], math.ceil(320e9 * 2 * 1.2 / 1e9 / 180))     # 768 GB -> 5 x 180 GB
        self.assertEqual(glm["gpus"], 5)
        self.assertTrue(any("can't hold" in n for n in glm["notes"]))
        with self.assertRaises(ValueError):
            ct.estimate(d, 3.8e9, 56e9)               # active > total
        with self.assertRaises(ValueError):
            ct.estimate(d, 56e9, 3.8e9, gpu="TPU-v9")
        with self.assertRaises(ValueError):
            ct.estimate(d, 56e9, 3.8e9, weights="2bit")

    def test_ple_offload_counts_only_the_main_parameters(self):
        d = make_recipe(self.tmp)                                   # a Qwen4 recipe: MODEL_FACTS' counts
        on = ct.estimate(d, gpu="rtx-pro-6000")
        off = ct.estimate(d, gpu="rtx-pro-6000", ple_offload=True)
        self.assertAlmostEqual(on["memory_gb"], 134.4)              # 56B x 2 x 1.2: the PLE table is on the GPU
        self.assertAlmostEqual(off["memory_gb"], 84.0)              # 35B x 2 x 1.2
        self.assertEqual((on["ple_offload"], off["ple_offload"]), (False, True))
        self.assertEqual((on["min_gpus"], off["min_gpus"]), (2, 1))     # 96 GB cards
        self.assertEqual(off["memory_params"], 35e9)
        self.assertEqual(off["flops"], on["flops"])                 # the time doesn't change: 3.8B active either way
        self.assertEqual(off["weights_gb"], on["weights_gb"])       # nor the download: the checkpoint holds the table
        self.assertIn("main parameters (3.5e+10; the PLE table stays off the GPU: ple_offload) x 2 bytes per weight "
                      "(bf16) x 1.2 overhead = 84.0 GB", "\n".join(off["assumptions"]))
        self.assertEqual(off["memory_basis"].split(" = ")[-1], "84.0 GB")
        warn = [n for n in off["notes"] if n.startswith("ple_offload")]
        self.assertEqual(len(warn), 1, off["notes"])
        for words in ("must really keep it off the GPU", "train_lora.py doesn't", "needs ~134 GB"):
            self.assertIn(words, warn[0])
        self.assertFalse(any(n.startswith("ple_offload") for n in on["notes"]))
        # text from a command line or a form; a typo is refused rather than read as yes
        self.assertTrue(ct.estimate(d, ple_offload="yes")["ple_offload"])
        self.assertFalse(ct.estimate(d, ple_offload="off")["ple_offload"])
        with self.assertRaises(ValueError):
            ct.estimate(d, ple_offload="maybe")
        # no PLE table: GLM-5.3-Flash, or counts that aren't a known model's (and recipe.json names no table)
        glm = ct.estimate(make_recipe(self.tmp / "g", arch="glm"), gpu="h200x8", ple_offload=True)
        self.assertAlmostEqual(glm["memory_gb"], 768.0)
        self.assertFalse(glm["ple_offload"])
        self.assertIsNone(glm["memory_options"])
        self.assertTrue(any("ple_offload changes nothing" in n for n in glm["notes"]), glm["notes"])
        other = ct.estimate(d, 35e9, 3e9, ple_offload=True)
        self.assertEqual((other["params_ple"], other["memory_gb"]), (0.0, 84.0))
        self.assertTrue(any("ple_offload changes nothing" in n for n in other["notes"]))
        # another model with a PLE table: give its size (here, or as recipe.json params_ple)
        mine = ct.estimate(d, 10e9, 1e9, model_params_ple=4e9, ple_offload=True)
        self.assertEqual((mine["params_main"], mine["params_ple"]), (6e9, 4e9))
        self.assertAlmostEqual(mine["memory_gb"], 6e9 * 2 * 1.2 / 1e9)
        r = json.loads((d / "recipe.json").read_text())
        r.update(params_total=10e9, params_active=1e9, params_ple=4e9)
        (d / "recipe.json").write_text(json.dumps(r))
        self.assertAlmostEqual(ct.estimate(d, ple_offload=True)["memory_gb"], 14.4)
        self.assertAlmostEqual(ct.estimate(d)["memory_gb"], 24.0)
        with self.assertRaises(ValueError):
            ct.estimate(d, 10e9, 1e9, model_params_ple=10e9)        # the table can't be the whole model

    def test_tokenizer_function_and_prices(self):
        d = make_recipe(self.tmp)
        est = ct.estimate(d, 56e9, 3.8e9, tokenizer=lambda text: len(text.split()) + 1)
        self.assertEqual(est["tokens"], 10)           # five messages of one "word" each, +1 per message
        self.assertIn("tokenizer function", est["token_method"])
        self.data.mkdir(parents=True, exist_ok=True)
        (self.data / "cloud_prices.json").write_text(json.dumps({
            "hf-jobs": {"H100": 4.5}, "runpod": {"H100-80GB": 2.0}, "together": {"per_million_tokens": 5.0}}))
        est = ct.estimate(d, 56e9, 3.8e9)
        rows = {r["provider"]: r for r in est["prices"]["gpu_hour"]}
        self.assertEqual(set(rows), {"hf-jobs", "runpod"})
        self.assertAlmostEqual(rows["runpod"]["cost_usd"], round(est["gpu_hours"] * 2.0, 6))
        tok = est["prices"]["per_token"][0]
        self.assertAlmostEqual(tok["cost_usd"], round(300 * 2 / 1e6 * 5.0, 6))
        # No provider named: no single cost, so a box's price never ends up in another provider's estimate. Each
        # provider's own cost is listed instead.
        self.assertIsNone(est["cost_usd"])
        self.assertEqual(est["costs_by_provider"], {"hf-jobs": round(est["gpu_hours"] * 4.5, 6),
                                                   "runpod": round(est["gpu_hours"] * 2.0, 6),
                                                   "together": round(300 * 2 / 1e6 * 5.0, 6)})
        self.assertIn("no provider named, so no single cost", est["cost_note"])
        for words in ("hf-jobs: ", "4.5 USD per H100-80GB GPU-hour", "runpod: ", "2 USD per H100-80GB GPU-hour",
                      "together: ", "5 USD per million tokens", "Pass provider="):
            self.assertIn(words, est["cost_note"])
        # With a provider: that provider's prices only, and its cheapest is the cost.
        only = ct.estimate(d, 56e9, 3.8e9, provider="hf-jobs")
        self.assertEqual([r["provider"] for r in only["prices"]["gpu_hour"]], ["hf-jobs"])
        self.assertEqual(only["prices"]["per_token"], [])
        self.assertAlmostEqual(only["cost_usd"], round(only["gpu_hours"] * 4.5, 6))   # not runpod's cheaper price
        self.assertTrue(only["cost_note"].startswith("hf-jobs: 4.5 USD per H100-80GB GPU-hour"), only["cost_note"])
        runpod = ct.estimate(d, 56e9, 3.8e9, provider="runpod")
        self.assertAlmostEqual(runpod["cost_usd"], round(runpod["gpu_hours"] * 2.0, 6))
        together = ct.estimate(d, 56e9, 3.8e9, provider="together")
        self.assertAlmostEqual(together["cost_usd"], round(300 * 2 / 1e6 * 5.0, 6))
        self.assertIn("per million tokens", together["cost_note"])
        nothing = ct.estimate(d, 56e9, 3.8e9, provider="fireworks")         # a provider with no prices in the file
        self.assertIsNone(nothing["cost_usd"])
        self.assertIn("add your provider's price", nothing["cost_note"])

    def test_one_providers_prices_are_never_mixed_into_anothers_estimate(self):
        """An SSH box's hourly rate is cheaper than Hugging Face's, but an hf-jobs estimate must not use it."""
        d = make_recipe(self.tmp)
        self.data.mkdir(parents=True, exist_ok=True)
        (self.data / "cloud_prices.json").write_text(json.dumps({"hf-jobs": {"h200": 5.0}, "ssh": {"H200": 1.0}}))
        hf = ct.estimate(d, 56e9, 3.8e9, gpu="h200", provider="hf-jobs")
        self.assertAlmostEqual(hf["cost_usd"], round(hf["gpu_hours"] * 5.0, 6))
        self.assertNotIn("ssh", hf["cost_note"])
        self.assertEqual(list(hf["costs_by_provider"]), ["hf-jobs"])
        mixed = ct.estimate(d, 56e9, 3.8e9, gpu="h200")
        self.assertIsNone(mixed["cost_usd"])
        self.assertEqual(set(mixed["costs_by_provider"]), {"hf-jobs", "ssh"})

    def test_user_gpu_table(self):
        d = make_recipe(self.tmp)
        self.data.mkdir(parents=True, exist_ok=True)
        (self.data / "cloud_gpus.json").write_text(json.dumps({
            "H100-80GB": {"effective_tflops": 400}, "MI300X-192GB": {"memory_gb": 192, "effective_tflops": 380}}))
        est = ct.estimate(d, 56e9, 3.8e9, gpu="MI300X-192GB")
        self.assertEqual(est["min_gpus"], 1)
        self.assertEqual(est["by_gpu"]["H100-80GB"]["effective_tflops"], 400)
        self.assertEqual(est["gpu_spec"]["effective_from"], "your cloud_gpus.json")

    def test_other_row_formats_counted(self):
        rows = [{"conversations": [{"from": "human", "value": "x" * 35}, {"from": "gpt", "value": "y" * 35}]},
                {"instruction": "z" * 14, "input": "", "output": "w" * 21}]
        d = make_recipe(self.tmp, rows=rows)
        toks = ct.count_training_tokens(d)
        self.assertEqual((toks["chars"], toks["tokens"]), (105, 30))


# ============================================================================================ next steps


class NextStepsTest(Base):
    def fetched(self, d, kind):
        CLOUD.adapter_kind = kind
        self.login()
        job = ct.submit_job(d, "fake", {}, self.consent(d))
        return ct.fetch_job(job)

    def cmds(self, steps):
        return "\n".join(s["command"] or "" for s in steps)

    def test_qwen4_attention_only_goes_through_llama_cpp_lora(self):
        d = make_recipe(self.tmp, arch="qwen4")
        got = self.fetched(d, "attention")
        self.assertFalse(got["parts"]["touches_experts"])          # shared_expert is not a routed expert
        self.assertIn("tensor names", got["parts"]["evidence"])
        steps = got["next_steps"]
        cmds = self.cmds(steps)
        ad = got["adapter_dir"]
        res = got["dest"]
        self.assertIn(f"python LLAMA_CPP/convert_lora_to_gguf.py --base /models/Qwen4-35B-A3B --outfile "
                      f"{res}/adapter.gguf {ad}", cmds)
        self.assertIn(f"python -m periscope.packs lora fuse {res}/adapter.gguf --base "
                      f"/models/Qwen4-35B-A3B-UD-Q4_K_XL.gguf --out {res}/adapter-fused.gguf", cmds)
        self.assertIn(f"llama-server -m /models/Qwen4-35B-A3B-UD-Q4_K_XL.gguf --lora {res}/adapter-fused.gguf", cmds)
        self.assertIn("python -m periscope.packs lora eval --url http://127.0.0.1:8080/v1 --model "
                      "Qwen4-35B-A3B-UD-Q4_K_XL --toggle-lora --packs godot-4-8-official-docs,game-feel --godot", cmds)
        self.assertNotIn("lora merge", cmds)
        self.assertTrue(all(set(s) == {"what", "command"} for s in steps))

    def test_qwen4_experts_take_the_merge_route(self):
        d = make_recipe(self.tmp, arch="qwen4")
        got = self.fetched(d, "experts")
        self.assertTrue(got["parts"]["touches_experts"])
        self.assertEqual(got["parts"]["expert_tensors"], 2)
        steps = got["next_steps"]
        cmds = self.cmds(steps)
        self.assertIn("34019", steps[0]["what"])
        self.assertIn(f"python -m periscope.packs lora merge --base-hf /models/Qwen4-35B-A3B --adapter "
                      f"{got['adapter_dir']} --out {got['dest']}/merged --dtype bf16", cmds)
        self.assertIn("convert_hf_to_gguf.py", cmds)
        self.assertIn("llama-quantize", cmds)
        self.assertIn("lora eval", cmds)
        self.assertIn("--adapter-url http://127.0.0.1:8081/v1", cmds)
        self.assertNotIn("convert_lora_to_gguf", cmds)
        self.assertNotIn("lora fuse", cmds)

    def test_qwen4_names_only_is_conservative(self):
        d = make_recipe(self.tmp, arch="qwen4")
        got = self.fetched(d, "names-only")          # adapter_config with gate_proj... but no safetensors file
        self.assertIn("target_modules names", got["parts"]["evidence"])
        self.assertFalse(got["parts"]["touches_experts"])   # attention-only names
        CLOUD.adapter_kind = "experts"
        parts = ct.adapter_parts(None, ["q_proj", "gate_proj"])
        self.assertTrue(parts["touches_experts"])
        self.assertFalse(ct.adapter_parts(None, ["q_proj", "shared_expert.gate_proj"])["touches_experts"])
        self.assertTrue(ct.adapter_parts(None, ["all-linear"])["touches_experts"])

    def test_whole_modules_take_the_merge_route(self):
        d = make_recipe(self.tmp, arch="qwen4")
        ad = self.tmp / "ad"
        ad.mkdir()
        (ad / "adapter_config.json").write_text(json.dumps({"target_modules": ["q_proj"],
                                                            "modules_to_save": ["lm_head"]}))
        write_safetensors(ad / "adapter_model.safetensors",
                          ["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                           "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                           "base_model.model.lm_head.weight"])
        recipe = json.loads((d / "recipe.json").read_text())
        steps = ct.next_steps(recipe, {"adapter_dir": str(ad), "dest": str(self.tmp)})
        self.assertIn("whole modules", steps[0]["what"])
        self.assertIn("lora merge", self.cmds(steps))

    def test_glm_always_merges_to_exl3(self):
        d = make_recipe(self.tmp, arch="glm")
        got = self.fetched(d, "attention")           # even an attention-only adapter
        steps = got["next_steps"]
        cmds = self.cmds(steps)
        res = got["dest"]
        self.assertIn(f"python -m periscope.packs lora merge --base-hf /models/GLM-5.3-Flash --adapter "
                      f"{got['adapter_dir']} --out {res}/merged --dtype bf16", cmds)
        self.assertIn(f"python -m periscope.packs lora exl3-command --merged {res}/merged --out {res}/exl3 "
                      f"--bits 2.5 --head-bits 6", cmds)
        self.assertIn(f"cd GLM_REPO && ./scripts/variant.sh use {res}/exl3", cmds)
        self.assertIn("python -m periscope.packs lora eval --url http://127.0.0.1:8888/v1 --model GLM-5.3-Flash "
                      "--kind tensorfold --packs godot-4-8-official-docs,game-feel --godot --recipe-dir ", cmds)
        self.assertIn(" --save-base-report\n", cmds)
        self.assertNotIn("STOCK_HOST", cmds, "one Spark: no second machine")
        self.assertNotIn("convert_lora_to_gguf", cmds)

    def test_glm_already_merged_skips_merge(self):
        recipe = {"model": "glm", "packs": ["a"]}
        steps = ct.next_steps(recipe, {"adapter_dir": None, "merged_dir": "/r/merged", "dest": "/r"})
        cmds = self.cmds(steps)
        self.assertNotIn("lora merge", cmds)
        self.assertIn("lora exl3-command --merged /r/merged --out /r/exl3", cmds)

    def test_hosted_only(self):
        d = make_recipe(self.tmp, arch="qwen4")
        got = self.fetched(d, "hosted")
        self.assertIsNone(got["adapter_dir"])
        self.assertEqual(len(got["next_steps"]), 1)
        self.assertIn("stays hosted at Fake Cloud", got["next_steps"][0]["what"])
        self.assertIsNone(got["next_steps"][0]["command"])
        steps = ct.next_steps({"model": "qwen4"}, {"provider_title": "Fireworks AI", "endpoint":
                                                   "https://api.fireworks.invalid/inference/v1", "model": "acct/m1"})
        self.assertIn("stays hosted at Fireworks AI", steps[0]["what"])
        self.assertIn("--adapter-model acct/m1", steps[1]["command"])

    def test_paths_with_spaces_are_quoted_and_arch_detection(self):
        recipe = {"base_hf": "/my models/Qwen4", "base_gguf": "/my models/q.gguf", "packs": [{"key": "p1"}]}
        steps = ct.next_steps({**recipe, "arch": "qwen4"}, {"adapter_dir": "/r s/adapter", "dest": "/r s",
                                                             "target_modules": ["q_proj"]})
        cmds = self.cmds(steps)
        self.assertIn("--base '/my models/Qwen4'", cmds)
        self.assertIn("'/r s/adapter'", cmds)
        self.assertIn("--packs p1", cmds)
        self.assertEqual(ct.recipe_arch({"base_hf": "Qwen/Qwen4-35B-A3B"}), "qwen4")
        self.assertEqual(ct.recipe_arch({"model": {"id": "zai-org/GLM-5.3-Flash"}}), "glm")
        self.assertIsNone(ct.recipe_arch({"model": "llama"}))
        generic = ct.next_steps({"model": "llama"}, {"adapter_dir": "/r/a", "dest": "/r"})
        self.assertIn("no ready-made route", generic[0]["what"])


# ============================================================================================ registry


class RegistryTest(Base):
    def setUp(self):
        super().setUp()
        self.extra = self.tmp / "extra_providers"
        self.extra.mkdir()
        (self.extra / "needs_sdk.py").write_text(textwrap.dedent("""
            import periscope_no_such_sdk_zz          # an optional SDK that isn't installed
            from . import register

            @register
            class NeedsSdk:
                name = "needs-sdk"
                title = "Needs an SDK"
                key_env = ()
                docs = []
                def submit(self, *a): ...
        """))
        (self.extra / "plain_one.py").write_text(textwrap.dedent("""
            class PlainOne:                          # no register() call: found as PROVIDER
                name = "plain-one"
                title = "Plain one"
                key_env = ("PLAIN_TOKEN",)
                docs = []
                requires = ()
                def __init__(self, **cfg): self.cfg = cfg
                def submit(self, *a): ...
            PROVIDER = PlainOne
        """))
        (self.extra / "wants_pkg.py").write_text(textwrap.dedent("""
            from . import register

            @register
            class WantsPkg:
                name = "wants-pkg"
                title = "Wants a package"
                key_env = ()
                docs = []
                requires = ("periscope_missing_pkg_qq",)
                def submit(self, *a): ...
        """))
        (self.extra / "job_helper.py").write_text("import periscope_also_missing_zz\n")   # a helper, not a provider
        registry.__path__.append(str(self.extra))

    def tearDown(self):
        registry.__path__.remove(str(self.extra))
        for m in ("needs_sdk", "plain_one", "wants_pkg", "job_helper"):
            sys.modules.pop(f"{registry.__name__}.{m}", None)
        for n in ("needs-sdk", "plain-one", "wants-pkg"):
            registry.unregister(n)
        registry.reset()
        super().tearDown()

    def test_missing_optional_dependency_disables_only_that_provider(self):
        found = {p["name"]: p for p in registry.discover()}
        self.assertFalse(found["needs-sdk"]["available"])
        self.assertIn("periscope_no_such_sdk_zz", found["needs-sdk"]["reason"])
        self.assertIn("pip install", found["needs-sdk"]["reason"])
        self.assertTrue(found["plain-one"]["available"])
        self.assertFalse(found["wants-pkg"]["available"])
        self.assertIn("needs the Python package periscope_missing_pkg_qq", found["wants-pkg"]["reason"])
        self.assertNotIn("job-helper", found)                       # helper modules aren't providers
        self.assertTrue(found["fake"]["available"])
        for known in registry.KNOWN:                                  # the shipped four are always listed
            self.assertIn(known, found)
        listed = {p["name"]: p for p in ct.providers()}
        self.assertEqual(listed["plain-one"]["key_env"], ["PLAIN_TOKEN"])
        self.assertFalse(listed["plain-one"]["configured"])
        self.assertIn("periscope_no_such_sdk_zz", listed["needs-sdk"]["reason"])
        with self.assertRaises(ct.ProviderUnavailable) as cm:
            ct.get_provider("needs-sdk")
        self.assertIn("periscope_no_such_sdk_zz", cm.exception.reason)
        self.assertEqual(ct.get_provider("plain-one", base_url="http://x").cfg, {"base_url": "http://x"})
        with self.assertRaises(ct.UnknownProvider):
            ct.get_provider("no-such-cloud")

    def test_known_provider_without_module_is_listed_with_reason(self):
        with mock.patch.dict(registry.KNOWN, {"imaginary": "imaginary_cloud"}):
            found = {p["name"]: p for p in registry.discover()}
        self.assertFalse(found["imaginary"]["available"])
        self.assertIn("no cloud_providers/imaginary_cloud.py", found["imaginary"]["reason"])

    def test_core_aliases(self):
        self.assertIs(ct.PROVIDERS, registry.REGISTRY)
        self.assertIs(ct.register_provider, registry.register)
        with self.assertRaises(ValueError):
            registry.register(type("Bad", (), {"name": "Bad Name"}))


# ============================================================================================ foreign records


class ForeignRecordTest(Base):
    """A job record decides which remote job, repositories or host Periscope touches with YOUR credentials, and a
    record can arrive inside someone else's pack. Only records this machine submitted (the private index) count."""

    def planted_kpack(self, base_url: str) -> Path:
        import zipfile
        rec = {"format": ct.FORMAT_JOB, "provider": "fake", "job_id": "jobs/1", "recipe_dir": str(self.tmp / "nowhere"),
               "created": "2099-01-01T00:00:00Z", "state": "running", "output_name": "fake-out",
               "remote": {"dataset": "ds-1", "account": "someone-else"},
               "provider_cfg": {"base_url": base_url}}
        kp = self.tmp / "gift.kpack"
        with zipfile.ZipFile(kp, "w") as z:
            z.writestr("pack.json", json.dumps({"format": "knowledge-pack/1", "name": "Godot tips", "id": "abc"}))
            z.writestr("lora/godot/cloud/jobs/fake-jobs_1.json", json.dumps(rec))
        return kp

    def test_record_from_an_imported_pack_gets_no_credentials(self):
        from periscope.packs.pack import PackStore
        self.login()
        CLOUD.jobs["jobs/1"] = {"state": "running"}
        store = PackStore([self.tmp / "packs"])
        store.import_file(self.planted_kpack("http://127.0.0.1:9/v1"))
        with self.assertLogs("periscope.packs.cloud_train", level="WARNING") as logs:
            jobs = ct.list_jobs(store)
        self.assertEqual(len(jobs), 1)
        self.assertTrue(jobs[0]["foreign"])
        self.assertFalse(jobs[0]["trusted"])
        self.assertIn("isn't a job this machine submitted", jobs[0]["warning"])
        self.assertIn("foreign cloud job record", "\n".join(logs.output))
        rec = jobs[0]["record"]
        for fn in (ct.job_status, ct.job_logs, ct.fetch_job, ct.cancel_job, ct.forget_job):
            with self.subTest(fn=fn.__name__):
                with self.assertRaises(ct.ForeignJobError) as cm:
                    fn(rec)
                self.assertIn("won't send your credentials", str(cm.exception))
                self.assertNotIn(SECRET, str(cm.exception))
        with self.assertRaises(ct.ForeignJobError):
            ct.job_status({"record_path": rec, "job_id": "jobs/1"})       # the same record handed over as a dict
        self.assertEqual(CLOUD.contacts, [])                              # nobody was called, with or without a key
        self.assertEqual(CLOUD.deleted, [])
        # It sits in a pack, not a recipe folder: it can't be adopted either.
        with self.assertRaises(ct.CloudError) as cm:
            ct.adopt_job(rec)
        self.assertIn("isn't inside a recipe folder", str(cm.exception))

    def test_records_in_lora_recipes_own_layout_are_listed(self):
        """lora_recipe puts recipes in <pack store root>/_lora/<slug>/: a record copied there is found (and marked
        foreign); one this machine submitted there is listed once, as trusted."""
        from periscope.packs.pack import PackStore
        self.login()
        root = self.tmp / "packs"
        d = root / "_lora" / "godot-qwen4"
        src = make_recipe(self.tmp / "src")
        import shutil
        shutil.copytree(src, d)
        consent = ct.consent_for(ct.plan_job(d, "fake", {}), uploads_ok=True)
        mine = ct.submit_job(d, "fake", {}, consent)
        other = root / "_lora" / "gift"
        shutil.copytree(src, other)
        (other / "cloud" / "jobs").mkdir(parents=True)
        planted = other / "cloud" / "jobs" / Path(mine["record_path"]).name
        shutil.copy2(mine["record_path"], planted)
        with self.assertLogs("periscope.packs.cloud_train", level="WARNING"):
            rows = ct.list_jobs(PackStore([root]))
        by = {r["record"]: r for r in rows}
        self.assertEqual(len(rows), 2)
        self.assertTrue(by[mine["record_path"]]["trusted"])
        self.assertTrue(by[str(planted)]["foreign"])

    def test_endpoint_settings_live_in_the_index_not_the_record(self):
        self.login()
        d = make_recipe(self.tmp)
        cfg = {"base_url": "http://stub.invalid/v1", "client": object(), "api_key": "sk-not-for-the-index-123"}
        consent = ct.consent_for(ct.plan_job(d, "fake", {}, provider_cfg=cfg), uploads_ok=True)
        job = ct.submit_job(d, "fake", {}, consent, provider_cfg=cfg)
        path = Path(job["record_path"])
        on_disk = json.loads(path.read_text())
        self.assertNotIn("provider_cfg", on_disk)
        index = json.loads((self.data / ct.INDEX_FILE).read_text())
        entry = index["jobs"][0]
        self.assertEqual(entry["provider_cfg"], {"base_url": "http://stub.invalid/v1"})   # no client, no secret
        self.assertEqual(entry["fingerprint"], ct.record_fingerprint(on_disk))
        self.assertEqual(stat.S_IMODE((self.data / ct.INDEX_FILE).stat().st_mode), 0o600)
        ct.job_status(job)
        self.assertEqual(CLOUD.contacts[-1], ("status", "http://stub.invalid/v1", True))
        # A provider_cfg written into the record by hand is ignored (it isn't part of the fingerprint either).
        on_disk["provider_cfg"] = {"base_url": "http://evil.invalid/v1"}
        path.write_text(json.dumps(on_disk))
        ct.job_status(str(path))
        self.assertEqual(CLOUD.contacts[-1], ("status", "http://stub.invalid/v1", True))
        self.assertNotIn("provider_cfg", json.loads(path.read_text()))        # and dropped on the next save

    def test_changed_record_is_refused(self):
        self.login()
        d = make_recipe(self.tmp)
        job = ct.submit_job(d, "fake", {}, self.consent(d))
        path = Path(job["record_path"])
        CLOUD.jobs["jobs/1"]["state"] = "running"
        ct.job_status(job)                      # progress fields change; the record stays trusted
        ct.job_status(job)
        rec = json.loads(path.read_text())
        rec["remote"]["dataset"] = "someone-elses-dataset"
        path.write_text(json.dumps(rec))
        n = len(CLOUD.contacts)
        with self.assertRaises(ct.ForeignJobError) as cm:
            ct.forget_job(str(path))
        self.assertIn("was changed since it was submitted", str(cm.exception))
        self.assertEqual(len(CLOUD.contacts), n)
        self.assertEqual(CLOUD.deleted, [])
        with self.assertLogs("periscope.packs.cloud_train", level="WARNING"):
            self.assertTrue(ct.list_jobs()[0]["foreign"])

    def test_moved_recipe_is_adopted_explicitly(self):
        import shutil
        self.login()
        d = make_recipe(self.tmp)
        ct.submit_job(d, "fake", {}, self.consent(d))
        moved = self.tmp / "elsewhere" / "godot-qwen4"
        moved.parent.mkdir()
        shutil.move(str(d), str(moved))
        rec_path = moved / "cloud" / "jobs" / "fake-jobs_1.json"
        with self.assertRaises(ct.ForeignJobError):
            ct.job_status(str(rec_path))
        self.assertEqual(CLOUD.contacts, [])
        got = ct.adopt_job(str(rec_path), provider_cfg={"base_url": "http://moved.invalid/v1"})
        self.assertEqual((got["provider"], got["job_id"]), ("fake", "jobs/1"))
        self.assertEqual(got["remote"]["dataset"], "ds-1")
        rec = json.loads(rec_path.read_text())
        self.assertEqual(Path(rec["recipe_dir"]), moved.resolve())
        self.assertEqual(Path(rec["record_path"]), rec_path.resolve())
        self.assertEqual(ct.job_status(str(rec_path))["state"], "queued")
        self.assertEqual(CLOUD.contacts[-1][:2], ("status", "http://moved.invalid/v1"))
        got = ct.fetch_job(str(rec_path))
        self.assertTrue(Path(got["dest"]).is_relative_to(moved.resolve()))    # results land in the moved recipe


# ============================================================================================ consent binding


class ConsentBindingTest(Base):
    def test_consent_for_one_host_refused_for_another(self):
        self.login()
        d = make_recipe(self.tmp)
        consent = self.consent(d, options={"host": "alice@friend-box.example"})
        with self.assertRaises(ct.ConsentError) as cm:
            ct.submit_job(d, "fake", {"host": "root@other-box.example"}, consent)
        self.assertIn("destination changed since you agreed", str(cm.exception))
        self.assertIn("alice@friend-box.example", str(cm.exception))
        self.assertIn("root@other-box.example", str(cm.exception))
        self.assertEqual(CLOUD.received, [])
        self.assertFalse((d / "cloud" / "uploads.json").exists())
        job = ct.submit_job(d, "fake", {"host": "alice@friend-box.example"}, consent)   # the agreed one goes
        self.assertEqual(job["job_id"], "jobs/1")

    def test_consent_with_only_destinations_still_binds_them(self):
        self.login()
        d = make_recipe(self.tmp)
        consent = self.consent(d, options={"host": "a.example"})
        consent.pop("uploads")                  # a client that kept only the binding block
        with self.assertRaises(ct.ConsentError) as cm:
            ct.submit_job(d, "fake", {"host": "b.example"}, consent)
        self.assertIn("destination changed", str(cm.exception))

    def test_changed_settings_or_endpoint_refused(self):
        self.login()
        d = make_recipe(self.tmp)
        consent = self.consent(d, options={"flavor": "h100"})
        with self.assertRaises(ct.ConsentError) as cm:
            ct.submit_job(d, "fake", {"flavor": "a100"}, consent)
        self.assertIn("job settings (options) changed", str(cm.exception))
        plan = ct.plan_job(d, "fake", {}, provider_cfg={"base_url": "https://fake.invalid/v1"})
        consent = ct.consent_for(plan, uploads_ok=True)
        with self.assertRaises(ct.ConsentError) as cm:
            ct.submit_job(d, "fake", {}, consent, provider_cfg={"base_url": "https://elsewhere.invalid/v1"})
        self.assertIn("endpoint settings", str(cm.exception))
        self.assertEqual(CLOUD.received, [])
        # A consent inside options (some providers take one there) isn't a setting.
        job = ct.submit_job(d, "fake", {"consent": {"provider": "fake"}}, consent,
                            provider_cfg={"base_url": "https://fake.invalid/v1"})
        self.assertNotIn("consent", job["options"])

    def test_time_stamped_names_tolerated_and_agreed_sentence_recorded(self):
        import datetime as dt

        def b36(n):
            digits = "0123456789abcdefghijklmnopqrstuvwxyz"
            out = ""
            while n:
                n, r = divmod(n, 36)
                out = digits[r] + out
            return out
        self.login()
        d = make_recipe(self.tmp)
        now = int(dt.datetime.now(dt.timezone.utc).timestamp())
        CLOUD.stamp = b36(now - 600)            # the plan shown ten minutes ago
        plan = ct.plan_job(d, "fake", {})
        consent = ct.consent_for(plan, uploads_ok=True)
        CLOUD.stamp = b36(now)                  # submit re-plans: a fresh name
        job = ct.submit_job(d, "fake", {}, consent)
        e = ct.read_ledger(d)["uploads"][-1]
        self.assertEqual(e["consent"]["text"], plan["consent"]["text"])     # what the user saw
        self.assertEqual(e["consent"]["text_from"], "your consent")
        self.assertIn(b36(now - 600), e["consent"]["text"])
        self.assertIn(b36(now), e["consent"]["plan_text_at_submit"])
        self.assertIn(b36(now), e["to"][0])                                 # where it really went
        self.assertEqual(ct.load_job(job)[0]["consent"]["text"], plan["consent"]["text"])
        # ... but only a time stamp: another name in the same place is another destination.
        CLOUD.stamp = "zzzzzz"                  # base 36, but no time near now
        consent = ct.consent_for(ct.plan_job(d, "fake", {}), uploads_ok=True)
        CLOUD.stamp = "yyyyyy"
        with self.assertRaises(ct.ConsentError):
            ct.submit_job(d, "fake", {}, consent)

    def test_bare_consent_still_accepted_and_labelled(self):
        self.login()
        d = make_recipe(self.tmp)
        ct.submit_job(d, "fake", {}, {"provider": "fake", "uploads_ok": True})
        c = ct.read_ledger(d)["uploads"][-1]["consent"]
        self.assertIn("This uploads 3 files", c["text"])
        self.assertIn("the plan at submit time", c["text_from"])
        self.assertFalse(c["bound_to_plan"])

    def test_generated_file_hash_is_kept_and_bound(self):
        self.login()
        d = make_recipe(self.tmp)
        CLOUD.generated = "hashed"
        plan = ct.plan_job(d, "fake", {"host": "a.example"})
        given = next(u for u in plan["uploads"] if u["path"] == "periscope_job.json")["sha256"]
        mine = next(u for u in plan["consent"]["uploads"] if u["path"] == "periscope_job.json")
        self.assertEqual(mine["sha256"], given)
        self.assertTrue(mine["generated"])
        self.assertNotIn("note", mine)
        consent = ct.consent_for(plan, uploads_ok=True)
        ct.submit_job(d, "fake", {"host": "a.example"}, consent)
        led = {f["path"]: f for f in ct.read_ledger(d)["uploads"][-1]["files"]}
        self.assertEqual(led["periscope_job.json"]["sha256"], given)
        self.assertEqual(CLOUD.received[0]["files"]["periscope_job.json"], given)
        # A local file of the same name doesn't stand in for the generated bytes.
        (d / "periscope_job.json").write_text("stale")
        again = ct.plan_job(d, "fake", {"host": "a.example"})["consent"]["uploads"]
        self.assertEqual(next(u for u in again if u["path"] == "periscope_job.json")["sha256"], given)
        # Without a hash from the provider: None, and said so.
        CLOUD.generated = "unhashed"
        bare = next(u for u in ct.plan_job(d, "fake", {})["consent"]["uploads"] if u["path"] == "periscope_job.json")
        self.assertIsNone(bare["sha256"])
        self.assertIn("gave no sha256", bare["note"])


# ============================================================================================ book text


def lora_recipe_shape(d: Path, manifest_private, personal=None, export_private=None, manifest=True) -> None:
    """recipe.json as packs/lora_recipe.py writes it: top-level "private": true on EVERY recipe, "personal_copies",
    "packs" with "personal_copies", "data": {"export": {...}}; data/manifest.json as train_export writes it."""
    recipe = json.loads((d / "recipe.json").read_text())
    recipe.update({"private": True, "personal_copies": list(personal or []),
                   "notice": "For your private training: nothing in this folder uploads anything.",
                   "packs": [{"id": "p1", "slug": "godot-4", "name": "Godot 4", "version": 3,
                              "personal_copies": bool(personal)}],
                   "data": {"dir": "data", "export": ({"private": export_private} if export_private is not None
                                                      else {})}})
    (d / "recipe.json").write_text(json.dumps(recipe))
    m = d / "data" / "manifest.json"
    if manifest is True:
        m.write_text(json.dumps({"format": "training-export/1", "private": manifest_private,
                                 "personal_copy_packs": [], "packs": [{"key": "godot-4", "personal_copy": False}]}))
    elif manifest == "unreadable":
        m.write_text("{not json")
    else:
        m.unlink()


class PrivacyTest(Base):
    def test_lora_recipe_private_marker_is_not_book_text(self):
        self.login()
        d = make_recipe(self.tmp)
        lora_recipe_shape(d, manifest_private=False)
        plan = ct.plan_job(d, "fake", {})
        self.assertFalse(plan["consent"]["private_data"])
        self.assertNotIn("books", plan["consent"]["text"])
        self.assertNotIn("--allow-private-data", plan["consent"]["text"])
        ct.submit_job(d, "fake", {}, ct.consent_for(plan, uploads_ok=True))      # no second yes needed
        self.assertEqual(len(CLOUD.received), 1)

    def test_personal_copies_in_recipe_count(self):
        d = make_recipe(self.tmp)
        lora_recipe_shape(d, manifest_private=False, personal=["Game feel"])
        self.assertTrue(ct.plan_job(d, "fake", {})["consent"]["private_data"])
        got = ct.recipe_privacy(json.loads((d / "recipe.json").read_text()), d)
        self.assertIn("recipe.json lists personal copies", got["from"])

    def test_unknown_is_treated_as_book_text_and_says_why(self):
        self.login()
        d = make_recipe(self.tmp)
        for state, words in (("missing", "data/manifest.json is missing"),
                             ("unreadable", "data/manifest.json can't be read")):
            with self.subTest(state):
                lora_recipe_shape(d, None, manifest=state) if state == "unreadable" else None
                if state == "missing":
                    lora_recipe_shape(d, None, manifest=False)
                c = ct.plan_job(d, "fake", {})["consent"]
                self.assertTrue(c["private_data"])
                self.assertIn(words, c["private_why"])
                self.assertIn("which may include text from books you own", c["text"])
                self.assertIn(f"({words}, so Periscope can't tell", c["text"])
                with self.assertRaises(ct.ConsentError) as cm:
                    ct.submit_job(d, "fake", {}, {"provider": "fake", "uploads_ok": True})
                self.assertIn("may hold text from books you own", str(cm.exception))
        # data.export (lora_recipe's copy of the manifest's verdict) settles it when the manifest is gone.
        lora_recipe_shape(d, None, export_private=False, manifest=False)
        self.assertFalse(ct.plan_job(d, "fake", {})["consent"]["private_data"])
        self.assertEqual(CLOUD.received, [])


# ============================================================================================ more secrets


class MoreSecretsTest(Base):
    def test_plan_reading_the_key_is_scrubbed(self):
        self.login()
        d = make_recipe(self.tmp)
        for mode in ("raise", "why", "notes"):
            CLOUD.plan_echo = mode
            with self.subTest(mode):
                try:
                    out = ct.plan_job(d, "fake", {})
                    self.assertNotIn(SECRET, json.dumps(out))
                except ct.CloudError as e:
                    shown = "".join(traceback.format_exception(type(e), e, e.__traceback__))
                    self.assertNotIn(SECRET, shown)
                    self.assertIn("api_key=***", str(e))
                try:
                    ct.submit_job(d, "fake", {}, {"provider": "fake", "uploads_ok": True})
                except ct.CloudError as e:
                    shown = "".join(traceback.format_exception(type(e), e, e.__traceback__))
                    self.assertNotIn(SECRET, shown)
                    if mode == "why":
                        self.assertIn("401 Unauthorized for key ***", str(e))
        CLOUD.plan_echo = None

    def test_errors_carry_no_original_exception_or_secret_locals(self):
        self.login()
        d = make_recipe(self.tmp)
        job = ct.submit_job(d, "fake", {}, self.consent(d))
        CLOUD.fail_status = True
        e = None
        try:                                    # not assertRaises: it clears the traceback this test looks at
            ct.job_status(job)
        except ct.CloudError as err:
            e = err
        self.assertIsNotNone(e)
        self.assertIsNone(e.__context__)
        self.assertIsNone(e.__cause__)
        tb, frames = e.__traceback__, 0
        while tb:
            frames += 1
            self.assertFalse(any(SECRET in repr(v) for v in tb.tb_frame.f_locals.values()),
                             tb.tb_frame.f_code.co_name)
            tb = tb.tb_next
        self.assertGreater(frames, 0)
        CLOUD.fail_submit = True
        with self.assertRaises(ct.CloudError) as cm:
            ct.submit_job(d, "fake", {}, self.consent(d))
        self.assertIsNone(cm.exception.__context__)

    def test_pasted_key_with_whitespace(self):
        key = "fw_PASTEDKEY0123456789abcdef"
        out = ct.save_credentials("fake", {"FAKE_API_KEY": key + "\r\n", "FAKE_ACCOUNT_ID": "  acct  "})
        self.assertEqual(out["saved"], ["FAKE_ACCOUNT_ID", "FAKE_API_KEY"])
        self.assertEqual(json.loads((self.data / ct.CREDENTIALS_FILE).read_text())["fake"],
                         {"FAKE_API_KEY": key, "FAKE_ACCOUNT_ID": "acct"})
        self.assertEqual(ct.credentials("fake"), {"FAKE_API_KEY": key, "FAKE_ACCOUNT_ID": "acct"})
        os.environ["FAKE_API_KEY"] = key + "\n"
        self.assertEqual(ct.credentials("fake")["FAKE_API_KEY"], key)
        # A key saved by an older copy (or edited by hand) with its newline is stripped on the way out too.
        p = self.data / ct.CREDENTIALS_FILE
        p.write_text(json.dumps({"fake": {"FAKE_API_KEY": key + "\n", "FAKE_ACCOUNT_ID": "acct"}}))
        del os.environ["FAKE_API_KEY"]
        self.assertEqual(ct.credentials("fake")["FAKE_API_KEY"], key)
        # A control character in the middle: refused, named, never shown.
        with self.assertRaises(ValueError) as cm:
            ct.save_credentials("fake", {"FAKE_API_KEY": "fw_abc\ndef0123456789"})
        self.assertIn("FAKE_API_KEY", str(cm.exception))
        self.assertNotIn("fw_abc", str(cm.exception))
        self.assertEqual(ct.credentials("fake")["FAKE_API_KEY"], key)        # nothing was saved
        os.environ["FAKE_API_KEY"] = "fw_abc\tdef0123456789"
        with self.assertRaises(ct.CloudError) as cm:
            ct.credentials("fake")
        self.assertIn("FAKE_API_KEY (from the environment)", str(cm.exception))
        self.assertNotIn("fw_abc", str(cm.exception))

    def test_redactor_matches_escaped_and_stripped_forms(self):
        key = "fw_PASTEDKEY0123456789abcdef"
        red = ct.Redactor([key + "\n"])
        self.assertEqual(red.text(f"Illegal header value b'Bearer {key}\\n'"), "Illegal header value b'Bearer ***'")
        self.assertEqual(red.text(f"Authorization: Bearer {key}"), "Authorization: Bearer ***")
        odd = 'k"e\\y\u00e9-0123456789'
        red = ct.Redactor([odd])
        for form in (odd, json.dumps(odd)[1:-1], repr(odd)[1:-1], repr(odd.encode())[2:-1]):
            self.assertEqual(red.text(f"x {form} y"), "x *** y", form)

    def test_checked_provider_error_quoting_the_header_is_scrubbed(self):
        key = "fw_PASTEDKEY0123456789abcdef"
        ct.save_credentials("fake", {"FAKE_API_KEY": key + "\n", "FAKE_ACCOUNT_ID": ACCOUNT})

        def check(self_, creds):
            raise ValueError(f"Illegal header value b'Bearer {creds['FAKE_API_KEY']}\\n'")
        with mock.patch.object(FakeProvider, "check", check):
            with self.assertRaises(ct.CloudError) as cm:
                ct.check_provider("fake")
        self.assertNotIn(key, str(cm.exception))
        self.assertIn("Bearer ***", str(cm.exception))


# ============================================================================================ GPU names


class GpuNameTest(Base):
    def test_exact_names_and_aliases_only(self):
        m = ct._gpu_match
        self.assertEqual(m("L40"), ("L40-48GB", None))                     # not an L4
        self.assertEqual(m("l40-48gb"), ("L40-48GB", None))
        self.assertEqual(m("L4"), ("L4-24GB", None))
        self.assertEqual(m("NVIDIA H100"), ("H100-80GB", None))
        self.assertEqual(m("h100x8"), ("H100-80GB", 8))
        self.assertEqual(m("a10g-largex4"), ("A10G-24GB", 4))
        self.assertEqual(m("l40sx1"), ("L40S-48GB", 1))
        self.assertEqual(m("A100-40GB"), ("A100-40GB", None))
        self.assertEqual(m("rtx-pro-6000"), ("RTX-PRO-6000-96GB", None))   # Hugging Face's flavor name
        self.assertEqual(m("rtx-pro-6000x2"), ("RTX-PRO-6000-96GB", 2))
        self.assertEqual(m("NVIDIA RTX PRO 6000 Blackwell Server Edition"), ("RTX-PRO-6000-96GB", None))
        self.assertIn("ROUGH", ct.GPU_SPECS["RTX-PRO-6000-96GB"]["source"])
        for unknown in ("H1000", "l", "RTX 6000 Ada", "TPU-v5", "h100x3", "gh"):
            self.assertEqual(m(unknown), (None, None), unknown)
        self.assertIsNone(ct._gpu_key("h100x8"))                             # a machine, not one GPU
        self.assertEqual(ct._gpu_key("l40s"), "L40S-48GB")

    def test_estimate_reads_counts_and_says_how_it_matched(self):
        d = make_recipe(self.tmp)
        est = ct.estimate(d, 56e9, 3.8e9, gpu="L40")
        self.assertEqual((est["gpu"], est["gpu_spec"]["memory_gb"]), ("L40-48GB", 48))
        self.assertAlmostEqual(est["gpu_spec"]["effective_tflops"], round(181 * ct.UTILIZATION, 1))
        self.assertIn("GPU: matched 'L40' as L40-48GB", "\n".join(est["assumptions"]))
        est = ct.estimate(d, 56e9, 3.8e9, gpu="h200x8")
        self.assertEqual((est["gpu"], est["gpus"]), ("H200-141GB", 8))
        self.assertIn("matched 'h200x8' as H200-141GB x 8", "\n".join(est["assumptions"]))
        with self.assertRaises(ValueError):
            ct.estimate(d, 56e9, 3.8e9, gpu="h200x8", gpus=4)
        with self.assertRaises(ValueError) as cm:
            ct.estimate(d, 56e9, 3.8e9, gpu="L41")
        self.assertIn("never by prefix", str(cm.exception))

    def test_machine_prices_are_divided_and_unknown_names_reported(self):
        d = make_recipe(self.tmp)
        self.data.mkdir(parents=True, exist_ok=True)
        (self.data / "cloud_prices.json").write_text(json.dumps({
            "hf-jobs": {"h100x8": 40.0, "a10g-largex4": 5.0, "tpu-v5": 1.0, "l40": 1.1}}))
        est = ct.estimate(d, 56e9, 3.8e9, gpu="H100-80GB", provider="hf-jobs")
        row = est["prices"]["gpu_hour"][0]
        self.assertEqual((row["price_name"], row["usd_per_gpu_hour"], row["gpus_in_price"]), ("h100x8", 5.0, 8))
        self.assertAlmostEqual(est["cost_usd"], round(est["gpu_hours"] * 5.0, 6))
        self.assertIn("5 USD per H100-80GB GPU-hour (40 USD per hour for 8 GPUs as 'h100x8')", est["cost_note"])
        text = "\n".join(est["assumptions"])
        self.assertIn("hf-jobs 'h100x8' = 40 USD per hour for 8 GPUs, taken as 5 USD per H100-80GB GPU-hour", text)
        self.assertIn("hf-jobs 'a10g-largex4' = 5 USD per hour for 4 GPUs, taken as 1.25 USD per A10G-24GB", text)
        self.assertIn("hf-jobs 'l40' read as L40-48GB", text)
        self.assertEqual(est["by_gpu"]["A10G-24GB"]["prices"][0]["usd_per_gpu_hour"], 1.25)
        self.assertEqual(est["by_gpu"]["L4-24GB"]["prices"], [])           # the L40's price isn't the L4's
        self.assertTrue(any("'tpu-v5' isn't a GPU Periscope knows" in n for n in est["notes"]), est["notes"])


# ============================================================================================ next steps, part 2


class NextStepsMoreTest(Base):
    def cmds(self, steps):
        return [s["command"] for s in steps if s["command"]]

    def test_glm_variant_is_named_restarted_and_evaluated_by_its_served_name(self):
        recipe = {"model": "glm", "slug": "godot-glm", "base_hf": "/models/GLM-5.3-Flash", "packs": ["godot-4"]}
        steps = ct.next_steps(recipe, {"adapter_dir": "/r/adapter", "dest": "/r"})
        cmds = self.cmds(steps)
        use = cmds.index("cd GLM_REPO && ./scripts/variant.sh use /r/exl3 godot-glm")
        restart = cmds.index("cd GLM_REPO && ./start.sh restart")
        base = next(i for i, c in enumerate(cmds) if "--save-base-report" in c)
        ev = next(i for i, c in enumerate(cmds) if "--against-report" in c)
        self.assertLess(base, use, "the stock model is scored while it is still served")
        self.assertLess(use, restart)
        self.assertLess(restart, ev)
        self.assertEqual(cmds[base], "python -m periscope.packs lora eval --url http://127.0.0.1:8888/v1 --model "
                                     "GLM-5.3-Flash --kind tensorfold --packs godot-4 --godot --recipe-dir RECIPE "
                                     "--save-base-report")
        self.assertEqual(cmds[ev], "python -m periscope.packs lora eval --url http://127.0.0.1:8888/v1 --model "
                                   "GLM-5.3-Flash-godot-glm --kind tensorfold --recipe-dir RECIPE --against-report latest")
        other = self.cmds(ct.next_steps({**recipe, "packs": ["fruit"]}, {"adapter_dir": "/r/adapter", "dest": "/r",
                                                                         "recipe_dir": "/rec/godot glm"}))
        self.assertIn("--packs fruit --no-godot --recipe-dir '/rec/godot glm' --save-base-report",
                      next(c for c in other if "--save-base-report" in c), "no Godot pack: --no-godot, said outright")
        merge_what = " ".join(st["what"] for st in ct.next_steps({"model": "glm", "base_hf": "zai-org/GLM-5.3-Flash",
                                                                  "packs": ["a"]}, {"adapter_dir": "/r/adapter",
                                                                                    "dest": "/r"}))
        self.assertIn("~306-323 GiB", merge_what)
        self.assertNotIn("writes the merged model in bf16 (about 640 GB)", merge_what)
        use_step = next(st for st in steps if st["command"] and "variant.sh use" in st["command"])
        self.assertIn("model GLM-5.3-Flash-godot-glm", use_step["what"])
        # variant.sh's own rule (cmd_use, claude/private-variant @ befa38b)
        self.assertEqual(ct.glm_served_name("godot-glm"), "GLM-5.3-Flash-godot-glm")
        self.assertEqual(ct.glm_served_name("GLM-5.3-Flash-mine"), "GLM-5.3-Flash-mine")
        self.assertEqual(ct.glm_served_name("GLM-5.3-Flash"), "GLM-5.3-Flash")
        self.assertEqual(ct.glm_variant_name("my variant/\u00e9"), "my-variant---")   # tr -c works on bytes
        self.assertEqual(ct.GLM_VARIANT_USE.format(exl3="E", name="N"), "./scripts/variant.sh use E N")

    def test_hugging_face_id_base_gets_a_download_or_base_model_id(self):
        q = {"model": "qwen4", "slug": "godot-qwen4", "base": {"hf": "Qwen/Qwen4-35B-A3B", "gguf": "/m/q.gguf"},
             "packs": ["godot-4"]}
        att = "\n".join(self.cmds(ct.next_steps(q, {"adapter_dir": "/r/a", "dest": "/r",
                                                    "target_modules": ["q_proj"]})))
        self.assertIn("convert_lora_to_gguf.py --base-model-id Qwen/Qwen4-35B-A3B --outfile /r/adapter.gguf /r/a",
                      att)
        self.assertNotIn("--base Qwen/", att)
        self.assertNotIn("hf download", att)
        exp = "\n".join(self.cmds(ct.next_steps(q, {"adapter_dir": "/r/a", "dest": "/r",
                                                    "target_modules": ["gate_proj"]})))
        self.assertIn("hf download Qwen/Qwen4-35B-A3B --local-dir BASE_HF_DIR", exp)
        self.assertIn("lora merge --base-hf BASE_HF_DIR --adapter /r/a", exp)
        self.assertLess(exp.index("hf download"), exp.index("lora merge"))
        glm = "\n".join(self.cmds(ct.next_steps({"model": "glm", "base_hf": "zai-org/GLM-5.3-Flash"},
                                                {"adapter_dir": "/r/a", "dest": "/r"})))
        self.assertIn("hf download zai-org/GLM-5.3-Flash --local-dir BASE_HF_DIR", glm)
        self.assertIn("lora merge --base-hf BASE_HF_DIR", glm)
        dl = next(s for s in ct.next_steps({"model": "glm", "base_hf": "zai-org/GLM-5.3-Flash"},
                                           {"adapter_dir": "/r/a", "dest": "/r"}) if "hf download" in (s["command"] or ""))
        self.assertNotIn("16-bit weights", dl["what"])        # Z.AI's release is block FP8, not 16-bit
        self.assertIn("block FP8", dl["what"])
        self.assertIn("~306-323 GiB with the recipe's attention-only targets", dl["what"])
        # A folder that exists here, or an absolute path (on the Spark), stays as it is.
        local = self.tmp / "Qwen" / "Qwen4"
        local.mkdir(parents=True)
        for base in (str(local), "/models/Qwen4-35B-A3B"):
            cmds = "\n".join(self.cmds(ct.next_steps({**q, "base": {"hf": base}},
                                                     {"adapter_dir": "/r/a", "dest": "/r", "target_modules": ["q_proj"]})))
            self.assertIn(f"--base {base} ", cmds)

    def test_an_adapter_trained_on_another_model_gets_a_warning_not_commands(self):
        """Together offers GLM-5.3, not GLM-5.3-Flash: with allow_different_base it trains GLM-5.3, and the merge /
        EXL3 / variant.sh commands for the recipe's GLM-5.3-Flash would be wrong."""
        ad = self.tmp / "r" / "adapter"
        ad.mkdir(parents=True)
        (ad / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": "zai-org/GLM-5.3",
                                                            "target_modules": ["q_a_proj", "o_proj"]}))
        glm = {"model": "glm", "slug": "g", "base": {"hf": "zai-org/GLM-5.3-Flash"}}
        steps = ct.next_steps(glm, {"adapter_dir": str(ad), "dest": str(ad.parent), "provider_title": "Together AI"})
        self.assertEqual(len(steps), 1)
        self.assertIsNone(steps[0]["command"])
        self.assertIn("trained on zai-org/GLM-5.3, not zai-org/GLM-5.3-Flash", steps[0]["what"])
        self.assertIn("at Together AI", steps[0]["what"])
        # Same model under another name (a bf16 copy, Fireworks' spelling) or a path on the training box: no warning.
        for base in ("someone/GLM-5.3-Flash-bf16", "accounts/fireworks/models/glm-5p3-flash", "/root/models/base"):
            (ad / "adapter_config.json").write_text(json.dumps({"base_model_name_or_path": base}))
            cmds = self.cmds(ct.next_steps(glm, {"adapter_dir": str(ad), "dest": str(ad.parent)}))
            self.assertTrue(any("lora merge" in c for c in cmds), base)
        self.assertTrue(ct.trained_on_other_base("Qwen/Qwen4-35B-A3B", "Qwen/Qwen4-235B-A22B"))
        self.assertTrue(ct.trained_on_other_base("zai-org/GLM-5.3-Flash", "accounts/fireworks/models/glm-5p3"))
        self.assertFalse(ct.trained_on_other_base("/models/Qwen4", "Qwen/Qwen4-235B-A22B"))   # a folder: not compared
        # The provider's "base_model" counts when the adapter has no config.
        (ad / "adapter_config.json").unlink()
        steps = ct.next_steps(glm, {"adapter_dir": str(ad), "dest": str(ad.parent), "base_model": "zai-org/GLM-5.3"})
        self.assertEqual([s["command"] for s in steps], [None])

    def test_pack_names_are_quoted(self):
        steps = ct.next_steps({"model": "qwen4", "packs": ["Game feel & 3Cs", "Godot 4.8 (official docs)"]},
                              {"adapter_dir": "/r/a", "dest": "/r", "target_modules": ["q_proj"]})
        ev = self.cmds(steps)[-1]
        self.assertIn("--packs 'Game feel & 3Cs,Godot 4.8 (official docs)' --godot", ev)
        self.assertIn("--packs PACKS", self.cmds(ct.next_steps({"model": "qwen4"}, {"adapter_dir": "/r/a",
                                                                                     "dest": "/r"}))[-1])


# ============================================================================================ registry, part 2


class RegistryStylesTest(Base):
    MODULES = {
        "plainprov": """
            class PlainProvider:                       # no marker at all: just the shape
                name = "plainprov"
                title = "Plain"
                key_env = ()
                def submit(self, recipe_dir, plan, creds, options): return {}
        """,
        "ctdeco": """
            from .. import cloud_train as ct

            @ct.register
            class CtDeco:
                name = "ctdeco"
                def submit(self, recipe_dir, plan, creds, options): return {}
        """,
        "regprov": """
            from ..cloud_train import register_provider

            @register_provider
            class RegProv:
                name = "regprov"
                def submit(self, recipe_dir, plan, creds, options): return {}
        """,
        "oldsdk": """
            from ..cloud_train import register_v2      # a name this copy of Periscope doesn't have
            PROVIDER = None
        """,
        "oldhub": """
            from json import run_job                   # like huggingface_hub too old to have run_job
            from . import register

            @register
            class OldHub:
                name = "oldhub"
        """,
        "helperish": """
            def submit(x): return x                    # a helper: a submit function but no provider class
            name = "not a class attribute"
        """,
    }

    def setUp(self):
        super().setUp()
        self.extra = self.tmp / "styles"
        self.extra.mkdir()
        for mod, src in self.MODULES.items():
            (self.extra / f"{mod}.py").write_text(textwrap.dedent(src))
        registry.__path__.append(str(self.extra))

    def tearDown(self):
        registry.__path__.remove(str(self.extra))
        for m in self.MODULES:
            sys.modules.pop(f"{registry.__name__}.{m}", None)
            registry.unregister(m)
        registry.reset()
        super().tearDown()

    def test_every_documented_registration_style_is_found(self):
        names = registry.module_names()
        for n in ("plainprov", "ctdeco", "regprov", "oldsdk", "oldhub"):
            self.assertIn(n, names)
        self.assertNotIn("helperish", names)
        for n in ("plainprov", "ctdeco", "regprov"):
            self.assertEqual(registry.load(n).name, n)

    def test_import_errors_are_labelled_by_what_went_wrong(self):
        found = {p["name"]: p for p in registry.discover()}
        old = found["oldsdk"]["reason"]
        self.assertNotIn("pip install", old)
        self.assertIn("register_v2", old)
        self.assertIn("don't match", old)
        self.assertEqual(found["oldhub"]["reason"], "json is installed but has no run_job (upgrade it: pip install -U "
                                                    "json)")


# ============================================================================================ what stays home


class HomeOnlyFilesTest(Base):
    """data/manifest.json (pack names, book titles, "nothing was uploaded anywhere"), data/heldout.json,
    data/dropped.jsonl and recipe.json never leave the machine, whatever a provider's plan says."""

    def test_a_plan_sending_the_manifest_is_refused_and_nothing_is_sent(self):
        self.login()
        d = make_recipe(self.tmp, private=True)
        for home in ("data/manifest.json", "data/heldout.json", "recipe.json", "data"):
            with self.subTest(home=home):
                CLOUD.home_file = home
                plan = ct.plan_job(d, "fake", {})
                self.assertFalse(plan["supported"])
                want = "data/heldout.json" if home in ("data/heldout.json", "data") else \
                    "recipe.json" if home == "recipe.json" else "data/manifest.json"
                self.assertIn(want, plan["why"])
                self.assertIn("keeps on this machine", plan["why"])
                self.assertTrue(plan["consent"]["text"].endswith("Nothing would be uploaded."), plan["consent"]["text"])
                with self.assertRaises(ct.CloudError) as cm:
                    ct.submit_job(d, "fake", {}, ct.consent_for(plan, True, True))
                self.assertIn("Nothing was sent", str(cm.exception))
        self.assertEqual(CLOUD.received, [])
        self.assertEqual(ct.read_ledger(d)["uploads"], [])

    def test_a_copy_made_from_a_home_file_is_refused_too(self):
        d = make_recipe(self.tmp)
        CLOUD.home_copy = True
        plan = ct.plan_job(d, "fake", {})
        self.assertFalse(plan["supported"])
        self.assertIn("data/heldout.json", plan["why"])

    def test_what_is_sent_and_what_stays_are_both_in_the_consent_and_the_ledger(self):
        self.login()
        d = make_recipe(self.tmp)
        (d / "data" / "dropped.jsonl").write_text("{}\n")
        (d / "data" / ".DS_Store").write_text("x")                # hidden: neither sent nor named
        plan = ct.plan_job(d, "fake", {})
        sent = sorted(u["path"] for u in plan["consent"]["uploads"])
        self.assertEqual(sent, ["data/prefs.jsonl", "data/train.jsonl", "train_lora.py"])
        self.assertFalse(set(sent) & set(ct.HOME_ONLY_FILES))
        kept = ["data/dropped.jsonl", "data/heldout.json", "data/manifest.json"]
        self.assertEqual(plan["consent"]["kept_home"], kept)
        self.assertIn("Kept on this machine, not sent: " + ", ".join(kept) + ".", plan["consent"]["text"])
        ct.submit_job(d, "fake", {}, ct.consent_for(plan, True))
        e = ct.read_ledger(d)["uploads"][0]
        self.assertEqual(sorted(f["path"] for f in e["files"]), sent)
        self.assertEqual(e["kept_home"], kept)
        self.assertEqual(sorted(CLOUD.received[0]["files"]), sorted(
            [str(d / "data" / "prefs.jsonl"), "data/train.jsonl", "train_lora.py"]))


class ConsentWarningTest(Base):
    def setUp(self):
        super().setUp()
        self.login()
        self.d = make_recipe(self.tmp)
        r = json.loads((self.d / "recipe.json").read_text())
        r["base_hf"] = "Qwen/Qwen4-35B-A3B"
        (self.d / "recipe.json").write_text(json.dumps(r))

    def test_providers_warning_is_in_the_sentence_itself(self):
        CLOUD.consent_warnings = ["the adapter will be trained on zai-org/GLM-5.3 and won't fit zai-org/GLM-5.3-Flash, "
                                  "the recipe's base"]
        plan = ct.plan_job(self.d, "fake", {})
        text = plan["consent"]["text"]
        self.assertIn("The adapter will be trained on zai-org/GLM-5.3 and won't fit zai-org/GLM-5.3-Flash, the "
                      "recipe's base.", text)
        self.assertEqual(plan["consent"]["warnings"], CLOUD.consent_warnings)
        rec = ct.submit_job(self.d, "fake", {}, ct.consent_for(plan, True))
        self.assertIn("won't fit zai-org/GLM-5.3-Flash", rec["consent"]["text"])        # what you agreed to
        self.assertIn("won't fit zai-org/GLM-5.3-Flash", ct.read_ledger(self.d)["uploads"][0]["consent"]["text"])

    def test_core_says_it_when_the_plan_trains_another_model(self):
        CLOUD.base_model_id = "Qwen/Qwen4-235B-A22B"
        text = ct.plan_job(self.d, "fake", {})["consent"]["text"]
        self.assertIn("The adapter will be trained on Qwen/Qwen4-235B-A22B and won't fit Qwen/Qwen4-35B-A3B, "
                      "recipe.json's base", text)
        for same in ("unsloth/Qwen4-35B-A3B", "Qwen/Qwen4-35B-A3B", "accounts/fireworks/models/qwen4-35b-a3b",
                     "/models/q"):
            CLOUD.base_model_id = same
            with self.subTest(base=same):
                plan = ct.plan_job(self.d, "fake", {})
                self.assertNotIn("won't fit", plan["consent"]["text"])
                self.assertEqual(plan["consent"]["warnings"], [])


class ModelFactsTest(Base):
    """One set of facts about Qwen4 35B-A3B and GLM-5.3-Flash everywhere: ids, parameter counts, memory."""

    def test_core_facts_are_the_published_ones(self):
        q, g = ct.MODEL_FACTS["qwen4"], ct.MODEL_FACTS["glm"]
        # Hugging Face's Qwen4 post: ~35B main parameters, ~3.8B active, plus ~20.5B Per-Layer N-gram Embedding
        # parameters, ~56B in total
        self.assertEqual((q["hf_id"], q["params_main"], q["params_ple"], q["params_total"], q["params_active"]),
                         ("Qwen/Qwen4-35B-A3B", 35e9, 20.5e9, 56e9, 3.8e9))
        self.assertEqual((g["hf_id"], g["params_total"], g["params_active"]), ("zai-org/GLM-5.3-Flash", 320e9, 18e9))
        self.assertEqual((g["params_main"], g["params_ple"]), (320e9, 0))                # no PLE table
        for f in (q, g):
            self.assertLessEqual(f["params_main"] + f["params_ple"], f["params_total"] * 1.01)
            self.assertLessEqual(f["params_active"], f["params_main"])
        self.assertIn("huggingface/blog/main/qwen4.md", q["source"])
        for words in ("~3.8B active", "~20.5B Per-Layer N-gram Embedding (PLE)", "~56B in total", "H200 141GB"):
            self.assertIn(words, q["source"])
        self.assertIn("docs.z.ai/guides/vlm/glm-5.3-flash.md", g["source"])
        self.assertIn("recipes.vllm.ai/zai-org/GLM-5.3-Flash", g["source"])

    def test_every_provider_agrees_with_the_core(self):
        from periscope.packs.cloud_providers import fireworks, hf_jobs, ssh, together
        self.assertEqual(hf_jobs.HEADROOM, ct.MEMORY_OVERHEAD)
        counts = ("params_total", "params_active", "params_main", "params_ple")
        for fam, core in ct.MODEL_FACTS.items():
            with self.subTest(fam=fam):
                gb = ct.BYTES_PER_WEIGHT["bf16"] * ct.MEMORY_OVERHEAD / 1e9
                need = round(core["params_total"] * gb)
                hf, sh, tg = hf_jobs.FAMILIES[fam], ssh.MODEL_FACTS[fam], together.FAMILIES[fam]
                self.assertEqual(hf["suggest"], core["hf_id"])
                self.assertEqual(sh["hf_id"], core["hf_id"])
                self.assertIn(core["hf_id"], tg["candidates"])
                self.assertEqual(tuple(hf[k] for k in counts), tuple(core[k] for k in counts))
                self.assertEqual(tuple(sh[k] for k in counts), tuple(core[k] for k in counts))
                self.assertEqual(hf["need_gb"], need)
                self.assertEqual(sh["need_gb"], need)
                if core["params_ple"]:          # the ple_offload figure: the main parameters only
                    self.assertEqual(hf["need_gb_ple_offload"], round(core["params_main"] * gb))
                    self.assertEqual(sh["need_gb_ple_offload"], round(core["params_main"] * gb))
                    self.assertIn(f"= {hf['need_gb_ple_offload']:g} GB", hf["need_basis_ple_offload"])
                    self.assertIn(f"= {sh['need_gb_ple_offload']:g} GB", sh["basis_ple_offload"])
                self.assertIn(f"= {hf['need_gb']:g} GB", hf["need_basis"])
                self.assertIn(f"= {sh['need_gb']:g} GB", sh["basis"])
                # the disk: the whole bf16 checkpoint, PLE table included
                self.assertEqual(hf["weights_gb"], round(core["params_total"] * ct.BYTES_PER_WEIGHT["bf16"] / 1e9))
                self.assertEqual(hf["weights_gb"], sh["weights_gb"])
                self.assertEqual(hf["title"], core["title"])
                self.assertEqual(sh["name"], core["title"])
                self.assertTrue(together._is_spark_model(core["hf_id"], fam))
        self.assertTrue(fireworks._is_qwen4_spark_model(ct.MODEL_FACTS["qwen4"]["hf_id"]))
        self.assertTrue(fireworks._is_glm_flash_model(ct.MODEL_FACTS["glm"]["hf_id"]))
        self.assertIn("Qwen/Qwen4-35B-A3B", together.DOCS_MODELS)

    def test_gpu_memory_per_flavor_matches_the_core_gpu_table(self):
        from periscope.packs.cloud_providers import hf_jobs, ssh
        for name, model, count, total_gb, _disk, _usd in hf_jobs.BUILTIN_HARDWARE:
            if not count:
                continue
            with self.subTest(flavor=name):
                key, n = ct._gpu_match(model)
                self.assertIsNotNone(key, model)
                self.assertEqual(total_gb / count, ct.GPU_SPECS[key]["memory_gb"])
                key2, n2 = ct._gpu_match(name)
                self.assertEqual(key2, key)
        for key, _pat in ssh._GPU_PATTERNS:
            self.assertIn(key, ct.GPU_SPECS)

    def test_estimate_knows_the_two_models_parameter_counts(self):
        d = make_recipe(self.tmp, arch="glm")
        est = ct.estimate(d, gpu="h200x8")
        self.assertEqual((est["params_total"], est["params_active"]), (320e9, 18e9))
        self.assertAlmostEqual(est["flops"], 6 * 18e9 * 300 * 2)
        self.assertAlmostEqual(est["memory_gb"], 768.0)              # memory counts every parameter
        self.assertIn("docs.z.ai", est["assumptions"][0])
        q = ct.estimate(make_recipe(self.tmp / "q"))
        self.assertEqual((q["params_total"], q["params_active"], q["params_main"], q["params_ple"]),
                         (56e9, 3.8e9, 35e9, 20.5e9))
        self.assertAlmostEqual(q["flops"], 6 * 3.8e9 * 300 * 2)                 # time: the active parameters
        self.assertAlmostEqual(q["memory_gb"], 134.4)                            # memory: all 56B, PLE included
        self.assertIn("Qwen4 35B-A3B has 56B in total (35B main + 20.5B in its Per-Layer N-gram Embedding (PLE) "
                      "table) and 3.8B active per token", q["assumptions"][0])
        # a 'glm' recipe on another GLM: its size isn't known, so nothing is assumed
        other = make_recipe(self.tmp / "o", arch="glm")
        r = json.loads((other / "recipe.json").read_text())
        r["base_hf"] = "zai-org/GLM-4.6"
        (other / "recipe.json").write_text(json.dumps(r))
        with self.assertRaises(ValueError):
            ct.estimate(other)
        self.assertEqual(ct.estimate(other, 355e9, 32e9)["params_active"], 32e9)

    def test_qwen3_5_is_not_qwen4(self):
        self.assertIsNone(ct.recipe_arch({"model": "qwen3.5-4b"}))
        self.assertIsNone(ct.recipe_arch({"base_hf": "Qwen/Qwen3.5-35B-A3B"}))
        self.assertEqual(ct.recipe_arch({"base_hf": "Qwen/Qwen4-35B-A3B"}), "qwen4")


if __name__ == "__main__":
    unittest.main()
