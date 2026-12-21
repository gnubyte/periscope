"""Together AI provider: checked against a stub of Together's API that answers the way the official SDKs expect
(together-python 37da5cd6, together-py 4a5ebe74). Nothing here talks to the real service.

    cd engine && .venv/bin/python -W ignore -m unittest tests/cloud_together_test.py -v

What the stub mimics: the signed-URL upload (POST /files -> 302 + Location + X-Together-File-Id, PUT to storage,
POST /files/{id}/preprocess, 409 for a file it already holds), GET /models, GET /fine-tunes/models/limits,
POST /fine-tunes/estimate-price, POST/GET /fine-tunes, GET /fine-tunes/{id} moving through Together's statuses,
GET /fine-tunes/{id}/events, POST /fine-tunes/{id}/cancel, GET /finetune/download (redirect to storage on another
host, tar.gz or zip), DELETE /files/{id} and DELETE /fine-tunes/{id}. A wrong key gets a 401 whose body echoes
the key back, so the tests can see it never leaks.

Also covered: recipes in the exact layout packs/lora_recipe.py writes (recipe.json "hyperparameters"; targets
'attention' mapped to the family's attention modules; train_on 'last' masking earlier answers); settings Together
can't take becoming blockers; the provider's own consent lock (options, an agreed plan block, or cloud_train's fresh
ledger entry; plan_job's plan alone uploads nothing); failures after the file id is issued deleting the file again;
storage and download redirects checked (https only, no private address literals, no credentials in the URL);
unknown job statuses; the price cap with no estimate; the privacy rule agreeing with cloud_train.recipe_privacy.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import os
import re
import socket
import struct
import sys
import tarfile
import tempfile
import threading
import time
import unittest
import zipfile
from pathlib import Path
from unittest import mock
from urllib.parse import parse_qs, urlsplit

import httpx

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

from periscope.packs.cloud_providers import together as T  # noqa: E402

try:                                   # only the real-HTTP test needs these (module level: FastAPI reads the
    import uvicorn                     # route annotations from this module's globals)
    from fastapi import FastAPI, Request, Response
except ImportError:                    # pragma: no cover
    uvicorn = FastAPI = Request = Response = None

KEY = "tgp_v1_SECRETkey0123456789abcdefSECRET"
CREDS = {"TOGETHER_API_KEY": KEY}
API = "https://api.together.test/v1"
CONSENT = {"provider": "together", "uploads_ok": True}

GLM53_LIMITS = {
    "model_name": "zai-org/GLM-5.3", "default_gradient_accumulation_steps": 1,
    "lora_training": {"default_rank": 16, "max_rank": 16, "min_batch_size": 8, "max_batch_size": 32,
                      "max_batch_size_dpo": 16,
                      "target_modules": ["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"]},
    "max_learning_rate": 0.01, "min_learning_rate": 1e-6, "max_num_checkpoints": 10, "max_num_epochs": 20,
    "max_num_evals": 10, "max_seq_length_dpo": 25344, "max_seq_length_sft": 50688, "merge_output_lora": False,
    "min_max_seq_length": 1024, "supports_full_training": False, "supports_reasoning": True,
    "supports_tools": True, "supports_vision": False,
}
QWEN4_LIMITS = {
    **GLM53_LIMITS, "model_name": "Qwen/Qwen4-35B-A3B", "max_seq_length_sft": 32768, "max_seq_length_dpo": 16384,
    "lora_training": {"default_rank": 16, "max_rank": 64, "min_batch_size": 8, "max_batch_size": 64,
                      "max_batch_size_dpo": 32,
                      "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z",
                                         "out_proj", "w_up", "w_gate", "w_down"]},
}
FLASH_LIMITS = {**GLM53_LIMITS, "model_name": "zai-org/GLM-5.3-Flash"}


def safetensors_bytes() -> bytes:
    """A small but valid safetensors file: two float32 LoRA matrices."""
    header = {"base_model.model.layers.0.self_attn.o_proj.lora_A.weight":
              {"dtype": "F32", "shape": [2, 4], "data_offsets": [0, 32]},
              "base_model.model.layers.0.self_attn.o_proj.lora_B.weight":
              {"dtype": "F32", "shape": [4, 2], "data_offsets": [32, 64]}}
    h = json.dumps(header).encode()
    h += b" " * (-len(h) % 8)
    return struct.pack("<Q", len(h)) + h + struct.pack("<16f", *range(16))


def adapter_files(base="zai-org/GLM-5.3", targets=("q_a_proj", "o_proj")) -> dict[str, bytes]:
    cfg = {"peft_type": "LORA", "r": 16, "lora_alpha": 32, "target_modules": list(targets),
           "base_model_name_or_path": base, "task_type": "CAUSAL_LM"}
    return {"adapter_config.json": json.dumps(cfg).encode(), "adapter_model.safetensors": safetensors_bytes()}


def make_tar_gz(files: dict[str, bytes], prefix="") -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tf:
        for name, data in sorted(files.items()):
            info = tarfile.TarInfo(prefix + name)
            info.size = len(data)
            info.mtime = 0
            tf.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def make_zip(files: dict[str, bytes], prefix="") -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        for name, data in sorted(files.items()):
            z.writestr(prefix + name, data)
    return buf.getvalue()


class FakeTogether:
    """Together's API as the SDKs see it, for httpx.MockTransport. Every request is recorded with its headers."""

    def __init__(self, models=None, catalog=None, archive=None, redirect_download=True, estimate=None):
        self.limits = models if models is not None else {"zai-org/GLM-5.3": GLM53_LIMITS,
                                                         "Qwen/Qwen4-35B-A3B": QWEN4_LIMITS}
        self.catalog = catalog if catalog is not None else ["zai-org/GLM-5.3", "zai-org/GLM-4.6",
                                                             "meta-llama/Llama-4-Scout"]
        self.archive = archive if archive is not None else make_tar_gz(adapter_files(), prefix="ft-adapter/")
        self.redirect_download = redirect_download
        self.estimate = estimate or {"estimation_available": True, "allowed_to_proceed": True,
                                     "estimated_total_price": 12.5, "user_limit": 100.0,
                                     "estimated_train_token_count": 1000.0, "estimated_eval_token_count": 0.0}
        self.requests: list[tuple[str, str, dict]] = []
        self.pending_uploads: dict[str, dict] = {}
        self.files: dict[str, dict] = {}
        self.jobs: dict[str, dict] = {}
        self.created: list[dict] = []
        self.fail_create: str | None = None
        self.fail_once: dict[tuple[str, str], int] = {}
        self.progression = ["pending", "queued", "running", "running", "compressing", "completed"]
        self.n = 0

    # -- helpers
    def transport(self):
        return httpx.MockTransport(self.handle)

    def client(self):
        return httpx.Client(transport=self.transport())

    @staticmethod
    def j(status, body, headers=None):
        return httpx.Response(status, json=body, headers=headers)

    def api_requests(self):
        return [r for r in self.requests if urlsplit(r[1]).hostname == "api.together.test"]

    # -- routing
    def handle(self, req: httpx.Request) -> httpx.Response:
        req.read()                         # uploads are streamed in chunks
        url = urlsplit(str(req.url))
        self.requests.append((req.method, str(req.url), dict(req.headers)))
        key = (req.method, url.path)
        if self.fail_once.get(key):
            self.fail_once[key] -= 1
            return self.j(503, {"error": {"message": "busy"}})
        if url.hostname == "uploads.storage.test":
            return self.storage_put(req, url)
        if url.hostname == "dl.storage.test":
            return httpx.Response(200, content=self.archive, headers={"content-type": "application/x-tar"})
        if url.hostname != "api.together.test":
            return self.j(404, {"error": "unknown host"})
        auth = req.headers.get("authorization", "")
        if auth != f"Bearer {KEY}":
            return self.j(401, {"error": {"message": f"Invalid API key provided: {auth}"}})
        p, q = url.path.removeprefix("/v1/"), parse_qs(url.query)
        m = req.method
        if m == "GET" and p == "models":
            return self.j(200, [{"id": i, "object": "model", "pricing": {}} for i in self.catalog])
        if m == "GET" and p == "fine-tunes/models/limits":
            lim = self.limits.get(q.get("model_name", [""])[0])
            return self.j(200, lim) if lim else self.j(404, {"error": {"message": "model not supported"}})
        if m == "POST" and p == "files":
            return self.start_upload(req)
        if m == "POST" and re.fullmatch(r"files/[^/]+/preprocess", p):
            fid = p.split("/")[1]
            f = self.files.get(fid)
            if not f:
                return self.j(404, {"error": "no such file"})
            f["processed"] = True
            return self.j(200, {"id": fid, "object": "file", "filename": f["name"], "bytes": len(f["content"]),
                                "purpose": "fine-tune", "LineCount": f["content"].count(b"\n"), "Processed": True})
        if m == "DELETE" and re.fullmatch(r"files/[^/]+", p):
            fid = p.split("/")[1]
            if self.files.pop(fid, None) is None:
                return self.j(404, {"error": {"message": "file not found"}})
            return self.j(200, {"id": fid, "object": "file", "deleted": True})
        if m == "POST" and p == "fine-tunes/estimate-price":
            return self.j(200, self.estimate)
        if m == "POST" and p == "fine-tunes":
            return self.create_job(json.loads(req.content))
        if m == "GET" and p == "fine-tunes":
            return self.j(200, {"object": "list", "data": list(self.jobs.values())})
        mm = re.fullmatch(r"fine-tunes/(ft-[\w-]+)(/events|/cancel)?", p)
        if mm:
            job = self.jobs.get(mm.group(1))
            if job is None:
                return self.j(404, {"error": {"message": "job not found"}})
            if m == "GET" and mm.group(2) is None:
                return self.j(200, self.advance(job))
            if m == "GET" and mm.group(2) == "/events":
                return self.j(200, {"object": "list", "data": job["events"]})
            if m == "POST" and mm.group(2) == "/cancel":
                job["status"] = "cancel_requested"
                job["fixed"] = True
                return self.j(200, self.public(job))
            if m == "DELETE" and mm.group(2) is None:
                assert q.get("force") == ["false"], q
                del self.jobs[job["id"]]
                return self.j(200, {"message": "Fine-tune job deleted"})
        if m == "GET" and p == "finetune/download":
            job = self.jobs.get(q.get("ft_id", [""])[0])
            if job is None or job["status"] != "completed":
                return self.j(400, {"error": {"message": "job not complete"}})
            assert q.get("checkpoint") == ["adapter"], q
            if self.redirect_download:
                return httpx.Response(302, headers={"location": f"https://dl.storage.test/{job['id']}.tar.gz?sig=x"})
            return httpx.Response(200, content=self.archive, headers={"content-type": "application/octet-stream"})
        return self.j(404, {"error": {"message": f"no route {m} {p}"}})

    def start_upload(self, req):
        assert req.headers["content-type"].startswith("multipart/form-data"), req.headers["content-type"]
        fields = dict(re.findall(rb'name="(\w+)"\r\n\r\n(.*?)\r\n--', req.content, re.S))
        fields = {k.decode(): v.decode() for k, v in fields.items()}
        assert fields.get("purpose") == "fine-tune" and fields.get("file_type") == "jsonl", fields
        for fid, f in self.files.items():
            if f["checksum"] == fields["checksum"]:
                return self.j(409, {"file_id": fid, "message": "file already exists"})
        fid = f"file-{len(self.files) + len(self.pending_uploads) + 1:04d}"
        self.pending_uploads[fid] = fields
        return httpx.Response(302, headers={"Location": f"https://uploads.storage.test/put/{fid}?X-Sig=abc",
                                            "X-Together-File-Id": fid})

    def storage_put(self, req, url):
        assert req.method == "PUT"
        fid = url.path.rsplit("/", 1)[-1]
        fields = self.pending_uploads.pop(fid)
        assert hashlib.sha256(req.content).hexdigest() == fields["checksum"], "checksum must be the file's sha256"
        self.files[fid] = {"name": fields["file_name"], "content": req.content, "checksum": fields["checksum"],
                           "processed": False}
        return httpx.Response(200)

    def create_job(self, body):
        self.created.append(body)
        if self.fail_create:
            return self.j(400, {"error": {"message": self.fail_create}})
        f = self.files.get(body.get("training_file"))
        if not f or not f["processed"]:
            return self.j(400, {"error": {"message": "training_file not found or not processed"}})
        self.n += 1
        jid = f"ft-{self.n:04d}-abcd"
        job = {"id": jid, "status": "pending", "model": body.get("model"), "i": 0, "fixed": False,
               "model_output_name": f"me/{body.get('model', 'x')}-{body.get('suffix')}",
               "n_epochs": body.get("n_epochs"), "training_type": body.get("training_type"),
               "events": [{"object": "fine-tune-event", "created_at": "2026-12-21T10:00:00Z", "level": "Info",
                           "type": "JOB_PENDING", "message": "Fine tune request created"}]}
        self.jobs[jid] = job
        return self.j(200, self.public(job))

    @staticmethod
    def public(job):
        return {k: v for k, v in job.items() if k not in ("i", "fixed")}

    def advance(self, job):
        if not job["fixed"]:
            job["status"] = self.progression[min(job["i"], len(self.progression) - 1)]
            job["i"] += 1
        st = job["status"]
        job["total_steps"] = 100
        job["steps_completed"] = {"pending": 0, "queued": 0, "running": 20 * job["i"], "compressing": 100,
                                  "completed": 100}.get(st, 0)
        if st == "running" and not any(e["type"] == "TRAINING_START" for e in job["events"]):
            job["events"].append({"object": "fine-tune-event", "created_at": "2026-12-21T10:05:00Z",
                                  "level": "Info", "type": "TRAINING_START", "message": "Training started"})
        if st == "completed" and not any(e["type"] == "JOB_COMPLETE" for e in job["events"]):
            job["events"].append({"object": "fine-tune-event", "created_at": "2026-12-21T11:00:00Z",
                                  "level": "Info", "type": "JOB_COMPLETE", "message": "Job finished"})
        return self.public(job)


def make_recipe(root: Path, model="glm", private=False, rank=32, targets=None, bad_rows=0, prefs=True,
                base_hf=None) -> tuple[dict, Path]:
    d = root / "lora" / "godot-glm"
    (d / "data").mkdir(parents=True)
    rows = []
    for i in range(6):
        rows.append({"messages": [{"role": "system", "content": "You are a Godot 4 expert."},
                                  {"role": "user", "content": f"How do I move a CharacterBody2D? ({i})"},
                                  {"role": "assistant", "content": f"Call move_and_slide() after setting velocity. {i}"}],
                     "source": {"kind": "behaviour", "pack": "godot-4", "id": f"b{i}"}, "weight": 1.0})
    for i in range(bad_rows):
        rows.append({"messages": [{"role": "user", "content": "a"}, {"role": "user", "content": "b"}],
                     "source": {}, "weight": 1})
    (d / "data" / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    if prefs:
        pr = [{"prompt": [{"role": "user", "content": f"Make the player jump {i}"}],
               "chosen": [{"role": "assistant", "content": "velocity.y = JUMP_VELOCITY when is_on_floor()"}],
               "rejected": [{"role": "assistant", "content": "position.y -= 10"}], "source": {}, "weight": 1}
              for i in range(3)]
        (d / "data" / "prefs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in pr), encoding="utf-8")
    (d / "data" / "manifest.json").write_text(json.dumps({"format": "training-export/1", "private": private}))
    recipe = {"format": "lora-recipe/1", "model": model,
              "base_hf": base_hf or {"glm": "zai-org/GLM-5.3-Flash", "qwen4": "Qwen/Qwen4-35B-A3B"}[model],
              "lora": {"r": rank, "alpha": rank * 2, "dropout": 0.05,
                       "target_modules": targets if targets is not None else
                       (["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj", "gate_proj"]
                        if model == "glm" else ["q_proj", "k_proj", "v_proj", "o_proj"])},
              "train": {"epochs": 2, "learning_rate": 2e-4, "batch_size": 1, "grad_accum": 16,
                        "max_seq_len": 4096, "seed": 7}}
    (d / "recipe.json").write_text(json.dumps(recipe))
    return recipe, d


FALLBACK_HYPER = {"r": 16, "alpha": 16, "dropout": 0.0, "lr": 2e-4, "epochs": 2, "max_seq": 1024, "batch": 1,
                  "grad_accum": 4, "seed": 0, "targets": "attention", "thinking": "off", "train_on": "last"}


def _lora_recipe():
    """packs/lora_recipe.py when it imports here (it is written alongside this module), else None."""
    try:
        from periscope.packs import lora_recipe
        return lora_recipe
    except Exception:                  # pragma: no cover
        return None


def make_real_recipe(root: Path, model="qwen4", hyper=None, manifest_private=False, personal=None,
                     multi_turn=True) -> tuple[dict, Path]:
    """A recipe folder in exactly the layout packs/lora_recipe.py's make_recipe writes: recipe.json with
    "hyperparameters" (lora_recipe.HYPER overridden by `hyper`), "base": {"hf"}, top-level "private": true,
    "personal_copies", "data": {"dir": "data"}; data/train.jsonl rows with "messages", "source", "weight"."""
    LR = _lora_recipe()
    base_hyper = dict(LR.HYPER) if LR is not None else dict(FALLBACK_HYPER)
    fmt = getattr(LR, "FORMAT", "lora-recipe/1") if LR is not None else "lora-recipe/1"
    d = root / "lora" / f"{model}-godot-4"
    (d / "data").mkdir(parents=True)
    rows = [{"messages": [{"role": "system", "content": "You are a Godot 4 expert."},
                          {"role": "user", "content": f"How do I move a CharacterBody2D? ({i})"},
                          {"role": "assistant", "content": f"Set velocity, then call move_and_slide(). {i}"}],
             "source": {"kind": "behaviour", "pack": "godot-4", "id": f"b{i}"}, "weight": 1.0} for i in range(4)]
    if multi_turn:
        rows.append({"messages": [{"role": "user", "content": "What node do I use for a player?"},
                                  {"role": "assistant", "content": "CharacterBody2D."},
                                  {"role": "user", "content": "And how does it jump?"},
                                  {"role": "assistant", "content": "velocity.y = JUMP_VELOCITY when on the floor."}],
                     "source": {"kind": "correction", "pack": "godot-4", "id": "c1"}, "weight": 2.0})
    (d / "data" / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (d / "data" / "manifest.json").write_text(json.dumps({"format": "training-export/1", "private": manifest_private,
                                                          "counts": {"train": len(rows)}}))
    recipe = {
        "format": fmt, "slug": d.name, "name": "Godot 4 for Qwen4", "model": model, "model_how": "asked for",
        "route": "lora16" if model == "qwen4" else "cloud", "route_why": "", "fallback_route": None,
        "engine": "peft",
        "packs": [{"id": "p1", "slug": "godot-4", "name": "Godot 4", "version": 3, "path": str(root / "packs"),
                   "personal_copies": bool(personal)}],
        "private": True, "personal_copies": list(personal or []),
        "notice": "For your private training: nothing in this folder uploads anything.",
        "base": {"gguf": None, "gguf_path": None, "gguf_found": False, "arch": None, "gguf_name": None,
                 "fused_qkv_gate": None, "fingerprint": None,
                 "hf": {"qwen4": "Qwen/Qwen4-35B-A3B", "glm": "zai-org/GLM-5.3-Flash"}[model], "hf_model_type": None},
        "hyperparameters": {**base_hyper, **(hyper or {})}, "hyperparameter_sources": {},
        "data": {"dir": "data", "files": ["train.jsonl", "manifest.json"], "train_rows": len(rows), "prefs": False,
                 "val": False},
        "created": "2026-12-20T10:00:00Z", "updated": "2026-12-20T10:00:00Z", "history": [],
    }
    (d / "recipe.json").write_text(json.dumps(recipe))
    return recipe, d


def routed(fake: "FakeTogether", fn) -> httpx.Client:
    """A client whose requests go to `fn(req)` first; when it returns None, the fake answers as usual."""
    def handle(req):
        out = fn(req)
        if out is None:
            return fake.handle(req)
        req.read()
        fake.requests.append((req.method, str(req.url), dict(req.headers)))
        return out
    return httpx.Client(transport=httpx.MockTransport(handle))


class Capture(logging.Handler):
    def __init__(self):
        super().__init__(logging.DEBUG)
        self.lines: list[str] = []

    def emit(self, record):
        self.lines.append(record.getMessage())


class TmpCase(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.root = Path(self._td.name)
        self.sleeps: list[float] = []
        self.addCleanup(self._td.cleanup)
        # no real key from this machine, and Periscope's data folder (saved credentials, job index) in the temp dir
        env = mock.patch.dict("os.environ", {"PERISCOPE_DATA": str(self.root / "periscope-data")}, clear=False)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("TOGETHER_API_KEY", None)

    def provider(self, fake: FakeTogether, **kw) -> T.TogetherProvider:
        return T.TogetherProvider(base_url=API, client=fake.client(), sleep=self.sleeps.append,
                                  now=lambda: "2026-12-21T10:00:00+00:00", **kw)

    def assertNoKey(self, *things):
        for t in things:
            text = t if isinstance(t, str) else json.dumps(t, default=str)
            self.assertNotIn(KEY, text)
            self.assertNotIn(KEY[8:24], text)


# ---------------------------------------------------------------------------------------------- data rules

class DataRulesTest(unittest.TestCase):
    def test_good_chat_passes(self):
        self.assertEqual(T.check_messages([{"role": "system", "content": "s"}, {"role": "user", "content": "q"},
                                           {"role": "assistant", "content": "a", "weight": 1}]), [])

    def test_each_rule(self):
        cases = {
            "alternate": [{"role": "user", "content": "a"}, {"role": "user", "content": "b"},
                          {"role": "assistant", "content": "c"}],
            "Together accepts system": [{"role": "human", "content": "a"}, {"role": "assistant", "content": "b"}],
            "after the start": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"},
                                {"role": "system", "content": "c"}, {"role": "user", "content": "d"},
                                {"role": "assistant", "content": "e"}],
            "weight 2": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "b", "weight": 2}],
            "has no text": [{"role": "user", "content": "a"}, {"role": "assistant", "content": "  "}],
            "no assistant message": [{"role": "user", "content": "a"}],
            "multimodal": [{"role": "user", "content": [{"type": "text", "text": "a"}]},
                           {"role": "assistant", "content": "b"}],
            "is empty": [],
        }
        for needle, msgs in cases.items():
            with self.subTest(needle):
                problems = T.check_messages(msgs)
                self.assertTrue(problems, msgs)
                self.assertTrue(any(needle in p for p in problems), problems)
        self.assertIn("must be a list", T.check_messages("hi")[0])
        self.assertTrue(T.check_messages([{"role": "user", "content": "a"},
                                          {"role": "assistant", "content": "b", "weight": True}]))

    def test_rows_become_together_chats(self):
        rec, probs = T.to_together_chat({"messages": [{"role": "user", "content": "q", "extra": 1},
                                                      {"role": "assistant", "content": "a"}],
                                         "source": {"kind": "fact"}, "weight": 2.0})
        self.assertEqual(probs, [])
        self.assertEqual(rec, {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]})
        rec, _ = T.to_together_chat({"conversations": [{"from": "system", "value": "s"},
                                                       {"from": "human", "value": "q"},
                                                       {"from": "gpt", "value": "a"}], "weight": 1})
        self.assertEqual([m["role"] for m in rec["messages"]], ["system", "user", "assistant"])
        rec, _ = T.to_together_chat({"instruction": "Do X", "input": "with Y", "output": "done", "system": "s",
                                     "history": [["earlier q", "earlier a"]]})
        self.assertEqual([m["role"] for m in rec["messages"]], ["system", "user", "assistant", "user", "assistant"])
        self.assertEqual(rec["messages"][3]["content"], "Do X\n\nwith Y")
        rec, probs = T.to_together_chat({"text": "plain"})
        self.assertIsNone(rec)
        self.assertIn("no 'messages'", probs[0])
        rec, _ = T.to_together_chat({"messages": [{"role": "user", "content": "q"},
                                                  {"role": "assistant", "content": "a"}], "tools": [{"x": 1}]})
        self.assertEqual(rec["tools"], [{"x": 1}])

    def test_preferences_become_together_preference_records(self):
        rec, probs = T.to_together_preference({"prompt": [{"role": "user", "content": "q"}],
                                               "chosen": [{"role": "assistant", "content": "good"}],
                                               "rejected": [{"role": "assistant", "content": "bad"}],
                                               "source": {}, "weight": 1})
        self.assertEqual(probs, [])
        self.assertEqual(rec, {"input": {"messages": [{"role": "user", "content": "q"}]},
                               "preferred_output": [{"role": "assistant", "content": "good"}],
                               "non_preferred_output": [{"role": "assistant", "content": "bad"}]})
        rec, _ = T.to_together_preference({"conversations": [{"from": "human", "value": "q"}],
                                           "chosen": {"from": "gpt", "value": "g"},
                                           "rejected": {"from": "gpt", "value": "b"}})
        self.assertEqual(rec["preferred_output"], [{"role": "assistant", "content": "g"}])
        rec, _ = T.to_together_preference({"instruction": "q", "input": "", "chosen": "g", "rejected": "b"})
        self.assertEqual(rec["input"]["messages"], [{"role": "user", "content": "q"}])
        _, probs = T.to_together_preference({"prompt": [{"role": "user", "content": "q"},
                                                        {"role": "assistant", "content": "a"}],
                                             "chosen": "g", "rejected": "b"})
        self.assertIn("the prompt ends with an assistant message", probs)
        _, probs = T.to_together_preference({"prompt": [{"role": "user", "content": "q"}], "chosen": "g"})
        self.assertIn("'rejected' must be one assistant answer", probs)

    def test_staging_lists_every_bad_line(self):
        with tempfile.TemporaryDirectory() as td:
            src, dst = Path(td) / "train.jsonl", Path(td) / "out" / "train.together.jsonl"
            good = {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}]}
            bad = {"messages": [{"role": "assistant", "content": "a"}, {"role": "assistant", "content": "b"}]}
            src.write_text(json.dumps(good) + "\n" + json.dumps(bad) + "\n\nnot json\n" + json.dumps(good) + "\n")
            res = T.stage_jsonl(src, dst, T.to_together_chat, drop_invalid=False)
            self.assertEqual((res["rows"], res["written"], res["dropped"]), (4, 2, 2))
            self.assertEqual([p["line"] for p in res["problems"]], [2, 4])
            self.assertIsNone(res["path"])
            self.assertFalse(dst.exists())
            res = T.stage_jsonl(src, dst, T.to_together_chat, drop_invalid=True)
            self.assertEqual(res["path"], str(dst))
            lines = dst.read_text().splitlines()
            self.assertEqual(len(lines), 2)
            self.assertEqual(json.loads(lines[0]), good)
            # a later plan with problems removes the old staged copy, so it can't be uploaded by mistake
            T.stage_jsonl(src, dst, T.to_together_chat, drop_invalid=False)
            self.assertFalse(dst.exists())


# ---------------------------------------------------------------------------------------------------- plan

class PlanTest(TmpCase):
    def test_glm_recipe_refused_when_together_only_has_glm53(self):
        fake = FakeTogether()
        recipe, d = make_recipe(self.root, "glm")
        plan = self.provider(fake).plan(recipe, d, {"creds": CREDS})
        self.assertFalse(plan["supported"])
        self.assertEqual(plan["base_model_id"], "zai-org/GLM-5.3")
        self.assertTrue(plan["warnings"][0].startswith("WARNING"))
        self.assertIn("not GLM-5.3-Flash", plan["warnings"][0])
        self.assertIn("allow_different_base", plan["why"])
        self.assertEqual(plan["limits_from"], "api")
        self.assertNoKey(plan)

    def test_glm_with_allow_different_base_clamps_rank_and_keeps_attention_only(self):
        fake = FakeTogether()
        recipe, d = make_recipe(self.root, "glm", rank=32)
        plan = self.provider(fake).plan(recipe, d, {"creds": CREDS, "allow_different_base": True})
        self.assertTrue(plan["supported"], plan["why"])
        self.assertIn("not GLM-5.3-Flash", plan["warnings"][0])
        tt = plan["request"]["training_type"]
        self.assertEqual((tt["type"], tt["lora_r"], tt["lora_alpha"]), ("Lora", 16, 32))
        self.assertTrue(any("rank 32 asked" in n and "at most 16" in n for n in plan["notes"]), plan["notes"])
        self.assertEqual(plan["targets"], ["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"])
        self.assertEqual(tt["lora_trainable_modules"], "q_a_proj,q_b_proj,kv_a_proj_with_mqa,kv_b_proj,o_proj")
        self.assertTrue(any("gate_proj" in n and "left out" in n for n in plan["notes"]))
        self.assertTrue(any("attention only" in n and "lora merge" in n for n in plan["notes"]))
        r = plan["request"]
        self.assertEqual((r["model"], r["n_epochs"], r["learning_rate"], r["batch_size"], r["max_seq_length"]),
                         ("zai-org/GLM-5.3", 2, 2e-4, 16, 4096))
        self.assertEqual(r["training_method"], {"method": "sft", "train_on_inputs": "auto"})
        self.assertEqual(r["random_seed"], 7)
        self.assertTrue(r["suffix"].startswith("periscope-") and len(r["suffix"]) <= 40)
        self.assertNotIn("godot", r["suffix"])            # the recipe's name doesn't leave the machine
        self.assertEqual(len(plan["uploads"]), 1)
        up = plan["uploads"][0]
        self.assertEqual((up["from"], up["data"]), ("data/train.jsonl", True))   # cloud_train: this is training data
        staged = Path(up["path"])
        self.assertEqual(staged.parent, d / "cloud" / "staging" / "together")
        self.assertEqual(up["bytes"], staged.stat().st_size)
        self.assertEqual(up["sha256"], T._sha256(staged))
        rows = [json.loads(x) for x in staged.read_text().splitlines()]
        self.assertEqual(len(rows), 6)
        self.assertTrue(all(set(r) == {"messages"} for r in rows))
        self.assertTrue(any("prefs.jsonl isn't used" in n for n in plan["notes"]))
        self.assertGreater(plan["estimate"]["tokens_approx"], 0)
        self.assertIsNone(plan["estimate"]["price_usd"])
        for k in ("supported", "why", "base_model_id", "hardware", "estimate", "uploads", "downloads", "targets",
                  "notes", "keeps_data_until"):
            self.assertIn(k, plan)

    def test_flash_is_picked_when_together_offers_it(self):
        fake = FakeTogether(models={"zai-org/GLM-5.3": GLM53_LIMITS, "zai-org/GLM-5.3-Flash": FLASH_LIMITS})
        recipe, d = make_recipe(self.root, "glm")
        plan = self.provider(fake).plan(recipe, d, {"creds": CREDS})
        self.assertTrue(plan["supported"], plan["why"])
        self.assertEqual(plan["base_model_id"], "zai-org/GLM-5.3-Flash")
        self.assertEqual(plan["warnings"], [])

    def test_explicit_glm53_base_still_warns(self):
        fake = FakeTogether(models={"zai-org/GLM-5.3": GLM53_LIMITS, "zai-org/GLM-5.3-Flash": FLASH_LIMITS})
        recipe, d = make_recipe(self.root, "glm")
        plan = self.provider(fake).plan(recipe, d, {"creds": CREDS, "base_model_id": "zai-org/GLM-5.3"})
        self.assertFalse(plan["supported"])
        self.assertIn("not GLM-5.3-Flash", plan["warnings"][0])

    def test_without_credentials_the_docs_limits_are_used_and_said_so(self):
        recipe, d = make_recipe(self.root, "qwen4", rank=32)
        tg = T.TogetherProvider(base_url=API, client=httpx.Client(transport=httpx.MockTransport(
            lambda r: self.fail(f"plan made a request without credentials: {r.url}"))))
        plan = tg.plan(recipe, d, {})
        # docs-only limits are never 'ready to submit': confirm with the key first, and Qwen4's docs entry was
        # about LoRA post-training, which may be Together's separate RL service, not /fine-tunes
        self.assertFalse(plan["supported"])
        self.assertIn("isn't confirmed for LoRA fine-tuning", plan["why"])
        self.assertIn("/v1/rl/supported-models", plan["why"])
        self.assertIn("'hf-jobs' or 'ssh'", plan["why"])
        self.assertEqual(plan["limits_from"], "docs")
        self.assertEqual(plan["base_model_id"], "Qwen/Qwen4-35B-A3B")
        self.assertTrue(any("not confirmed with the API" in n for n in plan["notes"]))
        self.assertEqual(plan["request"]["training_type"]["lora_r"], 32)       # under the documented max of 64
        self.assertEqual(plan["targets"], ["q_proj", "k_proj", "v_proj", "o_proj"])
        self.assertTrue(any("isn't known here" in n for n in plan["notes"]))
        self.assertTrue(any("llama.cpp" in n and "lora fuse" in n for n in plan["notes"]))
        # the GLM recipe offline: the only documented GLM is GLM-5.3, so it's refused with the warning
        recipe, d2 = make_recipe(self.root / "g", "glm")
        plan = tg.plan(recipe, d2, {})
        self.assertFalse(plan["supported"])
        self.assertIn("not GLM-5.3-Flash", plan["warnings"][0])
        self.assertEqual(plan["request"]["training_type"]["lora_r"], 16)

    def test_qwen4_expert_targets_choose_the_merge_route(self):
        fake = FakeTogether()
        recipe, d = make_recipe(self.root, "qwen4", rank=128, targets=["q_proj", "o_proj", "w_up", "w_down",
                                                                       "gate_proj"])
        plan = self.provider(fake).plan(recipe, d, {"creds": CREDS})
        self.assertTrue(plan["supported"], plan["why"])
        self.assertEqual(plan["targets"], ["q_proj", "o_proj", "w_up", "w_down"])
        self.assertEqual(plan["request"]["training_type"]["lora_r"], 64)
        self.assertTrue(plan["lora"]["touches_experts"])
        self.assertTrue(any("#34019" in n and "merge route" in n for n in plan["notes"]))
        self.assertTrue(any("gate_proj" in n and "left out" in n for n in plan["notes"]))

    def test_bad_rows_block_the_plan_unless_dropped(self):
        fake = FakeTogether()
        recipe, d = make_recipe(self.root, "qwen4", bad_rows=2)
        plan = self.provider(fake).plan(recipe, d, {"creds": CREDS})
        self.assertFalse(plan["supported"])
        self.assertIn("2 of 8 rows", plan["why"])
        self.assertEqual([p["line"] for p in plan["data_problems"]], [7, 8])
        self.assertEqual(plan["uploads"], [])
        plan = self.provider(fake).plan(recipe, d, {"creds": CREDS, "drop_invalid_rows": True})
        self.assertTrue(plan["supported"], plan["why"])
        self.assertTrue(any("2 of 8 rows" in n and "left out" in n for n in plan["notes"]))
        self.assertIn("6 training chats", plan["uploads"][0]["what"])

    def test_private_data_is_flagged(self):
        fake = FakeTogether()
        recipe, d = make_recipe(self.root, "qwen4", private=True)
        plan = self.provider(fake).plan(recipe, d, {"creds": CREDS})
        self.assertTrue(plan["private_data"])
        self.assertIn("books", plan["uploads"][0]["what"])
        self.assertTrue(any("second, explicit opt-in" in n for n in plan["notes"]))

    def test_dpo_plan_uses_prefs_and_can_continue_a_job(self):
        fake = FakeTogether()
        recipe, d = make_recipe(self.root, "qwen4")
        plan = self.provider(fake).plan(recipe, d, {"creds": CREDS, "method": "dpo",
                                                    "from_checkpoint": "ft-0001-abcd", "dpo_beta": 0.1})
        self.assertTrue(plan["supported"], plan["why"])
        r = plan["request"]
        self.assertEqual(r["training_method"]["method"], "dpo")
        self.assertEqual(r["training_method"]["dpo_beta"], 0.1)
        self.assertEqual(r["from_checkpoint"], "ft-0001-abcd")
        self.assertNotIn("model", r)
        self.assertNotIn("training_type", r)
        self.assertEqual(r["batch_size"], 16)               # within the DPO range 8-32
        staged = [json.loads(x) for x in Path(plan["uploads"][0]["path"]).read_text().splitlines()]
        self.assertEqual(len(staged), 3)
        self.assertEqual(set(staged[0]), {"input", "preferred_output", "non_preferred_output"})
        recipe, d2 = make_recipe(self.root / "np", "qwen4", prefs=False)
        plan = self.provider(fake).plan(recipe, d2, {"creds": CREDS, "method": "dpo"})
        self.assertFalse(plan["supported"])
        self.assertIn("prefs.jsonl", plan["why"])

    def test_models_are_confirmed_one_by_one(self):
        fake = FakeTogether()
        tg = self.provider(fake)
        models = tg.models(CREDS)
        self.assertEqual([m["id"] for m in models], ["Qwen/Qwen4-35B-A3B", "zai-org/GLM-5.3"])
        glm = models[1]
        self.assertEqual(glm["lora"]["max_rank"], 16)
        self.assertEqual(glm["context"], 50688)
        self.assertFalse(glm["same_as_spark_model"])
        self.assertTrue(models[0]["same_as_spark_model"])
        self.assertIn("no endpoint that lists", tg.models_note)
        self.assertIn("zai-org/GLM-4.6", tg.models_note)          # in /models, asked about, not offered
        self.assertNotIn("Llama", json.dumps(models))
        asked = [parse_qs(urlsplit(u).query)["model_name"][0] for m, u, _ in fake.requests if "limits" in u]
        self.assertNotIn("meta-llama/Llama-4-Scout", asked)        # only GLM / Qwen4 ids are probed


# ------------------------------------------------------------------------------------------------ lifecycle

class LifecycleTest(TmpCase):
    def test_upload_train_watch_fetch_forget_without_leaking_the_key(self):
        cap = Capture()
        root_logger = logging.getLogger()
        old_level = root_logger.level
        root_logger.addHandler(cap)
        root_logger.setLevel(logging.DEBUG)
        self.addCleanup(root_logger.removeHandler, cap)
        self.addCleanup(root_logger.setLevel, old_level)

        fake = FakeTogether(models={"zai-org/GLM-5.3": GLM53_LIMITS, "zai-org/GLM-5.3-Flash": FLASH_LIMITS},
                            archive=make_tar_gz(adapter_files("zai-org/GLM-5.3-Flash"), prefix="ft-0001/adapter/"))
        tg = self.provider(fake)
        recipe, d = make_recipe(self.root, "glm")
        plan = tg.plan(recipe, d, {"creds": CREDS})
        self.assertTrue(plan["supported"], plan["why"])
        staged = Path(plan["uploads"][0]["path"]).read_bytes()

        job = tg.submit(d, plan, CREDS, {"consent": CONSENT})
        self.assertEqual(job["provider"], "together")
        self.assertEqual(job["job_id"], "ft-0001-abcd")
        self.assertEqual(job["created"], "2026-12-21T10:00:00+00:00")
        rem = job["remote"]
        self.assertEqual(rem["file_ids"], ["file-0001"])
        self.assertEqual(rem["uploaded"][0]["sha256"], plan["uploads"][0]["sha256"])
        self.assertEqual(rem["price_estimate"]["estimated_total_price"], 12.5)
        self.assertEqual(fake.files["file-0001"]["content"], staged)          # exactly the staged copy left
        self.assertEqual(fake.files["file-0001"]["name"], "periscope-train.jsonl")
        body = fake.created[0]
        self.assertEqual(body["training_file"], "file-0001")
        self.assertEqual(body["model"], "zai-org/GLM-5.3-Flash")
        self.assertEqual(body["training_type"]["lora_r"], 16)

        states, progress = [], []
        for _ in range(8):
            st = tg.status(job, CREDS)
            states.append(st["state"])
            progress.append(st["progress"])
            if st["state"] == "succeeded":
                break
        self.assertEqual(states, ["queued", "queued", "running", "running", "running", "succeeded"])
        self.assertEqual(progress[-1], 1.0)
        self.assertEqual(progress[2], 0.6)
        logs = tg.logs(job, CREDS)
        self.assertIn("JOB_PENDING", logs)
        self.assertIn("JOB_COMPLETE: Job finished", logs)
        self.assertEqual(tg.logs(job, CREDS, tail=1).splitlines()[0], "(2 earlier events not shown)")

        dest = d / "cloud" / "results" / "together-ft-0001-abcd"
        got = tg.fetch(job, CREDS, dest)
        self.assertEqual(got["adapter_dir"], str(dest / "adapter"))
        self.assertTrue((dest / "adapter" / "adapter_config.json").is_file())
        self.assertEqual((dest / "adapter" / "adapter_model.safetensors").read_bytes(), safetensors_bytes())
        self.assertEqual(got["target_modules"], ["o_proj", "q_a_proj"])
        self.assertIsNone(got["merged_dir"])
        self.assertTrue(got["archive"].endswith(".tar.gz"))
        self.assertIn("lora merge", got["note"])
        self.assertNotIn("WARNING", got["note"])

        gone = tg.forget(job, CREDS)
        self.assertEqual(gone["deleted"], ["file file-0001", "fine-tune job ft-0001-abcd and its model/checkpoints"])
        self.assertEqual(gone["kept"], [])
        self.assertEqual(fake.files, {})
        self.assertEqual(fake.jobs, {})
        again = tg.forget(job, CREDS)
        self.assertEqual(again["deleted"], ["file file-0001 (already gone)", "fine-tune job ft-0001-abcd (already gone)"])
        self.assertEqual(again["kept"], [])

        # the key went only to Together's API, only as "Authorization: Bearer"
        for method, url, headers in fake.requests:
            host = urlsplit(url).hostname
            if host == "api.together.test":
                self.assertEqual(headers.get("authorization"), f"Bearer {KEY}", url)
            else:
                self.assertNotIn("authorization", {k.lower() for k in headers}, f"key sent to {host}")
            self.assertNotIn(KEY, url)
            self.assertNotIn(KEY, json.dumps({k: v for k, v in headers.items() if k.lower() != "authorization"}))
        hosts = {urlsplit(u).hostname for _, u, _ in fake.requests}
        self.assertEqual(hosts, {"api.together.test", "uploads.storage.test", "dl.storage.test"})
        self.assertNoKey(plan, job, st, logs, got, gone, again, "\n".join(cap.lines))
        self.assertTrue(any("uploaded periscope-train.jsonl" in x for x in cap.lines), cap.lines)
        for p in d.rglob("*"):
            if p.is_file() and p.suffix in (".json", ".jsonl", ".txt"):
                self.assertNotIn(KEY, p.read_text(errors="replace"), p)

    def test_nothing_is_uploaded_without_consent(self):
        fake = FakeTogether()
        tg = self.provider(fake)
        recipe, d = make_recipe(self.root, "qwen4", private=True)
        plan = tg.plan(recipe, d, {"creds": CREDS})
        before = len(fake.requests)
        for consent, needle in (({}, "consent must name 'together'"),
                                ({"provider": "fireworks", "uploads_ok": True}, "consent must name 'together'"),
                                ({"provider": "together", "uploads_ok": "yes"}, "consent must name 'together'"),
                                (CONSENT, "text from your books")):
            with self.subTest(consent=consent):
                with self.assertRaises(T.TogetherError) as cm:
                    tg.submit(d, plan, CREDS, {"consent": consent})
                self.assertIn(needle, str(cm.exception))
        # a plan whose consent block names another provider doesn't count either
        with self.assertRaises(T.TogetherError):
            tg.submit(d, {**plan, "consent": {"provider": "fireworks"}}, CREDS, {})
        self.assertEqual(len(fake.requests), before)
        # a consent block in the plan counts only when it says yes itself: plan_job's block (uploads_ok False)
        # or a hand-made one doesn't, and book text still needs its own yes
        for block in ({"provider": "together", "uploads_ok": False, "private_data_ok": False, "private_data": True},
                      {"provider": "together", "uploads_ok": False},
                      {"provider": "together", "uploads_ok": True}):
            with self.subTest(block=block):
                with self.assertRaises(T.TogetherError):
                    tg.submit(d, {**plan, "consent": block}, CREDS, {})
        self.assertEqual(len(fake.requests), before)
        job = tg.submit(d, plan, CREDS, {"consent": {**CONSENT, "private_data_ok": True}})
        self.assertEqual(job["job_id"], "ft-0001-abcd")
        # cloud_train.consent_for's answer stored in the plan is explicit consent
        yes = {"provider": "together", "uploads_ok": True, "private_data_ok": True, "private_data": True}
        job = tg.submit(d, {**plan, "consent": yes}, CREDS, {})
        self.assertEqual(job["job_id"], "ft-0002-abcd")

    def test_a_changed_file_or_unsupported_plan_is_refused_before_upload(self):
        fake = FakeTogether()
        tg = self.provider(fake)
        recipe, d = make_recipe(self.root, "qwen4")
        plan = tg.plan(recipe, d, {"creds": CREDS})
        Path(plan["uploads"][0]["path"]).write_text("{}\n")
        before = len(fake.requests)
        with self.assertRaises(T.TogetherError) as cm:
            tg.submit(d, plan, CREDS, {"consent": CONSENT})
        self.assertIn("changed since the plan", str(cm.exception))
        with self.assertRaises(T.TogetherError):
            tg.submit(d, {**plan, "supported": False, "why": "no"}, CREDS, {"consent": CONSENT})
        with self.assertRaises(T.TogetherError) as cm:
            tg.submit(d, plan, {}, {"consent": CONSENT})
        self.assertIn("TOGETHER_API_KEY", str(cm.exception))
        self.assertEqual(len(fake.requests), before)

    def test_price_refusal_deletes_the_upload(self):
        fake = FakeTogether(estimate={"estimation_available": True, "allowed_to_proceed": False,
                                      "estimated_total_price": 900.0, "user_limit": 5.0})
        tg = self.provider(fake)
        recipe, d = make_recipe(self.root, "qwen4")
        plan = tg.plan(recipe, d, {"creds": CREDS})
        with self.assertRaises(T.TogetherError) as cm:
            tg.submit(d, plan, CREDS, {"consent": CONSENT})
        self.assertIn("wasn't started", str(cm.exception))
        self.assertIn("deleted again", str(cm.exception))
        self.assertEqual(fake.files, {})
        self.assertEqual(fake.created, [])
        fake.estimate = {**fake.estimate, "allowed_to_proceed": True}
        with self.assertRaises(T.TogetherError) as cm:
            tg.submit(d, plan, CREDS, {"consent": CONSENT, "max_price_usd": 100})
        self.assertIn("over your limit of $100", str(cm.exception))
        self.assertEqual(fake.files, {})
        # no estimate at all: a price limit can't be checked, so the job isn't started (asked 3 times first,
        # since Together says the file isn't validated yet)
        fake.estimate = {"estimation_available": False, "unavailable_reason": "train_file_not_validated"}
        self.sleeps.clear()
        with self.assertRaises(T.TogetherError) as cm:
            tg.submit(d, plan, CREDS, {"consent": CONSENT, "max_price_usd": 100})
        self.assertIn("gave no price estimate (train_file_not_validated)", str(cm.exception))
        self.assertIn("ignore_price_limit", str(cm.exception))
        self.assertIn("deleted again", str(cm.exception))
        self.assertEqual(self.sleeps, [2.0, 4.0])
        self.assertEqual(sum(1 for m, u, _ in fake.requests if u.endswith("/estimate-price")), 5)
        self.assertEqual((fake.files, fake.created), ({}, []))
        job = tg.submit(d, plan, CREDS, {"consent": CONSENT, "max_price_usd": 100, "ignore_price_limit": True})
        self.assertEqual(job["remote"]["price_estimate"], {"available": False, "why": "train_file_not_validated"})
        job = tg.submit(d, plan, CREDS, {"consent": CONSENT})          # no limit set: recorded, not fatal
        self.assertFalse(job["remote"]["price_estimate"]["available"])

    def test_a_failed_create_deletes_the_upload_and_the_error_hides_the_key(self):
        fake = FakeTogether()
        fake.fail_create = f"bad request from client with key {KEY}"
        tg = self.provider(fake)
        recipe, d = make_recipe(self.root, "qwen4")
        plan = tg.plan(recipe, d, {"creds": CREDS})
        with self.assertRaises(T.TogetherError) as cm:
            tg.submit(d, plan, CREDS, {"consent": CONSENT})
        msg = str(cm.exception)
        self.assertIn("HTTP 400", msg)
        self.assertIn("deleted again", msg)
        self.assertNoKey(msg)
        self.assertEqual(fake.files, {})

    def test_an_identical_file_is_reused_not_uploaded_twice(self):
        fake = FakeTogether()
        tg = self.provider(fake)
        recipe, d = make_recipe(self.root, "qwen4")
        plan = tg.plan(recipe, d, {"creds": CREDS})
        j1 = tg.submit(d, plan, CREDS, {"consent": CONSENT})
        j2 = tg.submit(d, plan, CREDS, {"consent": CONSENT})
        self.assertEqual(j2["remote"]["file_ids"], j1["remote"]["file_ids"])
        self.assertTrue(j2["remote"]["uploaded"][0]["reused"])
        self.assertEqual(len(fake.files), 1)
        self.assertEqual(sum(1 for m, u, _ in fake.requests if m == "PUT"), 1)

    def test_check_accepts_a_good_key_and_reports_a_bad_one_without_echoing_it(self):
        fake = FakeTogether()
        tg = self.provider(fake)
        self.assertEqual(tg.check(CREDS)["ok"], True)
        bad = {"TOGETHER_API_KEY": "wrong-key-ABCDEFGH12345"}
        res = tg.check(bad)
        self.assertFalse(res["ok"])
        self.assertIn("HTTP 401", res["problems"][0])
        self.assertIn("refused", res["problems"][0])
        self.assertNotIn("wrong-key-ABCDEFGH12345", json.dumps(res))
        self.assertEqual(tg.check({})["problems"], ["TOGETHER_API_KEY isn't set"])

    def test_cancel_and_a_failed_job_message(self):
        fake = FakeTogether()
        tg = self.provider(fake)
        recipe, d = make_recipe(self.root, "qwen4")
        job = tg.submit(d, tg.plan(recipe, d, {"creds": CREDS}), CREDS, {"consent": CONSENT})
        res = tg.cancel(job, CREDS)
        self.assertEqual(res["state"], "running")
        self.assertIn("cancel_requested", res["message"])
        self.assertEqual(tg.status(job, CREDS)["message"], "cancel requested; Together is stopping the job")
        fake.jobs[job["job_id"]]["status"] = "cancelled"
        self.assertEqual(tg.status(job, CREDS)["state"], "cancelled")
        fake.jobs[job["job_id"]]["status"] = "user_error"
        fake.jobs[job["job_id"]]["events"].append({"level": "Error", "type": "JOB_USER_ERROR",
                                                   "message": "Dataset has a row longer than max_seq_length"})
        st = tg.status(job, CREDS)
        self.assertEqual(st["state"], "failed")
        self.assertIn("Dataset has a row longer", st["message"])
        out = tg.fetch(job, CREDS, self.root / "dl")
        self.assertIsNone(out["adapter_dir"])
        self.assertIn("once it has succeeded", out["note"])
        self.assertFalse(any("finetune/download" in u for _, u, _ in fake.requests))

    def test_forget_cancels_a_running_job_first_and_can_keep_the_model(self):
        fake = FakeTogether()
        tg = self.provider(fake)
        recipe, d = make_recipe(self.root, "qwen4")
        plan = tg.plan(recipe, d, {"creds": CREDS})
        job = tg.submit(d, plan, CREDS, {"consent": CONSENT})
        fake.jobs[job["job_id"]].update(status="running", fixed=True)
        gone = tg.forget(job, CREDS)
        calls = [(m, urlsplit(u).path) for m, u, _ in fake.requests]
        i_cancel = calls.index(("POST", f"/v1/fine-tunes/{job['job_id']}/cancel"))
        i_delete = calls.index(("DELETE", f"/v1/fine-tunes/{job['job_id']}"))
        self.assertLess(i_cancel, i_delete)
        self.assertEqual(gone["kept"], [])
        self.assertIn("billing records", gone["note"])
        job2 = tg.submit(d, plan, CREDS, {"consent": CONSENT})
        kept = tg.forget(job2, CREDS, keep_model=True)
        self.assertEqual(kept["deleted"], [f"file {job2['remote']['file_ids'][0]}"])
        self.assertEqual(kept["kept"], [f"fine-tune job {job2['job_id']} and its model (keep_model)"])
        self.assertIn(job2["job_id"], fake.jobs)

    def test_fetch_a_zip_served_directly(self):
        fake = FakeTogether(archive=make_zip(adapter_files("Qwen/Qwen4-35B-A3B", ["q_proj", "w_up"]),
                                             prefix="out/final/"),
                            redirect_download=False)
        fake.progression = ["completed"]
        tg = self.provider(fake)
        recipe, d = make_recipe(self.root, "qwen4")
        job = tg.submit(d, tg.plan(recipe, d, {"creds": CREDS}), CREDS, {"consent": CONSENT})
        got = tg.fetch(job, CREDS, self.root / "res")
        self.assertTrue(got["archive"].endswith(".zip"))
        self.assertEqual(got["target_modules"], ["q_proj", "w_up"])
        self.assertTrue((Path(got["adapter_dir"]) / "adapter_model.safetensors").is_file())
        self.assertFalse((self.root / "res" / "unpacked").exists())

    def test_fetch_zstd_without_a_decoder_keeps_the_archive_and_says_what_to_install(self):
        fake = FakeTogether(archive=b"\x28\xb5\x2f\xfd" + b"\x00" * 64)
        fake.progression = ["completed"]
        tg = self.provider(fake)
        recipe, d = make_recipe(self.root, "qwen4")
        job = tg.submit(d, tg.plan(recipe, d, {"creds": CREDS}), CREDS, {"consent": CONSENT})
        with mock.patch.object(T, "_zstd_opener", return_value=None):
            got = tg.fetch(job, CREDS, self.root / "res")
        self.assertIsNone(got["adapter_dir"])
        self.assertIn("zstandard", got["note"])
        self.assertTrue(Path(got["archive"]).is_file())
        self.assertTrue(got["archive"].endswith(".tar.zst"))

    def test_fetch_a_zstd_archive_through_an_opener(self):
        tar_bytes = io.BytesIO()
        with tarfile.open(fileobj=tar_bytes, mode="w") as tf:
            for name, data in adapter_files().items():
                info = tarfile.TarInfo(name)
                info.size = len(data)
                tf.addfile(info, io.BytesIO(data))
        fake = FakeTogether(archive=b"\x28\xb5\x2f\xfd" + tar_bytes.getvalue())
        fake.progression = ["completed"]
        tg = self.provider(fake)
        recipe, d = make_recipe(self.root, "glm")
        plan = tg.plan(recipe, d, {"creds": CREDS, "allow_different_base": True})
        job = tg.submit(d, plan, CREDS, {"consent": CONSENT})
        # a stand-in decoder: strips the 4 magic bytes (the real ones come from zstandard / compression.zstd)
        opener = lambda p: io.BytesIO(Path(p).read_bytes()[4:])  # noqa: E731
        with mock.patch.object(T, "_zstd_opener", return_value=opener):
            got = tg.fetch(job, CREDS, self.root / "res")
        self.assertTrue((Path(got["adapter_dir"]) / "adapter_config.json").is_file())
        self.assertIn("WARNING: it was trained on zai-org/GLM-5.3, not GLM-5.3-Flash", got["note"])

    def test_unsafe_archives_are_refused(self):
        for maker, name in ((make_tar_gz, "../evil.txt"), (make_zip, "../evil.txt"), (make_tar_gz, "/abs.txt")):
            with self.subTest(maker=maker.__name__, name=name):
                src = self.root / f"a-{maker.__name__}"
                src.write_bytes(maker({name: b"x"}))
                with self.assertRaises(T.TogetherError):
                    T.unpack_archive(src, self.root / "out")
                self.assertFalse((self.root / "evil.txt").exists())
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tf:
            info = tarfile.TarInfo("link")
            info.type = tarfile.SYMTYPE
            info.linkname = "/etc/passwd"
            tf.addfile(info)
        src = self.root / "sym.tar.gz"
        src.write_bytes(buf.getvalue())
        with self.assertRaises(T.TogetherError):
            T.unpack_archive(src, self.root / "out2")

    def test_reads_retry_on_503_but_creates_do_not(self):
        fake = FakeTogether()
        tg = self.provider(fake)
        recipe, d = make_recipe(self.root, "qwen4")
        job = tg.submit(d, tg.plan(recipe, d, {"creds": CREDS}), CREDS, {"consent": CONSENT})
        fake.fail_once[("GET", f"/v1/fine-tunes/{job['job_id']}")] = 1
        self.assertEqual(tg.status(job, CREDS)["state"], "queued")
        self.assertEqual(self.sleeps, [1.0])
        fake.fail_once[("POST", "/v1/fine-tunes")] = 1
        with self.assertRaises(T.TogetherError) as cm:
            tg.submit(d, tg.plan(recipe, d, {"creds": CREDS}), CREDS, {"consent": CONSENT})
        self.assertIn("HTTP 503", str(cm.exception))
        self.assertEqual(self.sleeps, [1.0])

    def test_registration_and_protocol_attributes(self):
        self.assertIs(T.PROVIDER, T.TogetherProvider)
        p = T.TogetherProvider()
        self.assertEqual((p.name, p.title, p.key_env), ("together", "Together AI", ("TOGETHER_API_KEY",)))
        self.assertEqual(p.base_url, "https://api.together.xyz/v1")
        self.assertTrue(all(u.startswith("https://") for u in p.docs))
        self.assertIn("not yet run against the real service", T.__doc__.lower())
        for m in ("check", "models", "plan", "submit", "status", "logs", "fetch", "cancel", "forget"):
            self.assertTrue(callable(getattr(p, m)))
        p2 = T.TogetherProvider(base_url="http://127.0.0.1:9/v1/", paths={"download": "finetune/v2/download"})
        self.assertEqual(p2._url("download"), "http://127.0.0.1:9/v1/finetune/v2/download")
        self.assertEqual(p2._url("job", id="ft-1"), "http://127.0.0.1:9/v1/fine-tunes/ft-1")


# ------------------------------------------------------------------- a recipe as lora_recipe.py really writes it

class RealRecipeTest(TmpCase):
    """plan() on recipe.json in the layout packs/lora_recipe.py writes ("hyperparameters": {r, alpha, ...})."""

    QWEN = {"Qwen/Qwen4-35B-A3B": QWEN4_LIMITS}
    QWEN4_ATTN = "q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,out_proj"

    def test_the_layout_is_what_lora_recipe_writes(self):
        LR = _lora_recipe()
        if LR is None:                                 # pragma: no cover
            self.skipTest("lora_recipe isn't importable here")
        import inspect
        self.assertTrue({"r", "alpha", "dropout", "lr", "epochs", "max_seq", "batch", "grad_accum", "seed",
                         "targets", "train_on"} <= set(LR.HYPER), LR.HYPER)
        self.assertIn('"hyperparameters": hyper', inspect.getsource(LR.make_recipe))
        self.assertEqual(LR.HYPER["targets"], "attention")

    def test_plan_reads_the_recipes_hyperparameters(self):
        fake = FakeTogether(models=self.QWEN)
        recipe, d = make_real_recipe(self.root, "qwen4", hyper={"r": 32, "alpha": 32, "lr": 3e-4, "epochs": 3,
                                                                "max_seq": 2048, "batch": 2, "grad_accum": 4,
                                                                "seed": 7})
        plan = self.provider(fake).plan(recipe, d, {"creds": CREDS})
        self.assertTrue(plan["supported"], plan["why"])
        r = plan["request"]
        self.assertEqual((r["n_epochs"], r["learning_rate"], r["batch_size"], r["max_seq_length"], r["random_seed"]),
                         (3, 3e-4, 8, 2048, 7))
        tt = r["training_type"]
        self.assertEqual((tt["lora_r"], tt["lora_alpha"], tt["lora_dropout"]), (32, 32, 0.0))
        # targets 'attention' -> Qwen4's attention modules Together offers, never its w_up/w_gate/w_down experts
        self.assertEqual(tt["lora_trainable_modules"], self.QWEN4_ATTN)
        self.assertIs(plan["lora"]["touches_experts"], False)
        self.assertTrue(any("llama.cpp" in n and "lora fuse" in n for n in plan["notes"]), plan["notes"])
        self.assertFalse(any("#34019" in n for n in plan["notes"]))
        self.assertFalse([n for n in plan["notes"] if "names no" in n], plan["notes"])
        self.assertTrue(any("batch 2 x gradient accumulation 4 = 8" in n for n in plan["notes"]))
        sf = plan["settings_from"]
        self.assertEqual(sf["rank"], "recipe.json hyperparameters.r")
        self.assertEqual(sf["epochs"], "recipe.json hyperparameters.epochs")
        self.assertEqual(sf["targets"], "recipe.json hyperparameters.targets")
        self.assertEqual(sf["batch_size"], "recipe.json hyperparameters.batch x recipe.json hyperparameters.grad_accum")
        # train_on 'last': loss on answers only, and the multi-turn chat's earlier answer isn't trained
        self.assertEqual(r["training_method"], {"method": "sft", "train_on_inputs": False})
        self.assertTrue(any("1 chat has earlier assistant answers" in n for n in plan["notes"]), plan["notes"])
        rows = [json.loads(x) for x in Path(plan["uploads"][0]["path"]).read_text().splitlines()]
        multi = [row for row in rows if sum(m["role"] == "assistant" for m in row["messages"]) > 1]
        self.assertEqual(len(multi), 1)
        answers = [m for m in multi[0]["messages"] if m["role"] == "assistant"]
        self.assertEqual(answers[0]["weight"], 0)
        self.assertNotIn("weight", answers[1])
        self.assertTrue(all("weight" not in m for row in rows if row not in multi for m in row["messages"]))
        # every lora_recipe recipe says "private": true ('for your private training'); with a manifest saying
        # "private": false that isn't book text, so one yes is enough (cloud_train.recipe_privacy's rule)
        self.assertFalse(plan["private_data"])
        self.assertFalse(plan["book_text"])
        self.assertNotIn("books", plan["uploads"][0]["what"])
        self.assertTrue(any(n.startswith("No book text in the data") for n in plan["notes"]), plan["notes"])

    def test_glm_recipe_maps_attention_and_keeps_the_scale(self):
        fake = FakeTogether(models={"zai-org/GLM-5.3": GLM53_LIMITS, "zai-org/GLM-5.3-Flash": FLASH_LIMITS})
        recipe, d = make_real_recipe(self.root, "glm", hyper={"r": 32, "alpha": 32, "train_on": "all"})
        plan = self.provider(fake).plan(recipe, d, {"creds": CREDS})
        self.assertTrue(plan["supported"], plan["why"])
        self.assertEqual(plan["base_model_id"], "zai-org/GLM-5.3-Flash")
        tt = plan["request"]["training_type"]
        self.assertEqual((tt["lora_r"], tt["lora_alpha"]), (16, 16))           # alpha/rank stays 1
        self.assertTrue(any("keeping the recipe's alpha/rank scale of 1" in n for n in plan["notes"]))
        self.assertEqual(tt["lora_trainable_modules"], "q_a_proj,q_b_proj,kv_a_proj_with_mqa,kv_b_proj,o_proj")
        self.assertEqual(plan["request"]["training_method"]["train_on_inputs"], False)
        self.assertEqual(plan["request"]["n_epochs"], 2)                          # lora_recipe's default
        rows = [json.loads(x) for x in Path(plan["uploads"][0]["path"]).read_text().splitlines()]
        self.assertTrue(all("weight" not in m for row in rows for m in row["messages"]))   # 'all': nothing masked

    def test_book_text_comes_from_the_manifest_or_personal_copies(self):
        fake = FakeTogether(models=self.QWEN)
        recipe, d = make_real_recipe(self.root / "a", "qwen4", manifest_private=True)
        plan = self.provider(fake).plan(recipe, d, {"creds": CREDS})
        self.assertTrue(plan["book_text"] and plan["private_data"])
        self.assertIn("includes text from your books", plan["uploads"][0]["what"])
        self.assertTrue(any('data/manifest.json says "private": true' in n for n in plan["notes"]), plan["notes"])
        recipe, d = make_real_recipe(self.root / "b", "qwen4", personal=["Godot Engine Game Development"])
        plan = self.provider(fake).plan(recipe, d, {"creds": CREDS})
        self.assertTrue(plan["book_text"] and plan["private_data"])
        self.assertTrue(any("personal copies" in n for n in plan["notes"]), plan["notes"])
        # a manifest that's missing can't vouch for the data: treated as book text, to be safe, and said so
        recipe, d = make_real_recipe(self.root / "c", "qwen4")
        (d / "data" / "manifest.json").unlink()
        plan = self.provider(fake).plan(recipe, d, {"creds": CREDS})
        self.assertTrue(plan["private_data"])
        self.assertFalse(plan["book_text"])
        self.assertIn("treated as holding text from your books: data/manifest.json is missing",
                      plan["uploads"][0]["what"])

    def test_the_mirrored_privacy_rule_matches_cloud_trains(self):
        recipes = {
            "plain": ({}, {"private": False}), "manifest": ({}, {"private": True}),
            "personal": ({"personal_copies": ["A Book"]}, {"private": False}),
            "pack": ({"packs": [{"slug": "x", "personal_copies": True}]}, {"private": False}),
            "export": ({"data": {"dir": "data", "export": {"private": True}}}, None),
            "silent": ({}, {"format": "training-export/1"}), "missing": ({}, None),
            "top-level only": ({"private": True}, {"private": False}),
        }
        try:
            from periscope.packs import cloud_train as ct
        except Exception:                               # pragma: no cover
            ct = None
        for name, (extra, manifest) in recipes.items():
            with self.subTest(name):
                d = self.root / name.replace(" ", "-")
                (d / "data").mkdir(parents=True)
                if manifest is not None:
                    (d / "data" / "manifest.json").write_text(json.dumps(manifest))
                recipe = {"format": "lora-recipe/1", "model": "qwen4", **extra}
                if ct is not None and hasattr(ct, "recipe_privacy"):      # switch the core's rule off
                    with mock.patch.object(ct, "recipe_privacy", side_effect=AttributeError("gone")):
                        mirrored = T._privacy(recipe, d, d / "data")
                else:                                                      # pragma: no cover
                    mirrored = T._privacy(recipe, d, d / "data")
                self.assertEqual(mirrored["rule"], "mirrored")
                self.assertEqual(mirrored["private"], name not in ("plain", "top-level only"), mirrored)
                if ct is not None and hasattr(ct, "recipe_privacy"):
                    self.assertEqual(mirrored["private"], ct.recipe_privacy(recipe, d)["private"], name)
                    self.assertEqual(T._privacy(recipe, d, d / "data")["rule"], "cloud_train.recipe_privacy")

    def test_whole_epochs_and_settings_together_cant_take(self):
        fake = FakeTogether(models=self.QWEN)
        tg = self.provider(fake)
        for epochs, want in ((2.6, 3), (0.5, 1), (2.4, 2)):
            with self.subTest(epochs=epochs):
                recipe, d = make_real_recipe(self.root / f"e{epochs}", "qwen4", hyper={"epochs": epochs})
                plan = tg.plan(recipe, d, {"creds": CREDS})
                self.assertTrue(plan["supported"], plan["why"])
                self.assertEqual(plan["request"]["n_epochs"], want)
                self.assertTrue(any(f"Together trains whole epochs: {epochs:g}" in n and f"becomes {want}" in n
                                    for n in plan["notes"]), plan["notes"])
        for hyper, needle in (({"r": 0}, "LoRA rank 0"), ({"r": -4}, "LoRA rank -4"), ({"r": 8.5}, "LoRA rank 8.5"),
                              ({"alpha": 0}, "LoRA alpha 0"), ({"epochs": -1}, "epochs -1"),
                              ({"lr": "fast"}, "learning rate 'fast'")):
            with self.subTest(hyper=hyper):
                recipe, d = make_real_recipe(self.root / f"bad{len(list(self.root.iterdir()))}", "qwen4",
                                             hyper=hyper)
                plan = tg.plan(recipe, d, {"creds": CREDS})        # a blocker, not a crash
                self.assertFalse(plan["supported"])
                self.assertIn(needle, plan["why"])

    def test_targets_other_than_attention(self):
        fake = FakeTogether(models=self.QWEN)
        tg = self.provider(fake)

        def plan_for(targets, models=None, **kw):
            recipe, d = make_real_recipe(self.root / f"t{len(list(self.root.iterdir()))}", "qwen4",
                                         hyper={"targets": targets})
            prov = self.provider(FakeTogether(models=models)) if models is not None else tg
            return prov.plan(recipe, d, {"creds": CREDS, **kw})

        p = plan_for("attention+shared")
        self.assertEqual(p["request"]["training_type"]["lora_trainable_modules"], self.QWEN4_ATTN)
        self.assertTrue(any("shared expert's MLP can't be told apart" in n for n in p["notes"]))
        p = plan_for("regex:^w_")
        self.assertEqual(p["targets"], ["w_up", "w_gate", "w_down"])
        self.assertTrue(p["lora"]["touches_experts"])
        self.assertTrue(any("#34019" in n and "merge route" in n for n in p["notes"]))
        self.assertIn("not a valid regular expression", plan_for("regex:[")["why"])
        self.assertIn("matches none of the modules", plan_for("regex:^nothing$")["why"])
        self.assertIn("none of the recipe's target modules", plan_for(["gate_proj", "lm_head"])["why"])
        experts_only = {"Qwen/Qwen4-35B-A3B": {**QWEN4_LIMITS, "lora_training": {
            **QWEN4_LIMITS["lora_training"], "target_modules": ["w_up", "w_gate", "w_down"]}}}
        p = plan_for("attention", models=experts_only)
        self.assertFalse(p["supported"])
        self.assertIn("offers none of the attention modules", p["why"])
        partial = {"Qwen/Qwen4-35B-A3B": {**QWEN4_LIMITS, "lora_training": {
            **QWEN4_LIMITS["lora_training"], "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "w_up"]}}}
        p = plan_for("attention", models=partial)
        self.assertEqual(p["targets"], ["q_proj", "k_proj", "v_proj", "o_proj"])
        self.assertTrue(any("in_proj_qkv, in_proj_z, out_proj aren't offered there and stay frozen" in n
                            for n in p["notes"]), p["notes"])

    def test_batch_outside_togethers_range_goes_to_the_nearest_end(self):
        fake = FakeTogether(models=self.QWEN)
        recipe, d = make_real_recipe(self.root, "qwen4", hyper={"batch": 1, "grad_accum": 2})
        plan = self.provider(fake).plan(recipe, d, {"creds": CREDS})
        self.assertEqual(plan["request"]["batch_size"], 8)
        self.assertTrue(any("below Together's minimum of 8" in n for n in plan["notes"]))
        plan = self.provider(fake).plan(recipe, d, {"creds": CREDS, "batch_size": 500})
        self.assertEqual(plan["request"]["batch_size"], 64)

    def test_offline_glm_with_allow_different_base_still_needs_confirming(self):
        recipe, d = make_real_recipe(self.root, "glm")
        plan = T.TogetherProvider(offline=True).plan(recipe, d, {"allow_different_base": True})
        self.assertFalse(plan["supported"])
        self.assertIn("isn't confirmed for LoRA fine-tuning", plan["why"])
        self.assertNotIn("/v1/rl/", plan["why"])                   # GLM-5.3's page was the fine-tuning list
        self.assertEqual(plan["request"]["training_type"]["lora_r"], 16)


# ----------------------------------------------------------------------------------------------- consent

class ConsentTest(TmpCase):
    """submit()'s own consent check: options, an agreed plan block, or cloud_train's fresh ledger entry."""

    def setUp(self):
        super().setUp()
        self.fake = FakeTogether(models={"Qwen/Qwen4-35B-A3B": QWEN4_LIMITS})
        self.tg = self.provider(self.fake)
        self.recipe, self.d = make_real_recipe(self.root, "qwen4")
        self.plan = self.tg.plan(self.recipe, self.d, {"creds": CREDS})
        up = self.plan["uploads"][0]
        # what cloud_train.plan_job adds: the files (relative to the recipe) and uploads_ok False
        self.block = {"provider": "together", "provider_title": "Together AI",
                      "uploads": [{"path": "cloud/staging/together/train.together.jsonl", "bytes": up["bytes"],
                                   "sha256": up["sha256"]}], "private_data": True, "private_books": [],
                      "uploads_ok": False, "private_data_ok": False}
        self.core_plan = {**self.plan, "consent": self.block}

    def ledger(self, **entry):
        e = {"id": "abc123", "when": datetime_now_z(), "provider": "together", "job_id": None, "status": "uploading",
             "files": self.block["uploads"], "private_data": True,
             "consent": {"uploads_ok": True, "private_data_ok": True, "text": "...", "given": datetime_now_z()}}
        e.update(entry)
        path = self.d / "cloud" / "uploads.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"format": "cloud-uploads/1", "uploads": [e]}))

    def assertRefused(self, plan, options, needle="nothing was uploaded"):
        before = len(self.fake.requests)
        with self.assertRaises(T.TogetherError) as cm:
            self.tg.submit(self.d, plan, CREDS, options)
        self.assertIn(needle, str(cm.exception))
        self.assertEqual(len(self.fake.requests), before, "a request went out without consent")

    def test_a_plan_from_plan_job_uploads_nothing_by_itself(self):
        self.assertRefused(self.core_plan, {})
        self.assertRefused({**self.plan, "consent": {"provider": "together", "uploads_ok": False}}, {})
        self.assertRefused(self.plan, {})                                              # no consent anywhere
        self.assertRefused(self.core_plan, {"consent": {"provider": "together", "uploads_ok": True}}, "own opt-in")
        self.assertRefused(self.core_plan, {"consent": {**CONSENT, "private_data_ok": True,
                                                        "uploads": [{"sha256": "0" * 64}]}}, "different files")
        self.assertEqual(self.fake.files, {})

    def test_cloud_trains_fresh_ledger_entry_counts(self):
        self.ledger()
        job = self.tg.submit(self.d, self.core_plan, CREDS, {})
        self.assertEqual(job["job_id"], "ft-0001-abcd")

    def test_a_ledger_entry_that_doesnt_match_doesnt_count(self):
        old = "2026-01-01T00:00:00Z"
        for entry, why in (({"when": old}, "stale"), ({"status": "failed"}, "failed"),
                           ({"status": "submitted", "job_id": "ft-9"}, "used"), ({"provider": "fireworks"}, "other"),
                           ({"files": [{"path": "x", "sha256": "1" * 64}]}, "files"),
                           ({"consent": {"uploads_ok": False}}, "no yes"), ({"when": "yesterday"}, "bad time")):
            with self.subTest(why=why):
                self.ledger(**entry)
                self.assertRefused(self.core_plan, {})
        self.ledger(consent={"uploads_ok": True, "private_data_ok": False})
        self.assertRefused(self.core_plan, {}, "own opt-in")


def datetime_now_z() -> str:
    from datetime import datetime, timezone
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


# ------------------------------------------------------------------------------- failures during the upload

class UploadFailureTest(TmpCase):
    def setUp(self):
        super().setUp()
        self.fake = FakeTogether(models={"Qwen/Qwen4-35B-A3B": QWEN4_LIMITS})
        self.recipe, self.d = make_recipe(self.root, "qwen4", private=True)
        self.consent = {"consent": {**CONSENT, "private_data_ok": True}}

    def prov(self, fn):
        return T.TogetherProvider(base_url=API, client=routed(self.fake, fn), sleep=self.sleeps.append,
                                  creds=CREDS)

    def deletes(self):
        return [urlsplit(u).path for m, u, _ in self.fake.requests if m == "DELETE"]

    def test_a_failed_preprocess_deletes_the_uploaded_file(self):
        tg = self.prov(lambda r: httpx.Response(500, json={"error": {"message": f"oops {KEY}"}})
                       if r.url.path.endswith("/preprocess") else None)
        plan = tg.plan(self.recipe, self.d, {})
        with self.assertRaises(T.TogetherError) as cm:
            tg.submit(self.d, plan, CREDS, self.consent)
        msg = str(cm.exception)
        self.assertIn("HTTP 500", msg)
        self.assertIn("file-0001 Together had issued was deleted again", msg)
        self.assertNoKey(msg)
        self.assertEqual(self.fake.files, {})
        self.assertEqual(self.deletes(), ["/v1/files/file-0001"])
        self.assertEqual(self.fake.created, [])

    def test_a_refused_put_deletes_the_file_id(self):
        tg = self.prov(lambda r: httpx.Response(403, text="SignatureDoesNotMatch")
                       if r.url.host == "uploads.storage.test" else None)
        plan = tg.plan(self.recipe, self.d, {})
        with self.assertRaises(T.TogetherError) as cm:
            tg.submit(self.d, plan, CREDS, self.consent)
        self.assertIn("storage failed: HTTP 403", str(cm.exception))
        self.assertIn("deleted again", str(cm.exception))
        self.assertEqual(self.deletes(), ["/v1/files/file-0001"])

    def test_a_put_cut_off_deletes_the_file_id(self):
        def fn(r):
            if r.url.host == "uploads.storage.test":
                raise httpx.WriteError("connection reset")
            return None
        tg = self.prov(fn)
        plan = tg.plan(self.recipe, self.d, {})
        with self.assertRaises(T.TogetherError) as cm:
            tg.submit(self.d, plan, CREDS, self.consent)
        self.assertIn("WriteError", str(cm.exception))
        self.assertEqual(self.deletes(), ["/v1/files/file-0001"])

    def test_a_file_that_cant_be_deleted_is_named_with_what_to_do(self):
        def fn(r):
            if r.url.path.endswith("/preprocess"):
                return httpx.Response(500, json={"error": "oops"})
            if r.method == "DELETE":
                return httpx.Response(500, json={"error": "also oops"})
            return None
        tg = self.prov(fn)
        plan = tg.plan(self.recipe, self.d, {})
        with self.assertRaises(T.TogetherError) as cm, self.assertLogs("periscope.packs.cloud_providers.together", level="WARNING") as logs:
            tg.submit(self.d, plan, CREDS, self.consent)
        self.assertIn("file-0001 could not be deleted", "\n".join(logs.output))
        self.assertIn("file-0001 Together had issued could NOT be deleted", str(cm.exception))
        self.assertIn("DELETE /files/file-0001", str(cm.exception))

    def test_storage_redirects_are_checked(self):
        sent = []

        def to(location):
            def fn(r):
                if r.url.host == "uploads.storage.test":
                    return httpx.Response(307, headers={"location": location})
                if r.url.host in ("plain.storage.test", "10.0.0.5", "127.0.0.1"):
                    sent.append(str(r.url))
                    return httpx.Response(200)
                return None
            return fn
        for location, why in (("http://plain.storage.test/put/x", "isn't https"),
                              ("https://10.0.0.5/put/x", "non-public address"),
                              ("https://127.1/put/x", "non-public address"),
                              (f"https://other.storage.test/put/x?k={KEY}", "contains your credentials")):
            with self.subTest(location=location):
                self.fake = FakeTogether(models={"Qwen/Qwen4-35B-A3B": QWEN4_LIMITS})
                tg = self.prov(to(location))
                plan = tg.plan(self.recipe, self.d, {})
                with self.assertRaises(T.TogetherError) as cm:
                    tg.submit(self.d, plan, CREDS, self.consent)
                self.assertIn("refused to follow a redirect", str(cm.exception))
                self.assertIn(why, str(cm.exception))
                self.assertNoKey(str(cm.exception))
                self.assertEqual(self.deletes(), ["/v1/files/file-0001"])
                self.assertFalse(any(KEY in u for _, u, _ in self.fake.requests))
        self.assertEqual(sent, [])
        # a redirect to another https storage host is followed (the whole file again, still without the key)
        def hop(r):
            if r.url.host == "uploads.storage.test" and "hop" not in str(r.url):
                return httpx.Response(307, headers={"location": str(r.url).replace("?", "?hop=1&")})
            return None
        self.fake = FakeTogether(models={"Qwen/Qwen4-35B-A3B": QWEN4_LIMITS})
        tg = self.prov(hop)
        job = tg.submit(self.d, tg.plan(self.recipe, self.d, {}), CREDS, self.consent)
        self.assertTrue(job["job_id"])
        puts = [h for m, _, h in self.fake.requests if m == "PUT"]
        self.assertEqual(len(puts), 2)
        self.assertFalse(any("authorization" in {k.lower() for k in h} for h in puts))

    def test_download_redirects_are_checked(self):
        self.fake.progression = ["completed"]
        tg = self.prov(lambda r: httpx.Response(302, headers={"location": "http://dl.storage.test/a.tar.gz"})
                       if r.url.path.endswith("finetune/download") else None)
        job = tg.submit(self.d, tg.plan(self.recipe, self.d, {}), CREDS, self.consent)
        with self.assertRaises(T.TogetherError) as cm:
            tg.fetch(job, CREDS, self.root / "res")
        self.assertIn("isn't https", str(cm.exception))
        self.assertFalse(any(u.startswith("http://") for _, u, _ in self.fake.requests))

    def test_redirect_rules(self):
        refuse = ["http://x.example/a", "https://localhost/a", "https://a.localhost/a", "https://127.0.0.1/a",
                  "https://127.1/a", "https://0177.0.0.1/a", "https://2130706433/a", "https://0x7f000001/a",
                  "https://[::1]/a", "https://[::ffff:127.0.0.1]/a", "https://10.1.2.3/a", "https://192.168.1.1/a",
                  "https://169.254.169.254/latest", "https://metadata.google.internal/x", "ftp://x.example/a",
                  "https:///nohost"]
        for url in refuse:
            with self.subTest(url=url):
                self.assertIsNotNone(T.redirect_refusal(url, allow_http=False))
        for url in ("https://s3.us-west-2.amazonaws.com/b/k?X-Amz-Signature=1", "https://8.8.8.8/a"):
            self.assertIsNone(T.redirect_refusal(url, allow_http=False), url)
        self.assertIsNone(T.redirect_refusal("http://localhost:9/a", allow_http=True))      # an http stub
        self.assertIsNotNone(T.redirect_refusal("http://metadata.google.internal/", allow_http=True))


# -------------------------------------------------------------------------------------- statuses and events

class StatusTest(TmpCase):
    def setUp(self):
        super().setUp()
        self.fake = FakeTogether(models={"Qwen/Qwen4-35B-A3B": QWEN4_LIMITS})
        self.tg = self.provider(self.fake)
        recipe, d = make_recipe(self.root, "qwen4")
        self.job = self.tg.submit(d, self.tg.plan(recipe, d, {"creds": CREDS}), CREDS, {"consent": CONSENT})
        self.raw = self.fake.jobs[self.job["job_id"]]
        self.raw["fixed"] = True

    def status(self, st, events=None):
        self.raw["status"] = st
        if events is not None:
            self.raw["events"] = events
        return self.tg.status(self.job, CREDS)

    def test_statuses_outside_the_known_ten(self):
        for st, state in (("failed", "failed"), ("deleted", "failed"), ("expired", "failed"), ("timeout", "failed"),
                          ("succeeded", "succeeded"), ("canceled", "cancelled"), ("job_stopped", "cancelled")):
            with self.subTest(status=st), self.assertLogs("periscope.packs.cloud_providers.together", level="WARNING") as logs:
                out = self.status(st)
                self.assertIn("a status this module doesn't know", "\n".join(logs.output))
                self.assertEqual(out["state"], state)
                self.assertIn(f"Together reports {st!r}, a status this module doesn't know; read as {state}",
                              out["message"])
        with self.assertLogs("periscope.packs.cloud_providers.together", level="WARNING") as logs:
            out = self.status("warming_up")
        self.assertEqual(out["state"], "running")
        self.assertEqual(out["message"], "unknown status 'warming_up', treated as running")
        self.assertIn("treated as running", "\n".join(logs.output))
        with self.assertLogs("periscope.packs.cloud_providers.together", level="WARNING") as logs:
            out = self.status(f"weird-{KEY}")
        self.assertNoKey(out, "\n".join(logs.output))
        for st, state in (("pending", "queued"), ("compressing", "running"), ("user_error", "failed"),
                          ("completed", "succeeded"), ("cancelled", "cancelled")):
            self.assertEqual(self.status(st)["state"], state, st)

    def test_failure_reasons_from_both_sdks_event_spellings(self):
        for ev in ({"type": "job_error", "level": None, "message": "CUDA OOM at step 12"},
                   {"type": "job_error", "level": "legacy_ierror", "message": "CUDA OOM at step 12"},
                   {"type": "billing_limit", "level": "error", "message": "CUDA OOM at step 12"},
                   {"type": "JOB_ERROR", "level": "Error", "message": "CUDA OOM at step 12"}):
            with self.subTest(event=ev):
                out = self.status("error", events=[{"type": "job_start", "level": "info", "message": "go"}, ev])
                self.assertEqual(out["state"], "failed")
                self.assertIn("CUDA OOM at step 12", out["message"])
        with self.assertLogs("periscope.packs.cloud_providers.together", level="WARNING"):
            out = self.status("deleted", events=[{"type": "job_error", "level": None, "message": "removed by admin"}])
        self.assertIn("removed by admin", out["message"])

    def test_cancel_and_forget_read_unknown_statuses_too(self):
        self.raw["status"] = "stopping_soon"
        res = self.tg.cancel(self.job, CREDS)            # the fake answers cancel_requested
        self.assertEqual(res["state"], "running")
        self.raw.update(status="expired")
        gone = self.tg.forget(self.job, CREDS)          # a terminal job isn't cancelled first
        calls = [(m, urlsplit(u).path) for m, u, _ in self.fake.requests]
        self.assertEqual(calls.count(("POST", f"/v1/fine-tunes/{self.job['job_id']}/cancel")), 1)
        self.assertEqual(gone["kept"], [])


# ------------------------------------------------------------------------------------------------ price

class PriceTest(TmpCase):
    def setUp(self):
        super().setUp()
        self.fake = FakeTogether(models={"Qwen/Qwen4-35B-A3B": QWEN4_LIMITS})
        self.recipe, self.d = make_recipe(self.root, "qwen4")

    def test_the_estimate_is_asked_again_until_the_file_is_validated(self):
        answers = [{"estimation_available": False, "unavailable_reason": "train_file_not_validated"},
                   {"estimation_available": True, "allowed_to_proceed": True, "estimated_total_price": 3.0}]

        def fn(r):
            if r.url.path.endswith("/estimate-price"):
                return httpx.Response(200, json=answers.pop(0))
            return None
        tg = T.TogetherProvider(base_url=API, client=routed(self.fake, fn), sleep=self.sleeps.append, creds=CREDS)
        job = tg.submit(self.d, tg.plan(self.recipe, self.d, {}), CREDS, {"consent": CONSENT, "max_price_usd": 5})
        self.assertEqual(job["remote"]["price_estimate"]["estimated_total_price"], 3.0)
        self.assertEqual(self.sleeps, [2.0])

    def test_an_estimate_that_fails_stops_a_capped_job(self):
        tg = T.TogetherProvider(base_url=API, sleep=self.sleeps.append, creds=CREDS, client=routed(
            self.fake, lambda r: httpx.Response(503, json={"error": "busy"})
            if r.url.path.endswith("/estimate-price") else None))
        plan = tg.plan(self.recipe, self.d, {})
        with self.assertRaises(T.TogetherError) as cm:
            tg.submit(self.d, plan, CREDS, {"consent": CONSENT, "max_price_usd": 0.01})
        self.assertIn("gave no price estimate", str(cm.exception))
        self.assertEqual(self.sleeps, [1.0, 2.0])         # the read-only estimate is retried like a GET
        self.assertEqual((self.fake.files, self.fake.created), ({}, []))
        job = tg.submit(self.d, plan, CREDS, {"consent": CONSENT})        # no cap: recorded, the job starts
        self.assertFalse(job["remote"]["price_estimate"]["available"])
        self.assertIn("HTTP 503", job["remote"]["price_estimate"]["why"])


# --------------------------------------------------------------------------------- through cloud_train (core)

class CoreIntegrationTest(TmpCase):
    """The provider driven by cloud_train's plan_job / submit_job / job_status / fetch_job / forget_job, the way the
    CLI and HTTP routes use it. Skipped when cloud_train can't be imported (it is built alongside this module)."""

    def setUp(self):
        super().setUp()
        try:
            from periscope.packs import cloud_train
        except Exception as e:                         # pragma: no cover
            self.skipTest(f"cloud_train isn't importable here: {e}")
        needed = ("plan_job", "consent_for", "submit_job", "job_status", "job_logs", "fetch_job", "forget_job",
                  "read_ledger", "ConsentError")
        if not all(hasattr(cloud_train, n) for n in needed):  # pragma: no cover
            self.skipTest("cloud_train lacks part of the core API")
        self.ct = cloud_train
        os.environ["TOGETHER_API_KEY"] = KEY            # where cloud_train.credentials() looks first

    def test_core_flow_with_private_data(self):
        ct = self.ct
        fake = FakeTogether(models={"Qwen/Qwen4-35B-A3B": QWEN4_LIMITS},
                            archive=make_tar_gz(adapter_files("Qwen/Qwen4-35B-A3B", ["q_proj", "o_proj"])))
        tg = self.provider(fake)
        recipe, d = make_recipe(self.root, "qwen4", private=True)
        self.assertIn("together", ct.PROVIDERS)          # registered with @register
        plan = ct.plan_job(d, "together", {}, instance=tg)
        self.assertTrue(plan["supported"], plan["why"])
        self.assertEqual(plan["limits_from"], "api")     # plan found the key the way cloud_train does
        self.assertTrue(plan["consent"]["private_data"], plan["consent"])   # the staged copy counts as data
        before = len(fake.requests)
        with self.assertRaises(ct.ConsentError):
            ct.submit_job(d, "together", {}, ct.consent_for(plan, uploads_ok=True), instance=tg)
        self.assertFalse(any(m in ("PUT",) or u.endswith("/files") for m, u, _ in fake.requests[before:]))
        rec = ct.submit_job(d, "together", {}, ct.consent_for(plan, uploads_ok=True, private_data_ok=True),
                            instance=tg)
        self.assertEqual(rec["job_id"], "ft-0001-abcd")
        ledger = ct.read_ledger(d)["uploads"]
        self.assertEqual(ledger[-1]["files"][0]["sha256"], plan["uploads"][0]["sha256"])
        states = [ct.job_status(rec, instance=tg)["state"] for _ in range(6)]
        self.assertEqual(states[-1], "succeeded")
        self.assertIn("JOB_COMPLETE", ct.job_logs(rec, instance=tg))
        got = ct.fetch_job(rec, instance=tg)
        self.assertTrue((Path(got["adapter_dir"]) / "adapter_model.safetensors").is_file())
        self.assertEqual(sorted(got["target_modules"]), ["o_proj", "q_proj"])
        gone = ct.forget_job(rec, instance=tg)
        self.assertEqual(len(gone["deleted"]), 2, gone)
        self.assertEqual(fake.files, {})
        for f in list(d.rglob("*")) + list((self.root / "periscope-data").rglob("*")):
            if f.is_file() and f.suffix in (".json", ".jsonl"):
                self.assertNotIn(KEY, f.read_text(errors="replace"), f)

    def test_allow_different_base_is_said_in_the_consent_sentence(self):
        """A yes given with allow_different_base must be a yes to "this adapter won't fit your model": the sentence
        the user agrees to says it, not only plan['warnings']."""
        ct = self.ct
        fake = FakeTogether(archive=make_tar_gz(adapter_files("zai-org/GLM-5.3", ["q_a_proj"])))
        tg = self.provider(fake)
        recipe, d = make_recipe(self.root, "glm")
        refused = ct.plan_job(d, "together", {}, instance=tg)
        self.assertFalse(refused["supported"])                          # without the option: no consent to give
        self.assertIn("Nothing would be uploaded", refused["consent"]["text"])
        plan = ct.plan_job(d, "together", {"allow_different_base": True}, instance=tg)
        self.assertTrue(plan["supported"], plan["why"])
        text = plan["consent"]["text"]
        self.assertIn("The adapter will be trained on zai-org/GLM-5.3 and won't fit zai-org/GLM-5.3-Flash, the "
                      "recipe's base (GLM-5.3-Flash, the model your Spark serves)", text)
        self.assertIn("usable only where zai-org/GLM-5.3 runs", text)
        self.assertEqual(plan["consent"]["warnings"], plan["consent_warnings"])
        rec = ct.submit_job(d, "together", {"allow_different_base": True}, ct.consent_for(plan, uploads_ok=True),
                            instance=tg)
        self.assertIn("won't fit zai-org/GLM-5.3-Flash", rec["consent"]["text"])
        self.assertIn("won't fit zai-org/GLM-5.3-Flash", ct.read_ledger(d)["uploads"][-1]["consent"]["text"])
        # the consent for this plan doesn't carry over to a plan without the option (its settings differ)
        self.assertNotEqual(plan["consent"]["binding"]["options_sha256"],
                            refused["consent"]["binding"]["options_sha256"])

    def test_a_folder_base_is_named_by_the_model_your_spark_serves(self):
        ct = self.ct
        tg = self.provider(FakeTogether())
        recipe, d = make_recipe(self.root, "glm", base_hf="/models/GLM-5.3-Flash")
        text = ct.plan_job(d, "together", {"allow_different_base": True}, instance=tg)["consent"]["text"]
        self.assertIn("The adapter will be trained on zai-org/GLM-5.3 and won't fit GLM-5.3-Flash, the recipe's base "
                      "and the model your Spark serves", text)

    def test_the_spark_model_needs_no_warning(self):
        ct = self.ct
        tg = self.provider(FakeTogether(models={"Qwen/Qwen4-35B-A3B": QWEN4_LIMITS}))
        recipe, d = make_recipe(self.root, "qwen4")
        plan = ct.plan_job(d, "together", {}, instance=tg)
        self.assertEqual(plan["consent_warnings"], [])
        self.assertNotIn("won't fit", plan["consent"]["text"])

    def test_together_gets_only_the_converted_chats(self):
        """data/manifest.json (pack names, book titles, "nothing was uploaded anywhere") and data/heldout.json never
        reach Together; the consent and the ledger name what stays."""
        ct = self.ct
        fake = FakeTogether(models={"Qwen/Qwen4-35B-A3B": QWEN4_LIMITS})
        tg = self.provider(fake)
        recipe, d = make_recipe(self.root, "qwen4", private=True)
        book, pack, local_only = "The Secret Title Of A Book I Own", "My shelf", "nothing was uploaded anywhere"
        (d / "data" / "manifest.json").write_text(json.dumps(
            {"format": "training-export/1", "private": True, "local_only": local_only,
             "packs": [{"key": "b", "name": pack, "personal_copy": True, "books": [book]}]}))
        (d / "data" / "heldout.json").write_text(json.dumps({"probes": ["HELDOUT-QUESTION-42"]}))
        plan = ct.plan_job(d, "together", {}, instance=tg)
        self.assertEqual([u.get("from") for u in plan["consent"]["uploads"]], ["data/train.jsonl"])
        self.assertEqual(plan["consent"]["kept_home"], ["data/heldout.json", "data/manifest.json",
                                                        "data/prefs.jsonl"])
        self.assertIn("Kept on this machine, not sent: data/heldout.json, data/manifest.json, data/prefs.jsonl.",
                      plan["consent"]["text"])
        ct.submit_job(d, "together", {}, ct.consent_for(plan, True, True), instance=tg)
        sent = b"".join(f["content"] for f in fake.files.values()) + json.dumps(fake.created).encode()
        for secret in (book, pack, local_only, "HELDOUT-QUESTION-42"):
            self.assertNotIn(secret.encode(), sent)
        self.assertEqual(ct.read_ledger(d)["uploads"][-1]["kept_home"], plan["consent"]["kept_home"])

    def test_core_flow_with_a_real_recipe(self):
        ct = self.ct
        fake = FakeTogether(models={"Qwen/Qwen4-35B-A3B": QWEN4_LIMITS},
                            archive=make_tar_gz(adapter_files("Qwen/Qwen4-35B-A3B", ["q_proj", "out_proj"])))
        tg = self.provider(fake)
        recipe, d = make_real_recipe(self.root, "qwen4", hyper={"epochs": 3})
        plan = ct.plan_job(d, "together", {}, instance=tg)
        self.assertTrue(plan["supported"], plan["why"])
        self.assertEqual(plan["request"]["n_epochs"], 3)
        self.assertFalse(plan["consent"]["private_data"])      # no book text: one yes is enough, both locks agree
        self.assertFalse(plan["private_data"])
        # the provider on its own, handed plan_job's plan (uploads_ok False) and no consent: nothing leaves
        before = len(fake.requests)
        with self.assertRaises(T.TogetherError):
            tg.submit(d, plan, CREDS, {})
        self.assertEqual(len(fake.requests), before)
        # through submit_job, which checks the consent and records it in the ledger before calling the provider
        rec = ct.submit_job(d, "together", {}, ct.consent_for(plan, uploads_ok=True), instance=tg)
        self.assertEqual(rec["job_id"], "ft-0001-abcd")
        self.assertEqual(fake.created[0]["training_type"]["lora_trainable_modules"],
                         "q_proj,k_proj,v_proj,o_proj,in_proj_qkv,in_proj_z,out_proj")
        self.assertEqual(ct.read_ledger(d)["uploads"][-1]["status"], "submitted")
        # the ledger entry is used now: a later direct call with the same plan doesn't ride on it
        with self.assertRaises(T.TogetherError):
            tg.submit(d, plan, CREDS, {})

    def test_a_failed_upload_through_the_core_leaves_nothing_at_together(self):
        ct = self.ct
        fake = FakeTogether(models={"Qwen/Qwen4-35B-A3B": QWEN4_LIMITS})
        tg = T.TogetherProvider(base_url=API, sleep=self.sleeps.append, client=routed(
            fake, lambda r: httpx.Response(500, json={"error": {"message": "internal"}})
            if r.url.path.endswith("/preprocess") else None))
        recipe, d = make_real_recipe(self.root, "qwen4")
        plan = ct.plan_job(d, "together", {}, instance=tg)
        with self.assertRaises(ct.CloudError) as cm:
            ct.submit_job(d, "together", {}, ct.consent_for(plan, uploads_ok=True, private_data_ok=True),
                          instance=tg)
        self.assertIn("deleted again", str(cm.exception))
        self.assertEqual(fake.files, {})
        self.assertEqual(fake.created, [])
        self.assertEqual(ct.read_ledger(d)["uploads"][-1]["status"], "failed")


# ----------------------------------------------------------------------------- over a real socket (uvicorn)

def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class RealHTTPTest(TmpCase):
    """The same flow over real HTTP with the provider's own httpx client: the stub runs on 127.0.0.1 and sends its
    storage redirects to 'localhost' (another host name), so the key must not follow them."""

    def setUp(self):
        super().setUp()
        if uvicorn is None:                             # pragma: no cover
            self.skipTest("fastapi/uvicorn not installed")
        self.port = _free_port()
        seen = self.seen = []
        store: dict = {"files": {}, "job": None}
        port = self.port
        archive = make_tar_gz(adapter_files("Qwen/Qwen4-35B-A3B", ["q_proj", "o_proj"]))
        app = FastAPI()

        def authed(req: Request) -> bool:
            seen.append((req.method, str(req.url), req.headers.get("authorization")))
            return req.headers.get("authorization") == f"Bearer {KEY}"

        @app.post("/v1/files")
        async def start(req: Request):
            if not authed(req):
                return Response(status_code=401)
            body = await req.body()
            assert b'name="checksum"' in body
            return Response(status_code=302, headers={"Location": f"http://localhost:{port}/storage/file-1",
                                                      "X-Together-File-Id": "file-1"})

        @app.put("/storage/{fid}")
        async def put(fid: str, req: Request):
            seen.append((req.method, str(req.url), req.headers.get("authorization")))
            store["files"][fid] = await req.body()
            return Response(status_code=200)

        @app.post("/v1/files/{fid}/preprocess")
        async def pre(fid: str, req: Request):
            authed(req)
            return {"id": fid, "object": "file", "Processed": True}

        @app.get("/v1/fine-tunes/models/limits")
        async def limits(model_name: str, req: Request):
            authed(req)
            return QWEN4_LIMITS if model_name == "Qwen/Qwen4-35B-A3B" else Response(status_code=404)

        @app.get("/v1/models")
        async def models(req: Request):
            authed(req)
            return []

        @app.post("/v1/fine-tunes/estimate-price")
        async def est(req: Request):
            authed(req)
            return {"estimation_available": True, "allowed_to_proceed": True, "estimated_total_price": 1.0}

        @app.post("/v1/fine-tunes")
        async def create(req: Request):
            authed(req)
            store["job"] = await req.json()
            return {"id": "ft-real-1", "status": "pending"}

        @app.get("/v1/fine-tunes/{jid}")
        async def get(jid: str, req: Request):
            authed(req)
            return {"id": jid, "status": "completed", "total_steps": 10, "steps_completed": 10}

        @app.get("/v1/finetune/download")
        async def dl(ft_id: str, checkpoint: str, req: Request):
            authed(req)
            return Response(status_code=307, headers={"Location": f"http://localhost:{port}/blob/{ft_id}"})

        @app.get("/blob/{name}")
        async def blob(name: str, req: Request):
            seen.append((req.method, str(req.url), req.headers.get("authorization")))
            return Response(content=archive, media_type="application/x-tar")

        @app.delete("/v1/files/{fid}")
        async def delf(fid: str, req: Request):
            authed(req)
            return {"id": fid, "object": "file", "deleted": True}

        @app.delete("/v1/fine-tunes/{jid}")
        async def delj(jid: str, req: Request):
            authed(req)
            return {"message": "deleted"}

        self.store = store
        config = uvicorn.Config(app, host="127.0.0.1", port=self.port, log_level="error", lifespan="off")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self.server.run, daemon=True)
        self.thread.start()
        deadline = time.time() + 10
        while not self.server.started and time.time() < deadline:
            time.sleep(0.02)
        self.assertTrue(self.server.started, "the stub server didn't start")

        def stop():
            self.server.should_exit = True
            self.thread.join(5)
        self.addCleanup(stop)

    def test_round_trip_over_http(self):
        tg = T.TogetherProvider(base_url=f"http://127.0.0.1:{self.port}/v1", retries=0)
        self.addCleanup(tg.close)
        recipe, d = make_recipe(self.root, "qwen4")
        plan = tg.plan(recipe, d, {"creds": CREDS})
        self.assertTrue(plan["supported"], plan["why"])
        job = tg.submit(d, plan, CREDS, {"consent": CONSENT})
        self.assertEqual(job["job_id"], "ft-real-1")
        self.assertEqual(self.store["files"]["file-1"], Path(plan["uploads"][0]["path"]).read_bytes())
        self.assertEqual(self.store["job"]["training_file"], "file-1")
        got = tg.fetch(job, CREDS, self.root / "res")
        self.assertEqual(got["target_modules"], ["o_proj", "q_proj"])
        gone = tg.forget(job, CREDS)
        self.assertEqual(len(gone["deleted"]), 2)
        for method, url, auth in self.seen:
            if urlsplit(url).hostname == "localhost":
                self.assertIsNone(auth, f"the key followed a redirect to {url}")
            else:
                self.assertEqual(auth, f"Bearer {KEY}", url)
        self.assertTrue(any(urlsplit(u).hostname == "localhost" and m == "PUT" for m, u, _ in self.seen))
        self.assertTrue(any(urlsplit(u).path.startswith("/blob/") for _, u, _ in self.seen))
        self.assertNoKey(job, got, gone)


if __name__ == "__main__":
    unittest.main()
