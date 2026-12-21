"""Tests for the Fireworks AI cloud provider (periscope/packs/cloud_providers/fireworks.py).

Everything runs against a local stub server (FastAPI under uvicorn on 127.0.0.1) that answers in the shapes the
Fireworks SDK (fireworks-ai 1.2.46) documents: accounts, the public model list with pages, datasets (create with an
example count, signed upload URL or direct upload, validate, list, delete), supervised fine-tuning jobs (create with
?supervisedFineTuningJobId=, get, cancel, delete) and models (get, getDownloadEndpoint, delete), plus the signed
URLs themselves. No test talks to api.fireworks.ai.

    cd engine && python -W ignore -m unittest tests/cloud_fireworks_test.py -v
"""
from __future__ import annotations

import contextlib
import io
import json
import logging
import os
import re
import socket
import struct
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from unittest import mock

import httpx
import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import Response

from periscope.packs.cloud_providers import fireworks as fw

try:  # the provider-independent core; the integration test runs only when it's present
    from periscope.packs import cloud_train as ct
except Exception:  # pragma: no cover
    ct = None

KEY = "fw-SECRET-key-4f9a2c71e0b3"
ACCOUNT = "acct-unit-test"
CREDS = {"FIREWORKS_API_KEY": KEY, "FIREWORKS_ACCOUNT_ID": ACCOUNT}
FIXED = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)

PUBLIC_MODELS = [
    {"name": "accounts/fireworks/models/qwen4-35b-a3b", "displayName": "Qwen4 35B A3B", "kind": "HF_BASE_MODEL",
     "tunable": True, "supportsLora": True, "trainingContextLength": 65536,
     "baseModelDetails": {"moe": True, "parameterCount": "35000000000"}},
    {"name": "accounts/fireworks/models/qwen4-vl-35b-a3b", "displayName": "Qwen4 VL", "kind": "HF_BASE_MODEL",
     "tunable": True, "supportsLora": True},
    {"name": "accounts/fireworks/models/qwen4-235b-a22b", "displayName": "Qwen4 235B", "kind": "HF_BASE_MODEL",
     "tunable": True, "supportsLora": True},
    {"name": "accounts/fireworks/models/glm-5p3", "displayName": "GLM-5.3", "kind": "HF_BASE_MODEL",
     "tunable": True, "supportsLora": True, "trainingContextLength": 50688},
    {"name": "accounts/fireworks/models/llama-v9-8b", "displayName": "not tunable", "kind": "HF_BASE_MODEL",
     "tunable": False},
    {"name": "accounts/fireworks/models/some-addon", "displayName": "an addon", "kind": "HF_PEFT_ADDON",
     "tunable": True},
]


def safetensors_blob(n: int = 4) -> bytes:
    """A small but complete safetensors file (header length, JSON header, tensor bytes that fill the rest)."""
    header = json.dumps({"__metadata__": {"format": "pt"},
                         "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight":
                             {"dtype": "F32", "shape": [1, n], "data_offsets": [0, 4 * n]}}).encode()
    return struct.pack("<Q", len(header)) + header + b"\x00" * (4 * n)


class FireworksStub:
    """A fake Fireworks API. Records every request (method, path, query, headers, body) for the assertions."""

    def __init__(self):
        self.base = ""
        self.reset()

    def reset(self):
        self.requests = []
        self.datasets = {}
        self.jobs = {}
        self.models = {}
        self.download = "refuse"        # refuse | empty | peft | other | unsafe
        self.reject_filter = False
        self.reject_jobs = False
        self.http_signed_urls = True    # signed URLs on this http stub (not https)
        self.trainer_logs = None
        self.page_size = 2
        self.require_ready = True       # refuse jobs on datasets that aren't READY
        self.signed_override = {}       # signed path suffix -> (status, body), to fake odd signed-URL answers

    # ----------------------------------------------------------------------------------------------- app
    def app(self) -> FastAPI:
        app = FastAPI()

        @app.api_route("/{path:path}", methods=["GET", "POST", "PUT", "DELETE", "PATCH"])
        async def any_route(path: str, request: Request):
            body = await request.body()
            form = None
            if request.headers.get("content-type", "").startswith("multipart/"):
                f = (await request.form()).get("file")
                form = {"filename": f.filename, "data": await f.read()} if f is not None else {}
            headers = {k.lower(): v for k, v in request.headers.items()}
            self.requests.append({"method": request.method, "path": "/" + path, "query": dict(request.query_params),
                                  "headers": headers, "body": body, "url": str(request.url)})
            status, payload = self.handle(request.method, "/" + path, dict(request.query_params), headers, body, form)
            if isinstance(payload, (bytes, str)):
                return Response(content=payload, status_code=status, media_type="application/octet-stream")
            return Response(content=json.dumps(payload), status_code=status, media_type="application/json")

        return app

    @staticmethod
    def err(status, message, code="FAILED_PRECONDITION"):
        return status, {"error": {"code": status, "message": message, "status": code}}

    def handle(self, method, path, query, headers, body, form):
        if path.startswith("/signed/"):
            return self.signed(method, path, headers, body)
        if headers.get("authorization") != f"Bearer {KEY}":
            return self.err(401, "invalid API key", "UNAUTHENTICATED")
        m = re.fullmatch(r"/v1/accounts/([^/]+)(/.*)?", path)
        if not m:
            return self.err(404, "no such path", "NOT_FOUND")
        acct, rest = m.group(1), m.group(2) or ""
        if acct == "fireworks" and rest == "/models" and method == "GET":
            return self.list_models(query)
        if acct != ACCOUNT:
            return self.err(404, f"account {acct} not found", "NOT_FOUND")
        js = json.loads(body) if body and not form else {}
        if rest == "" and method == "GET":
            return 200, {"name": f"accounts/{acct}", "displayName": "Unit Test Org", "email": "owner@example.com",
                         "state": "READY"}
        if rest == "/datasets":
            if method == "POST":
                did = js.get("datasetId")
                if did in self.datasets:
                    return self.err(409, "exists", "ALREADY_EXISTS")
                ds = js.get("dataset") or {}
                self.datasets[did] = {"name": f"accounts/{acct}/datasets/{did}", "state": "UPLOADING",
                                      "exampleCount": ds.get("exampleCount"), "format": ds.get("format"),
                                      "displayName": ds.get("displayName"), "files": {},
                                      "userUploaded": ds.get("userUploaded")}
                return 200, self.public_ds(did)
            if method == "GET":
                return 200, {"datasets": [self.public_ds(d) for d in sorted(self.datasets)]}
        m = re.fullmatch(r"/datasets/([^/:]+)(:\w+)?", rest)
        if m:
            did, verb = m.group(1), m.group(2)
            if did not in self.datasets:
                return self.err(404, "dataset not found", "NOT_FOUND")
            ds = self.datasets[did]
            if verb is None and method == "GET":
                return 200, self.public_ds(did)
            if verb is None and method == "DELETE":
                del self.datasets[did]
                return 200, {}
            if verb == ":getUploadEndpoint" and method == "POST":
                sizes = js.get("filenameToSize") or {}
                scheme_base = self.base if self.http_signed_urls else self.base.replace("http://", "https://")
                return 200, {"filenameToSignedUrls": {fn: f"{scheme_base}/signed/upload/{did}/{fn}" for fn in sizes}}
            if verb == ":upload" and method == "POST":
                if not form:
                    return self.err(400, "no file", "INVALID_ARGUMENT")
                ds["files"][form["filename"]] = form["data"]
                return 200, {"id": did, "bytes": len(form["data"]), "filename": form["filename"]}
            if verb == ":validateUpload" and method == "POST":
                if not ds["files"]:
                    return self.err(400, "nothing uploaded")
                for data in ds["files"].values():
                    for line in data.decode().splitlines():
                        rec = json.loads(line)
                        if set(rec) != {"messages"}:
                            return self.err(400, f"unexpected fields {sorted(rec)}", "INVALID_ARGUMENT")
                ds["state"] = "READY"
                return 200, {}
        if rest == "/supervisedFineTuningJobs" and method == "POST":
            if self.reject_jobs:
                return self.err(400, "base model is not tunable", "INVALID_ARGUMENT")
            jid = query.get("supervisedFineTuningJobId") or "generated-uuid"
            dname = js.get("dataset", "")
            did = dname.rsplit("/", 1)[-1]
            if not dname.startswith(f"accounts/{acct}/datasets/") or did not in self.datasets:
                return self.err(400, "dataset not found", "INVALID_ARGUMENT")
            if self.require_ready and self.datasets[did]["state"] != "READY":
                return self.err(400, "dataset not ready")
            r = js.get("loraRank")
            if r is not None and (r > 32 or r & (r - 1)):
                return self.err(400, "loraRank must be a power of 2 up to 32", "INVALID_ARGUMENT")
            job = dict(js, name=f"accounts/{acct}/supervisedFineTuningJobs/{jid}", state="JOB_STATE_CREATING",
                       createdBy="owner@example.com")
            self.jobs[jid] = job
            return 200, job
        m = re.fullmatch(r"/supervisedFineTuningJobs/([^/:]+)(:\w+)?", rest)
        if m:
            jid, verb = m.group(1), m.group(2)
            if jid not in self.jobs:
                return self.err(404, "job not found", "NOT_FOUND")
            job = self.jobs[jid]
            if verb is None and method == "GET":
                out = dict(job)
                if self.trainer_logs is not None:
                    out["trainerLogsSignedUrl"] = f"{self.base}/signed/logs/{jid}?sig=abc"
                return 200, out
            if verb is None and method == "DELETE":
                del self.jobs[jid]
                return 200, {}
            if verb == ":cancel" and method == "POST":
                if job["state"] in ("JOB_STATE_COMPLETED", "JOB_STATE_FAILED", "JOB_STATE_CANCELLED"):
                    return self.err(400, "job already finished")
                job["state"] = "JOB_STATE_CANCELLED"
                return 200, {}
        m = re.fullmatch(r"/models/([^/:]+)(:\w+)?", rest)
        if m:
            mid, verb = m.group(1), m.group(2)
            if mid not in self.models:
                return self.err(404, "model not found", "NOT_FOUND")
            if verb is None and method == "GET":
                return 200, self.models[mid]
            if verb is None and method == "DELETE":
                del self.models[mid]
                return 200, {}
            if verb == ":getDownloadEndpoint" and method == "GET":
                if self.download == "refuse":
                    return self.err(403, "downloading this model is not allowed", "PERMISSION_DENIED")
                if self.download == "empty":
                    return 200, {}
                names = {"peft": ["adapter_config.json", "adapter_model.safetensors", "README.md"],
                         "other": ["weights.bin"], "unsafe": ["../evil.sh"]}[self.download]
                return 200, {"filenameToSignedUrls": {n: f"{self.base}/signed/download/{mid}/{n}?sig=xyz"
                                                      for n in names}}
        return self.err(404, f"no route for {method} {rest}", "NOT_FOUND")

    def signed(self, method, path, headers, body):
        for suffix, answer in self.signed_override.items():
            if path.endswith(suffix):
                return answer
        parts = path.split("/")
        if parts[2] == "upload" and method == "PUT":
            did, fn = parts[3], parts[4]
            want = f"{len(body)},{len(body)}"
            if headers.get("content-type") != "application/octet-stream" or \
                    headers.get("x-goog-content-length-range") != want or \
                    headers.get("x-goog-if-generation-match") != "0":
                return 400, {"error": "signature mismatch"}
            self.datasets[did]["files"][fn] = body
            return 200, {}
        if parts[2] == "download" and method == "GET":
            fn = parts[4]
            if fn == "adapter_config.json":
                return 200, json.dumps({"peft_type": "LORA", "r": 16,
                                        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]}).encode()
            if fn == "adapter_model.safetensors":
                return 200, safetensors_blob()
            return 200, b"\x00weights:" + fn.encode()
        if parts[2] == "logs" and method == "GET":
            return 200, self.trainer_logs
        return 404, {"error": "no signed route"}

    def list_models(self, query):
        if self.reject_filter and query.get("filter"):
            return self.err(400, "filter not supported", "INVALID_ARGUMENT")
        start = int(query.get("pageToken") or 0)
        page = PUBLIC_MODELS[start:start + self.page_size]
        out = {"models": page}
        if start + self.page_size < len(PUBLIC_MODELS):
            out["nextPageToken"] = str(start + self.page_size)
        return 200, out

    def public_ds(self, did):
        return {k: v for k, v in self.datasets[did].items() if k != "files"}

    # -------------------------------------------------------------------------------------- test helpers
    def complete(self, jid, targets=("q_proj", "k_proj", "v_proj", "o_proj")):
        job = self.jobs[jid]
        job["state"] = "JOB_STATE_COMPLETED"
        mid = job["outputModel"].rsplit("/", 1)[-1]
        self.models[mid] = {"name": job["outputModel"], "kind": "HF_PEFT_ADDON", "state": "READY",
                            "createdBy": "owner@example.com",
                            "peftDetails": {"baseModel": job["baseModel"], "r": job.get("loraRank") or 8,
                                            "targetModules": list(targets)}}
        return mid


class StubServer:
    def __init__(self, stub: FireworksStub):
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.base = f"http://127.0.0.1:{self.port}"
        stub.base = self.base
        self.server = uvicorn.Server(uvicorn.Config(stub.app(), log_level="error", lifespan="off",
                                                    access_log=False))
        self.thread = threading.Thread(target=self.server.run, kwargs={"sockets": [self.sock]}, daemon=True)

    def start(self):
        self.thread.start()
        deadline = time.time() + 15
        while not self.server.started:
            if time.time() > deadline:
                raise RuntimeError("stub server didn't start")
            time.sleep(0.02)

    def stop(self):
        self.server.should_exit = True
        self.thread.join(10)
        self.sock.close()


def write_recipe(root: Path, rows=None, private=False, recipe=None) -> Path:
    d = root / "lora" / "godot-qwen4"
    (d / "data").mkdir(parents=True)
    rows = rows if rows is not None else [
        {"messages": [{"role": "system", "content": "You are a Godot 4 expert."},
                      {"role": "user", "content": "How do I move a CharacterBody2D?"},
                      {"role": "assistant", "content": "Set velocity, then call move_and_slide()."}],
         "source": {"pack": "godot-4", "kind": "behaviour"}, "weight": 2},
        {"messages": [{"role": "user", "content": "What is @export?"},
                      {"role": "assistant", "content": "It shows a variable in the inspector."}],
         "source": {"pack": "godot-4"}, "weight": 1},
    ]
    (d / "data" / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (d / "data" / "heldout.json").write_text("{}", encoding="utf-8")
    (d / "data" / "prefs.jsonl").write_text("", encoding="utf-8")
    (d / "data" / "manifest.json").write_text(json.dumps({"format": "training-export/1", "private": private}),
                                              encoding="utf-8")
    rec = recipe or {"format": "lora-recipe/1", "slug": "godot-qwen4", "model": "qwen4",
                     "hyperparameters": {"rank": 24, "alpha": 48, "epochs": 2, "learning_rate": 0.0001,
                                         "max_seq_len": 4096}}
    (d / "recipe.json").write_text(json.dumps(rec), encoding="utf-8")
    return d


CONSENT = {"provider": "fireworks", "uploads_ok": True}


class FireworksProviderTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.stub = FireworksStub()
        cls.server = StubServer(cls.stub)
        cls.server.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.stop()

    def setUp(self):
        self.stub.reset()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.client = httpx.Client(trust_env=False, timeout=15)
        self.sleeps = []
        self.p = self.provider()

    def tearDown(self):
        self.client.close()
        self.tmp.cleanup()

    def provider(self, **kw):
        cfg = dict(client=self.client, require_https_signed_urls=False, clock=lambda: FIXED,
                   sleep=self.sleeps.append, dataset_ready_wait=10, poll_every=5)
        cfg.update(kw)
        return fw.FireworksProvider(base_url=self.server.base + "/v1", **cfg)

    def recipe(self, **kw):
        d = write_recipe(self.root, **kw)
        return json.loads((d / "recipe.json").read_text()), d

    def plan(self, d, recipe, **options):
        options.setdefault("base_model_id", "accounts/fireworks/models/qwen4-35b-a3b")
        return self.p.plan(recipe, d, options)

    def submitted(self, **plan_options):
        recipe, d = self.recipe()
        plan = self.plan(d, recipe, **plan_options)
        job = self.p.submit(d, plan, CREDS, {"consent": dict(CONSENT)})
        return d, plan, job

    def api_requests(self):
        return [r for r in self.stub.requests if r["path"].startswith("/v1/")]

    # ------------------------------------------------------------------------------------------- helpers
    def test_round_lora_rank(self):
        self.assertEqual(fw.round_lora_rank(16), (16, None))
        self.assertEqual(fw.round_lora_rank(None), (None, None))
        for given, want in ((24, 32), (12, 16), (6, 8), (5, 4), (3, 4), (1, 4), (64, 32), (1000, 32), (32, 32),
                            ("8", 8)):
            got, note = fw.round_lora_rank(given)
            self.assertEqual(got, want, given)
            if int(given) != want:
                self.assertIn(f"LoRA rank {int(given)} -> {want}", note)
        self.assertIn("maximum of 32", fw.round_lora_rank(64)[1])
        self.assertIn("below", fw.round_lora_rank(2)[1])
        self.assertEqual(fw.round_lora_rank(48, max_rank=64), (64, "LoRA rank 48 -> 64: Fireworks takes a power "
                                                                   "of two from 4 to 64."))
        for bad in (0, -8, 8.5, "abc"):
            with self.assertRaises(ValueError):
                fw.round_lora_rank(bad)

    def test_map_state(self):
        self.assertEqual(fw.map_state("JOB_STATE_RUNNING"), "running")
        self.assertEqual(fw.map_state("JOB_STATE_COMPLETED"), "succeeded")
        self.assertEqual(fw.map_state("JOB_STATE_EARLY_STOPPED"), "succeeded")
        self.assertEqual(fw.map_state("JOB_STATE_FAILED"), "failed")
        self.assertEqual(fw.map_state("JOB_STATE_CANCELLED"), "cancelled")
        self.assertEqual(fw.map_state("JOB_STATE_VALIDATING"), "queued")
        self.assertEqual(fw.map_state("JOB_STATE_SOMETHING_NEW"), "queued")
        self.assertEqual(fw.map_state(None), "queued")
        # Still stopping: not terminal, so callers keep polling (and forget() waits).
        self.assertEqual(fw.map_state("JOB_STATE_CANCELLING"), "running")
        # Being deleted: the last known end state stays; with none known it can't finish any more.
        self.assertEqual(fw.map_state("JOB_STATE_DELETING", "succeeded"), "succeeded")
        self.assertEqual(fw.map_state("JOB_STATE_DELETING_CLEANING_UP", "failed"), "failed")
        self.assertEqual(fw.map_state("JOB_STATE_DELETING", "running"), "cancelled")
        self.assertEqual(fw.map_state("JOB_STATE_DELETING"), "cancelled")

    def test_prepare_chat_jsonl_keeps_messages_only_and_counts_every_drop(self):
        src = self.root / "t.jsonl"
        lines = [
            json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}],
                        "source": {"x": 1}, "weight": 3}),
            "",
            json.dumps({"conversations": [{"from": "human", "value": "q2"}, {"from": "gpt", "value": "a2"}]}),
            json.dumps({"prompt": "q3", "completion": "a3"}),
            json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "tool", "content": "x"},
                                     {"role": "assistant", "content": "a"}]}),
            json.dumps({"messages": [{"role": "user", "content": "q"}]}),
            json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "system", "content": "s"},
                                     {"role": "assistant", "content": "a"}]}),
            "{not json",
            json.dumps({"messages": [{"role": "user", "content": [{"type": "text", "text": "pa"},
                                                                  {"type": "text", "text": "rts"}]},
                                     {"role": "assistant", "content": "ok", "weight": 0}]}),
            json.dumps({"messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {}}]},
                                     {"role": "assistant", "content": "ok"}]}),
            json.dumps({"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "  "}]}),
        ]
        src.write_text("\n".join(lines) + "\n", encoding="utf-8")
        out = fw.prepare_chat_jsonl(src)
        rows = [json.loads(x) for x in out["data"].decode().splitlines()]
        self.assertEqual(out["rows"], 4)
        self.assertEqual(out["blank_lines"], 1)
        self.assertTrue(all(set(r) == {"messages"} for r in rows))
        self.assertEqual(rows[1]["messages"], [{"role": "user", "content": "q2"},
                                               {"role": "assistant", "content": "a2"}])
        self.assertEqual(rows[2]["messages"][0], {"role": "user", "content": "q3"})
        self.assertEqual(rows[3]["messages"], [{"role": "user", "content": "parts"},
                                               {"role": "assistant", "content": "ok", "weight": 0}])
        reasons = {d["line"]: d["reason"] for d in out["dropped"]}
        self.assertEqual(sorted(reasons), [5, 6, 7, 8, 10, 11])
        self.assertIn("tool", reasons[5])
        self.assertIn("assistant answer", reasons[6])
        self.assertIn("system", reasons[7])
        self.assertIn("not JSON", reasons[8])
        self.assertIn("non-text", reasons[10])
        self.assertIn("empty", reasons[11])
        self.assertEqual(fw.prepare_chat_jsonl(src)["data"], out["data"], "same input, same bytes")

    # ---------------------------------------------------------------------------------------------- plan
    def test_plan_qwen4_from_model_list_rounds_rank_and_stages_exact_upload(self):
        recipe, d = self.recipe()
        models = [{"id": m["name"], "name": m["displayName"], "context": m.get("trainingContextLength")}
                  for m in PUBLIC_MODELS if m.get("tunable") and m["kind"] == "HF_BASE_MODEL"]
        plan = self.p.plan(recipe, d, {"models": models})
        self.assertTrue(plan["supported"], plan["why"])
        self.assertEqual(plan["base_model_id"], "accounts/fireworks/models/qwen4-35b-a3b")
        self.assertEqual(plan["settings"]["lora_rank"], 32)
        self.assertTrue(any("LoRA rank 24 -> 32" in n for n in plan["notes"]))
        self.assertTrue(any("alpha" in n for n in plan["notes"]))
        self.assertEqual(plan["settings"]["epochs"], 2)
        self.assertEqual(plan["settings"]["max_context_length"], 4096)
        self.assertFalse(plan["private_data"])
        self.assertEqual(plan["label"], fw.LABEL)
        up = plan["uploads"][0]
        src = d / "data" / "train.jsonl"
        self.assertEqual(Path(up["path"]), src, "the entry names the source, so consent and ledger cover data/")
        self.assertEqual((up["bytes"], up["sha256"]), (src.stat().st_size, fw._sha256(src.read_bytes())))
        staged = Path(up["sent_copy"])
        self.assertEqual(staged, d / "cloud" / "staging" / "fireworks" / "train.jsonl")
        data = staged.read_bytes()
        self.assertEqual(up["sent_bytes"], len(data))
        self.assertEqual(up["sent_sha256"], fw._sha256(data))
        self.assertEqual(plan["settings"]["sent_sha256"], up["sent_sha256"])
        self.assertIn(up["sent_sha256"][:16], up["what"])
        self.assertNotIn(b"source", data)
        self.assertIn("Fireworks", up["to"])
        self.assertIn("2 training chats", up["what"])
        self.assertIn("forget", plan["keeps_data_until"])
        self.assertTrue(plan["downloads"] and "stays hosted at Fireworks" in plan["downloads"][0])
        self.assertEqual(self.stub.requests, [], "plan with a model list makes no network call")
        again = self.p.plan(recipe, d, {"models": models})
        self.assertEqual(again["uploads"][0]["sha256"], up["sha256"])
        self.assertEqual(again["settings"]["dataset_id"], plan["settings"]["dataset_id"])

    def test_plan_clamps_context_to_model_limit_with_a_note(self):
        recipe, d = self.recipe()
        models = [{"id": "accounts/fireworks/models/qwen4-35b-a3b", "context": 2048}]
        plan = self.p.plan(recipe, d, {"models": models, "max_context_length": 9000})
        self.assertEqual(plan["settings"]["max_context_length"], 2048)
        self.assertTrue(any("9000 -> 2048" in n for n in plan["notes"]))

    def test_plan_glm_flash_is_not_glm(self):
        rec = {"format": "lora-recipe/1", "model": "glm", "base_hf": "zai-org/GLM-5.3-Flash"}
        recipe, d = self.recipe(recipe=rec)
        only_glm = [{"id": "accounts/fireworks/models/glm-5p3"}, {"id": "accounts/fireworks/models/qwen4-35b-a3b"}]
        plan = self.p.plan(recipe, d, {"models": only_glm})
        self.assertFalse(plan["supported"])
        self.assertIn("GLM-5.3-Flash", plan["why"])
        self.assertIn("glm-5p3", plan["why"])
        self.assertIsNone(plan["base_model_id"])
        with_flash = only_glm + [{"id": "accounts/fireworks/models/glm-5p3-flash"}]
        plan = self.p.plan(recipe, d, {"models": with_flash})
        self.assertTrue(plan["supported"], plan["why"])
        self.assertEqual(plan["base_model_id"], "accounts/fireworks/models/glm-5p3-flash")
        plan = self.p.plan(recipe, d, {"models": only_glm, "base_model_id": "glm-5p3"})
        self.assertTrue(plan["supported"])
        self.assertEqual(plan["base_model_id"], "accounts/fireworks/models/glm-5p3")
        self.assertTrue(any("isn't GLM-5.3-Flash" in n for n in plan["notes"]))

    def test_plan_without_base_or_credentials_says_what_to_do(self):
        recipe, d = self.recipe(recipe={"format": "lora-recipe/1"})
        with mock.patch.object(fw.FireworksProvider, "_lookup_creds", return_value={}):
            plan = self.p.plan(recipe, d, {})
        self.assertFalse(plan["supported"])
        self.assertIn("base_model_id", plan["why"])
        self.assertEqual(self.stub.requests, [])

    def test_plan_reads_the_tunable_list_when_it_has_credentials(self):
        recipe, d = self.recipe()
        with mock.patch.object(fw.FireworksProvider, "_lookup_creds", return_value=dict(CREDS)):
            plan = self.p.plan(recipe, d, {})
        self.assertTrue(plan["supported"], plan["why"])
        self.assertEqual(plan["base_model_id"], "accounts/fireworks/models/qwen4-35b-a3b")
        self.assertTrue(any("read-only" in n for n in plan["notes"]))
        self.assertTrue(all(r["method"] == "GET" for r in self.stub.requests))
        self.assertNotIn(KEY, json.dumps(plan))

    def test_plan_private_data_and_unusable_data(self):
        recipe, d = self.recipe(private=True)
        plan = self.plan(d, recipe)
        self.assertTrue(plan["private_data"])
        self.assertIn("books you own", plan["uploads"][0]["what"])
        self.root = Path(tempfile.mkdtemp(dir=self.tmp.name))
        recipe, d = self.recipe(rows=[{"messages": [{"role": "user", "content": "q"}]}])
        plan = self.plan(d, recipe)
        self.assertFalse(plan["supported"])
        self.assertIn("no row", plan["why"])
        self.assertEqual(plan["uploads"], [])
        self.assertTrue(any("line 1" in n for n in plan["notes"]))

    def test_plan_rejects_a_bad_rank(self):
        recipe, d = self.recipe()
        plan = self.plan(d, recipe, lora_rank=0)
        self.assertFalse(plan["supported"])
        self.assertIn("LoRA rank", plan["why"])

    # ------------------------------------------------------------------------------------- check / models
    def test_check(self):
        res = self.p.check(CREDS)
        self.assertEqual(res, {"ok": True, "problems": [], "account": "Unit Test Org"})
        bad = self.p.check({"FIREWORKS_API_KEY": "wrong-key-000", "FIREWORKS_ACCOUNT_ID": ACCOUNT})
        self.assertFalse(bad["ok"])
        self.assertIn("401", bad["problems"][0])
        self.assertNotIn("wrong-key-000", json.dumps(bad))
        self.assertNotIn(ACCOUNT, json.dumps(bad))
        missing = self.p.check({"FIREWORKS_API_KEY": KEY})
        self.assertFalse(missing["ok"])
        self.assertIn("FIREWORKS_ACCOUNT_ID", missing["problems"][0])
        other = self.p.check({"FIREWORKS_API_KEY": KEY, "FIREWORKS_ACCOUNT_ID": "someone-else"})
        self.assertFalse(other["ok"])
        self.assertIn("404", other["problems"][0])

    def test_models_lists_tunable_bases_over_pages_and_survives_a_refused_filter(self):
        got = self.p.models(CREDS)
        self.assertEqual([m["id"] for m in got], sorted([
            "accounts/fireworks/models/glm-5p3", "accounts/fireworks/models/qwen4-235b-a22b",
            "accounts/fireworks/models/qwen4-35b-a3b", "accounts/fireworks/models/qwen4-vl-35b-a3b"]))
        q = next(m for m in got if m["id"].endswith("qwen4-35b-a3b"))
        self.assertEqual(q["lora"], {"max_rank": 32, "targets": []})
        self.assertEqual(q["context"], 65536)
        self.assertTrue(q["moe"])
        model_calls = [r for r in self.stub.requests if r["path"] == "/v1/accounts/fireworks/models"]
        self.assertEqual(len(model_calls), 3)
        self.assertEqual(model_calls[0]["query"].get("filter"), "tunable=true")
        self.assertEqual(self.p.last_models_note, "")
        self.stub.reset()
        self.stub.reject_filter = True
        got2 = self.p.models(CREDS)
        self.assertEqual([m["id"] for m in got2], [m["id"] for m in got])
        self.assertIn("filter", self.p.last_models_note)
        limited = self.provider(max_pages=1)
        self.stub.reset()
        self.assertEqual(len(limited.models(CREDS)), 2)
        self.assertIn("Stopped after 1 pages", limited.last_models_note)
        self.assertEqual(self.p.models({"FIREWORKS_API_KEY": "nope-nope", "FIREWORKS_ACCOUNT_ID": ACCOUNT}), [])
        self.assertIn("401", self.p.last_models_note)

    # ---------------------------------------------------------------------------------------------- submit
    def test_submit_refuses_without_consent_and_uploads_nothing(self):
        recipe, d = self.recipe()
        plan = self.plan(d, recipe)
        for options in ({}, {"consent": {"provider": "together", "uploads_ok": True}},
                        {"consent": {"provider": "fireworks", "uploads_ok": False}},
                        {"consent": {"provider": "fireworks"}}, {"consent": "yes"}):
            with self.assertRaises(fw.ConsentError):
                self.p.submit(d, plan, CREDS, options)
        self.assertEqual(self.stub.requests, [])

    def test_consent_can_come_as_the_agreed_plan_consent_block(self):
        recipe, d = self.recipe()
        plan = self.plan(d, recipe)
        asked = dict(plan, consent={"provider": "fireworks", "uploads_ok": False})
        with self.assertRaises(fw.ConsentError):
            self.p.submit(d, asked, CREDS, {})
        self.assertEqual(self.stub.requests, [])
        agreed = dict(plan, consent={"provider": "fireworks", "uploads_ok": True})
        job = self.p.submit(d, agreed, CREDS, {})
        self.assertTrue(job["job_id"])

    def test_private_book_data_needs_a_second_yes(self):
        recipe, d = self.recipe(private=True)
        plan = self.plan(d, recipe)
        with self.assertRaises(fw.ConsentError) as cm:
            self.p.submit(d, plan, CREDS, {"consent": dict(CONSENT)})
        self.assertIn("books", str(cm.exception))
        # The manifest is re-read at submit: a plan that lost the flag doesn't get past it.
        with self.assertRaises(fw.ConsentError):
            self.p.submit(d, dict(plan, private_data=False), CREDS, {"consent": dict(CONSENT)})
        self.assertEqual(self.stub.requests, [])
        job = self.p.submit(d, plan, CREDS, {"consent": dict(CONSENT, private_data_ok=True)})
        self.assertTrue(job["private_data"])

    def test_submit_signed_upload_full_flow(self):
        d, plan, job = self.submitted()
        stamp = fw._base36(int(FIXED.timestamp()))
        did = plan["settings"]["dataset_id"]
        self.assertEqual(did, f"{plan['settings']['name_stem']}-{stamp}")
        self.assertIn(f"'{did}'", plan["uploads"][0]["to"], "the consent and the ledger name the real dataset")
        self.assertEqual(job["provider"], "fireworks")
        self.assertEqual(job["job_id"], plan["settings"]["job_id"])
        self.assertEqual(job["remote"]["dataset_id"], did)
        self.assertEqual(job["remote"]["upload_mode"], "signed")
        self.assertEqual(job["remote"]["dataset_state"], "READY")
        self.assertEqual(job["created"], "2026-12-21T12:00:00Z")
        self.assertEqual(job["uploads"][0]["sha256"], plan["uploads"][0]["sha256"])
        self.assertEqual(job["uploads"][0]["sent_sha256"], plan["uploads"][0]["sent_sha256"])
        self.assertEqual(job["remote"]["sent"]["sha256"], plan["uploads"][0]["sent_sha256"])
        self.assertEqual(self.stub.datasets[did]["files"]["train.jsonl"],
                         Path(plan["uploads"][0]["sent_copy"]).read_bytes())
        self.assertEqual(self.stub.datasets[did]["exampleCount"], "2")
        self.assertEqual(self.stub.datasets[did]["format"], "CHAT")
        steps = [(r["method"], r["path"].split(ACCOUNT, 1)[-1]) for r in self.stub.requests]
        self.assertEqual(steps, [
            ("POST", "/datasets"), ("GET", f"/datasets/{did}"), ("POST", f"/datasets/{did}:getUploadEndpoint"),
            ("PUT", f"/signed/upload/{did}/train.jsonl"), ("POST", f"/datasets/{did}:validateUpload"),
            ("GET", f"/datasets/{did}"), ("POST", "/supervisedFineTuningJobs")])
        create = self.stub.requests[-1]
        self.assertEqual(create["query"], {"supervisedFineTuningJobId": job["job_id"]})
        body = json.loads(create["body"])
        self.assertEqual(body["dataset"], f"accounts/{ACCOUNT}/datasets/{did}")
        self.assertEqual(body["baseModel"], "accounts/fireworks/models/qwen4-35b-a3b")
        self.assertEqual(body["outputModel"], f"accounts/{ACCOUNT}/models/{job['remote']['output_model_id']}")
        self.assertEqual((body["loraRank"], body["epochs"], body["learningRate"], body["maxContextLength"]),
                         (32, 2, 0.0001, 4096))
        put = next(r for r in self.stub.requests if r["method"] == "PUT")
        self.assertNotIn("authorization", put["headers"], "signed URLs never get the key")
        for r in self.api_requests():
            self.assertEqual(r["headers"]["authorization"], f"Bearer {KEY}")
        dumped = json.dumps(job)
        self.assertNotIn(KEY, dumped)
        self.assertNotIn(ACCOUNT, dumped)

    def test_submit_direct_upload(self):
        self.p = self.provider(upload_mode="direct")
        d, plan, job = self.submitted()
        did = job["remote"]["dataset_id"]
        self.assertEqual(job["remote"]["upload_mode"], "direct")
        self.assertTrue(any(r["path"].endswith(f"/datasets/{did}:upload") for r in self.stub.requests))
        self.assertFalse(any(r["method"] == "PUT" for r in self.stub.requests))
        self.assertEqual(self.stub.datasets[did]["files"]["train.jsonl"],
                         Path(plan["uploads"][0]["sent_copy"]).read_bytes())

    def test_submit_refuses_changed_data_and_unsupported_plans(self):
        recipe, d = self.recipe()
        plan = self.plan(d, recipe)
        with open(d / "data" / "train.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"prompt": "added later", "completion": "after the plan"}) + "\n")
        with self.assertRaises(fw.FireworksError) as cm:
            self.p.submit(d, plan, CREDS, {"consent": dict(CONSENT)})
        self.assertIn("changed since the plan", str(cm.exception))
        with self.assertRaises(fw.FireworksError):
            self.p.submit(d, dict(plan, supported=False, why="no"), CREDS, {"consent": dict(CONSENT)})
        self.assertEqual(self.stub.requests, [])

    def test_failed_job_creation_deletes_the_dataset_and_reports_the_upload(self):
        self.stub.reject_jobs = True
        recipe, d = self.recipe()
        plan = self.plan(d, recipe)
        with self.assertRaises(fw.FireworksError) as cm:
            self.p.submit(d, plan, CREDS, {"consent": dict(CONSENT)})
        e = cm.exception
        self.assertEqual(self.stub.datasets, {}, "the uploaded dataset was deleted again")
        self.assertTrue(e.cleanup["deleted"])
        self.assertEqual(e.uploaded[0]["sha256"], plan["uploads"][0]["sha256"])
        self.assertEqual(e.status, 400)
        self.assertIn("not tunable", str(e))
        self.assertIn("deleted again", str(e))
        self.assertNotIn(KEY, str(e))
        self.assertNotIn(ACCOUNT, str(e))

    def test_signed_urls_must_be_https_by_default(self):
        self.p = self.provider(require_https_signed_urls=True)
        recipe, d = self.recipe()
        plan = self.plan(d, recipe)
        with self.assertRaises(fw.FireworksError) as cm:
            self.p.submit(d, plan, CREDS, {"consent": dict(CONSENT)})
        self.assertIn("isn't https", str(cm.exception))
        self.assertFalse(any(r["method"] == "PUT" for r in self.stub.requests))
        self.assertEqual(self.stub.datasets, {})

    def test_dataset_not_ready_is_waited_for_then_noted(self):
        orig = self.stub.handle

        def slow(method, path, query, headers, body, form):
            status, payload = orig(method, path, query, headers, body, form)
            if path.endswith(":validateUpload"):
                did = path.split("/datasets/")[1].split(":")[0]
                self.stub.datasets[did]["state"] = "UPLOADING"
            return status, payload
        self.stub.handle = slow
        try:
            recipe, d = self.recipe()
            plan = self.plan(d, recipe)
            with self.assertRaises(fw.FireworksError) as cm:   # this stub refuses jobs on datasets not READY
                self.p.submit(d, plan, CREDS, {"consent": dict(CONSENT)})
            self.assertEqual(self.sleeps, [5, 5], "polled every 5 s up to the 10 s wait")
            self.assertIn("not ready", str(cm.exception))
            self.assertEqual(self.stub.datasets, {})
            self.sleeps.clear()
            self.stub.require_ready = False                     # Fireworks may accept it and validate later
            job = self.p.submit(d, plan, CREDS, {"consent": dict(CONSENT)})
        finally:
            del self.stub.handle
        self.assertEqual(job["remote"]["dataset_state"], "UPLOADING")
        self.assertTrue(any("still UPLOADING after waiting 10 s" in n for n in job["notes"]))

    # ------------------------------------------------------------------------------------- status / logs
    def test_status_maps_states_progress_and_cost_without_private_fields(self):
        d, plan, job = self.submitted()
        st = self.p.status(job, CREDS)
        self.assertEqual(st["state"], "queued")
        self.assertIsNone(st["progress"])
        j = self.stub.jobs[job["job_id"]]
        j.update(state="JOB_STATE_RUNNING", jobProgress={"percent": 42, "epoch": 1},
                 estimatedCost={"currencyCode": "USD", "units": "3", "nanos": 250000000})
        self.stub.trainer_logs = "x"
        st = self.p.status(job, CREDS)
        self.assertEqual((st["state"], st["progress"]), ("running", 0.42))
        self.assertIn("42% done", st["message"])
        self.assertIn("3.25 USD", st["message"])
        self.assertNotIn("createdBy", st["raw"])
        self.assertNotIn("trainerLogsSignedUrl", st["raw"])
        self.assertNotIn(ACCOUNT, json.dumps(st))
        self.assertIn("<account>", st["raw"]["name"])
        j.update(state="JOB_STATE_FAILED", status={"code": "INVALID_ARGUMENT", "message": "bad row 7"})
        st = self.p.status(job, CREDS)
        self.assertEqual(st["state"], "failed")
        self.assertIn("bad row 7", st["message"])
        j.update(state="JOB_STATE_COMPLETED", jobProgress={}, status={})
        self.assertEqual(self.p.status(job, CREDS)["progress"], 1.0)

    def test_logs_from_signed_url_or_a_summary(self):
        d, plan, job = self.submitted()
        self.stub.jobs[job["job_id"]].update(state="JOB_STATE_RUNNING", jobProgress={"percent": 10, "epoch": 0})
        text = self.p.logs(job, CREDS)
        self.assertIn("doesn't hand out trainer logs", text)
        self.assertIn("10% done", text)
        self.stub.trainer_logs = "\n".join(f"step {i} loss {1 / (i + 1):.3f}" for i in range(300))
        self.stub.requests.clear()
        text = self.p.logs(job, CREDS, tail=5)
        self.assertTrue(text.startswith("(the last 5 of 300 lines)"))
        self.assertIn("step 299", text)
        self.assertNotIn("step 294", text)
        log_get = next(r for r in self.stub.requests if r["path"].startswith("/signed/logs/"))
        self.assertNotIn("authorization", log_get["headers"])

    # ---------------------------------------------------------------------------------------------- fetch
    def test_fetch_when_fireworks_keeps_the_weights(self):
        d, plan, job = self.submitted()
        dest = d / "cloud" / "results" / f"fireworks-{job['job_id']}"
        early = self.p.fetch(job, CREDS, dest)
        self.assertIsNone(early["adapter_dir"])
        self.assertIn("Nothing to fetch yet", early["note"])
        mid = self.stub.complete(job["job_id"])
        res = self.p.fetch(job, CREDS, dest)
        self.assertIsNone(res["adapter_dir"])
        self.assertIsNone(res["merged_dir"])
        self.assertEqual(res["target_modules"], ["q_proj", "k_proj", "v_proj", "o_proj"])
        self.assertIn("stays hosted at Fireworks", res["note"])
        self.assertIn("refused the download (403", res["note"])
        self.assertIn(f"accounts/<your account id>/models/{mid}", res["note"])
        self.assertNotIn(ACCOUNT, res["note"], "notes get stored; the full address is only under 'hosted'")
        self.assertIn("https://api.fireworks.ai/inference/v1", res["note"])
        h = res["hosted"]
        self.assertEqual(h["model"], f"accounts/{ACCOUNT}/models/{mid}")
        self.assertEqual(h["eval"]["adapter_model"], h["model"])
        self.assertEqual(h["eval"]["model"], "accounts/fireworks/models/qwen4-35b-a3b")
        self.assertEqual(h["eval"]["adapter_api_key_env"], "FIREWORKS_API_KEY")
        self.assertTrue(any("dedicated deployment" in s for s in h["deploy"]))
        saved = (dest / "fireworks_model.json").read_text()
        self.assertNotIn("owner@example.com", saved)
        self.assertNotIn(ACCOUNT, saved)
        self.assertNotIn(KEY, json.dumps(res))
        self.stub.download = "empty"
        self.assertIn("handed out no files", self.p.fetch(job, CREDS, dest)["note"])

    def test_fetch_downloads_a_peft_adapter_when_offered(self):
        d, plan, job = self.submitted()
        self.stub.complete(job["job_id"], targets=["model.layers.0.mlp.experts.0.down_proj"])
        self.stub.download = "peft"
        self.stub.requests.clear()
        dest = d / "cloud" / "results" / "x"
        res = self.p.fetch(job, CREDS, dest)
        self.assertEqual(res["adapter_dir"], str(dest / "adapter"))
        self.assertTrue((dest / "adapter" / "adapter_model.safetensors").is_file())
        self.assertEqual(res["target_modules"], ["q_proj", "k_proj", "v_proj", "o_proj"],
                         "the downloaded adapter_config.json wins over the listing")
        self.assertIn("attention layers only", res["note"])
        self.assertEqual(len([f for f in res["files"] if "/adapter/" in f]), 3)
        for r in self.stub.requests:
            if r["path"].startswith("/signed/"):
                self.assertNotIn("authorization", r["headers"])
        self.stub.download = "other"
        res = self.p.fetch(job, CREDS, d / "cloud" / "results" / "y")
        self.assertIsNone(res["adapter_dir"])
        self.assertIn("aren't a PEFT adapter folder", res["note"])
        self.stub.download = "unsafe"
        with self.assertRaises(fw.FireworksError):
            self.p.fetch(job, CREDS, d / "cloud" / "results" / "z")
        self.assertFalse((d / "cloud" / "results" / "evil.sh").exists())

    def test_expert_and_mlp_targets_are_flagged(self):
        self.assertTrue(fw._maybe_expert_or_mlp("model.layers.0.mlp.experts.3.down_proj"))
        self.assertTrue(fw._maybe_expert_or_mlp("down_proj"))
        self.assertTrue(fw._maybe_expert_or_mlp("w2"))
        self.assertFalse(fw._maybe_expert_or_mlp("mlp.shared_expert.down_proj"))
        self.assertFalse(fw._maybe_expert_or_mlp("q_proj"))
        self.assertFalse(fw._maybe_expert_or_mlp("self_attn.kv_b_proj"))

    # ------------------------------------------------------------------------------------- cancel / forget
    def test_cancel(self):
        d, plan, job = self.submitted()
        self.stub.jobs[job["job_id"]]["state"] = "JOB_STATE_RUNNING"
        res = self.p.cancel(job, CREDS)
        self.assertEqual((res["ok"], res["state"]), (True, "cancelled"))
        again = self.p.cancel(job, CREDS)
        self.assertFalse(again["ok"])
        self.assertIn("already finished", again["message"])

    def test_forget_deletes_the_dataset_and_copies_keeps_the_model_unless_asked(self):
        d, plan, job = self.submitted()
        did = job["remote"]["dataset_id"]
        busy = self.p.forget(job, CREDS)
        self.assertEqual(busy["deleted"], [])
        self.assertIn("cancel it first", busy["kept"][0])
        self.assertIn(did, self.stub.datasets)
        mid = self.stub.complete(job["job_id"])
        self.stub.datasets[did + "-eval"] = {"name": f"accounts/{ACCOUNT}/datasets/{did}-eval", "files": {}}
        self.stub.datasets["derived-1"] = {"name": f"accounts/{ACCOUNT}/datasets/derived-1", "files": {},
                                           "sourceJobName": f"accounts/{ACCOUNT}/supervisedFineTuningJobs/"
                                                            f"{job['job_id']}"}
        self.stub.datasets["unrelated"] = {"name": f"accounts/{ACCOUNT}/datasets/unrelated", "files": {}}
        res = self.p.forget(job, CREDS)
        self.assertIn(f"dataset {did}", res["deleted"])
        self.assertTrue(any(f"{did}-eval" in x for x in res["deleted"]))
        self.assertTrue(any("derived-1" in x for x in res["deleted"]))
        self.assertEqual(sorted(self.stub.datasets), ["unrelated"])
        self.assertIn(mid, self.stub.models)
        self.assertTrue(any(x.startswith(f"model {mid}") for x in res["kept"]))
        self.assertTrue(any("no training text" in x for x in res["kept"]))
        self.assertIn("retention", res["note"])
        res = self.p.forget(job, CREDS, delete_model=True, delete_job=True)
        self.assertIn(f"dataset {did} (already gone)", res["deleted"])
        self.assertIn(f"model {mid}", res["deleted"])
        self.assertIn(f"job {job['job_id']}", res["deleted"])
        self.assertEqual(self.stub.models, {})
        self.assertEqual(self.stub.jobs, {})
        self.assertNotIn(ACCOUNT, json.dumps(res))

    # ---------------------------------------------------------------------------------------- credentials
    def test_the_key_appears_only_in_authorization_headers(self):
        logs = io.StringIO()
        handler = logging.StreamHandler(logs)
        logging.getLogger().addHandler(handler)
        logging.getLogger().setLevel(logging.DEBUG)
        out, err = io.StringIO(), io.StringIO()
        try:
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
                recipe, d = self.recipe()
                with mock.patch.object(fw.FireworksProvider, "_lookup_creds", return_value=dict(CREDS)):
                    plan = self.p.plan(recipe, d, {})
                results = [plan, self.p.check(CREDS), self.p.models(CREDS)]
                job = self.p.submit(d, plan, CREDS, {"consent": dict(CONSENT)})
                self.stub.trainer_logs = f"oops the trainer printed {KEY} and account {ACCOUNT}"
                results += [job, self.p.status(job, CREDS), self.p.logs(job, CREDS)]
                self.stub.complete(job["job_id"])
                results += [self.p.fetch(job, CREDS, d / "cloud" / "results" / "r"), self.p.cancel(job, CREDS),
                            self.p.forget(job, CREDS)]
                self.stub.reject_jobs = True
                try:
                    self.p.submit(d, plan, CREDS, {"consent": dict(CONSENT)})
                except fw.FireworksError as e:
                    results.append({"error": str(e), "uploaded": e.uploaded, "cleanup": e.cleanup})
                try:
                    fw.FireworksProvider(base_url="http://127.0.0.1:9/v1", client=self.client).check(CREDS)
                except Exception as e:  # check() reports instead of raising, but be sure
                    results.append(str(e))
                results.append(fw.FireworksProvider(base_url="http://127.0.0.1:9/v1",
                                                    client=self.client).check(CREDS))
        finally:
            logging.getLogger().removeHandler(handler)
        everything = json.dumps(results, default=str) + out.getvalue() + err.getvalue() + logs.getvalue()
        self.assertNotIn(KEY, everything)
        self.assertNotIn("oops the trainer printed fw-", everything)
        for r in self.stub.requests:
            self.assertNotIn(KEY, r["url"])
            self.assertNotIn(KEY.encode(), r["body"])
            for name, value in r["headers"].items():
                if KEY in value:
                    self.assertEqual((name, value), ("authorization", f"Bearer {KEY}"))
                    self.assertTrue(r["path"].startswith("/v1/"))
        job_text = json.dumps(job)
        self.assertNotIn(ACCOUNT, job_text)

    # ------------------------------------------------------------------------------------ through the core
    @unittest.skipIf(ct is None, "cloud_train isn't in this copy")
    def test_through_cloud_train_plan_submit_status_fetch_forget(self):
        recipe, d = self.recipe(private=True)
        opts = {"base_model_id": "accounts/fireworks/models/qwen4-35b-a3b"}
        env = {"PERISCOPE_DATA": str(self.root / "periscope-data"), **CREDS}
        with mock.patch.dict(os.environ, env):
            plan = ct.plan_job(d, "fireworks", opts, instance=self.p)
            self.assertTrue(plan["supported"], plan["why"])
            c = plan["consent"]
            self.assertTrue(c["private_data"], "book text is detected because the entry names data/train.jsonl")
            self.assertEqual([u["path"] for u in c["uploads"]], ["data/train.jsonl"])
            self.assertEqual(c["uploads"][0]["sha256"], plan["uploads"][0]["sha256"])
            with self.assertRaises(ct.ConsentError):
                ct.submit_job(d, "fireworks", opts, ct.consent_for(plan, uploads_ok=True), instance=self.p)
            self.assertEqual(self.stub.requests, [])
            yes = ct.consent_for(plan, uploads_ok=True, private_data_ok=True)
            # The documented call: the consent is submit_job's argument, not part of the options.
            rec = ct.submit_job(d, "fireworks", opts, yes, instance=self.p)
            self.assertEqual(rec["provider"], "fireworks")
            self.assertNotIn("consent", rec["options"], "the consent object isn't copied into the job's options")
            did = rec["remote"]["dataset_id"]
            self.assertIn(did, self.stub.datasets)
            ledger = ct.read_ledger(d)["uploads"]
            self.assertEqual(len(ledger), 1)
            self.assertEqual((ledger[0]["status"], ledger[0]["job_id"]), ("submitted", rec["job_id"]))
            self.assertEqual(ledger[0]["files"][0]["sha256"], plan["uploads"][0]["sha256"])
            self.assertTrue(any(did in t for t in ledger[0]["to"]), "the ledger names the real remote dataset")
            self.assertEqual(ct.job_status(rec, instance=self.p)["state"], "queued")
            self.stub.complete(rec["job_id"])
            got = ct.fetch_job(rec, instance=self.p)
            self.assertIsNone(got["adapter_dir"])
            self.assertIn("stays hosted at Fireworks", got["note"])
            gone = ct.forget_job(rec, instance=self.p)
            self.assertIn(f"dataset {did}", gone["deleted"])
            self.assertNotIn(did, self.stub.datasets)
        stored = "".join(f.read_text(encoding="utf-8", errors="replace")
                         for f in list((d / "cloud").rglob("*.json")) + [d / "recipe.json"])
        self.assertNotIn(KEY, stored)
        self.assertTrue((self.root / "periscope-data").is_dir(), "the core's index went to the temp data dir")

    @unittest.skipIf(ct is None, "cloud_train isn't in this copy")
    def test_a_named_base_that_isnt_the_sparks_model_is_said_in_the_consent(self):
        rec = {"format": "lora-recipe/1", "slug": "godot-qwen4", "model": "qwen4", "base_hf": "Qwen/Qwen4-35B-A3B"}
        recipe, d = self.recipe(recipe=rec)
        opts = {"models": [], "base_model_id": "accounts/fireworks/models/qwen4-235b-a22b"}
        with mock.patch.dict(os.environ, {"PERISCOPE_DATA": str(self.root / "pd"), **CREDS}):
            plan = ct.plan_job(d, "fireworks", opts, instance=self.p)
            self.assertTrue(plan["supported"], plan["why"])
            self.assertIn("The adapter will be trained on accounts/fireworks/models/qwen4-235b-a22b and won't fit "
                          "Qwen/Qwen4-35B-A3B, the recipe's base (Qwen4 35B-A3B, the model your Spark serves)",
                          plan["consent"]["text"])
            same = ct.plan_job(d, "fireworks", {"models": [], "base_model_id": "accounts/fireworks/models/"
                                                "qwen4-35b-a3b"}, instance=self.p)
            self.assertEqual(same["consent"]["warnings"], [])
            self.assertNotIn("won't fit", same["consent"]["text"])

    @unittest.skipIf(ct is None, "cloud_train isn't in this copy")
    def test_fireworks_gets_only_the_training_chats(self):
        """data/manifest.json (pack names, book titles, "nothing was uploaded anywhere") and data/heldout.json never
        reach Fireworks; the consent and the ledger name what stays."""
        recipe, d = self.recipe(private=True)
        book, pack, local_only = "The Secret Title Of A Book I Own", "My shelf", "nothing was uploaded anywhere"
        (d / "data" / "manifest.json").write_text(json.dumps(
            {"format": "training-export/1", "private": True, "local_only": local_only,
             "packs": [{"key": "b", "name": pack, "personal_copy": True, "books": [book]}]}), encoding="utf-8")
        (d / "data" / "heldout.json").write_text(json.dumps({"probes": ["HELDOUT-QUESTION-42"]}), encoding="utf-8")
        opts = {"base_model_id": "accounts/fireworks/models/qwen4-35b-a3b"}
        with mock.patch.dict(os.environ, {"PERISCOPE_DATA": str(self.root / "pd"), **CREDS}):
            plan = ct.plan_job(d, "fireworks", opts, instance=self.p)
            self.assertEqual([u["path"] for u in plan["consent"]["uploads"]], ["data/train.jsonl"])
            kept = ["data/heldout.json", "data/manifest.json", "data/prefs.jsonl"]
            self.assertEqual(plan["consent"]["kept_home"], kept)
            self.assertIn("Kept on this machine, not sent: " + ", ".join(kept) + ".", plan["consent"]["text"])
            rec = ct.submit_job(d, "fireworks", opts, ct.consent_for(plan, True, True), instance=self.p)
            self.assertEqual(ct.read_ledger(d)["uploads"][-1]["kept_home"], kept)
        files = self.stub.datasets[rec["remote"]["dataset_id"]]["files"]
        self.assertEqual(list(files), ["train.jsonl"])
        sent = b"".join(v if isinstance(v, bytes) else str(v).encode() for v in files.values())
        for secret in (book, pack, local_only, "HELDOUT-QUESTION-42"):
            self.assertNotIn(secret.encode(), sent)

    # ------------------------------------------------------------------------------------ review fixes
    def keep_uploading_after_validate(self):
        """Make the stub leave datasets in UPLOADING after validateUpload (so submit waits). Undo with
        `del self.stub.handle`."""
        orig = self.stub.handle

        def slow(method, path, query, headers, body, form):
            status, payload = orig(method, path, query, headers, body, form)
            if path.endswith(":validateUpload"):
                for ds in self.stub.datasets.values():
                    ds["state"] = "UPLOADING"
            return status, payload
        self.stub.handle = slow

    @unittest.skipIf(ct is None, "cloud_train isn't in this copy")
    def test_core_submit_job_with_the_consent_argument_only(self):
        recipe, d = self.recipe()
        opts = {"base_model_id": "accounts/fireworks/models/qwen4-35b-a3b"}
        with mock.patch.dict(os.environ, {"PERISCOPE_DATA": str(self.root / "pd"), **CREDS}):
            plan = ct.plan_job(d, "fireworks", opts, instance=self.p)
            self.assertFalse(plan["consent"]["private_data"])
            with self.assertRaises(ct.ConsentError):        # the core's own lock still comes first
                ct.submit_job(d, "fireworks", opts, ct.consent_for(plan, uploads_ok=False), instance=self.p)
            self.assertEqual(self.stub.requests, [])
            rec = ct.submit_job(d, "fireworks", opts, ct.consent_for(plan, uploads_ok=True), instance=self.p)
        self.assertTrue(rec["job_id"])
        self.assertNotIn("consent", rec["options"])
        self.assertEqual(ct.read_ledger(d)["uploads"][0]["status"], "submitted")
        self.assertIn(rec["remote"]["dataset_id"], self.stub.datasets)

    def test_a_plan_job_consent_block_is_accepted_only_as_plan_job_made_it(self):
        recipe, d = self.recipe()
        plan = self.plan(d, recipe)
        up = plan["uploads"][0]
        core = {"provider": "fireworks", "provider_title": "Fireworks AI", "text": "This uploads 2 chats ...",
                "uploads": [{"path": "data/train.jsonl", "sha256": up["sha256"]}], "private_data": False,
                "uploads_ok": False, "private_data_ok": False}
        for bad in (dict(core, provider="together"), dict(core, text=""), dict(core, uploads=[]),
                    dict(core, uploads=[{"path": "data/train.jsonl", "sha256": "0" * 64}])):
            with self.assertRaises(fw.ConsentError):
                self.p.submit(d, dict(plan, consent=bad), CREDS, {})
        # An explicit consent that says no wins over the block.
        with self.assertRaises(fw.ConsentError):
            self.p.submit(d, dict(plan, consent=core), CREDS, {"consent": {"provider": "fireworks",
                                                                           "uploads_ok": False}})
        self.assertEqual(self.stub.requests, [])
        job = self.p.submit(d, dict(plan, consent=core), CREDS, {})
        self.assertTrue(job["job_id"])
        # Book text: the block must show the core asked for the second yes. (A later clock: the same data at the
        # same second would get the same dataset name, which Fireworks refuses as a duplicate.)
        self.p = self.provider(clock=lambda: FIXED + timedelta(seconds=7))
        self.root = Path(tempfile.mkdtemp(dir=self.tmp.name))
        recipe, d = self.recipe(private=True)
        plan = self.plan(d, recipe)
        core["uploads"] = [{"path": "data/train.jsonl", "sha256": plan["uploads"][0]["sha256"]}]
        self.stub.requests.clear()
        with self.assertRaises(fw.ConsentError) as cm:
            self.p.submit(d, dict(plan, consent=core), CREDS, {})
        self.assertIn("second yes", str(cm.exception))
        self.assertEqual(self.stub.requests, [])
        job = self.p.submit(d, dict(plan, consent=dict(core, private_data=True)), CREDS, {})
        self.assertTrue(job["private_data"])

    def test_glm_recipes_need_flash_even_with_a_local_bf16_base(self):
        rec = {"format": "lora-recipe/1", "slug": "glm-godot", "model": "glm", "route": "cloud",
               "base": {"hf": "/data/models/glm-5.3-bf16"}, "hyperparameters": {"r": 16}}
        recipe, d = self.recipe(recipe=rec)
        models = [{"id": m["name"], "context": m.get("trainingContextLength"), "supports_lora": True}
                  for m in PUBLIC_MODELS if m.get("tunable") and m["kind"] == "HF_BASE_MODEL"]
        plan = self.p.plan(recipe, d, {"models": models})
        self.assertFalse(plan["supported"])
        self.assertIsNone(plan["base_model_id"])
        self.assertIn("GLM-5.3-Flash", plan["why"])
        self.assertIn("glm-5p3", plan["why"])
        plan = self.p.plan(recipe, d, {"models": models, "base_model_id": "accounts/fireworks/models/glm-5p3"})
        self.assertTrue(plan["supported"], plan["why"])
        self.assertTrue(any("isn't GLM-5.3-Flash" in n for n in plan["notes"]))
        flash = models + [{"id": "accounts/fireworks/models/glm-5p3-flash"}]
        plan = self.p.plan(recipe, d, {"models": flash})
        self.assertEqual(plan["base_model_id"], "accounts/fireworks/models/glm-5p3-flash")
        self.assertFalse(any("isn't GLM-5.3-Flash" in n for n in plan["notes"]))

    def test_qwen4_recipes_pick_only_qwen4_35b_a3b(self):
        self.assertTrue(fw._is_qwen4_spark_model("accounts/fireworks/models/qwen4-35b-a3b"))
        self.assertTrue(fw._is_qwen4_spark_model("accounts/fireworks/models/qwen4-35b-a3b-instruct"))
        for other in ("qwen4-235b-a22b", "qwen4-vl-35b-a3b", "qwen4-235b-a3b", "qwen4-14b", "qwen4p5-35b-a3b",
                      "qwen3-35b-a3b"):
            self.assertFalse(fw._is_qwen4_spark_model(f"accounts/fireworks/models/{other}"), other)
        recipe, d = self.recipe()
        for listed in (["accounts/fireworks/models/qwen4-235b-a22b"], ["accounts/fireworks/models/qwen4-vl-35b-a3b"]):
            plan = self.p.plan(recipe, d, {"models": [{"id": x, "supports_lora": True} for x in listed]})
            self.assertFalse(plan["supported"], listed)
            self.assertIn("not Qwen4 35B-A3B", plan["why"])
            self.assertIn(listed[0], plan["why"])
            self.assertIsNone(plan["base_model_id"])
        plan = self.p.plan(recipe, d, {"models": [], "base_model_id": "accounts/fireworks/models/qwen4-235b-a22b"})
        self.assertTrue(plan["supported"], plan["why"])
        self.assertTrue(any("isn't Qwen4 35B-A3B" in n for n in plan["notes"]))
        plan = self.p.plan(recipe, d, {"models": [{"id": "accounts/fireworks/models/qwen4-35b-a3b"}]})
        self.assertFalse(any("isn't Qwen4 35B-A3B" in n for n in plan["notes"]))

    def test_plan_reads_the_real_recipe_settings(self):
        from periscope.packs import lora_recipe as lr
        rows = [{"messages": [{"role": "user", "content": "q1"}, {"role": "assistant", "content": "a1"},
                              {"role": "user", "content": "q2"}, {"role": "assistant", "content": "a2"}],
                 "source": {"pack": "p"}, "weight": 1},
                {"messages": [{"role": "user", "content": "x" * 6000}, {"role": "assistant", "content": "y"}]}]
        rec = {"format": "lora-recipe/1", "slug": "godot-qwen4", "model": "qwen4", "private": True,
               "personal_copies": [], "hyperparameters": dict(lr.HYPER)}
        recipe, d = self.recipe(recipe=rec, rows=rows)
        models = [{"id": "accounts/fireworks/models/qwen4-35b-a3b", "context": 65536, "supports_lora": True}]
        plan = self.p.plan(recipe, d, {"models": models})
        self.assertTrue(plan["supported"], plan["why"])
        s = plan["settings"]
        self.assertEqual((s["lora_rank"], s["epochs"], s["learning_rate"], s["max_context_length"], s["train_on"]),
                         (lr.HYPER["r"], lr.HYPER["epochs"], lr.HYPER["lr"], lr.HYPER["max_seq"], "last"))
        self.assertTrue(any("max_seq" in n and "maxContextLength" in n for n in plan["notes"]))
        self.assertTrue(any("over the 1024-token context" in n for n in plan["notes"]), plan["notes"])
        self.assertTrue(any("train_on 'last'" in n and "1 earlier assistant turn" in n for n in plan["notes"]))
        self.assertTrue(any("Not sent to Fireworks" in n and "grad_accum" in n for n in plan["notes"]))
        staged = [json.loads(x) for x in Path(plan["uploads"][0]["sent_copy"]).read_text().splitlines()]
        self.assertEqual(staged[0]["messages"][1], {"role": "assistant", "content": "a1", "weight": 0})
        self.assertEqual(staged[0]["messages"][3], {"role": "assistant", "content": "a2"})
        # Bad values block the plan with a reason; nothing is truncated.
        for epochs in (0.5, "1.5", 0, -1, "two", True):
            p = self.p.plan(recipe, d, {"models": models, "epochs": epochs})
            self.assertFalse(p["supported"], epochs)
            self.assertIn("epochs", p["why"])
        self.assertEqual(self.p.plan(recipe, d, {"models": models, "epochs": "3"})["settings"]["epochs"], 3)
        for bad in ({"learning_rate": "fast"}, {"learning_rate": 0}, {"max_context_length": 1.5},
                    {"train_on": "everything"}):
            self.assertFalse(self.p.plan(recipe, d, {"models": models, **bad})["supported"], bad)
        # The submitted file is converted the same way (train_on included), so the sha256 check passes.
        job = self.p.submit(d, plan, CREDS, {"consent": dict(CONSENT)})
        sent = self.stub.datasets[job["remote"]["dataset_id"]]["files"]["train.jsonl"]
        self.assertEqual(fw._sha256(sent), plan["uploads"][0]["sent_sha256"])
        self.assertIn(b'"content":"a1","weight":0', sent)
        body = json.loads(self.stub.requests[-1]["body"])
        self.assertEqual(body["maxContextLength"], 1024)
        self.assertEqual(job["remote"]["train_on"], "last")

    def test_train_on_and_alpaca_rows(self):
        raw = "\n".join(json.dumps(r) for r in [
            {"messages": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a", "weight": 1},
                          {"role": "user", "content": "q2"}, {"role": "assistant", "content": "b", "weight": 0}]},
            {"instruction": "Explain signals.", "input": "In Godot 4.", "output": "They decouple nodes.",
             "system": "Be brief.", "history": [["Hi", "Hello."]], "source": {"pack": "godot"}, "weight": 2},
            {"instruction": "Only this", "input": "", "output": "ok"},
            {"instruction": "bad history", "output": "x", "history": "nope"},
        ]).encode()
        keep = fw.prepare_chat_bytes(raw)
        rows = [json.loads(x)["messages"] for x in keep["data"].decode().splitlines()]
        self.assertEqual(keep["rows"], 3)
        self.assertEqual(rows[0][1]["weight"], 1)
        self.assertEqual(rows[0][3]["weight"], 0, "without train_on the row's own weights stay")
        self.assertEqual(rows[1], [{"role": "system", "content": "Be brief."}, {"role": "user", "content": "Hi"},
                                   {"role": "assistant", "content": "Hello."},
                                   {"role": "user", "content": "Explain signals.\nIn Godot 4."},
                                   {"role": "assistant", "content": "They decouple nodes."}])
        self.assertEqual(rows[2], [{"role": "user", "content": "Only this"}, {"role": "assistant", "content": "ok"}])
        self.assertIn("history", keep["dropped"][0]["reason"])
        last = fw.prepare_chat_bytes(raw, train_on="last")
        rows = [json.loads(x)["messages"] for x in last["data"].decode().splitlines()]
        self.assertEqual(rows[0][1], {"role": "assistant", "content": "a", "weight": 0})
        self.assertEqual(rows[0][3], {"role": "assistant", "content": "b"}, "the final answer is always learned")
        self.assertEqual(rows[1][2], {"role": "assistant", "content": "Hello.", "weight": 0})
        self.assertEqual(last["masked_turns"], 2)
        self.assertEqual(fw.prepare_chat_bytes(raw, train_on="all")["data"], keep["data"])
        with self.assertRaises(ValueError):
            fw.prepare_chat_bytes(raw, train_on="sometimes")

    def test_book_text_comes_from_the_manifest_not_the_recipe_marker(self):
        rec = {"format": "lora-recipe/1", "slug": "godot-qwen4", "model": "qwen4", "private": True,
               "personal_copies": [], "hyperparameters": {"r": 16}}
        recipe, d = self.recipe(recipe=rec, private=False)
        plan = self.plan(d, recipe)
        self.assertFalse(plan["private_data"])
        self.assertNotIn("books", plan["uploads"][0]["what"])
        job = self.p.submit(d, plan, CREDS, {"consent": dict(CONSENT)})
        self.assertFalse(job["private_data"])
        # personal_copies in recipe.json, personal_copy_packs in the manifest, or no readable manifest: book text.
        for case in ("personal_copies", "personal_copy_packs", "missing", "garbled"):
            self.root = Path(tempfile.mkdtemp(dir=self.tmp.name))
            r = dict(rec, personal_copies=["My Book"] if case == "personal_copies" else [])
            recipe, d = self.recipe(recipe=r)
            m = d / "data" / "manifest.json"
            if case == "personal_copy_packs":
                m.write_text(json.dumps({"private": False, "personal_copy_packs": ["book-pack"]}))
            elif case == "missing":
                m.unlink()
            elif case == "garbled":
                m.write_text("{not json")
            plan = self.plan(d, recipe)
            self.assertTrue(plan["private_data"], case)
            self.assertIn("books you own", plan["uploads"][0]["what"], case)
            if case in ("missing", "garbled"):
                self.assertTrue(any("safe choice" in n for n in plan["notes"]), case)
            with self.assertRaises(fw.ConsentError):
                self.p.submit(d, dict(plan, private_data=False), CREDS, {"consent": dict(CONSENT)})

    def test_ctrl_c_during_submit_deletes_the_dataset_and_is_passed_on(self):
        self.keep_uploading_after_validate()

        def interrupt(_seconds):
            raise KeyboardInterrupt
        try:
            self.p = self.provider(sleep=interrupt)
            recipe, d = self.recipe()
            plan = self.plan(d, recipe)
            with self.assertRaises(KeyboardInterrupt) as cm:
                self.p.submit(d, plan, CREDS, {"consent": dict(CONSENT)})
        finally:
            del self.stub.handle
        did = plan["settings"]["dataset_id"]
        self.assertEqual(self.stub.datasets, {}, "the uploaded dataset was deleted again")
        self.assertTrue(any(r["method"] == "DELETE" and r["path"].endswith(f"/datasets/{did}")
                            for r in self.stub.requests))
        self.assertIn("deleted again", " ".join(getattr(cm.exception, "__notes__", [])))
        self.assertFalse(any(r["path"].endswith("/supervisedFineTuningJobs") for r in self.stub.requests))

    @unittest.skipIf(ct is None, "cloud_train isn't in this copy")
    def test_ctrl_c_through_the_core_leaves_a_ledger_naming_the_real_dataset(self):
        self.keep_uploading_after_validate()

        def interrupt(_seconds):
            raise KeyboardInterrupt
        opts = {"base_model_id": "accounts/fireworks/models/qwen4-35b-a3b"}
        try:
            self.p = self.provider(sleep=interrupt)
            recipe, d = self.recipe()
            with mock.patch.dict(os.environ, {"PERISCOPE_DATA": str(self.root / "pd"), **CREDS}):
                plan = ct.plan_job(d, "fireworks", opts, instance=self.p)
                with self.assertRaises(KeyboardInterrupt):
                    ct.submit_job(d, "fireworks", opts, ct.consent_for(plan, uploads_ok=True), instance=self.p)
                ledger = ct.read_ledger(d)["uploads"]
        finally:
            del self.stub.handle
        deleted = [r["path"].rsplit("/", 1)[-1] for r in self.stub.requests if r["method"] == "DELETE"]
        self.assertEqual(len(deleted), 1)
        self.assertEqual(self.stub.datasets, {})
        self.assertTrue(any(deleted[0] in t for t in ledger[0]["to"]), (deleted, ledger[0]["to"]))

    def test_dataset_create_conflict_uploads_nothing(self):
        d, plan, job = self.submitted()
        self.stub.requests.clear()
        with self.assertRaises(fw.FireworksError) as cm:
            self.p.submit(d, plan, CREDS, {"consent": dict(CONSENT)})
        self.assertIn("already has a dataset", str(cm.exception))
        self.assertEqual([r["method"] for r in self.stub.requests], ["POST"])
        self.assertIn(job["remote"]["dataset_id"], self.stub.datasets, "the earlier upload isn't touched")

    def test_wait_settings_are_checked_and_the_wait_is_bounded(self):
        for bad in ({"poll_every": 0}, {"poll_every": -1}, {"dataset_ready_wait": -5}, {"timeout": 0},
                    {"max_pages": 0}, {"min_rank": 64}, {"output_model_form": "url"}):
            with self.assertRaises(ValueError, msg=bad):
                fw.FireworksProvider(**bad)
        self.keep_uploading_after_validate()
        try:
            self.p = self.provider(poll_every=3, dataset_ready_wait=10)
            self.stub.require_ready = False
            recipe, d = self.recipe()
            job = self.p.submit(d, self.plan(d, recipe), CREDS, {"consent": dict(CONSENT)})
        finally:
            del self.stub.handle
        self.assertEqual(self.sleeps, [3, 3, 3, 3], "ceil(10 / 3) polls, then it stops waiting")
        self.assertEqual(job["remote"]["dataset_state"], "UPLOADING")

    def test_cancelling_and_deleting_states(self):
        d, plan, job = self.submitted()
        j = self.stub.jobs[job["job_id"]]
        j["state"] = "JOB_STATE_CANCELLING"
        st = self.p.status(job, CREDS)
        self.assertEqual(st["state"], "running")
        self.assertIn("cancelling", st["message"])
        busy = self.p.forget(job, CREDS)
        self.assertEqual(busy["deleted"], [], "the data stays while the job is still stopping")
        self.assertIn(job["remote"]["dataset_id"], self.stub.datasets)
        self.stub.complete(job["job_id"])
        j["state"] = "JOB_STATE_DELETING"
        st = self.p.status(dict(job, state="succeeded"), CREDS)
        self.assertEqual(st["state"], "succeeded")
        self.assertIn("being deleted", st["message"])
        self.assertEqual(self.p.status(dict(job, state="running"), CREDS)["state"], "cancelled")
        got = self.p.fetch(dict(job, state="succeeded"), CREDS, d / "cloud" / "results" / "del")
        self.assertIn("stays hosted at Fireworks", got["note"])
        j["state"] = "JOB_STATE_FAILED"
        self.assertTrue(self.p.fetch(job, CREDS, d / "x")["note"].startswith("Nothing to fetch: "))

    def test_forget_follows_documented_lineage_fields(self):
        d, plan, job = self.submitted()
        did = job["remote"]["dataset_id"]
        self.stub.complete(job["job_id"])
        acct = f"accounts/{ACCOUNT}/datasets/"
        extra = {
            "eval-carveout-8f2a": {"splitted": {"sourceDatasetId": did}},
            "chat-transformed-77c1": {"transformed": {"sourceDatasetId": acct + did, "originalFormat": "CHAT"}},
            "copy-of-a-copy": {"transformed": {"sourceDatasetId": acct + "eval-carveout-8f2a"}},
            "auto-eval-x1": {},
            "someone-elses-split": {"splitted": {"sourceDatasetId": "unrelated"}},
            "unrelated": {},
        }
        for name, link in extra.items():
            self.stub.datasets[name] = {"name": acct + name, "state": "READY", "files": {}, **link}
        self.stub.jobs[job["job_id"]]["evaluationDataset"] = acct + "auto-eval-x1"
        res = self.p.forget(job, CREDS)
        self.assertEqual(sorted(self.stub.datasets), ["someone-elses-split", "unrelated"])
        text = " ".join(res["deleted"])
        for name in ("eval-carveout-8f2a", "chat-transformed-77c1", "copy-of-a-copy", "auto-eval-x1"):
            self.assertIn(name, text)
        self.assertIn("split from your upload", text)
        self.assertIn("evaluation split", text)
        self.assertNotIn(ACCOUNT, json.dumps(res))

    def test_redirects_are_errors_not_files(self):
        d, plan, job = self.submitted()
        self.stub.complete(job["job_id"])
        self.stub.download = "peft"
        self.stub.signed_override = {"adapter_model.safetensors": (307, b"<html>moved</html>")}
        with self.assertRaises(fw.FireworksError) as cm:
            self.p.fetch(job, CREDS, d / "cloud" / "results" / "r1")
        self.assertIn("redirect", str(cm.exception))
        self.assertNotIn("sig=", str(cm.exception), "the signed URL isn't repeated")
        # A cut-off or fake safetensors file isn't called an adapter.
        for body, why in ((safetensors_blob()[:-3], "cut-off"), (b"<html>not weights</html>", "not a safetensors"),
                          (b"", "shorter")):
            self.stub.signed_override = {"adapter_model.safetensors": (200, body)}
            res = self.p.fetch(job, CREDS, d / "cloud" / "results" / f"r-{len(body)}")
            self.assertIsNone(res["adapter_dir"], why)
            self.assertIn(why, res["note"])
            self.assertIn("stays hosted at Fireworks", res["note"])
        self.stub.signed_override = {}
        self.assertIsNotNone(self.p.fetch(job, CREDS, d / "cloud" / "results" / "ok")["adapter_dir"])
        # A redirect from the API itself, or from the signed upload URL, is an error too.
        self.stub.signed_override = {"/train.jsonl": (302, b"")}
        self.p = self.provider(clock=lambda: FIXED + timedelta(seconds=7))
        self.root = Path(tempfile.mkdtemp(dir=self.tmp.name))
        recipe, d = self.recipe()
        plan = self.plan(d, recipe)
        with self.assertRaises(fw.FireworksError) as cm:
            self.p.submit(d, plan, CREDS, {"consent": dict(CONSENT)})
        self.assertIn("redirect", str(cm.exception))
        self.assertNotIn(plan["settings"]["dataset_id"], self.stub.datasets, "deleted again")
        self.stub.signed_override = {}
        with mock.patch.object(self.stub, "handle", lambda *a: (308, {"error": "moved"})):
            with self.assertRaises(fw.FireworksError) as cm:
                self.p._api("GET", "/accounts/x", CREDS)
        self.assertIn("redirect", str(cm.exception))
        self.assertNotIn(KEY, str(cm.exception))

    def test_safetensors_and_bin_checks(self):
        f = self.root / "w.safetensors"
        f.write_bytes(safetensors_blob())
        self.assertIsNone(fw._safetensors_problem(f))
        f.write_bytes(safetensors_blob() + b"\x00")
        self.assertIn("doesn't match", fw._safetensors_problem(f))
        b = self.root / "w.bin"
        b.write_bytes(b"PK\x03\x04rest")
        self.assertIsNone(fw._torch_bin_problem(b))
        b.write_bytes(b"<html>")
        self.assertIn("torch.save", fw._torch_bin_problem(b))
        for unsafe in (".", "", "../x", "/etc/passwd", "a/../../x", "~/.ssh/id", "a\\b"):
            self.assertIsNone(fw._safe_relpath(unsafe), unsafe)
        self.assertEqual(str(fw._safe_relpath("sub/adapter_config.json")), "sub/adapter_config.json")

    # ------------------------------------------------------------------------------------------- module
    def test_module_shape(self):
        P = fw.PROVIDER
        self.assertIs(P, fw.FireworksProvider)
        self.assertEqual(P.name, "fireworks")
        self.assertEqual(P.title, "Fireworks AI")
        self.assertEqual(P.key_env, ("FIREWORKS_API_KEY", "FIREWORKS_ACCOUNT_ID"))
        self.assertTrue(all(u.startswith("https://") for u in P.docs))
        self.assertIn("not yet run against the real service", fw.LABEL)
        self.assertIn("not yet run against the real service", fw.__doc__)
        p = fw.FireworksProvider()
        self.assertEqual(p.base_url, "https://api.fireworks.ai/v1")
        self.assertEqual(fw.FireworksProvider(paths={"account": "/v2/acct/{account}"}).paths["account"],
                         "/v2/acct/{account}")
        with self.assertRaises(ValueError):
            fw.FireworksProvider(upload_mode="carrier-pigeon")


if __name__ == "__main__":
    unittest.main()
