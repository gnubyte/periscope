"""Tests for the Hugging Face Jobs provider (cloud_providers/hf_jobs.py) and the script that runs inside the job
(cloud_providers/hf_job_entry.py).

Hugging Face can't be reached from here, so a disk-backed stand-in for huggingface_hub.HfApi (FakeHub) plays the
Hub: repos are folders, jobs are records, every call is logged with its arguments. The provider and the entry script
both talk to the same FakeHub, so one test runs the whole path: plan -> submit (private repos, upload, job start) ->
the entry script inside the "job" (download, train with a stand-in train_lora.py, private adapter upload, done
marker) -> status -> fetch (a PEFT folder lands on disk) -> forget. The token must never show up anywhere except
the HfApi constructor and run_job's `secrets`.

Also covered (from a code review of this provider): resubmitting a recipe gives each job its own repos and fetch
never returns another job's adapter; forget deletes only repos its submit created; a flaky Hub (429/5xx) never makes
an existing repo count as free; train_lora.py gets the recipe's own command (--dequantize-fp8, --val); the
requirements path stays inside the recipe; any staging failure removes the new repos; the uploads ledger has a
sha256 for every file; gated base models are caught before anything is created; and the job script ends every
failure with a FAILED line, a documented exit code, the log saved and its work folder removed.

The last class drives the REAL huggingface_hub client against a local FastAPI stub of the Hub (skipped when
huggingface_hub, fastapi or uvicorn is missing).

Run: cd engine && python -W ignore -m unittest tests/cloud_hf_jobs_test.py -v
"""
from __future__ import annotations

import contextlib
import fnmatch
import importlib.util
import io
import json
import math
import os
import shlex
import shutil
import struct
import sys
import tempfile
import textwrap
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from periscope.packs import cloud_providers  # noqa: E402
from periscope.packs.cloud_providers import hf_job_entry as entry  # noqa: E402
from periscope.packs.cloud_providers import hf_jobs  # noqa: E402
from periscope.packs.cloud_providers.hf_jobs import HFJobsError, HFJobsProvider  # noqa: E402

HAVE_HUB = importlib.util.find_spec("huggingface_hub") is not None
HAVE_SERVER = all(importlib.util.find_spec(m) is not None for m in ("fastapi", "uvicorn"))
if HAVE_SERVER:   # module level: FastAPI resolves the stub's (string) annotations against these globals
    from fastapi import Request, Response  # noqa: E402

TOKEN = "hf_TESTtokenABCDEFGHIJKLMNOPqrstuvwx"   # shaped like a real token, so the generic scrubber is tested too
BOOK_LINE = "It was the best of times, it was the worst of times"   # stands in for private training text


# ---- a stand-in Hub ---------------------------------------------------------------------------------------------

def hw(name, model, qty, vram, usd_min, storage="1000 GB", availability="available"):
    """One flavor in the raw JSON shape of GET /api/jobs/hardware (huggingface_hub JobHardwareInfo kwargs)."""
    acc = None if model is None else {"type": "gpu", "model": model, "quantity": str(qty), "vram": f"{vram} GB",
                                      "manufacturer": "Nvidia"}
    return {"name": name, "prettyName": name, "cpu": "8 vCPU", "ram": "64 GB", "ephemeralStorage": storage,
            "accelerator": acc, "unitCostMicroUSD": int(usd_min * 1e6), "unitCostUSD": usd_min,
            "unitLabel": "minute", "availability": availability}


HARDWARE = [
    hw("cpu-basic", None, 0, 0, 0.000167),
    hw("a10g-large", "A10G", 1, 24, 0.025),
    hw("a100-large", "A100", 1, 80, 0.0417),
    hw("l4x4", "L4", 4, 96, 0.0633, "3200 GB"),
    hw("rtx-pro-6000", "RTX PRO 6000", 1, 96, 0.0458, "475 GB"),
    hw("rtx-pro-6000x2", "RTX PRO 6000", 2, 192, 0.0917, "950 GB"),
    hw("h200", "H200", 1, 141, 0.0833, "3000 GB"),
    hw("h200x2", "H200", 2, 282, 0.1667, "6000 GB"),
    hw("a100x8", "A100", 8, 640, 0.3333, "8000 GB"),
    hw("h200x8", "H200", 8, 1128, 0.6667, "24000 GB"),
]


class _HTTPError(Exception):
    """Shaped like huggingface_hub's HfHubHTTPError: the status is on .response.status_code."""
    status = 500

    def __init__(self, message="", status=None):
        super().__init__(message)
        self.response = SimpleNamespace(status_code=status or self.status)


class RepositoryNotFoundError(_HTTPError):
    """Same class name as huggingface_hub's (the provider recognises it by name or by the 404)."""
    status = 404


class GatedRepoError(RepositoryNotFoundError):
    """As in huggingface_hub: a subclass of RepositoryNotFoundError, but the repo exists."""
    status = 403


class ConflictError(_HTTPError):
    status = 409


NotFound = RepositoryNotFoundError


class FakeHub:
    """Plays huggingface_hub.HfApi: repos live in folders under `root`; every call is recorded in `calls`."""

    def __init__(self, root, hardware=HARDWARE, models=("Qwen/Qwen4-35B-A3B", "zai-org/GLM-5.3-Flash"), whoami=None):
        self.root = Path(root)
        self.calls: list[tuple[str, dict]] = []
        self.factory_calls: list[dict] = []
        self.repos: dict[tuple[str, str], dict] = {}
        self.hardware = hardware
        self.models = set(models)
        self.me = whoami or {"name": "alice", "auth": {"accessToken": {"role": "write", "displayName": "t"}}}
        self.stage, self.stage_message = "SCHEDULING", None
        self.log_lines = ["===== Job started", "step 1", "step 2", "step 3"]
        self.run_job_error = None
        self.delete_error = None
        self.repo_info_error = None        # callable(repo_id, repo_type) -> exception or None (flaky Hub)
        self.gated = set()                 # models whose terms the token's account hasn't accepted
        self.jobs = {}

    # factory used by the provider (HfApi(token=..., endpoint=...)) and module used by the entry script
    def factory(self, token=None, endpoint=None):
        self.factory_calls.append({"token": token, "endpoint": endpoint})
        return self

    def module(self):
        return SimpleNamespace(HfApi=lambda endpoint=None, token=None: self.factory(token=token, endpoint=endpoint))

    def _rec(self, _method, **kw):
        self.calls.append((_method, kw))

    def names(self):
        return [c[0] for c in self.calls]

    def _dir(self, repo_type, repo_id):
        return self.root / (repo_type or "model") / repo_id.replace("/", "__")

    def add_repo(self, repo_id, repo_type="model", private=True):
        self.repos[(repo_type, repo_id)] = {"private": private}
        self._dir(repo_type, repo_id).mkdir(parents=True, exist_ok=True)

    # account
    def whoami(self, token=None, **kw):
        self._rec("whoami", token=token, **kw)
        if isinstance(self.me, Exception):
            raise self.me
        return self.me

    def list_jobs_hardware(self, token=None):
        self._rec("list_jobs_hardware", token=token)
        return list(self.hardware)

    # repos
    def repo_info(self, repo_id, repo_type=None, token=None, **kw):
        self._rec("repo_info", repo_id=repo_id, repo_type=repo_type, token=token)
        err = self.repo_info_error(repo_id, repo_type or "model") if self.repo_info_error else None
        if err is not None:
            raise err
        key = (repo_type or "model", repo_id)
        if key in self.repos:
            return SimpleNamespace(id=repo_id, private=self.repos[key]["private"], gated=False)
        if (repo_type or "model") == "model" and repo_id in self.models:
            return SimpleNamespace(id=repo_id, private=False, gated="manual" if repo_id in self.gated else False)
        raise RepositoryNotFoundError(f"404 Client Error: Repository Not Found for url: /api/{repo_type}s/{repo_id}")

    def auth_check(self, repo_id, *, repo_type=None, token=None, write=False):
        """huggingface_hub >= 0.26: GatedRepoError for a gated repo the account may not read."""
        self._rec("auth_check", repo_id=repo_id, repo_type=repo_type, token=token)
        if repo_id in self.gated:
            raise GatedRepoError(f"403 Client Error: Cannot access gated repo for url /api/models/{repo_id}")
        if (repo_type or "model", repo_id) not in self.repos and repo_id not in self.models:
            raise RepositoryNotFoundError(f"404 Client Error: Repository Not Found for url: /api/models/{repo_id}")

    def create_repo(self, repo_id, repo_type=None, private=None, exist_ok=False, token=None, **kw):
        self._rec("create_repo", repo_id=repo_id, repo_type=repo_type, private=private, exist_ok=exist_ok,
                  token=token)
        key = (repo_type or "model", repo_id)
        if key in self.repos:
            if not exist_ok:
                raise ConflictError(f"409 Client Error: Conflict for url: /api/repos/create (You already created "
                                    f"this {repo_type or 'model'} repo)")
            return f"https://hf.test/{repo_id}"          # like the Hub: `private` is ignored for an existing repo
        self.add_repo(repo_id, repo_type or "model", private=bool(private))
        return f"https://hf.test/{repo_id}"

    def files_of(self, repo_id, repo_type="model"):
        d = self._dir(repo_type, repo_id)
        return sorted(p.relative_to(d).as_posix() for p in d.rglob("*") if p.is_file())

    def _delete_matching(self, repo_id, repo_type, patterns):
        """Like huggingface_hub's _prepare_folder_deletions: fnmatch over the repo's files, .gitattributes kept."""
        patterns = [patterns] if isinstance(patterns, str) else list(patterns)
        gone = []
        for rel in self.files_of(repo_id, repo_type or "model"):
            if rel != ".gitattributes" and any(fnmatch.fnmatch(rel, pat) for pat in patterns):
                (self._dir(repo_type, repo_id) / rel).unlink()
                gone.append(rel)
        return gone

    def upload_folder(self, repo_id, folder_path, repo_type=None, commit_message=None, token=None,
                      delete_patterns=None, **kw):
        files = sorted(p.relative_to(folder_path).as_posix() for p in Path(folder_path).rglob("*") if p.is_file())
        self._rec("upload_folder", repo_id=repo_id, repo_type=repo_type, folder_path=str(folder_path), files=files,
                  commit_message=commit_message, token=token, delete_patterns=delete_patterns)
        if (repo_type or "model", repo_id) not in self.repos:
            raise RepositoryNotFoundError("404 repo")
        if delete_patterns is not None:
            self._delete_matching(repo_id, repo_type, delete_patterns)
        shutil.copytree(folder_path, self._dir(repo_type, repo_id), dirs_exist_ok=True)

    def delete_files(self, repo_id, delete_patterns, *, repo_type=None, token=None, commit_message=None, **kw):
        self._rec("delete_files", repo_id=repo_id, delete_patterns=list(delete_patterns), repo_type=repo_type,
                  token=token)
        if (repo_type or "model", repo_id) not in self.repos:
            raise RepositoryNotFoundError(f"404 Client Error: Repository Not Found: /api/{repo_type}s/{repo_id}")
        self._delete_matching(repo_id, repo_type, delete_patterns)

    def upload_file(self, path_or_fileobj, path_in_repo, repo_id, repo_type=None, commit_message=None, token=None,
                    **kw):
        self._rec("upload_file", path_in_repo=path_in_repo, repo_id=repo_id, repo_type=repo_type, token=token)
        dest = self._dir(repo_type, repo_id) / path_in_repo
        dest.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(path_or_fileobj, (bytes, bytearray)):
            dest.write_bytes(path_or_fileobj)
        elif hasattr(path_or_fileobj, "read"):
            dest.write_bytes(path_or_fileobj.read())
        else:
            shutil.copy2(path_or_fileobj, dest)

    def snapshot_download(self, repo_id, repo_type=None, local_dir=None, token=None, **kw):
        self._rec("snapshot_download", repo_id=repo_id, repo_type=repo_type, local_dir=local_dir, token=token)
        if (repo_type or "model", repo_id) not in self.repos:
            raise RepositoryNotFoundError(f"404 {repo_id}")
        shutil.copytree(self._dir(repo_type, repo_id), local_dir, dirs_exist_ok=True)
        cache = Path(local_dir) / ".cache" / "huggingface"
        cache.mkdir(parents=True, exist_ok=True)          # snapshot_download(local_dir=...) leaves this behind
        (cache / "download.lock").write_text("")
        return str(local_dir)

    def delete_repo(self, repo_id, repo_type=None, missing_ok=False, token=None):
        self._rec("delete_repo", repo_id=repo_id, repo_type=repo_type, missing_ok=missing_ok, token=token)
        if self.delete_error:
            raise self.delete_error
        self.repos.pop((repo_type or "model", repo_id), None)
        shutil.rmtree(self._dir(repo_type, repo_id), ignore_errors=True)

    # jobs
    def run_job(self, image, command, env=None, secrets=None, flavor=None, timeout=None, name=None, labels=None,
                namespace=None, token=None, **kw):
        self._rec("run_job", image=image, command=command, env=env, secrets=secrets, flavor=flavor,
                  timeout=timeout, name=name, labels=labels, namespace=namespace, token=token, **kw)
        if self.run_job_error:
            raise self.run_job_error
        jid = f"68{len(self.jobs):022d}"
        self.jobs[jid] = {"flavor": flavor}
        return SimpleNamespace(id=jid, url=f"https://hf.test/jobs/alice/{jid}",
                               owner=SimpleNamespace(id="u1", name="alice", type="user"),
                               status=SimpleNamespace(stage="SCHEDULING", message=None))

    def inspect_job(self, job_id, namespace=None, token=None):
        self._rec("inspect_job", job_id=job_id, namespace=namespace, token=token)
        return SimpleNamespace(
            id=job_id, flavor="rtx-pro-6000", url=f"https://hf.test/jobs/alice/{job_id}",
            created_at=datetime(2026, 12, 21, 10, 0, tzinfo=timezone.utc), started_at=None, finished_at=None,
            durations=SimpleNamespace(scheduling_secs=5, running_secs=60, total_secs=65),
            status=SimpleNamespace(stage=self.stage, message=self.stage_message), environment={}, secrets={})

    def fetch_job_logs(self, job_id, namespace=None, follow=False, tail=None, token=None):
        self._rec("fetch_job_logs", job_id=job_id, namespace=namespace, follow=follow, tail=tail, token=token)
        lines = [ln for ln in self.log_lines if not ln.startswith("===== Job started")]
        yield from (lines[-tail:] if tail else lines)

    def cancel_job(self, job_id, namespace=None, token=None):
        self._rec("cancel_job", job_id=job_id, namespace=namespace, token=token)
        self.stage = "CANCELED"


class OldLogsHub(FakeHub):
    """huggingface_hub < 1.6: fetch_job_logs streams until the job ends (no follow / tail)."""

    def fetch_job_logs(self, job_id, namespace=None, token=None):
        self._rec("fetch_job_logs", job_id=job_id, namespace=namespace, token=token)
        yield from self.log_lines


class NoHardwareHub(FakeHub):
    """huggingface_hub < 1.4: no list_jobs_hardware."""
    list_jobs_hardware = None


# ---- a recipe folder --------------------------------------------------------------------------------------------

FAKE_TRAIN = textwrap.dedent(r'''
    """Stand-in for the recipe's train_lora.py: same flags, writes a tiny PEFT adapter, prints like the real one."""
    import argparse, json, os, struct, sys
    from pathlib import Path
    ap = argparse.ArgumentParser()
    ap.add_argument("--base"); ap.add_argument("--data"); ap.add_argument("--out"); ap.add_argument("--prefs")
    ap.add_argument("--r", type=int, default=16); ap.add_argument("--alpha"); ap.add_argument("--targets")
    a, _ = ap.parse_known_args()
    rows = [json.loads(x) for x in open(a.data, encoding="utf-8") if x.strip()]
    print("mask check, first example's trained tokens:", rows[0]["messages"][-1]["content"], flush=True)
    print("{'loss': 1.234, 'grad_norm': 0.5, 'learning_rate': 0.0002, 'epoch': 0.5}", flush=True)
    if os.environ.get("FAKE_TRAIN_FAIL"):
        print("Traceback (most recent call last):", flush=True)
        print('  File "train_lora.py", line 1, in <module>', flush=True)
        print("RuntimeError: CUDA out of memory", flush=True)
        sys.exit(3)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    (out / "adapter_config.json").write_text(json.dumps({"peft_type": "LORA", "r": a.r, "lora_alpha": 16,
        "base_model_name_or_path": a.base, "target_modules": ["q_proj", "v_proj", "o_proj"]}))
    header = json.dumps({"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight":
                         {"dtype": "F32", "shape": [1, 1], "data_offsets": [0, 4]}}).encode()
    (out / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(header)) + header + struct.pack("<f", 0.5))
    (out / "train_manifest.json").write_text(json.dumps({"base": a.base, "prefs": a.prefs, "args": sys.argv[1:]}))
    print("{'train_runtime': 12.0, 'train_loss': 1.1, 'epoch': 2.0}", flush=True)
''')


MANIFEST_LOCAL_ONLY = "Written to this folder only; nothing was uploaded anywhere."
MANIFEST_PACK = "My shelf of game-design books"
MANIFEST_BOOK = "The Secret Title Of A Book I Own"


def make_recipe(root: Path, *, private=False, model="qwen4", base_hf="Qwen/Qwen4-35B-A3B", slug="godot-qwen4",
                prefs=True, requirements=True) -> Path:
    d = root / slug
    (d / "data").mkdir(parents=True)
    recipe = {"format": "lora-recipe/1", "slug": slug, "model": model, "base_hf": base_hf, "route": "cloud",
              "lora": {"r": 16, "alpha": 16, "targets": "attention",
                       "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"]}}
    (d / "recipe.json").write_text(json.dumps(recipe), encoding="utf-8")
    rows = [{"messages": [{"role": "user", "content": "Quote the opening line."},
                          {"role": "assistant", "content": BOOK_LINE}]},
            {"messages": [{"role": "user", "content": "What is a Node2D?"},
                          {"role": "assistant", "content": "A 2D game object in Godot."}]}]
    (d / "data" / "train.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    if prefs:
        (d / "data" / "prefs.jsonl").write_text(json.dumps({"prompt": [{"role": "user", "content": "hi"}],
                                                            "chosen": [{"role": "assistant", "content": "a"}],
                                                            "rejected": [{"role": "assistant", "content": "b"}]})
                                                + "\n", encoding="utf-8")
    (d / "data" / "heldout.json").write_text(json.dumps({"probes": []}), encoding="utf-8")
    (d / "data" / "manifest.json").write_text(json.dumps(
        {"format": "training-export/1", "private": private, "local_only": MANIFEST_LOCAL_ONLY,
         "packs": [{"key": "godot-4", "name": "Godot 4 docs", "personal_copy": False},
                   {"key": "my-books", "name": MANIFEST_PACK, "personal_copy": private,
                    **({"books": [MANIFEST_BOOK]} if private else {})}]}), encoding="utf-8")
    (d / "train_lora.py").write_text(FAKE_TRAIN, encoding="utf-8")
    if requirements:
        (d / "requirements-spark.txt").write_text("torch>=2.4\ntransformers>=5.0\npeft>=0.15\ntrl>=0.20\n",
                                                  encoding="utf-8")
    return d


def recipe_of(d: Path) -> dict:
    return json.loads((d / "recipe.json").read_text(encoding="utf-8"))


def all_text(obj) -> str:
    return json.dumps(obj, default=str)


class Base(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="hfjobs-test-"))
        self.hub = FakeHub(self.tmp / "hub")
        self.p = HFJobsProvider(client=self.hub.factory)
        self.creds = {"HF_TOKEN": TOKEN}
        self.env = mock.patch.dict(os.environ, {}, clear=False)
        self.env.start()
        for k in ("HF_TOKEN", "HF_ENDPOINT"):
            os.environ.pop(k, None)
        os.environ["PERISCOPE_DATA"] = str(self.tmp / "periscope-data")   # never read ~/.periscope in tests

    def tearDown(self):
        self.env.stop()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def plan(self, d, **opts):
        return self.p.plan(recipe_of(d), d, opts)

    def run_job(self, job, *, workdir=None, hub=None, extra_env=None, **kw):
        """Run the entry script as `job` would on Hugging Face (HF_JOB_ID = its id)."""
        argv = ["--dataset-repo", job["remote"]["dataset_repo"]]
        if workdir is not None:
            argv += ["--workdir", str(workdir)]
        return self.run_entry(argv, hub=hub, extra_env={"HF_JOB_ID": job["job_id"], **(extra_env or {})}, **kw)

    def run_entry(self, argv, hub=None, pip_run=None, extra_env=None):
        """Run hf_job_entry.main as the job would, capturing its stdout/stderr."""
        out, err = io.StringIO(), io.StringIO()
        env = {"HF_TOKEN": TOKEN, "HF_JOB_GPU_COUNT": "1", "HF_JOB_ID": "job-1", "HF_JOB_FLAVOR": "rtx-pro-6000"}
        env.update(extra_env or {})
        pip_calls = []
        with mock.patch.dict(os.environ, env), contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            rc = entry.main(argv, hub=(hub or self.hub).module(),
                            pip_run=pip_run or (lambda cmd: pip_calls.append(cmd) or 0))
        return rc, out.getvalue(), err.getvalue(), pip_calls


# ---- plan: flavor choice --------------------------------------------------------------------------------------

class FlavorTests(Base):
    def test_qwen4_needs_134gb_and_gets_a_two_gpu_flavor_with_room(self):
        d = make_recipe(self.tmp)
        plan = self.plan(d)
        self.assertTrue(plan["supported"], plan["why"])
        # 192 GB on 2 GPUs at $5.50/h: room to spare beats one H200 (141 GB, under 5% to spare) and 8-GPU machines
        self.assertEqual(plan["hardware"], "rtx-pro-6000x2")
        # cloud_train.estimate's figure: all ~56B parameters (35B main + the 20.5B PLE table train_lora.py loads onto
        # the GPU) x 2 bytes x 1.2, the same the 'ssh' provider measures a box by
        self.assertEqual(plan["estimate"]["need_gb"], 134)
        self.assertFalse(plan["estimate"]["ple_offload"])
        basis = plan["estimate"]["assumptions"][0]
        self.assertIn("56B parameters (35B main + the 20.5B Per-Layer N-gram Embedding table", basis)
        self.assertIn("x 2 bytes (bf16) x 1.2 overhead = 134 GB", basis)
        self.assertIn("With ple_offload (a trainer that keeps the PLE table off the GPU) it would be ~84 GB", basis)
        self.assertAlmostEqual(plan["estimate"]["usd_per_hour"], 5.502, places=2)
        self.assertIn("live list", plan["hardware_source"])
        names = [c["name"] for c in plan["candidates"]]
        self.assertEqual(names[:4], ["rtx-pro-6000x2", "h200x2", "a100x8", "h200x8"])
        self.assertEqual(names[-1], "h200")                      # tight: last, after every flavor with room
        self.assertNotIn("rtx-pro-6000", names)                  # 96 GB can't hold 134 GB
        self.assertIn("list_jobs_hardware", self.hub.names())
        self.assertIn("fits a 16-bit LoRA of Qwen4 35B-A3B (needs ~134 GB)", plan["why"])
        self.assertTrue(any("2 GPUs in one container" in n for n in plan["notes"]))
        # the time counts the 3.8B active parameters; the setup counts the ~112 GB bf16 checkpoint
        self.assertEqual(plan["estimate"]["time"]["flops"], 6 * 3.8e9 * plan["estimate"]["time"]["tokens"])
        self.assertTrue(any("56B total (35B main + 20.5B PLE table) / 3.8B active" in a
                            for a in plan["estimate"]["assumptions"]), plan["estimate"]["assumptions"])
        self.assertEqual(plan["estimate"]["setup_hours"], 1.6)
        self.assertFalse(any("can't hold" in n for n in plan["estimate"]["time"]["notes"]))

    def test_qwen4_with_ple_offload_needs_84gb_and_one_96gb_gpu(self):
        d = make_recipe(self.tmp)
        plan = self.plan(d, ple_offload=True)
        self.assertTrue(plan["supported"], plan["why"])
        self.assertEqual(plan["hardware"], "rtx-pro-6000")       # 96 GB, 1 GPU, $2.75/h beats h200 ($5) and l4x4 (4 GPUs)
        self.assertEqual(plan["estimate"]["need_gb"], 84)
        self.assertTrue(plan["estimate"]["ple_offload"] and plan["ple_offload"])
        self.assertIn("35B main parameters x 2 bytes (bf16) x 1.2 overhead = 84 GB", plan["estimate"]["assumptions"][0])
        self.assertEqual([c["name"] for c in plan["candidates"]][:3], ["rtx-pro-6000", "h200", "rtx-pro-6000x2"])
        self.assertIn("(needs ~84 GB with ple_offload)", plan["why"])
        warn = [n for n in plan["notes"] if n.startswith("ple_offload:")]
        self.assertEqual(len(warn), 1, plan["notes"])
        self.assertIn("Your trainer must really keep that table off the GPU", warn[0])
        self.assertIn("train_lora.py loads it onto the GPU with the rest of the model, and then needs ~134 GB", warn[0])
        # the time estimate is sized the same way (one 96 GB card holds 84 GB), with cloud_train's own warning
        self.assertFalse(any("can't hold" in n for n in plan["estimate"]["time"]["notes"]))
        self.assertTrue(any(n.startswith("ple_offload: the memory leaves out") for n in
                            plan["estimate"]["time"]["notes"]), plan["estimate"]["time"]["notes"])
        # text from a command line or a form
        self.assertEqual(self.plan(d, ple_offload="true")["estimate"]["need_gb"], 84)
        self.assertEqual(self.plan(d, ple_offload="no")["estimate"]["need_gb"], 134)
        bad = self.plan(d, ple_offload="maybe")
        self.assertFalse(bad["supported"])
        self.assertIn("ple_offload must be true or false", bad["why"])

    def test_ple_offload_changes_nothing_for_glm_or_a_size_you_give(self):
        g = make_recipe(self.tmp, model="glm", base_hf="zai-org/GLM-5.3-Flash", slug="godot-glm")
        plan = self.plan(g, ple_offload=True)
        self.assertEqual((plan["hardware"], plan["estimate"]["need_gb"]), ("h200x8", 768))
        self.assertFalse(plan["ple_offload"])
        self.assertTrue(any("ple_offload changes nothing for GLM-5.3-Flash" in n for n in plan["notes"]))
        sized = self.plan(make_recipe(self.tmp), ple_offload=True, gpu_memory_gb=100)
        self.assertEqual(sized["estimate"]["need_gb"], 100)
        self.assertFalse(sized["ple_offload"])
        self.assertTrue(any("ple_offload isn't used" in n and "gpu_memory_gb" in n for n in sized["notes"]))

    def test_fewest_gpus_wins_over_least_memory(self):
        self.hub.hardware = [h for h in HARDWARE if h["name"] != "rtx-pro-6000"]
        plan = self.plan(make_recipe(self.tmp), ple_offload=True)
        self.assertEqual(plan["hardware"], "h200")                # one 141 GB GPU rather than four 24 GB L4s

    def test_not_available_flavors_go_last(self):
        self.hub.hardware = [dict(h, availability="not_available") if h["name"] == "rtx-pro-6000x2" else h
                             for h in HARDWARE]
        plan = self.plan(make_recipe(self.tmp))
        self.assertEqual(plan["hardware"], "h200x2")
        self.hub.hardware = [dict(h, availability="not_available") if h["name"] == "rtx-pro-6000" else h
                             for h in HARDWARE]
        plan = self.plan(make_recipe(self.tmp, slug="offload"), ple_offload=True)
        self.assertEqual(plan["hardware"], "h200")
        only = [dict(h, availability="not_available") if h["name"] == "rtx-pro-6000x2" else h
                for h in HARDWARE if h["name"] in ("cpu-basic", "a10g-large", "rtx-pro-6000", "rtx-pro-6000x2")]
        self.hub.hardware = only
        plan = self.plan(make_recipe(self.tmp, slug="other"))
        self.assertEqual(plan["hardware"], "rtx-pro-6000x2")
        self.assertTrue(any("not available right now" in n for n in plan["notes"]))

    def test_gpus_option_restricts_the_count(self):
        plan = self.plan(make_recipe(self.tmp), gpus=2)
        self.assertEqual(plan["hardware"], "rtx-pro-6000x2")
        one = self.plan(make_recipe(self.tmp, slug="one"), gpus=1)
        self.assertEqual(one["hardware"], "h200")                 # the only single GPU that holds 134 GB
        self.assertTrue(any("Memory is tight on h200: 141 GB of GPU memory for about 134 GB" in n
                            for n in one["notes"]), one["notes"])
        self.assertIn("h200 (1x H200, 141 GB GPU memory) holds, with under 5% to spare, a 16-bit LoRA", one["why"])

    def test_glm_needs_768gb_and_fits_h200x8(self):
        d = make_recipe(self.tmp, model="glm", base_hf="zai-org/GLM-5.3-Flash", slug="godot-glm")
        plan = self.plan(d)
        self.assertTrue(plan["supported"], plan["why"])
        self.assertEqual(plan["hardware"], "h200x8")
        self.assertEqual(plan["estimate"]["need_gb"], 768)                # 320B x 2 bytes x 1.2, as 'ssh' says
        self.assertTrue(any("8 GPUs in one container" in n for n in plan["notes"]))
        self.assertTrue(any("block FP8" in n for n in plan["notes"]))
        self.assertTrue(any("lora merge" in n for n in plan["notes"]))

    def test_glm_unsupported_when_no_flavor_is_big_enough(self):
        self.hub.hardware = [h for h in HARDWARE if h["name"] != "h200x8"]
        d = make_recipe(self.tmp, model="glm", base_hf="zai-org/GLM-5.3-Flash", slug="godot-glm")
        plan = self.plan(d)
        self.assertFalse(plan["supported"])
        self.assertIn("768", plan["why"])
        self.assertIn("a100x8", plan["why"])          # names the biggest flavor there is
        self.assertIn("'ssh' provider", plan["why"])
        self.assertIsNone(plan["hardware"])

    def test_qwen4_unsupported_when_no_flavor_holds_134gb_says_what_to_rent(self):
        self.hub.hardware = [h for h in HARDWARE if h["name"] in ("cpu-basic", "a100-large", "rtx-pro-6000", "l4x4")]
        plan = self.plan(make_recipe(self.tmp))
        self.assertFalse(plan["supported"])
        self.assertIn("needs ~134 GB of GPU memory (or ~84 GB with ple_offload, if your trainer keeps the PLE table "
                      "off the GPU)", plan["why"])
        self.assertIn("Rent a machine with one H200 (141 GB), two 80 GB GPUs or a B200", plan["why"])
        self.assertNotIn("8x H200", plan["why"])
        off = self.plan(make_recipe(self.tmp, slug="off"), ple_offload=True)
        self.assertEqual(off["hardware"], "rtx-pro-6000")

    def test_falls_back_to_the_documented_table_and_says_so(self):
        hub = NoHardwareHub(self.tmp / "hub2")
        p = HFJobsProvider(client=hub.factory)
        d = make_recipe(self.tmp)
        plan = p.plan(recipe_of(d), d, {})
        self.assertEqual(plan["hardware_source"], hf_jobs.BUILTIN_SOURCE)
        self.assertTrue(any("Couldn't read Hugging Face's live flavor list" in n and "1.4" in n
                            for n in plan["notes"]))
        self.assertEqual(plan["hardware"], "rtx-pro-6000x2")       # 192 GB, $5.50/h; the h200 is tight
        self.assertEqual(p.plan(recipe_of(d), d, {"ple_offload": True})["hardware"], "rtx-pro-6000")
        glm = make_recipe(self.tmp, model="glm", base_hf="zai-org/GLM-5.3-Flash", slug="g")
        self.assertEqual(p.plan(recipe_of(glm), glm, {})["hardware"], "h200x8")

    def test_hardware_errors_are_scrubbed(self):
        def boom(token=None):
            raise RuntimeError(f"401 for token {TOKEN}")
        self.hub.list_jobs_hardware = boom
        p = HFJobsProvider(client=self.hub.factory, creds=self.creds)
        plan = p.plan(recipe_of(make_recipe(self.tmp)), self.tmp / "godot-qwen4", {})
        self.assertNotIn(TOKEN, all_text(plan))
        self.assertEqual(plan["hardware_source"], hf_jobs.BUILTIN_SOURCE)

    def test_user_flavor_unknown_or_too_small(self):
        d = make_recipe(self.tmp)
        plan = self.plan(d, flavor="h100x2")
        self.assertFalse(plan["supported"])
        self.assertIn("no flavor called 'h100x2'", plan["why"])
        self.assertIn("rtx-pro-6000", plan["why"])
        small = self.plan(d, flavor="a100-large")
        self.assertTrue(small["supported"])
        self.assertEqual(small["hardware"], "a100-large")
        self.assertTrue(any("run out of memory" in n for n in small["notes"]))
        self.assertFalse(any("with ple_offload" in n for n in small["notes"]))      # 80 GB: too small for 84 GB too
        self.assertIn("is smaller than a 16-bit LoRA", small["why"])                 # never called a fit
        rtx = self.plan(d, flavor="rtx-pro-6000")                                     # 96 GB: holds the main part
        self.assertTrue(any("run out of memory (with ple_offload, a trainer that keeps the PLE table off the GPU "
                            "needs ~84 GB)" in n for n in rtx["notes"]), rtx["notes"])
        cpu = self.plan(d, flavor="cpu-basic")
        self.assertFalse(cpu["supported"])

    def test_normalize_flavor_reads_huggingface_hub_objects(self):
        obj = SimpleNamespace(name="h200x2", pretty_name="Nvidia H200", cpu="46 vCPU", ram="512 GB",
                              ephemeral_storage="6000 GB", unit_cost_usd=0.1667, unit_label="minute",
                              availability="low",
                              accelerator=SimpleNamespace(type="gpu", model="H200", quantity="2", vram="282 GB",
                                                          manufacturer="Nvidia"))
        f = hf_jobs.normalize_flavor(obj)
        self.assertEqual((f["name"], f["gpus"], f["gpu_memory_gb"], f["disk_gb"]), ("h200x2", 2, 282.0, 6000.0))
        self.assertAlmostEqual(f["usd_per_hour"], 10.002, places=2)
        self.assertEqual(f["availability"], "low")
        cpu = hf_jobs.normalize_flavor(hw("cpu-basic", None, 0, 0, 0.000167))
        self.assertEqual((cpu["gpus"], cpu["gpu_memory_gb"]), (0, 0.0))

    def test_unknown_model_needs_a_size(self):
        d = make_recipe(self.tmp, model="auto", base_hf="someone/tiny-llama")
        plan = self.plan(d)
        self.assertFalse(plan["supported"])
        self.assertIn("weights_gb", plan["why"])
        plan = self.plan(d, weights_gb=10)
        self.assertTrue(plan["supported"])
        self.assertEqual(plan["estimate"]["need_gb"], 12)          # 10 GB x 1.25 headroom, rounded
        self.assertEqual(plan["hardware"], "a10g-large")


# ---- plan: base model, uploads, consent text ----------------------------------------------------------------------

class PlanTests(Base):
    def test_uploads_list_every_file_with_size_and_hash(self):
        d = make_recipe(self.tmp)
        plan = self.plan(d)
        by = {Path(u["path"]).name: u for u in plan["uploads"]}
        self.assertEqual(set(by), {"train.jsonl", "prefs.jsonl", "train_lora.py",
                                   "requirements-spark.txt", "hf_job_entry.py", "periscope_job.json"})
        # training never reads the held-out tests or the export's manifest: they stay here (and 'lora eval' stays
        # fair; the manifest's pack names and book titles stay with you), and the plan says so
        self.assertTrue(any(n.startswith("Not uploaded: data/heldout.json") and "data/manifest.json" in n
                            for n in plan["notes"]), plan["notes"])
        tj = d / "data" / "train.jsonl"
        self.assertEqual(by["train.jsonl"]["bytes"], tj.stat().st_size)
        self.assertEqual(by["train.jsonl"]["sha256"], hf_jobs._sha256(tj))
        for u in plan["uploads"]:
            self.assertIn("(private)", u["to"])
            self.assertIn("<your username>/periscope-godot-qwen4-data", u["to"])
        self.assertTrue(by["periscope_job.json"]["generated"])
        self.assertIn("forget", plan["keeps_data_until"])
        self.assertIn("no API to delete", plan["keeps_data_until"])
        self.assertTrue(plan["downloads"])
        self.assertEqual(plan["targets"], ["q_proj", "k_proj", "v_proj", "o_proj"])
        self.assertFalse(plan["private_data"])
        self.assertEqual(plan["job_log"], "full")
        self.assertTrue(any("not yet run against the real service" in n for n in plan["notes"]))
        self.assertTrue(any("30 minutes" in n for n in plan["notes"]))
        self.assertEqual(plan["timeout"], "6h")        # tiny data on the RTX PRO 6000: Qwen4's 6 h floor

    def test_recipe_marker_private_true_alone_is_not_book_text(self):
        """lora_recipe writes "private": true on EVERY recipe ("for your private training"); book text is decided by
        the manifest (cloud_train.recipe_privacy), so the plan's note and job log agree with the core's consent."""
        d = make_recipe(self.tmp)
        rj = recipe_of(d)
        rj["private"] = True
        (d / "recipe.json").write_text(json.dumps(rj), encoding="utf-8")
        plan = self.plan(d)
        self.assertFalse(plan["private_data"])
        self.assertEqual(plan["job_log"], "full")
        self.assertFalse(any("books you own" in n for n in plan["notes"]), plan["notes"])
        (d / "data" / "manifest.json").write_text(json.dumps({"format": "training-export/1"}), encoding="utf-8")
        plan = self.plan(d)                                  # a silent manifest: treated as book text, and said why
        self.assertTrue(plan["private_data"])
        self.assertTrue(any("doesn't say" in n for n in plan["notes"]), plan["notes"])

    def test_private_book_data_is_flagged_and_keeps_the_job_log_quiet(self):
        plan = self.plan(make_recipe(self.tmp, private=True))
        self.assertTrue(plan["private_data"])
        self.assertEqual(plan["job_log"], "progress")
        self.assertEqual(plan["job_config"]["job_log"], "progress")
        self.assertTrue(any("second, separate yes" in n for n in plan["notes"]))
        self.assertIn("only progress lines", plan["keeps_data_until"])

    def test_namespace_fills_the_repo_names(self):
        plan = self.plan(make_recipe(self.tmp), namespace="alice")
        self.assertEqual(plan["dataset_repo"], "alice/periscope-godot-qwen4-data")
        self.assertEqual(plan["adapter_repo"], "alice/periscope-godot-qwen4-adapter")
        bad = self.plan(make_recipe(self.tmp, slug="x"), dataset_repo="not a repo")
        self.assertFalse(bad["supported"])

    def test_job_config_runs_train_lora_with_the_recipe_settings(self):
        d = make_recipe(self.tmp)
        cfg = self.plan(d)["job_config"]
        args = cfg["train_args"]
        self.assertEqual(args[:6], ["--base", "{base_model}", "--data", "{data_dir}/train.jsonl", "--out",
                                    "{out_dir}"])
        self.assertIn("--prefs", args)
        self.assertEqual(args[args.index("--r") + 1], "16")
        self.assertEqual(args[args.index("--targets") + 1], "attention")
        self.assertEqual(cfg["requirements"], "requirements-spark.txt")
        self.assertEqual(cfg["launcher"], "python")
        self.assertEqual(cfg["base_model_id"], "Qwen/Qwen4-35B-A3B")
        self.assertNotIn(TOKEN, all_text(cfg))
        custom = self.plan(d, train_args=["--base", "{base_model}", "--data", "{data_dir}/train.jsonl", "--out",
                                          "{out_dir}", "--max-steps", "5"])
        self.assertEqual(custom["job_config"]["train_args"][-2:], ["--max-steps", "5"])
        # deterministic: the same plan gives the same config bytes and hash
        self.assertEqual(self.plan(d)["uploads"][-1]["sha256"], self.plan(d)["uploads"][-1]["sha256"])

    def test_base_model_id_is_required_and_suggested(self):
        d = make_recipe(self.tmp, base_hf=str(self.tmp / "nowhere-local"))
        plan = self.plan(d)
        self.assertFalse(plan["supported"])
        self.assertIn("base_model_id", plan["why"])
        self.assertIn("Qwen/Qwen4-35B-A3B", plan["why"])
        ok = self.plan(d, base_model_id="Qwen/Qwen4-35B-A3B")
        self.assertTrue(ok["supported"])

    def test_base_model_id_from_a_local_folder(self):
        local = self.tmp / "models" / "qwen4"
        local.mkdir(parents=True)
        (local / "config.json").write_text(json.dumps({"_name_or_path": "Qwen/Qwen4-35B-A3B"}))
        d = make_recipe(self.tmp, base_hf=str(local))
        plan = self.plan(d)
        self.assertEqual(plan["base_model_id"], "Qwen/Qwen4-35B-A3B")
        cache = self.tmp / "hub-cache" / "models--zai-org--GLM-5.3-Flash" / "snapshots" / "abc123"
        cache.mkdir(parents=True)
        g = make_recipe(self.tmp, model="glm", base_hf=str(cache), slug="g")
        self.assertEqual(self.plan(g)["base_model_id"], "zai-org/GLM-5.3-Flash")

    def test_recipe_must_exist(self):
        d = make_recipe(self.tmp)
        (d / "train_lora.py").unlink()
        plan = self.plan(d)
        self.assertFalse(plan["supported"])
        self.assertIn("train_lora.py", plan["why"])

    def test_models_and_registration(self):
        self.assertEqual(self.p.models(self.creds), [])
        self.assertIn("Hugging Face repo id", HFJobsProvider.models_note)
        self.assertIs(cloud_providers.REGISTRY.get("hf-jobs"), HFJobsProvider)
        self.assertEqual(HFJobsProvider.key_env, ("HF_TOKEN",))
        self.assertTrue(all(u.startswith("https://") for u in HFJobsProvider.docs))
        if importlib.util.find_spec("huggingface_hub") is None:
            with self.assertRaises(cloud_providers.ProviderUnavailable) as cm:
                cloud_providers.load("hf-jobs")
            self.assertIn("huggingface_hub", cm.exception.reason)
        else:
            self.assertIs(cloud_providers.load("hf-jobs"), HFJobsProvider)


# ---- check ---------------------------------------------------------------------------------------------------------

class CheckTests(Base):
    def test_write_token(self):
        r = self.p.check(self.creds)
        self.assertTrue(r["ok"], r)
        self.assertEqual(r["account"], "alice")
        self.assertEqual(r["token_role"], "write")
        self.assertEqual(self.hub.factory_calls[-1]["token"], TOKEN)
        self.assertEqual(self.hub.calls[-1], ("whoami", {"token": None}))

    def test_read_token_and_fine_grained_scopes(self):
        self.hub.me = {"name": "alice", "auth": {"accessToken": {"role": "read"}}}
        r = self.p.check(self.creds)
        self.assertFalse(r["ok"])
        self.assertIn("read-only", r["problems"][0])
        self.hub.me = {"name": "alice", "auth": {"accessToken": {"role": "fineGrained", "fineGrained": {
            "global": [], "scoped": [{"entity": {"type": "user", "name": "alice"},
                                      "permissions": ["repo.content.read"]}]}}}}
        r = self.p.check(self.creds)
        self.assertFalse(r["ok"])
        self.assertIn("repo.write", r["problems"][0])
        self.assertTrue(any("Jobs permission" in n for n in r["notes"]))
        self.hub.me["auth"]["accessToken"]["fineGrained"]["scoped"][0]["permissions"] = ["repo.write", "job.write"]
        r = self.p.check(self.creds)
        self.assertTrue(r["ok"], r)
        self.assertFalse(any("Jobs permission" in n for n in r["notes"]))

    def test_missing_or_rejected_token(self):
        r = self.p.check({})
        self.assertFalse(r["ok"])
        self.assertIn("HF_TOKEN", r["problems"][0])
        self.hub.me = RuntimeError(f"401 Unauthorized: Invalid credentials in Authorization header ({TOKEN})")
        r = self.p.check(self.creds)
        self.assertFalse(r["ok"])
        self.assertNotIn(TOKEN, all_text(r))
        self.assertIn("401", r["problems"][0])


# ---- submit ------------------------------------------------------------------------------------------------------

class SubmitTests(Base):
    def submit(self, d, **opts):
        plan = self.plan(d, **opts)
        return plan, self.p.submit(d, plan, self.creds, opts)

    def test_private_repos_upload_and_job_with_secret(self):
        d = make_recipe(self.tmp)
        plan, job = self.submit(d)
        creates = [kw for n, kw in self.hub.calls if n == "create_repo"]
        self.assertEqual([(c["repo_id"], c["repo_type"], c["private"], c["exist_ok"]) for c in creates],
                         [("alice/periscope-godot-qwen4-data", "dataset", True, False),
                          ("alice/periscope-godot-qwen4-adapter", "model", True, False)])
        self.assertEqual(job["remote"]["created_repos"],
                         [{"repo": "alice/periscope-godot-qwen4-data", "type": "dataset"},
                          {"repo": "alice/periscope-godot-qwen4-adapter", "type": "model"}])
        # the base model is checked (auth_check: it catches gated models too) before anything is created
        names = self.hub.names()
        self.assertLess(names.index("auth_check"), names.index("create_repo"))
        self.assertEqual(self.hub.calls[names.index("auth_check")][1]["repo_id"], "Qwen/Qwen4-35B-A3B")
        up = next(kw for n, kw in self.hub.calls if n == "upload_folder")
        self.assertEqual(up["repo_id"], "alice/periscope-godot-qwen4-data")
        self.assertEqual(up["repo_type"], "dataset")
        self.assertEqual(up["files"], ["data/prefs.jsonl",
                                       "data/train.jsonl", "hf_job_entry.py", "periscope_job.json",
                                       "requirements-spark.txt", "train_lora.py"])
        run = next(kw for n, kw in self.hub.calls if n == "run_job")
        self.assertEqual(run["secrets"], {"HF_TOKEN": TOKEN})
        self.assertEqual(run["image"], "huggingface/trl")
        self.assertEqual(run["flavor"], "rtx-pro-6000x2")
        self.assertEqual(run["timeout"], "6h")
        self.assertEqual(run["command"][:2], ["python", "-c"])
        self.assertEqual(run["command"][-1], "alice/periscope-godot-qwen4-data")
        compile(run["command"][2], "<bootstrap>", "exec")
        self.assertNotIn(TOKEN, all_text(run["command"]) + all_text(run["env"]) + all_text(run["labels"]))
        self.assertEqual(run["labels"]["app"], "periscope")
        # the job record
        self.assertEqual(job["provider"], "hf-jobs")
        self.assertEqual(job["state"], "queued")
        self.assertEqual(job["remote"]["dataset_repo"], "alice/periscope-godot-qwen4-data")
        self.assertEqual(job["remote"]["adapter_repo"], "alice/periscope-godot-qwen4-adapter")
        self.assertEqual(job["remote"]["namespace"], "alice")
        self.assertTrue(job["remote"]["url"].endswith(job["job_id"]))
        self.assertEqual(len(job["remote"]["uploaded"]), 6)
        self.assertNotIn(TOKEN, all_text(job))
        # what's in the remote dataset repo matches the plan's hashes (the config now has the real repo names)
        remote = self.hub._dir("dataset", "alice/periscope-godot-qwen4-data")
        cfg = json.loads((remote / "periscope_job.json").read_text())
        self.assertEqual(cfg["adapter_repo"], "alice/periscope-godot-qwen4-adapter")
        planned = {Path(u["path"]).name: u["sha256"] for u in plan["uploads"]}
        for u in job["remote"]["uploaded"]:
            self.assertEqual(u["sha256"], hf_jobs._sha256(remote / u["repo_path"]))
            if u["repo_path"] != "periscope_job.json":
                self.assertEqual(u["sha256"], planned[Path(u["path"]).name])
        for p in remote.rglob("*"):
            if p.is_file():
                self.assertNotIn(TOKEN, p.read_text(errors="replace"))

    def test_default_names_skip_an_existing_repo_and_leave_it_alone(self):
        d = make_recipe(self.tmp)
        self.hub.add_repo("alice/periscope-godot-qwen4-data", "dataset", private=False)
        (self.hub._dir("dataset", "alice/periscope-godot-qwen4-data") / "theirs.txt").write_text("not ours")
        plan = self.plan(d)                                       # no token: the plan couldn't check the names
        self.assertFalse(plan["repos_checked"])
        self.assertTrue(any("couldn't check which repo names are free" in n for n in plan["notes"]))
        job = self.p.submit(d, plan, self.creds, {})
        self.assertEqual(job["remote"]["dataset_repo"], "alice/periscope-godot-qwen4-2-data")
        self.assertEqual(job["remote"]["adapter_repo"], "alice/periscope-godot-qwen4-2-adapter")
        self.assertEqual(job["remote"]["run"], 2)
        self.assertTrue(any("differs from the plan's copy" in n for n in job["remote"]["notes"]))
        touched = {kw.get("repo_id") for n, kw in self.hub.calls if n in ("create_repo", "upload_folder",
                                                                           "delete_repo", "delete_files")}
        self.assertNotIn("alice/periscope-godot-qwen4-data", touched)
        self.assertEqual(self.hub.files_of("alice/periscope-godot-qwen4-data", "dataset"), ["theirs.txt"])
        cfg = json.loads((self.hub._dir("dataset", job["remote"]["dataset_repo"]) / "periscope_job.json").read_text())
        self.assertEqual(cfg["adapter_repo"], "alice/periscope-godot-qwen4-2-adapter")

    def test_missing_base_model_stops_before_anything_is_created(self):
        d = make_recipe(self.tmp)
        plan = self.plan(d, base_model_id="Qwen/Qwen4-Typo")
        with self.assertRaises(HFJobsError) as cm:
            self.p.submit(d, plan, self.creds, {})
        self.assertIn("Qwen/Qwen4-Typo", str(cm.exception))
        self.assertNotIn("create_repo", self.hub.names())

    def test_failed_start_deletes_the_new_repos_and_hides_the_token(self):
        d = make_recipe(self.tmp)
        self.hub.run_job_error = RuntimeError(f"402 Payment Required (token {TOKEN})")
        plan = self.plan(d)
        with self.assertRaises(HFJobsError) as cm:
            self.p.submit(d, plan, self.creds, {})
        msg = str(cm.exception)
        self.assertNotIn(TOKEN, msg)
        self.assertIn("402", msg)
        self.assertIn("deleted the repo(s) it had just created", msg)
        self.assertEqual(self.hub.repos, {})
        self.assertIsNone(cm.exception.__cause__)

    def test_unsupported_plan_or_no_token_is_refused(self):
        d = make_recipe(self.tmp)
        with self.assertRaises(HFJobsError):
            self.p.submit(d, {"supported": False, "why": "too big"}, self.creds, {})
        with self.assertRaises(HFJobsError) as cm:
            self.p.submit(d, self.plan(d), {}, {})
        self.assertIn("HF_TOKEN", str(cm.exception))
        self.assertEqual(self.hub.calls[-1][0], "list_jobs_hardware")   # nothing after planning

    def test_older_huggingface_hub_without_labels(self):
        class OldRunJob(FakeHub):
            def run_job(self, image, command, env=None, secrets=None, flavor=None, timeout=None, namespace=None,
                        token=None):
                return FakeHub.run_job(self, image, command, env=env, secrets=secrets, flavor=flavor,
                                       timeout=timeout, namespace=namespace, token=token)
        hub = OldRunJob(self.tmp / "old")
        p = HFJobsProvider(client=hub.factory)
        d = make_recipe(self.tmp)
        job = p.submit(d, p.plan(recipe_of(d), d, {}), self.creds, {})
        run = next(kw for n, kw in hub.calls if n == "run_job")
        self.assertIsNone(run["labels"])
        self.assertEqual(run["secrets"], {"HF_TOKEN": TOKEN})
        self.assertTrue(job["job_id"])


# ---- status, logs, cancel, fetch, forget -----------------------------------------------------------------------------

class JobTests(Base):
    def job(self, d=None):
        d = d or make_recipe(self.tmp)
        return self.p.submit(d, self.plan(d), self.creds, {})

    def test_stage_mapping(self):
        job = self.job()
        expect = {"SCHEDULING": "queued", "RUNNING": "running", "COMPLETED": "succeeded", "ERROR": "failed",
                  "CANCELED": "cancelled", "DELETED": "cancelled"}
        for stage, state in expect.items():
            self.hub.stage = stage
            s = self.p.status(job, self.creds)
            self.assertEqual(s["state"], state, stage)
            self.assertIsNone(s["progress"])
            self.assertEqual(s["raw"]["stage"], stage)
            self.assertNotIn("secrets", s["raw"])
        self.hub.stage, self.hub.stage_message = "ERROR", f"exit code 5 ({TOKEN})"
        s = self.p.status(job, self.creds)
        self.assertIn("exit code 5", s["message"])
        self.assertNotIn(TOKEN, all_text(s))
        self.hub.stage, self.hub.stage_message = "UPDATING", None
        s = self.p.status(job, self.creds)
        self.assertEqual(s["state"], "running")
        self.assertIn("UPDATING", s["message"])
        call = next(kw for n, kw in self.hub.calls if n == "inspect_job")
        self.assertEqual((call["job_id"], call["namespace"]), (job["job_id"], "alice"))

    def test_logs_tail_and_scrub(self):
        job = self.job()
        self.hub.log_lines = ["===== Job started", "[periscope] downloading", f"leaked {TOKEN}", "{'loss': 1.0}"]
        text = self.p.logs(job, self.creds, tail=2)
        self.assertEqual(text, "leaked ***\n{'loss': 1.0}")
        call = [kw for n, kw in self.hub.calls if n == "fetch_job_logs"][-1]
        self.assertEqual((call["follow"], call["tail"]), (False, 2))
        self.assertEqual(len(self.p.logs(job, self.creds, tail=0).splitlines()), 3)

    def test_logs_with_old_huggingface_hub_dont_block(self):
        hub = OldLogsHub(self.tmp / "old")
        p = HFJobsProvider(client=hub.factory)
        d = make_recipe(self.tmp)
        job = p.submit(d, p.plan(recipe_of(d), d, {}), self.creds, {})
        hub.stage = "RUNNING"
        text = p.logs(job, self.creds)
        self.assertIn("huggingface_hub>=1.6", text)
        self.assertNotIn("fetch_job_logs", hub.names())
        hub.stage = "COMPLETED"
        self.assertIn("step 3", p.logs(job, self.creds))

    def test_cancel(self):
        job = self.job()
        r = self.p.cancel(job, self.creds)
        self.assertTrue(r["cancelled"])
        self.assertIn("forget", r["note"])
        self.assertEqual(self.p.status(job, self.creds)["state"], "cancelled")

    def test_fetch_before_any_upload_and_after_a_failed_run(self):
        job = self.job()
        r = self.p.fetch(job, self.creds, self.tmp / "results" / "a")
        self.assertIsNone(r["adapter_dir"])
        self.assertIn("hasn't uploaded", r["note"])
        repo = self.hub._dir("model", job["remote"]["adapter_repo"])
        (repo / hf_jobs.LOG_NAME).write_text("Traceback ...\n")
        r = self.p.fetch(job, self.creds, self.tmp / "results" / "b")
        self.assertIsNone(r["adapter_dir"])
        self.assertIn("failed", r["note"])
        self.assertIn(hf_jobs.LOG_NAME, r["files"])

    def test_fetch_without_done_marker_takes_nothing(self):
        job = self.job()
        repo = self.hub._dir("model", job["remote"]["adapter_repo"])
        (repo / "adapter_config.json").write_text(json.dumps({"target_modules": "q_proj|v_proj"}))
        (repo / "adapter_model.safetensors").write_bytes(b"x")
        r = self.p.fetch(job, self.creds, self.tmp / "results")
        self.assertIsNone(r["adapter_dir"])                       # the upload may be half done
        self.assertEqual(r["target_modules"], [])
        self.assertIn("no done marker", r["note"])
        self.assertIn("adapter_model.safetensors", r["files"])
        self.assertNotIn(".cache/huggingface/download.lock", r["files"])

    def test_forget_deletes_data_and_reports_what_stays(self):
        job = self.job()
        r = self.p.forget(job, self.creds)
        self.assertEqual(len(r["deleted"]), 1)
        self.assertIn("alice/periscope-godot-qwen4-data", r["deleted"][0])
        self.assertNotIn(("dataset", "alice/periscope-godot-qwen4-data"), self.hub.repos)
        self.assertIn(("model", "alice/periscope-godot-qwen4-adapter"), self.hub.repos)
        self.assertTrue(any("delete_adapter" in k for k in r["kept"]))
        self.assertTrue(any("no delete" in k for k in r["kept"]))
        r = self.p.forget(job, self.creds, {"delete_adapter": True})
        self.assertTrue(any("periscope-godot-qwen4-adapter" in x for x in r["deleted"]))
        self.assertEqual(self.hub.repos, {})
        dels = [kw for n, kw in self.hub.calls if n == "delete_repo"]
        self.assertTrue(all(kw["missing_ok"] for kw in dels))

    def test_forget_reports_failures_without_the_token(self):
        job = self.job()
        self.hub.delete_error = RuntimeError(f"403 Forbidden for {TOKEN}")
        r = self.p.forget(job, self.creds, {"delete_adapter": True})
        self.assertEqual(r["deleted"], [])
        self.assertEqual(sum("couldn't delete" in k for k in r["kept"]), 2)
        self.assertNotIn(TOKEN, all_text(r))


# ---- the script inside the job -----------------------------------------------------------------------------------

class EntryTests(Base):
    def staged(self, private=False, **opts):
        """Submit a recipe and return (job, the dataset repo name)."""
        d = make_recipe(self.tmp, private=private)
        job = self.p.submit(d, self.plan(d, **opts), self.creds, opts)
        return job, job["remote"]["dataset_repo"]

    def test_requirements_keep_the_images_gpu_packages(self):
        text, skipped = entry.filter_requirements("torch>=2.4 ; platform_machine=='aarch64'\nTorchVision\n"
                                                  "transformers>=5.0  # newest\n-r other.txt\n"
                                                  "peft[extra]==0.15\ntriton\n")
        self.assertEqual(skipped, ["torch>=2.4 ; platform_machine=='aarch64'", "TorchVision", "triton"])
        self.assertIn("transformers>=5.0", text)
        self.assertIn("-r other.txt", text)
        self.assertIn("peft[extra]==0.15", text)

    def test_install_requirements_runs_pip_and_reports_failure(self):
        d = make_recipe(self.tmp)
        work = self.tmp / "w"
        work.mkdir()
        calls = []
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            entry.install_requirements(d, {"requirements": "requirements-spark.txt"}, work,
                                       run=lambda cmd: calls.append(cmd) or 0)
        self.assertEqual(calls[0][1:4], ["-m", "pip", "install"])
        self.assertNotIn("torch", (work / "requirements-job.txt").read_text().split("\n")[0])
        self.assertIn("keeping the image's own build instead of 'torch>=2.4'", out.getvalue())
        with contextlib.redirect_stdout(io.StringIO()), self.assertRaises(entry.Failure) as cm:
            entry.install_requirements(d, {"requirements": "requirements-spark.txt"}, work, run=lambda cmd: 1)
        self.assertEqual(cm.exception.code, entry.EXIT_REQUIREMENTS)
        with contextlib.redirect_stdout(io.StringIO()):
            entry.install_requirements(d, {"requirements": "requirements-spark.txt", "install_requirements": "never"},
                                       work, run=lambda cmd: self.fail("pip ran"))

    def test_build_command_launchers(self):
        cfg = {"base_model_id": "Qwen/Qwen4-35B-A3B", "train_args": ["--base", "{base_model}", "--data",
                                                                 "{data_dir}/train.jsonl", "--out", "{out_dir}"]}
        r, o = Path("/r"), Path("/o")
        cmd = entry.build_command(cfg, r, o, 8, python="py")
        self.assertEqual(cmd, ["py", "/r/train_lora.py", "--base", "Qwen/Qwen4-35B-A3B", "--data", "/r/data/train.jsonl",
                               "--out", "/o"])
        self.assertEqual(entry.build_command({**cfg, "launcher": "torchrun"}, r, o, 8)[:2],
                         ["torchrun", "--nproc_per_node=8"])
        self.assertEqual(entry.build_command({**cfg, "launcher": "accelerate"}, r, o, 4)[:4],
                         ["accelerate", "launch", "--num_processes", "4"])

    def test_find_adapter(self):
        out = self.tmp / "out"
        for sub in ("checkpoint-10", "checkpoint-200", "deep/checkpoint-900"):
            (out / sub).mkdir(parents=True)
            (out / sub / "adapter_config.json").write_text("{}")
            (out / sub / "adapter_model.safetensors").write_bytes(b"x")
        self.assertEqual(entry.find_adapter(out).name, "checkpoint-200")
        (out / "adapter_config.json").write_text("{}")
        self.assertEqual(entry.find_adapter(out).name, "checkpoint-200")   # no weights at the top: the checkpoint
        (out / "adapter_model.safetensors").write_bytes(b"x")
        self.assertEqual(entry.find_adapter(out), out)
        empty = self.tmp / "empty"
        empty.mkdir()
        self.assertIsNone(entry.find_adapter(empty))

    def test_setup_failures_exit_2(self):
        rc, out, err, _ = self.run_entry(["--dataset-repo", "alice/x"], extra_env={"HF_TOKEN": ""})
        self.assertEqual(rc, entry.EXIT_SETUP)
        self.assertIn("HF_TOKEN isn't set", err)
        rc, out, err, _ = self.run_entry([])
        self.assertEqual(rc, entry.EXIT_SETUP)
        rc, out, err, _ = self.run_entry(["--dataset-repo", "alice/missing", "--workdir", str(self.tmp / "w")])
        self.assertEqual(rc, entry.EXIT_DOWNLOAD)
        self.assertIn("couldn't download alice/missing", err)

    def test_private_run_keeps_training_text_out_of_the_job_log(self):
        job, repo = self.staged(private=True)
        rc, out, err, pip_calls = self.run_entry(["--dataset-repo", repo, "--workdir", str(self.tmp / "work")])
        self.assertEqual(rc, 0, err + out)
        self.assertNotIn(BOOK_LINE, out + err)                          # the mask-check line stayed out
        self.assertIn("{'loss': 1.234", out)                            # progress lines go through
        self.assertIn("kept out of this job log", out)
        self.assertEqual(len(pip_calls), 1)
        adapter_repo = job["remote"]["adapter_repo"]
        remote = self.hub._dir("model", adapter_repo)
        self.assertIn(BOOK_LINE, (remote / entry.LOG_NAME).read_text())  # the full log is in the private repo
        self.assertTrue(self.hub.repos[("model", adapter_repo)]["private"])
        # the done marker is uploaded after the adapter
        names = [(n, kw.get("path_in_repo")) for n, kw in self.hub.calls if n in ("upload_folder", "upload_file")]
        self.assertEqual(names[-2:], [("upload_folder", None), ("upload_file", entry.DONE_NAME)])
        marker = json.loads((remote / entry.DONE_NAME).read_text())
        self.assertEqual(marker["base_model_id"], "Qwen/Qwen4-35B-A3B")
        self.assertEqual(marker["job_id"], "job-1")
        self.assertEqual(marker["files"]["adapter_model.safetensors"],
                         entry.sha256(remote / "adapter_model.safetensors"))
        # train_lora.py got the real paths and the base id
        manifest = json.loads((remote / "train_manifest.json").read_text())
        self.assertEqual(manifest["base"], "Qwen/Qwen4-35B-A3B")
        self.assertTrue(manifest["prefs"].endswith("data/prefs.jsonl"))
        self.assertNotIn(TOKEN, out + err)

    def test_full_log_mode_echoes_everything(self):
        job, repo = self.staged(private=False)
        rc, out, err, _ = self.run_entry(["--dataset-repo", repo, "--workdir", str(self.tmp / "work")])
        self.assertEqual(rc, 0, err)
        self.assertIn(BOOK_LINE, out)

    def test_training_failure_saves_the_log_and_exits_5(self):
        job, repo = self.staged(private=True)
        rc, out, err, _ = self.run_entry(["--dataset-repo", repo, "--workdir", str(self.tmp / "work")],
                                         extra_env={"FAKE_TRAIN_FAIL": "1"})
        self.assertEqual(rc, entry.EXIT_TRAIN)
        self.assertIn("exit code 3", err)
        self.assertIn("RuntimeError: CUDA out of memory", out)          # tracebacks are progress-mode safe
        remote = self.hub._dir("model", job["remote"]["adapter_repo"])
        self.assertTrue((remote / entry.LOG_NAME).is_file())
        self.assertFalse((remote / entry.DONE_NAME).exists())

    def test_refuses_a_public_adapter_repo(self):
        job, repo = self.staged()
        self.hub.repos[("model", job["remote"]["adapter_repo"])]["private"] = False
        rc, out, err, _ = self.run_entry(["--dataset-repo", repo, "--workdir", str(self.tmp / "work")])
        self.assertEqual(rc, entry.EXIT_UPLOAD)
        self.assertIn("not private", err)
        self.assertFalse(any(n == "upload_folder" and kw["repo_type"] == "model" for n, kw in self.hub.calls))


# ---- the whole path ------------------------------------------------------------------------------------------------

class EndToEndTests(Base):
    def test_plan_submit_job_status_fetch_forget_and_the_token_stays_secret(self):
        d = make_recipe(self.tmp, private=True)
        plan = self.p.plan(recipe_of(d), d, {})
        job = self.p.submit(d, plan, self.creds, {})
        self.hub.stage = "RUNNING"
        self.assertEqual(self.p.status(job, self.creds)["state"], "running")
        # what the job does: the bootstrap would download hf_job_entry.py and run it with --dataset-repo
        rc, out, err, _ = self.run_job(job, workdir=self.tmp / "job")
        self.assertEqual(rc, 0, err)
        self.hub.stage = "COMPLETED"
        self.assertEqual(self.p.status(job, self.creds)["state"], "succeeded")
        self.hub.log_lines = out.splitlines()
        logs = self.p.logs(job, self.creds, tail=500)
        self.assertIn("[periscope] done", logs)
        dest = self.tmp / "recipe-results" / f"hf-jobs-{job['job_id']}"
        got = self.p.fetch(job, self.creds, dest)
        adapter = Path(got["adapter_dir"])
        self.assertTrue((adapter / "adapter_config.json").is_file())
        st = (adapter / "adapter_model.safetensors").read_bytes()
        n = struct.unpack("<Q", st[:8])[0]
        self.assertTrue(any(".lora_A." in k for k in json.loads(st[8:8 + n])))   # a real safetensors header
        self.assertEqual(got["target_modules"], ["o_proj", "q_proj", "v_proj"])
        self.assertIsNone(got["merged_dir"])
        self.assertIn("adapter_model.safetensors", got["files"])
        self.assertIn("trained on Qwen/Qwen4-35B-A3B", got["note"])
        self.assertEqual(got["marker"]["format"], entry.DONE_FORMAT)
        gone = self.p.forget(job, self.creds)
        self.assertTrue(gone["deleted"])
        self.p.cancel(job, self.creds)

        # The token: only in the HfApi constructor (provider and entry) and in run_job's secrets.
        for fc in self.hub.factory_calls:
            self.assertIn(fc["token"], (TOKEN, None))
        for name, kw in self.hub.calls:
            if name == "run_job":
                self.assertEqual(kw["secrets"], {"HF_TOKEN": TOKEN})
                kw = {k: v for k, v in kw.items() if k != "secrets"}
            self.assertNotIn(TOKEN, all_text(kw), name)
        for obj in (plan, job, gone, got, self.p.status(job, self.creds), logs):
            self.assertNotIn(TOKEN, all_text(obj))
        for p in (self.tmp / "hub").rglob("*"):
            if p.is_file():
                self.assertNotIn(TOKEN, p.read_bytes().decode("utf-8", "replace"), p)
        self.assertNotIn(TOKEN, out + err)


# ---- each submission is its own: repos, settings, results, forget ------------------------------------------------

def adapter_r(hub: FakeHub, repo: str) -> int:
    return json.loads((hub._dir("model", repo) / "adapter_config.json").read_text())["r"]


class RunIsolationTests(Base):
    """Resubmitting a recipe must never mix two jobs' files (review findings: stale adapter, shared config)."""

    def submit(self, d, provider=None, **opts):
        p = provider or self.p
        return p.submit(d, p.plan(recipe_of(d), d, opts), self.creds, opts)

    def test_resubmitting_gets_new_repos_and_fetch_never_returns_the_old_adapter(self):
        d = make_recipe(self.tmp)
        a = self.submit(d, namespace="alice")
        self.assertEqual(self.run_job(a)[0], 0)
        b = self.submit(d, namespace="alice")                    # same recipe again, e.g. after a tweak
        self.assertNotEqual(b["remote"]["adapter_repo"], a["remote"]["adapter_repo"])
        self.assertNotEqual(b["remote"]["dataset_repo"], a["remote"]["dataset_repo"])
        self.assertEqual(b["remote"]["adapter_repo"], "alice/periscope-godot-qwen4-2-adapter")
        rc, out, err, _ = self.run_job(b, extra_env={"FAKE_TRAIN_FAIL": "1"})
        self.assertEqual(rc, entry.EXIT_TRAIN)
        got_b = self.p.fetch(b, self.creds, self.tmp / "res-b")
        self.assertIsNone(got_b["adapter_dir"])                   # B failed: no adapter, certainly not A's
        self.assertIn("training run failed", got_b["note"])
        got_a = self.p.fetch(a, self.creds, self.tmp / "res-a")
        self.assertIsNotNone(got_a["adapter_dir"])
        self.assertEqual(got_a["marker"]["job_id"], a["job_id"])

    def test_with_a_token_the_plan_names_the_free_run_and_submit_uses_exactly_that(self):
        p = HFJobsProvider(client=self.hub.factory, creds=self.creds)
        d = make_recipe(self.tmp)
        first = p.plan(recipe_of(d), d, {})
        self.assertTrue(first["repos_checked"])
        self.assertEqual((first["run"], first["dataset_repo"]), (1, "alice/periscope-godot-qwen4-data"))
        a = p.submit(d, first, self.creds, {})
        second = p.plan(recipe_of(d), d, {})
        self.assertEqual((second["run"], second["dataset_repo"], second["adapter_repo"]),
                         (2, "alice/periscope-godot-qwen4-2-data", "alice/periscope-godot-qwen4-2-adapter"))
        self.assertEqual(second["job_config"]["adapter_repo"], "alice/periscope-godot-qwen4-2-adapter")
        self.assertTrue(any("Earlier runs of this recipe" in n for n in second["notes"]))
        b = p.submit(d, second, self.creds, {})
        self.assertEqual(b["remote"]["dataset_repo"], second["dataset_repo"])
        self.assertEqual(b["remote"]["notes"], [])                # the config sent is byte for byte the planned one
        sent = self.hub._dir("dataset", second["dataset_repo"]) / hf_jobs.CONFIG_NAME
        planned = next(u for u in second["uploads"] if u.get("generated"))
        self.assertEqual(hf_jobs._sha256(sent), planned["sha256"])
        self.assertEqual(Path(planned["path"]).read_bytes(), sent.read_bytes())
        self.assertNotEqual(a["job_id"], b["job_id"])

    def test_a_queued_job_keeps_its_own_settings(self):
        d = make_recipe(self.tmp)
        a = self.submit(d)                                        # r 16, still waiting for hardware
        r = recipe_of(d)
        r["lora"]["r"] = 64
        (d / "recipe.json").write_text(json.dumps(r))
        b = self.submit(d)
        self.assertEqual(self.run_job(a)[0], 0)
        self.assertEqual(self.run_job(b)[0], 0)
        self.assertEqual(adapter_r(self.hub, a["remote"]["adapter_repo"]), 16)
        self.assertEqual(adapter_r(self.hub, b["remote"]["adapter_repo"]), 64)

    def test_fetch_refuses_another_jobs_marker_and_moves_its_files_aside(self):
        d = make_recipe(self.tmp)
        a, b = self.submit(d), self.submit(d)
        self.assertEqual(self.run_job(a)[0], 0)
        # B's repo ends up holding A's result (an older record sharing a repo, a rerun under a new id, ...)
        shutil.copytree(self.hub._dir("model", a["remote"]["adapter_repo"]),
                        self.hub._dir("model", b["remote"]["adapter_repo"]), dirs_exist_ok=True)
        dest = self.tmp / "res-b"
        got = self.p.fetch(b, self.creds, dest)
        self.assertIsNone(got["adapter_dir"])
        self.assertEqual(got["target_modules"], [])
        self.assertIn(f"job {a['job_id']}", got["note"])
        self.assertIn(f"not job {b['job_id']}", got["note"])
        self.assertFalse((dest / "adapter").exists())              # nothing in adapter/ to mistake for B's
        self.assertTrue((dest / "adapter-other-job" / "adapter_model.safetensors").is_file())
        # a marker without a job id (the script run by hand) isn't taken either
        marker_path = self.hub._dir("model", b["remote"]["adapter_repo"]) / hf_jobs.DONE_NAME
        marker = json.loads(marker_path.read_text())
        marker_path.write_text(json.dumps({**marker, "job_id": None}))
        got = self.p.fetch(b, self.creds, dest)
        self.assertIsNone(got["adapter_dir"])
        self.assertIn("outside Hugging Face Jobs", got["note"])

    def test_fetch_checks_every_file_against_the_done_marker(self):
        d = make_recipe(self.tmp)
        a = self.submit(d)
        self.assertEqual(self.run_job(a)[0], 0)
        (self.hub._dir("model", a["remote"]["adapter_repo"]) / "adapter_model.safetensors").write_bytes(b"tampered")
        got = self.p.fetch(a, self.creds, self.tmp / "res")
        self.assertIsNone(got["adapter_dir"])
        self.assertIn("doesn't match its done marker", got["note"])
        self.assertIn("adapter_model.safetensors", got["note"])

    def test_fetch_starts_from_a_clean_folder(self):
        d = make_recipe(self.tmp)
        a = self.submit(d)
        self.assertEqual(self.run_job(a)[0], 0)
        dest = self.tmp / "res"
        (dest / "adapter").mkdir(parents=True)
        (dest / "adapter" / "adapter_model.bin").write_bytes(b"left from an earlier fetch")
        got = self.p.fetch(a, self.creds, dest)
        self.assertIsNotNone(got["adapter_dir"])
        self.assertNotIn("adapter_model.bin", got["files"])
        self.assertNotIn(".bin format", got["note"])

    def test_a_retry_replaces_what_an_earlier_attempt_left(self):
        d = make_recipe(self.tmp)
        a = self.submit(d)
        self.assertEqual(self.run_job(a, extra_env={"FAKE_TRAIN_FAIL": "1"})[0], entry.EXIT_TRAIN)
        repo = self.hub._dir("model", a["remote"]["adapter_repo"])
        self.assertIn("FAILED", (repo / entry.LOG_NAME).read_text())
        (repo / "adapter_model.bin").write_bytes(b"old weights")
        (repo / ".gitattributes").write_text("*.safetensors filter=lfs\n")
        self.assertEqual(self.run_job(a)[0], 0)                   # run again by hand / retried attempt
        self.assertEqual(self.hub.files_of(a["remote"]["adapter_repo"]),
                         [".gitattributes", "adapter_config.json", "adapter_model.safetensors",
                          entry.DONE_NAME, entry.LOG_NAME, "train_manifest.json"])
        self.assertNotIn("FAILED", (repo / entry.LOG_NAME).read_text())
        up = [kw for n, kw in self.hub.calls if n == "upload_folder" and kw["repo_type"] == "model"][-1]
        self.assertEqual(up["delete_patterns"], "*")


class ForgetScopeTests(Base):
    """forget deletes only what this job's submit created (review finding: it deleted foreign repos)."""

    def test_a_name_you_chose_that_exists_is_refused_by_the_plan(self):
        self.hub.add_repo("alice/my-research-data", "dataset", private=True)
        p = HFJobsProvider(client=self.hub.factory, creds=self.creds)
        d = make_recipe(self.tmp)
        plan = p.plan(recipe_of(d), d, {"dataset_repo": "alice/my-research-data"})
        self.assertFalse(plan["supported"])
        self.assertIn("alice/my-research-data already exists", plan["why"])
        self.assertIn("leave dataset_repo out", plan["why"])

    def test_without_a_token_submit_refuses_an_existing_repo_before_creating_anything(self):
        for opt, rtype, repo in (("dataset_repo", "dataset", "alice/my-research-data"),
                                 ("adapter_repo", "model", "alice/precious-adapter")):
            hub = FakeHub(self.tmp / f"hub-{opt}")
            hub.add_repo(repo, rtype, private=True)
            (hub._dir(rtype, repo) / "years_of_work.bin").write_text("precious")
            p = HFJobsProvider(client=hub.factory)
            d = make_recipe(self.tmp / opt)
            plan = p.plan(recipe_of(d), d, {opt: repo, "namespace": "alice"})
            self.assertTrue(plan["supported"], plan["why"])          # no token: the plan couldn't look
            with self.assertRaises(HFJobsError) as cm:
                p.submit(d, plan, self.creds, {opt: repo})
            self.assertIn(f"{repo} already exists", str(cm.exception))
            self.assertIn("Nothing was uploaded", str(cm.exception))
            for name in ("create_repo", "upload_folder", "delete_repo", "delete_files", "run_job"):
                self.assertNotIn(name, hub.names(), (opt, name))
            self.assertEqual(hub.files_of(repo, rtype), ["years_of_work.bin"])

    def test_a_repo_that_appears_after_the_check_is_never_deleted(self):
        """create_repo's 409 is the final word: the repo stays, and only what this call created is removed."""
        d = make_recipe(self.tmp)
        plan = self.plan(d)
        real_create = self.hub.create_repo

        def create(repo_id, repo_type=None, **kw):
            if repo_type == "model" and not (("model", repo_id) in self.hub.repos):
                self.hub.add_repo(repo_id, "model")                   # someone else made it a moment ago
                (self.hub._dir("model", repo_id) / "theirs.bin").write_text("x")
            return real_create(repo_id, repo_type=repo_type, **kw)
        self.hub.create_repo = create
        with self.assertRaises(HFJobsError) as cm:
            self.p.submit(d, plan, self.creds, {})
        self.assertIn("already exists", str(cm.exception))
        self.assertIn("deleted the repo(s) it had just created: alice/periscope-godot-qwen4-data", str(cm.exception))
        self.assertEqual(self.hub.files_of("alice/periscope-godot-qwen4-adapter"), ["theirs.bin"])
        self.assertNotIn(("dataset", "alice/periscope-godot-qwen4-data"), self.hub.repos)

    def test_forget_on_an_older_record_removes_only_this_jobs_files(self):
        d = make_recipe(self.tmp)
        job = self.p.submit(d, self.plan(d), self.creds, {})
        del job["remote"]["created_repos"]                           # a record written before this was noted
        data_repo = job["remote"]["dataset_repo"]
        (self.hub._dir("dataset", data_repo) / "notes-of-mine.txt").write_text("keep me")
        r = self.p.forget(job, self.creds, {"delete_adapter": True})
        self.assertIn(("dataset", data_repo), self.hub.repos)
        self.assertEqual(self.hub.files_of(data_repo, "dataset"), ["notes-of-mine.txt"])
        self.assertIn(("model", job["remote"]["adapter_repo"]), self.hub.repos)
        self.assertNotIn("delete_repo", self.hub.names())
        self.assertTrue(any("6 file(s) this job uploaded" in x for x in r["deleted"]))
        self.assertTrue(any(data_repo in k and "older than" in k for k in r["kept"]))
        self.assertTrue(any(job["remote"]["adapter_repo"] in k and "left it alone" in k for k in r["kept"]))
        pats = next(kw for n, kw in self.hub.calls if n == "delete_files")["delete_patterns"]
        self.assertIn("data/train.jsonl", pats)

    def test_forgetting_an_old_job_leaves_a_newer_job_alone(self):
        d = make_recipe(self.tmp)
        a = self.p.submit(d, self.plan(d), self.creds, {})
        b = self.p.submit(d, self.plan(d), self.creds, {})            # queued
        r = self.p.forget(a, self.creds, {"delete_adapter": True})
        self.assertEqual(len(r["deleted"]), 2)
        self.assertIn(("dataset", b["remote"]["dataset_repo"]), self.hub.repos)
        self.assertIn(("model", b["remote"]["adapter_repo"]), self.hub.repos)
        self.assertEqual(self.run_job(b)[0], 0)
        self.assertIsNotNone(self.p.fetch(b, self.creds, self.tmp / "res-b")["adapter_dir"])


class TransientErrorTests(Base):
    """Only "repository not found" means a repo is free (review finding: a 429 made a repo count as new)."""

    def test_repo_exists_only_trusts_not_found(self):
        def raising(err):
            hub = FakeHub(self.tmp / "h")
            hub.repo_info_error = lambda repo_id, repo_type: err
            return HFJobsProvider._repo_exists(hub, "alice/x", "model", TOKEN)
        self.assertEqual(raising(RepositoryNotFoundError("404"))[0], False)
        self.assertEqual(raising(_HTTPError("404 Not Found", status=404))[0], False)
        self.assertEqual(raising(GatedRepoError("403 gated"))[0], True)
        for err in (_HTTPError("429 Too Many Requests", status=429), _HTTPError("502 Bad Gateway", status=502),
                    TimeoutError("read timed out"), RuntimeError(f"not found? {TOKEN}")):
            there, why = raising(err)
            self.assertIsNone(there, err)
            self.assertNotIn(TOKEN, why)

    def test_a_flaky_hub_never_gets_an_existing_repo_deleted(self):
        existing = "alice/periscope-godot-qwen4-data"
        self.hub.add_repo(existing, "dataset", private=True)
        (self.hub._dir("dataset", existing) / "earlier.jsonl").write_text("{}\n")
        self.hub.repo_info_error = lambda repo_id, repo_type: (
            _HTTPError("429 Too Many Requests", status=429) if repo_id == existing else None)
        self.hub.run_job_error = _HTTPError("402 Payment Required", status=402)
        p = HFJobsProvider(client=self.hub.factory, creds=self.creds)
        d = make_recipe(self.tmp)
        plan = p.plan(recipe_of(d), d, {})
        self.assertTrue(plan["supported"], plan["why"])
        self.assertFalse(plan["repos_checked"])
        self.assertTrue(any("429" in n for n in plan["notes"]))
        with self.assertRaises(HFJobsError) as cm:
            p.submit(d, plan, self.creds, {})
        self.assertIn("already exists", str(cm.exception))
        self.assertNotIn(existing, [kw["repo_id"] for n, kw in self.hub.calls if n == "delete_repo"])
        self.assertEqual(self.hub.files_of(existing, "dataset"), ["earlier.jsonl"])

    def test_more_than_max_runs_is_said_not_capped_silently(self):
        p = HFJobsProvider(client=self.hub.factory, creds=self.creds)
        with mock.patch.object(hf_jobs, "MAX_RUNS", 3):
            for run in (1, 2, 3):
                dname, aname = hf_jobs.run_repo_names("godot-qwen4", run)
                self.hub.add_repo(f"alice/{aname}", "model")
            d = make_recipe(self.tmp)
            plan = p.plan(recipe_of(d), d, {})
        self.assertFalse(plan["supported"])
        self.assertIn("runs 1 to 3", plan["why"])
        self.assertIn("forget", plan["why"])


class GatedBaseTests(Base):
    def test_a_gated_base_is_refused_before_anything_is_created(self):
        self.hub.gated = {"Qwen/Qwen4-35B-A3B"}
        d = make_recipe(self.tmp)
        with self.assertRaises(HFJobsError) as cm:
            self.p.submit(d, self.plan(d), self.creds, {})
        self.assertIn("accept its terms", str(cm.exception))
        self.assertIn("Nothing was uploaded", str(cm.exception))
        self.assertNotIn("create_repo", self.hub.names())

    def test_without_auth_check_a_gated_base_gets_a_warning(self):
        class OldHub(FakeHub):
            auth_check = None
        hub = OldHub(self.tmp / "old")
        hub.gated = {"Qwen/Qwen4-35B-A3B"}
        p = HFJobsProvider(client=hub.factory)
        d = make_recipe(self.tmp)
        job = p.submit(d, p.plan(recipe_of(d), d, {}), self.creds, {})
        self.assertTrue(any("gated" in n and "auth_check" in n for n in job["remote"]["notes"]))


# ---- what train_lora.py is told -------------------------------------------------------------------------------------

def lora_recipe_shaped(d: Path, *, base="zai-org/GLM-5.3-Flash", route="cloud", gguf=None) -> dict:
    """recipe.json the way lora_recipe.make_recipe writes it (commands.train as one shell line, paths quoted)."""
    model_args = (["--gguf", shlex.quote(gguf), "--engine", "unsloth", "--tokenizer", base] if gguf else
                  ["--base", shlex.quote(base), "--engine", "peft"] + (["--dequantize-fp8"]
                                                                        if base == "zai-org/GLM-5.3-Flash" else []))
    data_args = ["--data", "data/train.jsonl", "--val", "data/val.jsonl", "--prefs", "data/prefs.jsonl"]
    hyper = ["--r", "16", "--alpha", "16", "--dropout", "0", "--lr", "0.0002", "--epochs", "2", "--max-seq", "1024",
             "--batch", "1", "--grad-accum", "4", "--seed", "0", "--targets", "attention", "--thinking", "off",
             "--train-on", "last"]
    train = " ".join(["python", "train_lora.py", *model_args, *data_args, "--out", "adapter", *hyper] +
                     ([] if gguf else ["--bf16"]))
    commands = {"train": train}
    if gguf:
        commands["train_fallback"] = " ".join(["python", "train_lora.py", "--base", shlex.quote(base), "--engine",
                                               "peft", *data_args, "--out", "adapter", *hyper, "--bf16"])
    recipe = {"format": "lora-recipe/1", "slug": d.name, "model": "glm" if "GLM" in base else "qwen4",
              "route": route, "private": True, "base": {"hf": base, "gguf": gguf},
              "hyperparameters": {"r": 16, "alpha": 16}, "data": {"dir": "data", "val": True, "prefs": True},
              "commands": commands}
    (d / "recipe.json").write_text(json.dumps(recipe))
    (d / "data" / "val.jsonl").write_text((d / "data" / "train.jsonl").read_text())
    return recipe


class TrainArgsTests(Base):
    """The job runs the recipe's own training command (review finding: --dequantize-fp8 and --val were dropped)."""

    def test_glm_recipe_command_keeps_dequantize_fp8_val_and_the_engine(self):
        d = make_recipe(self.tmp, model="glm", base_hf=None, slug="godot-glm")
        recipe = lora_recipe_shaped(d)
        plan = self.p.plan(recipe, d, {})
        self.assertTrue(plan["supported"], plan["why"])
        self.assertEqual(plan["job_config"]["train_args"],
                         ["--base", "{base_model}", "--engine", "peft", "--dequantize-fp8",
                          "--data", "{data_dir}/train.jsonl", "--val", "{data_dir}/val.jsonl",
                          "--prefs", "{data_dir}/prefs.jsonl", "--out", "{out_dir}",
                          "--r", "16", "--alpha", "16", "--dropout", "0", "--lr", "0.0002", "--epochs", "2",
                          "--max-seq", "1024", "--batch", "1", "--grad-accum", "4", "--seed", "0",
                          "--targets", "attention", "--thinking", "off", "--train-on", "last", "--bf16"])
        self.assertTrue(any("commands.train" in n for n in plan["notes"]))
        self.assertEqual(plan["hardware"], "h200x8")
        # and the job really passes them: the stand-in train_lora.py records its argv
        job = self.p.submit(d, plan, self.creds, {})
        self.assertEqual(self.run_job(job)[0], 0)
        args = json.loads((self.hub._dir("model", job["remote"]["adapter_repo"]) / "train_manifest.json")
                          .read_text())["args"]
        self.assertIn("--dequantize-fp8", args)
        self.assertTrue(args[args.index("--val") + 1].endswith("data/val.jsonl"))
        self.assertEqual(args[args.index("--base") + 1], "zai-org/GLM-5.3-Flash")

    def test_a_bf16_base_drops_dequantize_fp8_and_says_so(self):
        d = make_recipe(self.tmp, model="glm", base_hf=None, slug="godot-glm")
        recipe = lora_recipe_shaped(d)
        plan = self.p.plan(recipe, d, {"base_model_id": "someone/GLM-5.3-Flash-bf16"})
        self.assertNotIn("--dequantize-fp8", plan["job_config"]["train_args"])
        self.assertTrue(any("--dequantize-fp8 dropped" in n for n in plan["notes"]))

    def test_gguf_route_falls_back_to_the_peft_command(self):
        d = make_recipe(self.tmp)
        recipe = lora_recipe_shaped(d, base="Qwen/Qwen4-35B-A3B", route="gguf", gguf="/models/Qwen4 Q4.gguf")
        plan = self.p.plan(recipe, d, {})
        args = plan["job_config"]["train_args"]
        self.assertNotIn("--gguf", args)
        self.assertEqual(args[:4], ["--base", "{base_model}", "--engine", "peft"])
        self.assertIn("--val", args)
        self.assertTrue(any("commands.train wasn't used" in n and "GGUF" in n for n in plan["notes"]))
        self.assertTrue(any("commands.train_fallback" in n for n in plan["notes"]))

    def test_without_a_command_the_built_arguments_add_val_and_fp8(self):
        d = make_recipe(self.tmp, model="glm", base_hf="zai-org/GLM-5.3-Flash", slug="g")
        (d / "data" / "val.jsonl").write_text((d / "data" / "train.jsonl").read_text())
        args = self.plan(d)["job_config"]["train_args"]
        self.assertEqual(args[args.index("--val") + 1], "{data_dir}/val.jsonl")
        self.assertIn("--dequantize-fp8", args)
        (d / "data" / "val.jsonl").write_text("")
        self.assertNotIn("--val", self.plan(d)["job_config"]["train_args"])   # an empty file isn't passed

    def test_args_from_command_handles_quoting_and_odd_inputs(self):
        got, notes, why = hf_jobs._args_from_command(
            "python train_lora.py --base '/my models/qwen4' --data=data/train.jsonl --out out --offline "
            "--tokenizer ~/tok --r 8", "Qwen/Qwen4-35B-A3B")
        self.assertIsNone(why)
        self.assertEqual(got, ["--base", "{base_model}", "--data", "{data_dir}/train.jsonl", "--out", "{out_dir}",
                               "--r", "8"])
        self.assertTrue(any("--offline dropped" in n for n in notes))
        self.assertTrue(any("--tokenizer" in n for n in notes))
        got, notes, _ = hf_jobs._args_from_command("python train_lora.py --data data/t.jsonl --r 4 2>&1 | tee x.log",
                                                    None)
        self.assertEqual(got, ["--data", "{data_dir}/t.jsonl", "--r", "4"])
        self.assertTrue(any("shell plumbing" in n for n in notes))
        self.assertIsNotNone(hf_jobs._args_from_command("echo hi", None)[2])
        self.assertIsNotNone(hf_jobs._args_from_command("python train_lora.py --data /elsewhere/x.jsonl", None)[2])
        self.assertIsNotNone(hf_jobs._args_from_command("python train_lora.py 'unclosed", None)[2])

    def test_with_a_recipe_made_by_lora_recipe(self):
        try:
            sys.path.insert(0, str(Path(__file__).resolve().parent))
            import lora_recipe_test as LT
            from periscope.packs import lora_recipe as LR
            from periscope.packs.pack import PackStore
            store = PackStore([self.tmp / "packs"])
            with mock.patch.dict(sys.modules, {"periscope.packs.train_export": LT.stand_in_export([])}):
                pack = LT.pineapple_pack(store)
                made = LR.make_recipe([pack], model="glm", store=store, out_dir=self.tmp / "glm-recipe")
        except Exception as e:  # noqa: BLE001 — lora_recipe is built elsewhere; its own tests cover it
            self.skipTest(f"couldn't make a recipe with lora_recipe.make_recipe here ({type(e).__name__}: {e})")
        d = Path(made["path"])
        plan = self.p.plan(recipe_of(d), d, {})
        self.assertTrue(plan["supported"], plan["why"])
        args = plan["job_config"]["train_args"]
        self.assertIn("--dequantize-fp8", args)                    # base defaulted to the FP8 release
        self.assertEqual(args[args.index("--base") + 1], "{base_model}")
        self.assertEqual(args[args.index("--out") + 1], "{out_dir}")
        self.assertEqual(args[args.index("--data") + 1], "{data_dir}/train.jsonl")
        self.assertIn("--bf16", args)
        self.assertTrue(any("commands.train" in n for n in plan["notes"]))


# ---- staging --------------------------------------------------------------------------------------------------------

class StagingTests(Base):
    def test_requirements_must_be_a_file_inside_the_recipe(self):
        d = make_recipe(self.tmp)
        (self.tmp / "shared-reqs.txt").write_text("transformers\n")
        (d / "cloud").mkdir()
        (d / "cloud" / "reqs.txt").write_text("x\n")
        for value, words in (("../shared-reqs.txt", "outside the recipe folder"),
                             (str(self.tmp / "shared-reqs.txt"), "outside the recipe folder"),
                             ("cloud/reqs.txt", "cloud/ folder"), ("nope.txt", "isn't a file"),
                             ("train_lora.py", "can't be called train_lora.py")):
            plan = self.plan(d, requirements=value)
            self.assertFalse(plan["supported"], value)
            self.assertIn(words, plan["why"], value)

    def test_a_requirements_file_in_a_subfolder_goes_up_under_its_own_name(self):
        d = make_recipe(self.tmp)
        (d / "extra").mkdir()
        (d / "extra" / "reqs-gpu.txt").write_text("transformers>=5.0\n")
        before = set(os.listdir(tempfile.gettempdir()))
        plan = self.plan(d, requirements="extra/reqs-gpu.txt")
        self.assertTrue(plan["supported"], plan["why"])
        self.assertEqual(plan["job_config"]["requirements"], "reqs-gpu.txt")
        self.assertIn(str((d / "extra" / "reqs-gpu.txt").resolve()), [u["path"] for u in plan["uploads"]])
        job = self.p.submit(d, plan, self.creds, {"requirements": "extra/reqs-gpu.txt"})
        up = next(kw for n, kw in self.hub.calls if n == "upload_folder")["files"]
        self.assertIn("reqs-gpu.txt", up)
        self.assertEqual({u["repo_path"] for u in job["remote"]["uploaded"]}, set(up))
        self.assertFalse({f for f in set(os.listdir(tempfile.gettempdir())) - before if "periscope-hf-" in f})

    def test_any_failure_while_staging_deletes_the_new_repos(self):
        d = make_recipe(self.tmp)
        plan = self.plan(d)
        with mock.patch.object(hf_jobs.shutil, "copy2", side_effect=OSError(28, "No space left on device")):
            with self.assertRaises(HFJobsError) as cm:
                self.p.submit(d, plan, self.creds, {})
        self.assertIn("No space left on device", str(cm.exception))
        self.assertIn("deleted the repo(s) it had just created", str(cm.exception))
        self.assertEqual(self.hub.repos, {})
        self.assertNotIn("run_job", self.hub.names())


# ---- the script inside the job, when things go wrong ----------------------------------------------------------------

class EntryFailureTests(Base):
    def staged(self, **opts):
        d = make_recipe(self.tmp, private=True)
        return self.p.submit(d, self.plan(d, **opts), self.creds, opts)

    def test_a_missing_launcher_fails_with_code_5_a_failed_line_and_the_log_saved(self):
        job = self.staged(launcher="torchrun")
        empty = self.tmp / "empty-bin"
        empty.mkdir()
        rc, out, err, _ = self.run_job(job, extra_env={"PATH": str(empty)})
        self.assertEqual(rc, entry.EXIT_TRAIN)
        self.assertIn("[periscope] FAILED: couldn't start torchrun", err)
        log = self.hub._dir("model", job["remote"]["adapter_repo"]) / entry.LOG_NAME
        self.assertIn("[periscope] FAILED", log.read_text())

    def test_an_unexpected_error_gets_its_steps_code_and_no_token(self):
        job = self.staged()
        with mock.patch.object(entry, "find_adapter", side_effect=RuntimeError(f"boom with {TOKEN}")):
            rc, out, err, _ = self.run_job(job)
        self.assertEqual(rc, entry.EXIT_NO_ADAPTER)
        self.assertIn("[periscope] FAILED: unexpected RuntimeError while looking for the adapter", err)
        self.assertNotIn(TOKEN, out + err)
        log = (self.hub._dir("model", job["remote"]["adapter_repo"]) / entry.LOG_NAME).read_text()
        self.assertIn("unexpected RuntimeError", log)
        self.assertNotIn(TOKEN, log)

    def test_the_work_folder_is_removed_after_a_failure_unless_kept(self):
        job = self.staged()
        for keep in (False, True):
            work = self.tmp / f"work-{keep}"
            work.mkdir()
            argv = ["--dataset-repo", job["remote"]["dataset_repo"]] + (["--keep-workdir"] if keep else [])
            with mock.patch.object(entry.tempfile, "mkdtemp", return_value=str(work)):
                rc, *_ = self.run_entry(argv, extra_env={"HF_JOB_ID": job["job_id"], "FAKE_TRAIN_FAIL": "1"})
            self.assertEqual(rc, entry.EXIT_TRAIN)
            self.assertEqual(work.exists(), keep)
            if keep:
                self.assertIn(BOOK_LINE, (work / "recipe" / "data" / "train.jsonl").read_text())

    def test_a_failed_pip_bootstrap_is_a_setup_failure(self):
        import subprocess
        with mock.patch("importlib.import_module", side_effect=ImportError("no huggingface_hub")), \
                mock.patch.object(entry.subprocess, "check_call",
                                  side_effect=subprocess.CalledProcessError(1, ["pip"])), \
                contextlib.redirect_stdout(io.StringIO()):
            with self.assertRaises(entry.Failure) as cm:
                entry.import_hub()
        self.assertEqual(cm.exception.code, entry.EXIT_SETUP)


# ---- through Periscope's core (cloud_train): consent, ledger, records ----------------------------------------------

HAVE_CORE = importlib.util.find_spec("periscope.packs.cloud_train") is not None


@unittest.skipUnless(HAVE_CORE, "cloud_train.py isn't in this copy of Periscope")
class CoreTests(Base):
    """The provider used the way the CLI and HTTP routes use it: cloud_train.plan_job -> consent_for -> submit_job
    -> job_status -> fetch_job -> forget_job, with the fake Hub underneath."""

    def setUp(self):
        super().setUp()
        from periscope.packs import cloud_train
        self.ct = cloud_train
        os.environ["HF_TOKEN"] = TOKEN          # cloud_train.credentials reads the environment first

    def test_consent_ledger_and_records(self):
        ct, d = self.ct, make_recipe(self.tmp, private=True)
        plan = ct.plan_job(d, "hf-jobs", {}, instance=self.p)
        self.assertTrue(plan["supported"], plan["why"])
        self.assertEqual(plan["dataset_repo"], "alice/periscope-godot-qwen4-data")   # whoami with the token
        self.assertTrue(plan["consent"]["private_data"])
        self.assertIn("alice/periscope-godot-qwen4-data", plan["consent"]["text"])
        paths = {u["path"] for u in plan["consent"]["uploads"]}
        self.assertIn("data/train.jsonl", paths)
        # book text without the second yes: refused before anything reaches the Hub
        with self.assertRaises(ct.ConsentError):
            ct.submit_job(d, "hf-jobs", {}, ct.consent_for(plan, uploads_ok=True), instance=self.p)
        self.assertNotIn("create_repo", self.hub.names())
        with self.assertRaises(ct.ConsentError):
            ct.submit_job(d, "hf-jobs", {}, {**ct.consent_for(plan, True, True), "provider": "together"},
                          instance=self.p)
        rec = ct.submit_job(d, "hf-jobs", {}, ct.consent_for(plan, uploads_ok=True, private_data_ok=True),
                            instance=self.p)
        self.assertEqual(rec["provider"], "hf-jobs")
        ledger = json.loads((d / "cloud" / "uploads.json").read_text())
        entry = ledger["uploads"][-1]
        self.assertEqual(entry["status"], "submitted")
        by = {f["path"]: f for f in entry["files"]}
        self.assertEqual(by["data/train.jsonl"]["sha256"], hf_jobs._sha256(d / "data" / "train.jsonl"))
        self.assertIn("(private)", by["data/train.jsonl"]["to"])
        # every upload has its sha256 in the ledger, the generated job settings included, and it is what was sent
        self.assertEqual([f["path"] for f in entry["files"] if not f.get("sha256")], [])
        cfg_entry = next(f for f in entry["files"] if f["path"].endswith(hf_jobs.CONFIG_NAME))
        sent = next(u for u in rec["remote"]["uploaded"] if u["repo_path"] == hf_jobs.CONFIG_NAME)
        self.assertEqual(cfg_entry["sha256"], sent["sha256"])
        self.assertEqual(rec["remote"]["notes"], [])
        saved = Path(rec["record_path"]).read_text()
        self.assertNotIn(TOKEN, saved + json.dumps(ledger))
        self.assertEqual(ct.job_status(rec, instance=self.p)["state"], "queued")
        rc, out, err, _ = self.run_job(rec, workdir=self.tmp / "job")
        self.assertEqual(rc, 0, err)
        self.hub.stage = "COMPLETED"
        self.assertEqual(ct.job_status(rec, instance=self.p)["state"], "succeeded")
        got = ct.fetch_job(rec, instance=self.p)
        self.assertTrue((Path(got["adapter_dir"]) / "adapter_config.json").is_file())
        self.assertIn(str(d / "cloud" / "results"), got["adapter_dir"])
        gone = ct.forget_job(rec, instance=self.p)
        self.assertTrue(any("periscope-godot-qwen4-data" in x for x in gone["deleted"]))
        self.assertNotIn(("dataset", "alice/periscope-godot-qwen4-data"), self.hub.repos)
        for f in (d / "cloud").rglob("*.json"):
            self.assertNotIn(TOKEN, f.read_text(), f)


    def test_resubmitting_through_the_core_gets_its_own_repos_and_consent_still_binds(self):
        ct, d = self.ct, make_recipe(self.tmp)
        recs = []
        for run in (1, 2):
            plan = ct.plan_job(d, "hf-jobs", {}, instance=self.p)
            self.assertEqual(plan["run"], run)
            recs.append(ct.submit_job(d, "hf-jobs", {}, ct.consent_for(plan, uploads_ok=True), instance=self.p))
        a, b = recs
        self.assertEqual(b["remote"]["dataset_repo"], "alice/periscope-godot-qwen4-2-data")
        ledger = json.loads((d / "cloud" / "uploads.json").read_text())
        self.assertEqual([e["job_id"] for e in ledger["uploads"]], [a["job_id"], b["job_id"]])
        self.assertIn("periscope-godot-qwen4-2-data", " ".join(ledger["uploads"][1]["to"]))
        # agreeing to run 1's plan doesn't let run 2 through: its config (other repo names) is another file
        stale = ct.plan_job(d, "hf-jobs", {}, instance=self.p)           # now run 3
        self.hub.add_repo("alice/periscope-godot-qwen4-3-adapter", "model")
        with self.assertRaises(ct.ConsentError):
            ct.submit_job(d, "hf-jobs", {}, ct.consent_for(stale, uploads_ok=True), instance=self.p)
        gone = ct.forget_job(a, instance=self.p)
        self.assertTrue(gone["deleted"])
        self.assertIn(("dataset", b["remote"]["dataset_repo"]), self.hub.repos)

    def test_time_estimate_sets_the_timeout_and_cost(self):
        d = make_recipe(self.tmp)
        plan = self.p.plan(recipe_of(d), d, {"flavor": "h200"})       # cloud_train knows the H200
        est = plan["estimate"]
        self.assertEqual(est["time"]["gpu"], "H200-141GB")
        self.assertGreater(est["hours"], 0)                             # tiny data: small, but not rounded to 0
        self.assertEqual(est["setup_hours"], 1.6)                       # 1 + 112 GB / 200 GB per hour
        self.assertAlmostEqual(est["usd"], (est["hours"] + 1.6) * est["usd_per_hour"], places=1)
        self.assertEqual(est["time"]["flops"], 6 * 3.8e9 * est["time"]["tokens"])     # 3.8B active per token
        self.assertTrue(any("Memory is tight on h200" in n for n in plan["notes"]), plan["notes"])
        self.assertEqual(plan["timeout"], "6h")                         # tiny data: Qwen4's 6 h floor
        self.assertTrue(any("3 x the training estimate" in n and "at least 6 h for Qwen4 35B-A3B" in n
                            for n in plan["notes"]), plan["notes"])
        rtx = self.p.plan(recipe_of(d), d, {})                          # the RTX PRO 6000: a ROUGH figure
        self.assertEqual(rtx["estimate"]["time"]["gpu"], "RTX-PRO-6000-96GB")
        self.assertGreater(rtx["estimate"]["hours"], 0)
        self.assertEqual(rtx["timeout"], "6h")
        odd = FakeHub(self.tmp / "hub-odd", hardware=[hw("z9000", "Z9000", 1, 160, 0.05)])
        z = HFJobsProvider(client=odd.factory).plan(recipe_of(d), d, {})   # a GPU cloud_train has no figures for
        self.assertTrue(z["supported"], z["why"])
        self.assertIsNone(z["estimate"]["hours"])
        self.assertTrue(any("no time estimate for Z9000" in a for a in z["estimate"]["assumptions"]))
        self.assertEqual(z["timeout"], "12h")                           # no estimate: Qwen4's default
        glm = make_recipe(self.tmp, model="glm", base_hf="zai-org/GLM-5.3-Flash", slug="g")
        gp = self.p.plan(recipe_of(glm), glm, {})
        self.assertEqual(gp["estimate"]["setup_hours"], 4.2)
        # GLM-5.3-Flash's 18B active parameters give a real time estimate (not the 48 h no-estimate default)
        self.assertGreater(gp["estimate"]["hours"], 0)
        self.assertEqual(gp["estimate"]["time"]["flops"], 6 * 18e9 * gp["estimate"]["time"]["tokens"])
        self.assertFalse(any("active parameter count" in a for a in gp["estimate"]["assumptions"]))
        self.assertTrue(any("320B total / 18B active" in a for a in gp["estimate"]["assumptions"]))
        self.assertEqual(gp["timeout"], "24h")                          # tiny data: GLM's 24 h floor


# ---- the REAL huggingface_hub client against a local stub of the Hub ------------------------------------------------

def make_stub_hub_app(state: dict):
    """A FastAPI app answering the Hub endpoints huggingface_hub 2.8.0 calls for this provider, with the request and
    response shapes read from its source (hf_api.py, _commit_api.py, _jobs_api.py). State lives in `state`:
    repos {(type, id): {"private", "files": {path: bytes}, "sha"}}, jobs, logs, and every request seen."""
    import base64
    import hashlib

    from fastapi import FastAPI
    from fastapi.responses import JSONResponse, StreamingResponse

    app = FastAPI()

    @app.middleware("http")
    async def record(request, call_next):
        body = await request.body()
        state["requests"].append({"method": request.method, "path": request.url.path, "query": str(request.url.query),
                                  "headers": dict(request.headers), "body": body.decode("utf-8", "replace")})
        return await call_next(request)

    def url_of(request, rtype, rid):
        return f"{str(request.base_url).rstrip('/')}/{'datasets/' if rtype == 'dataset' else ''}{rid}"

    @app.get("/api/whoami-v2")
    def whoami():
        return {"name": "alice", "type": "user", "auth": {"accessToken": {"role": "write", "displayName": "t"}}}

    @app.get("/api/jobs/hardware")
    def hardware():
        return state["hardware"]

    @app.post("/api/repos/create")
    async def create(request: Request):
        p = await request.json()
        rtype, rid = p.get("type") or "model", f"{p.get('organization') or 'alice'}/{p['name']}"
        if (rtype, rid) in state["repos"]:
            return JSONResponse({"error": "You already created this repo", "url": url_of(request, rtype, rid)},
                                status_code=409)
        # 2.8.0 sends {"visibility": "private"}; releases before it sent {"private": true}
        state["repos"][(rtype, rid)] = {"private": bool(p.get("private")) or p.get("visibility") == "private",
                                        "files": {}, "sha": "0" * 40}
        return {"url": url_of(request, rtype, rid), "name": rid}

    @app.delete("/api/repos/delete")
    async def delete(request: Request):
        p = await request.json()
        rid = f"{p.get('organization') or 'alice'}/{p['name']}"
        if state["repos"].pop((p.get("type") or "model", rid), None) is None:
            return JSONResponse({"error": "Repository not found"}, status_code=404)
        return {}

    def bind(rtype):
        prefix = "/datasets" if rtype == "dataset" else ""

        def missing():
            return JSONResponse({"error": "Repository not found"}, status_code=404,
                                headers={"X-Error-Code": "RepoNotFound"})

        @app.get(f"/api/{rtype}s/{{ns}}/{{name}}")
        @app.get(f"/api/{rtype}s/{{ns}}/{{name}}/revision/{{rev}}")
        def repo_info(ns: str, name: str, rev: str = "main"):
            r = state["repos"].get((rtype, f"{ns}/{name}"))
            if r is None:
                return missing()
            return {"id": f"{ns}/{name}", "private": r["private"], "sha": r["sha"],
                    "lastModified": "2026-12-21T10:00:00.000Z", "siblings": [{"rfilename": f} for f in sorted(r["files"])],
                    "downloads": 0, "likes": 0, "tags": []}

        @app.get(f"/api/{rtype}s/{{ns}}/{{name}}/auth-check")
        def auth_check(ns: str, name: str):     # hf_api.py auth_check: 200 when readable, else 404 / 403 GatedRepo
            rid = f"{ns}/{name}"
            if rid in state.get("gated", ()):
                return JSONResponse({"error": "Access to this model is restricted"}, status_code=403,
                                    headers={"X-Error-Code": "GatedRepo"})
            if (rtype, rid) not in state["repos"]:
                return missing()
            return {}

        @app.get(f"/api/{rtype}s/{{ns}}/{{name}}/tree/{{rev}}")
        def tree(ns: str, name: str, rev: str):
            r = state["repos"].get((rtype, f"{ns}/{name}"))
            if r is None:
                return missing()
            return [{"type": "file", "path": f, "size": len(b), "oid": hashlib.sha1(b).hexdigest()}
                    for f, b in sorted(r["files"].items())]

        @app.post(f"/api/{rtype}s/{{ns}}/{{name}}/preupload/{{rev}}")
        async def preupload(ns: str, name: str, rev: str, request: Request):
            files = (await request.json())["files"]
            return {"files": [{"path": f["path"], "uploadMode": "regular", "shouldIgnore": False} for f in files]}

        @app.post(f"/api/{rtype}s/{{ns}}/{{name}}/commit/{{rev}}")
        async def commit(ns: str, name: str, rev: str, request: Request):
            r = state["repos"].get((rtype, f"{ns}/{name}"))
            if r is None:
                return missing()
            for line in (await request.body()).decode().splitlines():   # NDJSON: header, then one line per file
                item = json.loads(line) if line.strip() else {}
                if item.get("key") == "file":
                    r["files"][item["value"]["path"]] = base64.b64decode(item["value"]["content"])
                elif item.get("key") == "deletedFile":                    # _commit_api.py: CommitOperationDelete
                    r["files"].pop(item["value"]["path"], None)
            r["sha"] = hashlib.sha1(json.dumps(sorted(r["files"])).encode()).hexdigest()
            return {"commitUrl": f"{url_of(request, rtype, f'{ns}/{name}')}/commit/{r['sha']}", "commitOid": r["sha"]}

        @app.api_route(f"{prefix}/{{ns}}/{{name}}/resolve/{{rev}}/{{path:path}}", methods=["GET", "HEAD"])
        def resolve(ns: str, name: str, rev: str, path: str, request: Request):
            r = state["repos"].get((rtype, f"{ns}/{name}"))
            if r is None or path not in r["files"]:
                return JSONResponse({"error": "Entry not found"}, status_code=404,
                                    headers={"X-Error-Code": "EntryNotFound"})
            data = r["files"][path]
            headers = {"ETag": f'"{hashlib.sha1(data).hexdigest()}"', "X-Repo-Commit": r["sha"],
                       "Content-Length": str(len(data))}
            if request.method == "HEAD":
                return Response(status_code=200, headers=headers)
            return Response(content=data, headers=headers, media_type="application/octet-stream")

    bind("model")
    bind("dataset")

    def job_json(jid):
        j = state["jobs"][jid]
        spec = j["spec"]
        return {"id": jid, "createdAt": "2026-12-21T10:00:00.000Z", "dockerImage": spec.get("dockerImage"),
                "command": spec.get("command"), "arguments": [], "environment": spec.get("environment"),
                "secrets": {k: None for k in spec.get("secrets") or {}}, "flavor": spec.get("flavor"),
                "labels": spec.get("labels"), "status": {"stage": j["stage"], "message": None},
                "owner": {"id": "u1", "name": "alice", "type": "user"},
                "durations": {"schedulingSecs": 3, "runningSecs": 10, "totalSecs": 13}}

    @app.post("/api/jobs/{ns}")
    async def run_job(ns: str, request: Request):
        jid = f"68{len(state['jobs']):022d}"
        state["jobs"][jid] = {"spec": await request.json(), "stage": "SCHEDULING"}
        return job_json(jid)

    @app.get("/api/jobs/{ns}/{jid}")
    def inspect(ns: str, jid: str):
        return job_json(jid) if jid in state["jobs"] else JSONResponse({"error": "not found"}, status_code=404)

    @app.post("/api/jobs/{ns}/{jid}/cancel")
    def cancel(ns: str, jid: str):
        state["jobs"][jid]["stage"] = "CANCELED"
        return {}

    @app.get("/api/jobs/{ns}/{jid}/logs")
    def logs(ns: str, jid: str, tail: int | None = None):
        lines = state["logs"].get(jid, [])
        lines = lines[-tail:] if tail else lines
        start = datetime.now(timezone.utc).replace(microsecond=0)

        def events():   # server-sent events, as _stream_sse_events reads them; timestamps before the Date header
            for i, text in enumerate(lines):
                ts = (start - timedelta(minutes=5) + timedelta(seconds=i)).strftime("%Y-%m-%dT%H:%M:%S.000Z")
                yield f"data: {json.dumps({'data': text, 'timestamp': ts})}\n\n"
        return StreamingResponse(events(), media_type="text/event-stream")   # uvicorn adds the Date header

    return app


@unittest.skipUnless(HAVE_HUB and HAVE_SERVER, "needs huggingface_hub, which Periscope's test environment doesn't "
                                               "install; run this file with a Python that has it")
class RealHuggingFaceHubTests(unittest.TestCase):
    """The provider, the job's real bootstrap command and hf_job_entry.py, all driving the REAL huggingface_hub
    client (whatever version is installed; written against 2.8.0) against the local stub above. This checks the
    actual HTTP requests: privacy flags, the job spec, the token only ever in the Authorization header and the job's
    `secrets`, and the files that land in each repo."""

    @classmethod
    def setUpClass(cls):
        import socket
        import threading
        import time

        import uvicorn
        cls.state = {"repos": {("model", "Qwen/Qwen4-35B-A3B"): {"private": False, "files": {"config.json": b"{}"},
                                                             "sha": "1" * 40}},
                     "jobs": {}, "logs": {}, "requests": [], "hardware": HARDWARE}
        s = socket.socket()
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
        s.close()
        cls.server = uvicorn.Server(uvicorn.Config(make_stub_hub_app(cls.state), host="127.0.0.1", port=port,
                                                   log_level="warning"))
        threading.Thread(target=cls.server.run, daemon=True).start()
        for _ in range(400):
            if cls.server.started:
                break
            time.sleep(0.025)
        cls.url = f"http://127.0.0.1:{port}"
        cls.tmp = Path(tempfile.mkdtemp(prefix="hfjobs-real-"))
        cls.env = mock.patch.dict(os.environ, {"HF_HUB_DISABLE_TELEMETRY": "1", "HF_HUB_DISABLE_PROGRESS_BARS": "1",
                                               "HF_HOME": str(cls.tmp / "hfhome"),
                                               "PERISCOPE_DATA": str(cls.tmp / "periscope-data"),
                                               "NO_PROXY": "127.0.0.1,localhost", "no_proxy": "127.0.0.1,localhost"})
        cls.env.start()
        os.environ.pop("HF_TOKEN", None)

    @classmethod
    def tearDownClass(cls):
        cls.server.should_exit = True
        cls.env.stop()
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_whole_path_with_the_real_client(self):
        import subprocess
        creds = {"HF_TOKEN": TOKEN}
        p = HFJobsProvider(base_url=self.url)
        self.assertTrue(p.check(creds)["ok"])
        d = make_recipe(self.tmp, private=True)
        plan = p.plan(recipe_of(d), d, {"install_requirements": "never"})
        self.assertEqual((plan["hardware"], plan["hardware_source"]),
                         ("rtx-pro-6000x2", "the live list from Hugging Face (GET /api/jobs/hardware)"))
        job = p.submit(d, plan, creds, {"install_requirements": "never"})
        data_repo, adapter_repo = job["remote"]["dataset_repo"], job["remote"]["adapter_repo"]
        repos = self.state["repos"]
        self.assertTrue(repos[("dataset", data_repo)]["private"])
        self.assertTrue(repos[("model", adapter_repo)]["private"])
        self.assertEqual(sorted(repos[("dataset", data_repo)]["files"]),
                         ["data/prefs.jsonl", "data/train.jsonl",
                          "hf_job_entry.py", "periscope_job.json", "requirements-spark.txt", "train_lora.py"])
        spec = self.state["jobs"][job["job_id"]]["spec"]
        self.assertEqual(spec["secrets"], {"HF_TOKEN": TOKEN})
        self.assertEqual(spec["timeoutSeconds"], 6 * 3600)
        self.assertEqual((spec["flavor"], spec["dockerImage"]), ("rtx-pro-6000x2", "huggingface/trl"))
        self.assertEqual(p.status(job, creds)["state"], "queued")

        # Run the job's command as Hugging Face would ('python' in the image = this interpreter here).
        env = dict(os.environ, HF_TOKEN=TOKEN, HF_ENDPOINT=self.url, HF_JOB_GPU_COUNT="1", HF_JOB_ID=job["job_id"])
        env.update(spec["environment"])
        run = subprocess.run([sys.executable, *spec["command"][1:]], env=env, capture_output=True, text=True,
                             timeout=300)
        self.assertEqual(run.returncode, 0, run.stdout[-2000:] + run.stderr[-2000:])
        self.assertIn("[periscope] done", run.stdout)
        self.assertNotIn(BOOK_LINE, run.stdout + run.stderr)
        self.assertNotIn(TOKEN, run.stdout + run.stderr)
        self.assertEqual(sorted(repos[("model", adapter_repo)]["files"]),
                         ["adapter_config.json", "adapter_model.safetensors", "periscope-done.json",
                          "periscope-train.log", "train_manifest.json"])

        self.state["jobs"][job["job_id"]]["stage"] = "COMPLETED"
        self.assertEqual(p.status(job, creds)["state"], "succeeded")
        self.state["logs"][job["job_id"]] = ["===== Job started", *run.stdout.splitlines(), f"stray {TOKEN}"]
        logs = p.logs(job, creds, tail=3)
        self.assertEqual(len(logs.splitlines()), 3)
        self.assertIn("stray ***", logs)
        got = p.fetch(job, creds, self.tmp / "results")
        self.assertTrue((Path(got["adapter_dir"]) / "adapter_model.safetensors").is_file())
        self.assertEqual(got["target_modules"], ["o_proj", "q_proj", "v_proj"])
        self.assertEqual(got["marker"]["job_id"], job["job_id"])
        self.assertEqual(job["remote"]["created_repos"], [{"repo": data_repo, "type": "dataset"},
                                                          {"repo": adapter_repo, "type": "model"}])

        # The same recipe again: the real client's RepositoryNotFoundError / 409 decide the names.
        job2 = p.submit(d, p.plan(recipe_of(d), d, {"install_requirements": "never"}), creds,
                        {"install_requirements": "never"})
        self.assertEqual(job2["remote"]["dataset_repo"], f"{data_repo.rsplit('-data', 1)[0]}-2-data")
        self.assertTrue(repos[("dataset", job2["remote"]["dataset_repo"])]["private"])
        self.assertEqual(p.fetch(job2, creds, self.tmp / "results2")["adapter_dir"], None)   # nothing trained yet
        self.state["gated"] = {"Qwen/Qwen4-35B-A3B"}
        with self.assertRaises(HFJobsError) as cm:
            p.submit(d, p.plan(recipe_of(d), d, {}), creds, {})
        self.assertIn("accept its terms", str(cm.exception))
        self.state["gated"] = set()

        gone = p.forget(job, creds, {"delete_adapter": True})
        self.assertEqual(len(gone["deleted"]), 2)
        self.assertNotIn(("dataset", data_repo), repos)
        self.assertIn(("dataset", job2["remote"]["dataset_repo"]), repos)       # the other job's repos stay
        self.assertEqual(len(p.forget(job2, creds, {"delete_adapter": True})["deleted"]), 2)
        self.assertEqual(p.cancel(job, creds)["cancelled"], True)

        # The token on the wire: the Authorization header, and the job spec's `secrets` -- nowhere else.
        for q in self.state["requests"]:
            auth = q["headers"].get("authorization")
            self.assertIn(auth, (f"Bearer {TOKEN}", None), q["path"])
            body = q["body"]
            if q["path"].startswith("/api/jobs/") and q["method"] == "POST" and body:
                spec_body = json.loads(body)
                spec_body.pop("secrets", None)
                body = json.dumps(spec_body)
            rest = {k: v for k, v in q["headers"].items() if k != "authorization"}
            self.assertNotIn(TOKEN, body + q["path"] + q["query"] + json.dumps(rest), q["path"])
        for obj in (plan, job, got, gone, job2):
            self.assertNotIn(TOKEN, all_text(obj))


# ---- the timeout, tight flavors, other models' sizes, and what stays home ---------------------------------------

class TimeoutTests(Base):
    """The default timeout must not kill a run that is slower than the rough estimate: TIMEOUT_FACTOR x the estimate
    plus setup, never below the model's floor; options['timeout'] always wins; the plan shows the cap in dollars."""

    def plan_with_hours(self, d, hours, **opts):
        from periscope.packs import cloud_train
        real = cloud_train.estimate

        def slow(*a, **kw):
            got = real(*a, **kw)
            return {**got, "wall_hours": hours}
        with mock.patch.object(cloud_train, "estimate", slow):
            return self.plan(d, **opts)

    def test_default_is_three_times_the_estimate_plus_setup(self):
        d = make_recipe(self.tmp)
        plan = self.plan_with_hours(d, 3.0)
        self.assertEqual(plan["estimate"]["hours"], 3.0)
        self.assertEqual(plan["estimate"]["setup_hours"], 1.6)
        self.assertEqual(plan["timeout"], "11h")                     # ceil(3 x 3 + 1.6); the old rule gave 6h
        self.assertEqual(plan["timeout_hours"], 11)
        self.assertGreaterEqual(plan["timeout_hours"], 3 * plan["estimate"]["hours"])
        price = plan["estimate"]["usd_per_hour"]
        self.assertAlmostEqual(plan["max_cost_usd"], round(11 * price, 2))
        self.assertEqual(plan["estimate"]["max_usd"], plan["max_cost_usd"])
        self.assertEqual(plan["estimate"]["timeout_hours"], 11)
        self.assertIn("stops it at the timeout", plan["estimate"]["max_usd_note"])
        self.assertIn(f"the job stops after 11h, so it costs at most ~${plan['max_cost_usd']:,.2f}", plan["why"])
        self.assertTrue(any(n.startswith("The job stops after 11h (3 x the training estimate (3 h) plus setup "
                                         "(1.6 h)") and f"at most ~${plan['max_cost_usd']:,.2f}" in n
                            for n in plan["notes"]), plan["notes"])

    def test_per_model_floor(self):
        q = self.plan_with_hours(make_recipe(self.tmp), 0.2)
        self.assertEqual(q["timeout"], "6h")                         # Qwen4 16-bit LoRA: never below 6 h
        g = make_recipe(self.tmp, model="glm", base_hf="zai-org/GLM-5.3-Flash", slug="godot-glm")
        gp = self.plan_with_hours(g, 2.0)
        self.assertEqual(gp["timeout"], "24h")                       # GLM: never below 24 h
        self.assertEqual(gp["max_cost_usd"], round(24 * gp["estimate"]["usd_per_hour"], 2))
        long = self.plan_with_hours(g, 10.0)
        self.assertEqual(long["timeout"], f"{math.ceil(10 * 3 + long['estimate']['setup_hours'])}h")

    def test_your_timeout_wins(self):
        d = make_recipe(self.tmp)
        plan = self.plan_with_hours(d, 3.0, timeout="2h")
        self.assertEqual((plan["timeout"], plan["timeout_hours"], plan["timeout_from"]), ("2h", 2, "your choice"))
        self.assertAlmostEqual(plan["max_cost_usd"], round(2 * plan["estimate"]["usd_per_hour"], 2))
        secs = self.plan(d, timeout=5400)
        self.assertEqual((secs["timeout"], secs["timeout_hours"]), (5400, 1.5))
        bad = self.plan(d, timeout="soon")
        self.assertFalse(bad["supported"])
        self.assertIn("isn't a duration", bad["why"])
        job = self.p.submit(d, plan, self.creds, {"timeout": "2h"})
        self.assertEqual(next(kw for n, kw in self.hub.calls if n == "run_job")["timeout"], "2h")
        self.assertEqual(job["remote"]["timeout"], "2h")

    def test_default_timeout_rule(self):
        self.assertEqual(hf_jobs.default_timeout(1.0, 1.0, {})[0], "6h")       # unknown model: the 6 h floor
        self.assertEqual(hf_jobs.default_timeout(5.0, 1.0, {})[0], "16h")
        self.assertEqual(hf_jobs.default_timeout(None, 1.0, {})[0], "12h")
        self.assertEqual(hf_jobs.default_timeout(None, 1.0, hf_jobs.FAMILIES["glm"])[0], "48h")
        self.assertEqual(hf_jobs.default_timeout(1.0, 1.0, hf_jobs.FAMILIES["qwen4"], "90m"), ("90m", "your choice"))


class TightFlavorTests(Base):
    def test_room_to_spare_beats_a_cheaper_tight_flavor(self):
        rtx8 = hw("rtx-pro-6000x8", "RTX PRO 6000", 8, 768, 0.3667, "3800 GB")    # exactly the 768 GB GLM needs
        self.hub.hardware = HARDWARE + [rtx8]
        g = make_recipe(self.tmp, model="glm", base_hf="zai-org/GLM-5.3-Flash", slug="godot-glm")
        plan = self.plan(g)
        self.assertEqual(plan["hardware"], "h200x8")
        self.assertIn("rtx-pro-6000x8", [c["name"] for c in plan["candidates"]])
        self.assertFalse(any("Memory is tight" in n for n in plan["notes"]))
        self.hub.hardware = [h for h in HARDWARE if h["name"] != "h200x8"] + [rtx8]
        tight = self.plan(make_recipe(self.tmp, model="glm", base_hf="zai-org/GLM-5.3-Flash", slug="g2"))
        self.assertEqual(tight["hardware"], "rtx-pro-6000x8")                    # nothing else holds it
        self.assertTrue(any("Memory is tight on rtx-pro-6000x8" in n for n in tight["notes"]), tight["notes"])

    def test_qwen4_takes_the_tight_h200_only_when_nothing_has_room(self):
        self.hub.hardware = [h for h in HARDWARE if h["name"] in ("cpu-basic", "a100-large", "rtx-pro-6000", "h200",
                                                                  "a100x8")]
        plan = self.plan(make_recipe(self.tmp))
        self.assertEqual(plan["hardware"], "a100x8")             # 8 GPUs with room still beat a tight single H200
        self.hub.hardware = [h for h in HARDWARE if h["name"] in ("cpu-basic", "a100-large", "rtx-pro-6000", "h200")]
        tight = self.plan(make_recipe(self.tmp, slug="tight"))
        self.assertEqual(tight["hardware"], "h200")
        self.assertTrue(any("Memory is tight on h200" in n for n in tight["notes"]), tight["notes"])

    def test_another_glm_is_sized_by_its_own_weights(self):
        d = make_recipe(self.tmp, model="glm", base_hf="zai-org/GLM-4.6", slug="godot-glm46")
        plain = self.plan(d)
        self.assertTrue(any("The GPU sizing assumes GLM-5.3-Flash" in n for n in plain["notes"]))
        self.assertTrue(any("no time estimate" in a for a in plain["estimate"]["assumptions"]))  # not Flash's 18B
        sized = self.plan(d, weights_gb=710)
        self.assertEqual(sized["estimate"]["need_gb"], 852)                      # 710 GB x 1.2, not Flash's 768
        self.assertFalse(any("The GPU sizing assumes" in n for n in sized["notes"]))


class KeptHomeTests(Base):
    """data/manifest.json (pack names, book titles, "nothing was uploaded anywhere") and data/heldout.json never
    reach the Hub; the consent sentence and the ledger say exactly what went."""

    def test_the_hub_never_gets_the_manifest_or_the_heldout_tests(self):
        from periscope.packs import cloud_train as ct
        os.environ["HF_TOKEN"] = TOKEN
        d = make_recipe(self.tmp, private=True)
        (d / "data" / "heldout.json").write_text(json.dumps({"probes": ["HELDOUT-QUESTION-42"]}), encoding="utf-8")
        plan = ct.plan_job(d, "hf-jobs", {}, instance=self.p)
        sent = sorted(u["path"] for u in plan["consent"]["uploads"])
        self.assertNotIn("data/manifest.json", sent)
        self.assertNotIn("data/heldout.json", sent)
        self.assertEqual(plan["consent"]["kept_home"], ["data/heldout.json", "data/manifest.json"])
        self.assertIn("Kept on this machine, not sent: data/heldout.json, data/manifest.json.",
                      plan["consent"]["text"])
        rec = ct.submit_job(d, "hf-jobs", {}, ct.consent_for(plan, True, True), instance=self.p)
        remote = self.hub._dir("dataset", rec["remote"]["dataset_repo"])
        names = sorted(p.relative_to(remote).as_posix() for p in remote.rglob("*") if p.is_file())
        self.assertEqual(names, ["data/prefs.jsonl", "data/train.jsonl", "hf_job_entry.py", "periscope_job.json",
                                 "requirements-spark.txt", "train_lora.py"])
        blob = "\n".join(p.read_text(errors="replace") for p in remote.rglob("*") if p.is_file())
        for secret in (MANIFEST_BOOK, MANIFEST_PACK, MANIFEST_LOCAL_ONLY, "HELDOUT-QUESTION-42"):
            self.assertNotIn(secret, blob)
        entry = ct.read_ledger(d)["uploads"][-1]
        self.assertEqual(sorted(f["path"] for f in entry["files"]), sent)
        self.assertEqual(entry["kept_home"], ["data/heldout.json", "data/manifest.json"])
        self.assertEqual(sorted(u["repo_path"] for u in rec["remote"]["uploaded"]), names)


if __name__ == "__main__":
    unittest.main()
