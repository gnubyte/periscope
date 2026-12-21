"""Hugging Face Jobs: train a Periscope LoRA recipe on GPUs rented from Hugging Face ('hf-jobs', key HF_TOKEN).

    from periscope.packs.cloud_providers.hf_jobs import HFJobsProvider
    hf = HFJobsProvider()
    plan = hf.plan(json.loads((recipe / "recipe.json").read_text()), recipe, {"base_model_id": "Qwen/Qwen4-35B-A3B"})
    job = hf.submit(recipe, plan, {"HF_TOKEN": "hf_..."}, {})          # normally through cloud_train.submit_job
    hf.status(job, creds)["state"]   # queued | running | succeeded | failed | cancelled
    hf.fetch(job, creds, recipe / "cloud" / "results" / f"hf-jobs-{job['job_id']}")
    hf.forget(job, creds)            # deletes the private dataset repo holding your data

**Implemented from the huggingface_hub source and Hugging Face's docs; not yet run against the real service.** The
calls follow huggingface_hub v2.8.0 (tag v2.8.0, commit 50c3c02af95b705e7e0a56cca35aaf9b7b49de62, 2026-12-17):

- src/huggingface_hub/hf_api.py: `HfApi.run_job` (POST {endpoint}/api/jobs/{namespace}; image, command, env,
  secrets, flavor, timeout, labels, name), `inspect_job` (GET .../{job_id}), `fetch_job_logs` (GET .../{job_id}/logs,
  server-sent events; `follow` since 1.6, `tail` since 2.0), `cancel_job` (POST .../{job_id}/cancel),
  `list_jobs_hardware` (GET /api/jobs/hardware; since 1.4), `whoami`, `create_repo` ("`private` is ignored if the
  repo already exists", so privacy is checked again with `repo_info`), `upload_folder`, `snapshot_download`,
  `delete_repo`. There is no call to delete a job or its logs.
- src/huggingface_hub/_jobs_api.py: `JobStage` (SCHEDULING, RUNNING, COMPLETED, ERROR, CANCELED, DELETED),
  `JobHardwareInfo` / `JobAccelerator` (`vram` is the flavor's total: the CLI prints "2x H200 (282 GB)").
- docs/source/en/guides/jobs.md: the hardware table (copied below as the fallback list), "secrets ... will be
  encrypted server side", the 30-minute default timeout, the HF_JOB_* variables inside a job, "Jobs are available to
  any user or organization with a positive credit balance".
- huggingface/trl docs/source/jobs_training.md (commit 46475dcdfb19148b8b207f85146d0d6ac7ded942): "A flavor with
  several GPUs ... use `hf jobs run` ... with the huggingface/trl image, which has TRL and Accelerate installed",
  and own training code "runs the same way on Jobs, as long as the image has the packages it needs".

Why `run_job` with the huggingface/trl image and not `run_uv_job`: `run_uv_job` with a local script uploads it to an
extra bucket (`<you>/jobs-artifacts`, `_upload_scripts_to_bucket`) that Periscope would have to track and delete,
and it starts from a bare Python image where torch and TRL are installed on every run. `run_job` with
`huggingface/trl` (CUDA 13, TRL, PEFT, Accelerate preinstalled, per trl's docker/trl/Dockerfile) runs our own entry
script (hf_job_entry.py) shipped inside the same private dataset repo as the data, so there is exactly one place your
files go, and `forget` deletes it.

What happens, step by step:

1. `plan` reads the recipe, works out the base model's Hugging Face id, how much GPU memory a 16-bit LoRA of it needs
   (cloud_train.estimate's rule, the same figure the 'ssh' provider uses: parameters on the GPU x 2 bytes x 1.2, so
   Qwen4 35B-A3B ~134 GB, all ~56B of it counted since train_lora.py loads its ~20.5B Per-Layer N-gram Embedding
   (PLE) table onto the GPU too, or ~84 GB for the ~35B main parameters with ple_offload=True when your trainer
   keeps that table off the GPU; GLM-5.3-Flash ~768 GB; 4-bit QLoRA isn't used because Unsloth doesn't support it
   for MoE models), reads Hugging Face's flavor list (the live one when it can, else the table below, and says
   which) and picks the flavor: enough total GPU memory and disk, then one with at least 5% to spare over one that
   is merely tight (the 'ssh' provider's "fits" / "tight" line), then the fewest GPUs (one process spreads less),
   then the lowest price, then the least memory. So Qwen4 gets a 2-GPU flavor with room (rtx-pro-6000x2 in the
   table below) ahead of one H200, which holds ~134 GB with under 5% to spare, and with ple_offload one 96 GB
   rtx-pro-6000. Flavors Hugging Face reports as 'not_available' are tried last. No flavor big enough ->
   unsupported, with the reason and a pointer to the 'ssh' provider (any rented box). It estimates the training
   time (cloud_train.estimate, 6 x active parameters x tokens: Qwen4 ~3.8B active, GLM-5.3-Flash 18B active) and
   sets a forgiving timeout (TIMEOUT_FACTOR x that estimate plus setup, never below the model's
   floor: 6 h for Qwen4, 24 h for GLM), so a slower-than-estimated run isn't killed near the end; the plan shows the
   timeout and the most it can then cost. It lists every file that would leave the machine, its size and sha256;
   the job settings file it generates (periscope_job.json) is written to <data>/cloud/hf-jobs/job-configs/<sha>/
   first, so the consent and the uploads ledger hash the exact bytes that are sent.
2. Every submission gets its OWN pair of private repos, so two jobs never share files and `forget` never touches
   another job's (or your own) repos: '<you>/periscope-<slug>-data' and '<you>/periscope-<slug>-adapter' for the
   first run, then '<you>/periscope-<slug>-2-data' / '-2-adapter' and so on. `plan` asks the Hub which run number
   is free (only "repository not found" counts as free: any other error means "can't tell"); names you choose with
   dataset_repo / adapter_repo must not exist yet.
3. `submit` (only after cloud_train has the consent) checks the token can read the base model (`auth_check`, which
   also catches a gated model whose terms you haven't accepted), creates both repos with create_repo(exist_ok=False)
   so "Periscope created it" comes from the server's answer (a 409 means it already exists: submit stops), checks
   they really are private, uploads data/ (except data/heldout.json, data/dropped.jsonl and data/manifest.json,
   which training never reads: the held-out tests stay here for 'lora eval', and the manifest's pack names, book
   titles and "nothing was uploaded" note stay with you), train_lora.py, the requirements file, hf_job_entry.py and
   periscope_job.json (the only metadata the job needs: base model id, repo names, train_lora.py arguments), and
   starts the job with HF_TOKEN as a job SECRET (never in the command or env text) and a timeout. If anything fails after a repo was created, it deletes the repos it created in that call, and only those.
4. Inside the job, hf_job_entry.py downloads the dataset repo, installs the requirements, runs train_lora.py with
   the recipe's own training command (recipe.json commands.train, with --base, --data/--val/--prefs and --out
   pointed at the job's copies), and uploads the adapter to the private model repo (replacing whatever an earlier
   attempt left there), then a done marker naming the job id.
5. `status` / `logs` / `cancel` map to inspect_job / fetch_job_logs / cancel_job; `fetch` downloads the adapter repo
   into the results folder and accepts it only when the done marker names THIS job and every file matches the
   marker's sha256; `forget` deletes the repos this job's submit created (the dataset repo; the adapter repo too
   with delete_adapter=True). A repo it didn't create (job records from before this rule) is never deleted: only
   the files this job uploaded to it are removed, and the repo is listed under "kept".

Credentials: the token is handed to HfApi once (HfApi(token=...)) and to run_job as the HF_TOKEN secret; it is never
written to job records, plans, logs or error messages (all text from Hugging Face is scrubbed of it).
"""
from __future__ import annotations

import glob
import hashlib
import inspect
import json
import math
import os
import re
import shlex
import shutil
import tempfile
from datetime import datetime, timezone
from pathlib import Path

from . import register

SOURCE = {"package": "huggingface_hub", "tag": "v2.8.0", "commit": "50c3c02af95b705e7e0a56cca35aaf9b7b49de62",
          "files": ["src/huggingface_hub/hf_api.py", "src/huggingface_hub/_jobs_api.py",
                    "docs/source/en/guides/jobs.md"]}
STATUS_LABEL = "implemented from docs, not yet run against the real service"
DEFAULT_IMAGE = "huggingface/trl"
ENTRY_FILE = Path(__file__).with_name("hf_job_entry.py")
CONFIG_NAME = "periscope_job.json"
CONFIG_FORMAT = "periscope-hf-job/1"
DONE_NAME = "periscope-done.json"
LOG_NAME = "periscope-train.log"
KEEP_IMAGE_PACKAGES = ["torch", "torchvision", "torchaudio", "triton"]
REQUIREMENTS_ORDER = ("requirements-cloud.txt", "requirements-gpu.txt", "requirements.txt", "requirements-spark.txt")
# 16-bit weights x this = GPU memory a LoRA run needs (activations, LoRA + optimizer, CUDA): cloud_train's
# MEMORY_OVERHEAD, so this provider, the 'ssh' provider and cloud_train.estimate give the same figure.
HEADROOM = 1.2
#: A flavor "fits" when the need is at most this share of its GPU memory; above it (up to all of it) it is only
#: "tight" and chosen when nothing fits. The same line as ssh.gpu_fit.
TIGHT_SHARE = 0.95
DISK_EXTRA_GB = 50         # disk beyond the weights: image, recipe, checkpoints, the adapter
#: The default timeout: this many times the training estimate, plus setup, never below the model's floor. LoRA on
#: an MoE model often runs well below the 30% utilization the estimate assumes (routing, small expert matrices), so
#: the estimate can be several times too short; a timeout that kills the run near the end wastes the whole bill.
TIMEOUT_FACTOR = 3
DEFAULT_TIMEOUT_FLOOR_H = 6     # floor for a model Periscope has no figures for
DEFAULT_TIMEOUT_H = 12          # when there's no time estimate at all and the model is unknown
MAX_RUNS = 100             # run numbers plan/submit try for a recipe's repo names before saying "forget old jobs"
#: Names the job's own files take at the top of the dataset repo; a requirements file can't use them.
RESERVED_REPO_PATHS = ("train_lora.py", "hf_job_entry.py", CONFIG_NAME, "data")
#: Base models published in block FP8: train_lora.py loads them with --dequantize-fp8 (FineGrainedFP8Config).
FP8_RELEASES = ("zai-org/GLM-5.3-Flash",)

#: Job stages (huggingface_hub _jobs_api.JobStage) -> the states cloud_train uses.
STATES = {"SCHEDULING": "queued", "RUNNING": "running", "COMPLETED": "succeeded", "ERROR": "failed",
          "CANCELED": "cancelled", "DELETED": "cancelled"}
TERMINAL = {"COMPLETED", "ERROR", "CANCELED", "DELETED"}

#: What Periscope knows about the two models it ships recipes for (cloud_train.MODEL_FACTS has the same ids and
#: parameter counts; engine/tests/cloud_train_test.py ModelFactsTest keeps them equal):
#: - Qwen4 35B-A3B: Hugging Face repo Qwen/Qwen4-35B-A3B. Hugging Face's Qwen4 post
#:   (https://raw.githubusercontent.com/huggingface/blog/main/qwen4.md): ~35B main parameters with ~3.8B active per
#:   token, plus ~20.5B Per-Layer N-gram Embedding (PLE) parameters, ~56B in total; its vLLM / SGLang recipes serve
#:   the BF16 checkpoint (~112 GB) on one H200 141GB. Apache-2.0, released 2026-12-04 with day-0 Transformers
#:   support; GGUFs at ggml-org/Qwen4-35B-A3B-GGUF.
#: - GLM-5.3-Flash: Hugging Face repo zai-org/GLM-5.3-Flash, 320B total / 18B active parameters (Z.ai's docs,
#:   https://docs.z.ai/guides/vlm/glm-5.3-flash.md, and https://huggingface.co/zai-org/GLM-5.3-Flash; vLLM's recipe,
#:   https://recipes.vllm.ai/zai-org/GLM-5.3-Flash, says ~321B / 18B and that the default checkpoint is FP8).
#: need_gb is the GPU memory for a 16-bit LoRA: total parameters x 2 bytes x 1.2 (cloud_train.estimate's formula; the
#: memory counts every parameter on the GPU, the time only the active ones). need_gb_ple_offload is the same for the
#: main parameters alone, with the option ple_offload (the trainer keeps the PLE table off the GPU); only a model
#: with a PLE table (params_ple > 0) has one. weights_gb (the bf16 checkpoint, PLE table included) sizes the disk.
#: timeout_floor_h is the least the default timeout gives a run; timeout_h is the default when there's no time
#: estimate at all.
FAMILIES = {
    "qwen4": {"title": "Qwen4 35B-A3B", "weights_gb": 112, "need_gb": 134, "need_gb_ple_offload": 84,
              "params_total": 56e9, "params_active": 3.8e9, "params_main": 35e9, "params_ple": 20.5e9,
              "timeout_floor_h": 6, "timeout_h": 12, "suggest": "Qwen/Qwen4-35B-A3B",
              "rent": "a machine with one H200 (141 GB), two 80 GB GPUs or a B200",
              "need_basis": "56B parameters (35B main + the 20.5B Per-Layer N-gram Embedding table, frozen but loaded "
                            "onto the GPU by train_lora.py) x 2 bytes (bf16) x 1.2 overhead = 134 GB "
                            "(cloud_train.estimate's formula)",
              "need_basis_ple_offload": "35B main parameters x 2 bytes (bf16) x 1.2 overhead = 84 GB "
                                        "(cloud_train.estimate's formula with ple_offload: the 20.5B-parameter PLE "
                                        "table is taken to stay off the GPU)",
              "note": ("Qwen4 adapters that touch only attention come back to the Spark through llama.cpp "
                       "(convert_lora_to_gguf, then 'lora fuse' for the fused attn_qkv_gate tensor); an adapter on "
                       "routed experts can't be converted (llama.cpp issue #34019) and goes the merge route.")},
    "glm": {"title": "GLM-5.3-Flash", "weights_gb": 640, "need_gb": 768, "params_total": 320e9,
            "params_active": 18e9, "params_main": 320e9, "params_ple": 0, "timeout_floor_h": 24, "timeout_h": 48,
            "suggest": "zai-org/GLM-5.3-Flash", "rent": "a bigger machine (8x H200/B200 class)",
            "need_basis": "320B parameters x 2 bytes (bf16) x 1.2 overhead = 768 GB (cloud_train.estimate's "
                          "formula; all 320B count for memory, only the 18B active ones for time)",
            "note": ("GLM adapters always come back through 'lora merge', then 'lora exl3-command', then the GLM Spark "
                     "repo's 'scripts/variant.sh use'. zai-org/GLM-5.3-Flash is published in block FP8: a 16-bit LoRA "
                     "needs bf16 weights (~640 GB), so with that base the job passes train_lora.py --dequantize-fp8 "
                     "(transformers' FineGrainedFP8Config(dequantize=True), not yet verified on GLM); give a bf16 "
                     "repo id as base_model_id if you have one.")},
}

#: Fallback flavor list: the hardware table in huggingface_hub v2.8.0 docs/source/en/guides/jobs.md (generated from
#: `hf jobs hardware` on 2026-12-17). (name, accelerator model, count, total GPU GB, disk GB, USD per hour)
BUILTIN_HARDWARE = [
    ("cpu-basic", None, 0, 0, 50, 0.01), ("cpu-upgrade", None, 0, 0, 50, 0.03),
    ("cpu-performance", None, 0, 0, 1024, 1.90), ("cpu-xl", None, 0, 0, 1000, 1.00),
    ("t4-small", "T4", 1, 16, 50, 0.40), ("t4-medium", "T4", 1, 16, 100, 0.60),
    ("a10g-small", "A10G", 1, 24, 110, 1.00), ("a10g-large", "A10G", 1, 24, 200, 1.50),
    ("a10g-largex2", "A10G", 2, 48, 1000, 3.00), ("a10g-largex4", "A10G", 4, 96, 2000, 5.00),
    ("a100-large", "A100", 1, 80, 1000, 2.50), ("a100x4", "A100", 4, 320, 4000, 10.00),
    ("a100x8", "A100", 8, 640, 8000, 20.00),
    ("h200", "H200", 1, 141, 3000, 5.00), ("h200x2", "H200", 2, 282, 6000, 10.00),
    ("h200x4", "H200", 4, 564, 12000, 20.00), ("h200x8", "H200", 8, 1128, 24000, 40.00),
    ("rtx-pro-6000", "RTX PRO 6000", 1, 96, 475, 2.75), ("rtx-pro-6000x2", "RTX PRO 6000", 2, 192, 950, 5.50),
    ("rtx-pro-6000x4", "RTX PRO 6000", 4, 384, 1900, 11.00), ("rtx-pro-6000x8", "RTX PRO 6000", 8, 768, 3800, 22.00),
    ("l4x1", "L4", 1, 24, 400, 0.80), ("l4x4", "L4", 4, 96, 3200, 3.80),
    ("l40sx1", "L40S", 1, 48, 380, 1.80), ("l40sx4", "L40S", 4, 192, 3200, 8.30),
    ("l40sx8", "L40S", 8, 384, 6500, 23.50),
]
BUILTIN_SOURCE = "the hardware table in huggingface_hub v2.8.0's Jobs guide (generated 2026-12-17)"

#: Files of the recipe's data/ that train_lora.py never reads, so they are never uploaded: the held-out tests (kept
#: here so 'lora eval' stays fair and the test questions stay private), the rows the export left out, and the
#: export's manifest (pack names, book titles, and a "nothing was uploaded anywhere" note that uploading would make
#: untrue). cloud_train.HOME_ONLY_FILES refuses a plan that sends any of them, as a second lock.
LOCAL_DATA_FILES = {"data/heldout.json": "the held-out tests ('lora eval' uses them here; training never reads them)",
                    "data/dropped.jsonl": "the rows the export left out of training (training never reads them)",
                    "data/manifest.json": "the export's manifest: pack names, book titles and its note that nothing "
                                          "was uploaded (training never reads it)"}

# The job's command: fetch hf_job_entry.py from the private dataset repo and run it. huggingface_hub reads HF_TOKEN
# (the job secret) from the environment, so the token appears nowhere in the command.
BOOTSTRAP = (
    "import os, subprocess, sys\n"
    "try:\n"
    "    import huggingface_hub\n"
    "except ImportError:\n"
    "    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q', 'huggingface_hub'])\n"
    "from huggingface_hub import hf_hub_download\n"
    "entry = hf_hub_download(repo_id=sys.argv[1], repo_type='dataset', filename='hf_job_entry.py')\n"
    "sys.exit(subprocess.call([sys.executable, entry, '--dataset-repo', sys.argv[1]]))\n"
)

_REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,95}/[A-Za-z0-9][A-Za-z0-9._-]{0,95}$")
_TOKEN_RE = re.compile(r"hf_[A-Za-z0-9]{16,}")
_GB = re.compile(r"([\d.]+)\s*([KMGT]i?B)", re.I)


class HFJobsError(RuntimeError):
    """A Hugging Face call failed; the message is plain English and never contains the token."""


def scrub(text, *secrets) -> str:
    """`text` with each secret (and anything shaped like a Hugging Face token) replaced by ***."""
    s = str(text)
    for sec in secrets:
        if sec:
            s = s.replace(str(sec), "***")
    return _TOKEN_RE.sub("hf_***", s)


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _get(obj, *names, default=None):
    """First present attribute / key among `names` (objects from huggingface_hub, or plain dicts from tests/JSON)."""
    for n in names:
        if isinstance(obj, dict):
            if obj.get(n) is not None:
                return obj[n]
        elif getattr(obj, n, None) is not None:
            return getattr(obj, n)
    return default


def _gb(text) -> float | None:
    """'141 GB' -> 141.0, '1.5 TB' -> 1536.0; numbers pass through; None when unreadable."""
    if text is None:
        return None
    if isinstance(text, (int, float)):
        return float(text)
    m = _GB.search(str(text))
    if not m:
        return None
    unit = m.group(2).upper().replace("I", "")
    return float(m.group(1)) * {"KB": 1 / 1024 / 1024, "MB": 1 / 1024, "GB": 1, "TB": 1024}[unit]


def _accepts(fn, name: str) -> bool:
    """Whether callable `fn` takes keyword `name` (older huggingface_hub releases lack some)."""
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return True
    return name in params or any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())


def _call(fn, **kwargs):
    """Call `fn` with only the keywords it accepts (labels/name/follow/tail arrived in later releases)."""
    return fn(**{k: v for k, v in kwargs.items() if v is not None and _accepts(fn, k)})


def _slug(text: str) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", str(text).lower()).strip("-")
    return (s or "recipe")[:60].strip("-")


def _class_names(e) -> set[str]:
    return {c.__name__ for c in type(e).__mro__}


def _http_status(e) -> int | None:
    """The HTTP status of a huggingface_hub error (HfHubHTTPError.response.status_code), or None."""
    code = getattr(getattr(e, "response", None), "status_code", None)
    if code is None:
        code = getattr(e, "status_code", None)
    try:
        return int(code) if code is not None else None
    except (TypeError, ValueError):
        return None


def _is_gated(e) -> bool:
    return "GatedRepoError" in _class_names(e)


def _is_not_found(e) -> bool:
    """Hugging Face said the repo isn't there: huggingface_hub's RepositoryNotFoundError, or an HTTP 404. Nothing
    else counts: a 429, a 5xx or a timeout means "can't tell", never "doesn't exist". (GatedRepoError subclasses
    RepositoryNotFoundError in huggingface_hub, but a gated repo exists.)"""
    if _is_gated(e):
        return False
    return "RepositoryNotFoundError" in _class_names(e) or _http_status(e) == 404


def _is_conflict(e) -> bool:
    """create_repo(exist_ok=False) on a repo that exists: HTTP 409 (hf_api.py create_repo re-raises it)."""
    return _http_status(e) == 409 or bool(re.search(r"\b409\b", str(e)))


def run_repo_names(slug: str, run: int) -> tuple[str, str]:
    """(dataset repo name, adapter repo name) for run number `run` of a recipe: run 1 is 'periscope-<slug>-data' /
    '-adapter', later runs 'periscope-<slug>-<run>-data' / '-adapter'. Each submission gets the first run number
    whose two repos don't exist yet."""
    stem = f"periscope-{slug}" if run <= 1 else f"periscope-{slug}-{run}"
    return f"{stem}-data", f"{stem}-adapter"


def _data_root() -> Path:
    """Periscope's data folder: $PERISCOPE_DATA, else ~/.periscope (the same rule as cloud_train.data_dir)."""
    return Path(os.environ.get("PERISCOPE_DATA") or Path.home() / ".periscope").expanduser()


def config_bytes(cfg: dict) -> bytes:
    """periscope_job.json's exact bytes (sorted keys: the same settings always give the same bytes and sha256)."""
    return (json.dumps(cfg, indent=1, sort_keys=True, ensure_ascii=False) + "\n").encode("utf-8")


def write_job_config(cfg: dict) -> Path:
    """Write periscope_job.json to <data>/cloud/hf-jobs/job-configs/<first 16 hex of its sha256>/ and return the
    path. The folder is named after the content, so planning twice gives the same path and hash (cloud_train's
    consent check compares both), and you can open the file to read exactly what would be sent."""
    data = config_bytes(cfg)
    path = _data_root() / "cloud" / "hf-jobs" / "job-configs" / _sha256_bytes(data)[:16] / CONFIG_NAME
    if not (path.is_file() and path.read_bytes() == data):
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
        tmp.write_bytes(data)
        os.replace(tmp, path)
    return path


def normalize_flavor(hw) -> dict:
    """One flavor as {"name", "gpu", "gpus", "gpu_memory_gb" (total), "disk_gb", "usd_per_hour", "availability"},
    from a huggingface_hub JobHardwareInfo, its raw JSON (camelCase) or a BUILTIN_HARDWARE row."""
    if isinstance(hw, tuple):
        name, model, count, vram, disk, usd = hw
        return {"name": name, "gpu": model, "gpus": count, "gpu_memory_gb": float(vram), "disk_gb": float(disk),
                "usd_per_hour": usd, "availability": None}
    acc = _get(hw, "accelerator")
    gpus, model, vram = 0, None, 0.0
    if acc:
        model = _get(acc, "model")
        try:
            gpus = int(str(_get(acc, "quantity", default="1")).strip() or 1)
        except ValueError:
            gpus = 1
        vram = _gb(_get(acc, "vram")) or 0.0
    cost = _get(hw, "unit_cost_usd", "unitCostUSD")
    if cost is None and _get(hw, "unit_cost_micro_usd", "unitCostMicroUSD") is not None:
        cost = _get(hw, "unit_cost_micro_usd", "unitCostMicroUSD") / 1e6
    unit = str(_get(hw, "unit_label", "unitLabel", default="minute")).lower()
    per_hour = None
    if cost is not None:
        per_hour = round(float(cost) * {"second": 3600, "minute": 60, "hour": 1}.get(unit, 60), 4)
    return {"name": _get(hw, "name"), "gpu": model, "gpus": gpus, "gpu_memory_gb": vram,
            "disk_gb": _gb(_get(hw, "ephemeral_storage", "ephemeralStorage")), "usd_per_hour": per_hour,
            "availability": _get(hw, "availability")}


def ple_offload_option(options: dict) -> bool:
    """options["ple_offload"] as a bool (it may arrive as text from a command line or a form); ValueError for
    anything that isn't clearly on or off, so a typo never shrinks the memory figure."""
    v = (options or {}).get("ple_offload")
    if v is None or v == "" or isinstance(v, bool):
        return bool(v)
    if isinstance(v, (int, float)) and v in (0, 1):
        return bool(v)
    word = str(v).strip().lower()
    if word in ("1", "true", "yes", "on"):
        return True
    if word in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"ple_offload must be true or false, not {v!r}")


def is_tight(flavor: dict, need_gb: float | None) -> bool:
    """True when `flavor` holds need_gb with less than 5% to spare (need > TIGHT_SHARE x its GPU memory)."""
    return bool(need_gb) and float(need_gb) > TIGHT_SHARE * float(flavor["gpu_memory_gb"] or 0)


def choose_flavor(flavors: list[dict], need_gb: float, disk_gb: float | None = None, gpus: int | None = None):
    """(best, fitting) among normalized flavors: total GPU memory >= need_gb, disk >= disk_gb when known, and
    exactly `gpus` GPUs when asked. Ranked: available before 'not_available', then room to spare before tight
    (is_tight: under 5% left, as the 'ssh' provider's gpu_fit calls it), then fewest GPUs, then cheapest per hour,
    then least memory, then name (so the choice is deterministic)."""
    fits = [f for f in flavors if f["gpus"] and f["gpu_memory_gb"] >= need_gb
            and (disk_gb is None or f["disk_gb"] is None or f["disk_gb"] >= disk_gb)
            and (gpus is None or f["gpus"] == gpus)]
    fits.sort(key=lambda f: (f.get("availability") == "not_available", is_tight(f, need_gb), f["gpus"],
                             f["usd_per_hour"] if f["usd_per_hour"] is not None else math.inf,
                             f["gpu_memory_gb"], f["name"]))
    return (fits[0] if fits else None), fits


def _family(recipe: dict, base_id: str | None) -> str | None:
    for key in ("model", "family", "model_family"):
        v = str(recipe.get(key) or "").lower()
        if v.startswith("qwen4"):
            return "qwen4"
        if v.startswith("glm"):
            return "glm"
    text = (base_id or "").lower() + " " + str(recipe.get("base_hf") or "").lower()
    if "qwen4" in text:
        return "qwen4"
    if "glm" in text:
        return "glm"
    return None


def _repo_id_from_local(path: Path) -> str | None:
    """A Hugging Face id for a local model folder: its config.json '_name_or_path', or the hub cache layout
    '.../models--OWNER--NAME/snapshots/<sha>'."""
    m = re.search(r"models--([^/\\]+?)--([^/\\]+)", str(path))
    if m and _REPO_ID.match(f"{m.group(1)}/{m.group(2)}"):
        return f"{m.group(1)}/{m.group(2)}"
    cfg = path / "config.json"
    if cfg.is_file():
        try:
            name = json.loads(cfg.read_text(encoding="utf-8")).get("_name_or_path")
        except (ValueError, OSError):
            name = None
        if isinstance(name, str) and _REPO_ID.match(name) and not Path(name).exists():
            return name
    return None


def resolve_base(recipe: dict, options: dict) -> tuple[str | None, str]:
    """(Hugging Face repo id of the base model or None, where it came from)."""
    if options.get("base_model_id"):
        return str(options["base_model_id"]), "options"
    base = recipe.get("base_hf")
    if not base and isinstance(recipe.get("base"), dict):
        base = recipe["base"].get("hf")
    for cand, where in ((recipe.get("base_model_id"), "recipe base_model_id"), (base, "recipe base_hf")):
        if not cand:
            continue
        cand = str(cand)
        p = Path(cand).expanduser()
        if p.exists():
            rid = _repo_id_from_local(p)
            if rid:
                return rid, f"{where} folder ({p}) names it"
            continue
        if _REPO_ID.match(cand):
            return cand, where
    return None, "nowhere"


def _recipe_hparams(recipe: dict) -> list[str]:
    """train_lora.py flags from the recipe's training settings (recipe['train'], ['lora'] or ['hyperparameters'])."""
    flags = {"r": "--r", "rank": "--r", "alpha": "--alpha", "lora_alpha": "--alpha", "dropout": "--dropout",
             "targets": "--targets", "lr": "--lr", "learning_rate": "--lr", "epochs": "--epochs",
             "max_steps": "--max-steps", "max_seq": "--max-seq", "max_seq_len": "--max-seq", "batch": "--batch",
             "grad_accum": "--grad-accum", "warmup": "--warmup", "seed": "--seed", "train_on": "--train-on",
             "thinking": "--thinking", "optim": "--optim"}
    switches = {"allow_experts": "--allow-experts", "trust_remote_code": "--trust-remote-code"}
    out, seen = [], set()
    for section in ("train", "lora", "hyperparameters"):
        sec = recipe.get(section)
        if not isinstance(sec, dict):
            continue
        for key, val in sec.items():
            flag = flags.get(key)
            if flag and flag not in seen and val is not None and not isinstance(val, (dict, list)):
                out += [flag, str(val)]
                seen.add(flag)
            elif key in switches and val is True and switches[key] not in seen:
                out.append(switches[key])
                seen.add(switches[key])
        extra = sec.get("extra_args")
        if isinstance(extra, list):
            out += [str(a) for a in extra]
    return out


def _nonempty(path: Path) -> bool:
    return path.is_file() and path.stat().st_size > 0


#: train_lora.py's data flags: their values are files in the recipe's data/ folder.
_DATA_FLAGS = ("--data", "--val", "--prefs")
_SHELL_OPERATORS = ("|", "||", "&&", ";", "&", ">", ">>", "<", "2>", "2>&1", "|&")


def _args_from_command(cmd, base_id: str | None) -> tuple[list[str] | None, list[str], str | None]:
    """train_lora.py's arguments for the job, from the recipe's own training command (a string, as lora_recipe.py
    writes commands.train). Only what must change in the job changes: --base becomes {base_model}, --data / --val /
    --prefs under data/ become {data_dir}/..., --out becomes {out_dir}, --offline is dropped (the job downloads the
    base model), --dequantize-fp8 is kept only while the base is still the one the command named (or an FP8
    release). Every other flag passes through as written. Returns (args or None, notes, why it couldn't be used)."""
    try:
        toks = shlex.split(str(cmd))
    except ValueError as e:
        return None, [], f"it isn't a valid shell command ({e})"
    at = next((i for i, t in enumerate(toks) if t == "train_lora.py" or t.endswith("/train_lora.py")), None)
    if at is None:
        return None, [], "it doesn't run train_lora.py"
    rest, out, notes = toks[at + 1:], [], []
    cmd_base = None
    i = 0
    while i < len(rest):
        tok = rest[i]
        if tok in _SHELL_OPERATORS:
            notes.append(f"the part of the command after '{tok}' is shell plumbing, not train_lora.py arguments: "
                         f"left out")
            break
        flag, has_eq, inline = tok.partition("=") if tok.startswith("--") else (tok, "", "")

        def value():
            nonlocal i
            if has_eq:
                return inline
            i += 1
            return rest[i] if i < len(rest) else ""

        if flag == "--gguf":
            return None, [], "it trains on a local GGUF file (route gguf), which a Hugging Face Job can't read"
        if flag == "--base":
            cmd_base = value()
            out += ["--base", "{base_model}"]
        elif flag in _DATA_FLAGS:
            v = value()
            norm = v[2:] if v.startswith("./") else v
            if not norm.startswith("data/"):
                return None, [], f"its {flag} ({v}) isn't a file in the recipe's data/ folder"
            out += [flag, "{data_dir}/" + norm[len("data/"):]]
        elif flag == "--out":
            value()
            out += ["--out", "{out_dir}"]
        elif flag == "--tokenizer":
            v = value()
            if v.startswith(("/", "~", ".")) or Path(v).expanduser().exists() or not re.match(r"^[\w.-]+/[\w.-]+$", v):
                notes.append(f"--tokenizer {v} is a folder on this machine; the job reads the tokenizer from the base "
                             f"model instead")
            else:
                out += ["--tokenizer", v]
        elif flag == "--offline":
            notes.append("--offline dropped: the job has to download the base model")
        elif flag == "--dequantize-fp8":
            if base_id and cmd_base and base_id != cmd_base and base_id not in FP8_RELEASES:
                notes.append(f"--dequantize-fp8 dropped: the recipe's command loads {cmd_base} (block FP8), but this "
                             f"job's base is {base_id}; pass extra_train_args ['--dequantize-fp8'] if it is FP8 too")
            else:
                out.append("--dequantize-fp8")
        else:
            out.append(tok)
        i += 1
    if base_id in FP8_RELEASES and "--dequantize-fp8" not in out:
        out.append("--dequantize-fp8")
        notes.append(f"--dequantize-fp8 added: {base_id} is published in block FP8")
    return out, notes, None


def _train_args_and_source(recipe: dict, recipe_dir: Path, options: dict) -> tuple[list[str], str, list[str]]:
    """(train_lora.py arguments, where they came from, notes). See train_args."""
    if isinstance(options.get("train_args"), list):
        args, source, notes = [str(a) for a in options["train_args"]], "your train_args option", []
    else:
        cloud = recipe.get("cloud") if isinstance(recipe.get("cloud"), dict) else {}
        commands = recipe.get("commands") if isinstance(recipe.get("commands"), dict) else {}
        base_id, _ = resolve_base(recipe, options)
        args, source, notes = None, "", []
        if isinstance(cloud.get("train_args"), list):
            args, source = [str(a) for a in cloud["train_args"]], "recipe.json cloud.train_args"
        for key in ("train", "train_fallback"):
            if args is not None or not commands.get(key):
                continue
            got, more, why = _args_from_command(commands[key], base_id)
            if got is None:
                notes.append(f"The recipe's commands.{key} wasn't used: {why}.")
                continue
            args, source = got, f"the recipe's own training command (commands.{key})"
            notes += more
        if args is None:
            args = ["--base", "{base_model}", "--data", "{data_dir}/train.jsonl", "--out", "{out_dir}"]
            if _nonempty(recipe_dir / "data" / "val.jsonl"):
                args += ["--val", "{data_dir}/val.jsonl"]
            if _nonempty(recipe_dir / "data" / "prefs.jsonl"):
                args += ["--prefs", "{data_dir}/prefs.jsonl"]
            args += _recipe_hparams(recipe)
            if base_id in FP8_RELEASES and "--dequantize-fp8" not in args:
                args.append("--dequantize-fp8")
            source = "the recipe's training settings (it has no commands.train)"
    if isinstance(options.get("extra_train_args"), list):
        args += [str(a) for a in options["extra_train_args"]]
    return args, source, notes


def train_args(recipe: dict, recipe_dir: Path, options: dict) -> list[str]:
    """The arguments the job passes to train_lora.py; {base_model}, {data_dir}, {out_dir} (and {recipe_dir}) are
    filled in inside the job. In order of preference: options['train_args'] (a list, used as given); recipe.json
    cloud.train_args; the recipe's own training command (commands.train, or commands.train_fallback when train
    uses a local GGUF), with only the base, data and output paths swapped for the job's (so --dequantize-fp8,
    --val, --engine, --bf16 and the hyperparameters are exactly what the recipe says); else arguments built from the
    recipe's hyperparameters. options['extra_train_args'] is appended in every case."""
    return _train_args_and_source(recipe, recipe_dir, options)[0]


def _manifest(recipe_dir: Path) -> dict:
    try:
        return json.loads((recipe_dir / "data" / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _privacy(recipe: dict, recipe_dir: Path) -> dict:
    """Does the data hold text from books you own? {"private", "why", "from"}: cloud_train.recipe_privacy's rule (the
    one its consent lock uses), so the plan's notes and job log setting agree with the consent. recipe.json's
    top-level "private" is not read: lora_recipe writes it on every recipe ("for your private training"). Without
    the core (this module used on its own), data/manifest.json decides, and a missing or silent manifest counts as
    private, to be safe."""
    try:
        from ..cloud_train import recipe_privacy
        got = recipe_privacy(recipe, recipe_dir)
        return {"private": bool(got.get("private")), "why": got.get("why"), "from": list(got.get("from") or [])}
    except ImportError:
        manifest = _manifest(recipe_dir)
        if manifest.get("private") is True or manifest.get("personal_copy_packs"):
            return {"private": True, "why": None, "from": ["data/manifest.json"]}
        if manifest.get("private") is False:
            return {"private": False, "why": None, "from": ['data/manifest.json says "private": false']}
        return {"private": True, "from": ["data/manifest.json doesn't say"],
                "why": "data/manifest.json doesn't say whether the data holds text from books you own, so it is "
                       "treated as if it does"}


def _requirements_file(recipe_dir: Path, options: dict) -> tuple[str | None, Path | None, str | None]:
    """(the requirements file's name in the job, the local file, the problem or None). options['requirements'] must
    name a file inside the recipe folder (not its local-only cloud/ folder); it is uploaded under its own name at
    the top of the dataset repo. Without it, the first of REQUIREMENTS_ORDER the recipe has."""
    raw = options.get("requirements")
    if raw:
        root = Path(recipe_dir).resolve()
        local = (Path(recipe_dir) / str(raw)).expanduser()
        try:
            local = local.resolve()
        except OSError as e:
            return None, None, f"requirements {raw!r} can't be read: {e}"
        if local != root and root not in local.parents:
            return None, None, (f"requirements {raw!r} is outside the recipe folder; Periscope only uploads files from "
                                f"the recipe, so copy it into {recipe_dir}")
        if local.relative_to(root).parts[:1] == ("cloud",):
            return None, None, f"requirements {raw!r} is in the recipe's cloud/ folder, which never leaves this machine"
        if not local.is_file():
            return None, None, f"requirements {raw!r} isn't a file in the recipe folder"
        if local.name in RESERVED_REPO_PATHS:
            return None, None, f"requirements can't be called {local.name}: the job uses that name for its own file"
        return local.name, local, None
    for name in REQUIREMENTS_ORDER:
        if (Path(recipe_dir) / name).is_file():
            return name, (Path(recipe_dir) / name).resolve(), None
    return None, None, None


def _requirements(recipe_dir: Path, options: dict) -> str | None:
    """The requirements file's name in the job (see _requirements_file), or None."""
    return _requirements_file(recipe_dir, options)[0]


def default_timeout(hours: float | None, setup_h: float, fam: dict, given=None) -> tuple[str | int | float, str]:
    """(the job's timeout as run_job takes it, how it was chosen). `given` (options['timeout']: seconds, or '8h',
    '90m'...) always wins. Otherwise TIMEOUT_FACTOR x the training estimate plus setup, rounded up to whole hours and
    never below the model's floor (FAMILIES timeout_floor_h: 6 h for Qwen4 16-bit LoRA, 24 h for GLM-5.3-Flash;
    DEFAULT_TIMEOUT_FLOOR_H for another model): the estimate assumes 30% GPU utilization, which an MoE LoRA can miss
    by a wide margin, and a timeout that hits near the end throws the whole run away. With no estimate at all, the
    model's default (FAMILIES timeout_h, else DEFAULT_TIMEOUT_H)."""
    if given is not None and given != "":
        return given, "your choice"
    title = fam.get("title", "this model")
    if hours is not None:
        floor_h = fam.get("timeout_floor_h", DEFAULT_TIMEOUT_FLOOR_H)
        by_estimate = math.ceil(hours * TIMEOUT_FACTOR + setup_h)
        h = max(by_estimate, floor_h)
        est_words = "under a minute" if hours < 1 / 60 else f"{hours:.3g} h"
        return f"{h}h", (f"{TIMEOUT_FACTOR} x the training estimate ({est_words}) plus setup ({setup_h:g} h), at "
                         f"least {floor_h} h for {title}, so a run slower than estimated still finishes")
    return f"{fam.get('timeout_h', DEFAULT_TIMEOUT_H)}h", f"Periscope's default for {title} without a time estimate"


def _model_key(name) -> str:
    """cloud_train._model_key's rule: the last path segment, lower case, letters and digits ('5p3' read as 5.3)."""
    last = str(name or "").rstrip("/").rsplit("/", 1)[-1].lower()
    return re.sub(r"[^a-z0-9]", "", re.sub(r"(?<=\d)p(?=\d)", ".", last))


def _same_model(family_id: str, base_id: str | None) -> bool:
    """Is `base_id` the family's model (its name is part of the base's: 'unsloth/Qwen4-35B-A3B' is Qwen4 35B-A3B,
    'Qwen/Qwen4-235B-A22B' isn't)? A local folder's name can't be told apart, so it counts as the same."""
    if not base_id or "/" not in str(base_id) or str(base_id).startswith(("/", "~", ".")):
        return True
    return _model_key(family_id) in _model_key(base_id)


def _parse_timeout_hours(value) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) / 3600
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?|\.\d+)\s*([smhd]?)\s*", str(value))
    if not m:
        return None
    return float(m.group(1)) * {"": 1 / 3600, "s": 1 / 3600, "m": 1 / 60, "h": 1, "d": 24}[m.group(2)]


@register
class HFJobsProvider:
    """Hugging Face Jobs. See the module docstring for what is sent where."""

    name = "hf-jobs"
    title = "Hugging Face Jobs"
    key_env = ("HF_TOKEN",)
    requires = ("huggingface_hub",)
    pip = {"huggingface_hub": "'huggingface_hub>=1.6'"}
    status_label = STATUS_LABEL
    source = SOURCE
    docs = ["https://huggingface.co/docs/huggingface_hub/guides/jobs",
            "https://huggingface.co/docs/hub/jobs",
            "https://huggingface.co/docs/hub/jobs-pricing",
            "https://huggingface.co/docs/trl/main/en/jobs_training",
            "https://huggingface.co/docs/huggingface_hub/package_reference/hf_api",
            "https://github.com/huggingface/huggingface_hub/blob/v2.8.0/src/huggingface_hub/hf_api.py"]
    models_note = "any Hugging Face model your token can read; the base must exist as a Hugging Face repo id"

    def __init__(self, base_url=None, client=None, runner=None, **cfg):
        """base_url: the Hub endpoint (default huggingface.co, or HF_ENDPOINT). client: an HfApi-like object, or a
        factory called as client(token=..., endpoint=...) (tests). runner: unused (SSH providers use it).
        cfg: 'creds' (used only by plan to read the live flavor list), 'image', 'delete_adapter'."""
        self.base_url = (base_url or os.environ.get("HF_ENDPOINT") or "").rstrip("/") or None
        self.cfg = cfg
        if client is None:
            self._factory = self._default_factory
        elif callable(client) and not hasattr(client, "run_job"):
            self._factory = client
        else:
            self._factory = lambda token=None, endpoint=None: client

    # ---- plumbing -----------------------------------------------------------------------------------------------

    @staticmethod
    def _default_factory(token=None, endpoint=None):
        try:
            from huggingface_hub import HfApi
        except ImportError:
            raise HFJobsError("Hugging Face Jobs needs the Python package huggingface_hub "
                              "(pip install 'huggingface_hub>=1.6'); it isn't installed here") from None
        return HfApi(endpoint=endpoint, token=token) if endpoint else HfApi(token=token)

    def _client(self, token):
        return self._factory(token=token, endpoint=self.base_url)

    @staticmethod
    def _token(creds: dict | None) -> str:
        token = (creds or {}).get("HF_TOKEN")
        if not token:
            raise HFJobsError("no Hugging Face token: set HF_TOKEN or run 'lora cloud login hf-jobs' (a token with "
                              "write access, from https://huggingface.co/settings/tokens)")
        return str(token)

    @staticmethod
    def _safe(what: str, fn, token: str | None = None):
        try:
            return fn()
        except HFJobsError:
            raise
        except Exception as e:  # noqa: BLE001 — every Hub error becomes one plain, scrubbed message
            raise HFJobsError(f"Hugging Face {what} failed: {type(e).__name__}: {scrub(e, token)}") from None

    def _plan_token(self) -> str | None:
        token = (self.cfg.get("creds") or {}).get("HF_TOKEN")
        if token:
            return token
        try:
            from ..cloud_train import credentials  # the core's lookup: env first, then ~/.periscope/credentials.json
            token = (credentials(self.name) or {}).get("HF_TOKEN")
        except Exception:  # noqa: BLE001 — no core yet, or no saved token: the list is read anonymously
            token = None
        return token or os.environ.get("HF_TOKEN") or None

    def _plan_namespace(self) -> str | None:
        """Your Hugging Face username when a token is at hand (so the plan names the real repos), else None and the
        plan says '<your username>'. whoami is rate-limited, so its answer is cached per provider."""
        if "_ns" in self.__dict__:
            return self._ns
        self._ns = None
        token = self._plan_token()
        if token:
            try:
                api = self._client(token)
                me = _call(api.whoami, cache=True)
                name = me.get("name") if isinstance(me, dict) else _get(me, "name")
                self._ns = name if isinstance(name, str) and name else None
            except Exception:  # noqa: BLE001 — the plan works without it
                self._ns = None
        return self._ns

    def hardware(self) -> tuple[list[dict], str, str | None]:
        """(normalized flavors, where the list came from, why the live list couldn't be read or None)."""
        token = self._plan_token()
        try:
            api = self._client(token)
            fn = getattr(api, "list_jobs_hardware", None)
            if fn is None:
                raise HFJobsError("this huggingface_hub has no list_jobs_hardware (added in 1.4)")
            rows = [normalize_flavor(h) for h in self._safe("listing the Jobs hardware", fn, token)]
            rows = [r for r in rows if r.get("name")]
            if rows:
                return rows, "the live list from Hugging Face (GET /api/jobs/hardware)", None
            why = "Hugging Face returned an empty hardware list"
        except Exception as e:  # noqa: BLE001 — any failure falls back to the documented table, saying why
            why = str(e) if isinstance(e, HFJobsError) else f"{type(e).__name__}: {e}"
        return [normalize_flavor(r) for r in BUILTIN_HARDWARE], BUILTIN_SOURCE, scrub(why, token)

    @staticmethod
    def _repo_exists(api, repo: str, repo_type: str, token: str | None) -> tuple[bool | None, str | None]:
        """(True / False, None) when Hugging Face answered, (None, why) when it couldn't be told: only
        RepositoryNotFoundError or a 404 means "doesn't exist"; a 429, 5xx, timeout or anything else is "can't tell"."""
        try:
            api.repo_info(repo_id=repo, repo_type=repo_type)
            return True, None
        except Exception as e:  # noqa: BLE001 — sorted below; never treated as "not there" unless it says so
            if _is_gated(e):
                return True, None
            if _is_not_found(e):
                return False, None
            return None, f"{type(e).__name__}: {scrub(e, token)}"

    def _free_run(self, api, ns: str, slug: str, token: str | None) -> dict:
        """The first run number whose dataset and adapter repos both don't exist in `ns`:
        {"run": n, "checked": True}; {"run": None, "checked": True, "why"} when runs 1..MAX_RUNS are all taken;
        {"run": None, "checked": False, "why"} when Hugging Face couldn't say."""
        for run in range(1, MAX_RUNS + 1):
            dname, aname = run_repo_names(slug, run)
            taken = False
            for repo, rtype in ((f"{ns}/{dname}", "dataset"), (f"{ns}/{aname}", "model")):
                there, why = self._repo_exists(api, repo, rtype, token)
                if there is None:
                    return {"run": None, "checked": False,
                            "why": f"couldn't tell whether {repo} exists ({why})"}
                taken = taken or there
                if taken:
                    break
            if not taken:
                return {"run": run, "checked": True, "why": None}
        return {"run": None, "checked": True,
                "why": (f"runs 1 to {MAX_RUNS} of this recipe all still have repos at Hugging Face "
                        f"(periscope-{slug}-...-data/-adapter in {ns}); run forget with delete_adapter on old jobs, "
                        f"or pass dataset_repo and adapter_repo")}

    # ---- protocol -----------------------------------------------------------------------------------------------

    def check(self, creds: dict) -> dict:
        """Whether the token works: whoami, and the token's role/scopes when Hugging Face reports them."""
        token = (creds or {}).get("HF_TOKEN")
        if not token:
            return {"ok": False, "account": None, "notes": [],
                    "problems": ["No Hugging Face token: set HF_TOKEN or run 'lora cloud login hf-jobs' (make a "
                                 "write token at https://huggingface.co/settings/tokens)."]}
        try:
            me = self._safe("whoami", lambda: self._client(token).whoami(), token)
        except HFJobsError as e:
            return {"ok": False, "account": None, "notes": [], "problems": [f"The token didn't work: {e}"]}
        problems, notes = [], []
        auth = ((me.get("auth") or {}).get("accessToken") or {}) if isinstance(me, dict) else {}
        role = auth.get("role")
        if role == "read":
            problems.append("This token is read-only: it can't create the private repos or start a job. Make a "
                            "'write' (or fine-grained) token.")
        elif role == "fineGrained":
            fg = auth.get("fineGrained") or {}
            perms = [str(p) for p in fg.get("global") or []]
            for sc in fg.get("scoped") or []:
                perms += [str(p) for p in (sc.get("permissions") or [])]
            if not any(p.startswith("repo.write") for p in perms):
                problems.append("This fine-grained token has no 'repo.write' permission: it can't create the private "
                                "dataset and adapter repos.")
            if not any(p.startswith("job") for p in perms):
                notes.append("This fine-grained token lists no Jobs permission ('job.*'); Hugging Face may refuse to "
                             "start a job with it. (Permission names are as Periscope understands them, not checked "
                             "against the live service.)")
        elif role is None:
            notes.append("Hugging Face didn't say what this token may do; Periscope finds out when it submits.")
        if isinstance(me, dict) and me.get("canPay") is False:
            notes.append("Jobs need a positive credit balance or a payment method on the account "
                         "(https://huggingface.co/settings/billing).")
        notes.append(f"hf-jobs is {STATUS_LABEL}.")
        return {"ok": not problems, "problems": problems, "notes": notes, "token_role": role,
                "account": me.get("name") if isinstance(me, dict) else None}

    def models(self, creds: dict) -> list[dict]:
        """Hugging Face Jobs can train any model your token can read, so there is no list: see `models_note`."""
        return []

    def plan(self, recipe: dict, recipe_dir: Path, options: dict) -> dict:
        """What would happen: base model id, flavor and price, every file that would be uploaded and where."""
        recipe_dir = Path(recipe_dir)
        options = dict(options or {})
        if recipe is None:
            recipe = json.loads((recipe_dir / "recipe.json").read_text(encoding="utf-8"))
        slug = _slug(recipe.get("slug") or recipe_dir.name)
        ns = options.get("namespace") or self._plan_namespace()
        chosen = {"dataset": "you" if options.get("dataset_repo") else "periscope",
                  "adapter": "you" if options.get("adapter_repo") else "periscope"}
        dname, aname = run_repo_names(slug, 1)
        data_repo = str(options.get("dataset_repo") or f"{ns or '<your username>'}/{dname}")
        adapter_repo = str(options.get("adapter_repo") or f"{ns or '<your username>'}/{aname}")
        base_id, base_from = resolve_base(recipe, options)
        family = _family(recipe, base_id)
        fam = FAMILIES.get(family or "", {})
        privacy = _privacy(recipe, recipe_dir)
        private = privacy["private"]
        job_log = options.get("job_log") or ("progress" if private else "full")
        notes = [f"Hugging Face Jobs support is {STATUS_LABEL} (it follows huggingface_hub {SOURCE['tag']}, "
                 f"commit {SOURCE['commit'][:12]})."]
        out = {"provider": self.name, "supported": False, "why": "", "base_model_id": base_id, "hardware": None,
               "estimate": {}, "uploads": [], "downloads": [], "targets": [], "notes": notes,
               "keeps_data_until": "", "family": family, "slug": slug, "namespace": ns,
               "dataset_repo": data_repo, "adapter_repo": adapter_repo,
               "dataset_repo_name": dname, "adapter_repo_name": aname, "run": 1, "repos_chosen_by": chosen,
               "repos_checked": False,
               "image": options.get("image") or self.cfg.get("image") or DEFAULT_IMAGE, "private_data": private,
               "job_log": job_log, "status_label": STATUS_LABEL}
        targets = (recipe.get("lora") or {}).get("target_modules") if isinstance(recipe.get("lora"), dict) else None
        targets = targets or recipe.get("target_modules") or recipe.get("targets")
        out["targets"] = list(targets) if isinstance(targets, (list, tuple)) else ([targets] if targets else [])

        for name in ("train_lora.py", "data/train.jsonl"):
            if not (recipe_dir / name).is_file():
                out["why"] = f"the recipe folder has no {name}: make the recipe first ('lora recipe')"
                return out
        for repo, what in ((data_repo, "dataset_repo"), (adapter_repo, "adapter_repo")):
            if options.get(what) and not _REPO_ID.match(str(repo)):
                out["why"] = f"{what} {repo!r} isn't a Hugging Face repo id (owner/name)"
                return out
        req_name, req_path, req_problem = _requirements_file(recipe_dir, options)
        if req_problem:
            out["why"] = req_problem
            return out
        out["requirements_path"] = str(req_path) if req_path else None
        if not base_id:
            suggest = f" (for {fam['title']}, e.g. {fam['suggest']}; check the exact id on huggingface.co)" if fam else ""
            out["why"] = ("Hugging Face Jobs downloads the base model from the Hub, so it needs its Hugging Face repo "
                          f"id (owner/name): pass base_model_id{suggest}, or make the recipe with --base-hf ID.")
            return out
        notes.append(f"Base model {base_id} (from {base_from}); submit checks your token can read it (auth_check) "
                     f"before anything is uploaded (for a gated model, accept its terms on huggingface.co first).")
        # The family's figures are for its own model: another size or version keeps the route but not the numbers.
        fam_is_base = bool(fam) and _same_model(fam["suggest"], base_id)
        if fam and not fam_is_base and not options.get("weights_gb") and not options.get("gpu_memory_gb"):
            notes.append(f"The GPU sizing assumes {fam['title']} (~{fam['weights_gb']} GB in bf16), but the base is "
                         f"{base_id}: if it's another model, pass weights_gb (its bf16 size in GB).")

        # This submission's own repos: the first free run number, and names you chose must not exist yet.
        token = self._plan_token()
        api, why_unchecked = None, None
        if not ns:
            why_unchecked = "your Hugging Face username isn't known without a token"
        elif not token:
            why_unchecked = "no Hugging Face token at hand"
        else:
            try:
                api = self._client(token)
            except Exception as e:  # noqa: BLE001 — the plan still works; submit checks again
                why_unchecked = scrub(f"{type(e).__name__}: {e}", token)
        if api is not None:
            checked = True
            if "periscope" in chosen.values():
                free = self._free_run(api, ns, slug, token)
                if free["run"] is None and free["checked"]:
                    out["why"] = free["why"]
                    return out
                if free["run"] is None:
                    checked, why_unchecked = False, free["why"]
                else:
                    out["run"] = free["run"]
                    dname, aname = run_repo_names(slug, free["run"])
                    out["dataset_repo_name"], out["adapter_repo_name"] = dname, aname
                    if chosen["dataset"] == "periscope":
                        data_repo = f"{ns}/{dname}"
                    if chosen["adapter"] == "periscope":
                        adapter_repo = f"{ns}/{aname}"
            for repo, rtype, what in ((data_repo, "dataset", "dataset_repo"), (adapter_repo, "model", "adapter_repo")):
                if chosen[what.split("_")[0]] != "you":
                    continue
                there, why = self._repo_exists(api, repo, rtype, token)
                if there:
                    out["why"] = (f"{what} {repo} already exists at Hugging Face. Periscope only uploads into repos it "
                                  f"creates for the job, so that forget can delete them without touching anything "
                                  f"else and two jobs never share files: choose a new name, or leave {what} out and "
                                  f"Periscope picks a free one")
                    return out
                if there is None:
                    checked, why_unchecked = False, f"couldn't tell whether {repo} exists ({why})"
            out["repos_checked"] = checked
        out["dataset_repo"], out["adapter_repo"] = data_repo, adapter_repo
        if out["repos_checked"] and out["run"] > 1:
            notes.append(f"Earlier runs of this recipe still have repos at Hugging Face, so this job gets its own "
                         f"(run {out['run']}): {data_repo} and {adapter_repo}.")
        elif not out["repos_checked"]:
            notes.append(f"Periscope couldn't check which repo names are free ({why_unchecked}). Submit creates them "
                         f"only if they don't exist: for names Periscope chose it then takes the next free run number "
                         f"(periscope_job.json names those repos, so its bytes differ from this plan's copy), and it "
                         f"refuses a name you chose that already exists.")

        # GPU memory needed: cloud_train.estimate's rule (16-bit weights x 1.2), the figure the 'ssh' provider uses.
        try:   # CLI options arrive as strings
            weights_opt = float(options["weights_gb"]) if options.get("weights_gb") else None
            need_opt = float(options["gpu_memory_gb"]) if options.get("gpu_memory_gb") else None
        except (TypeError, ValueError):
            out["why"] = "weights_gb and gpu_memory_gb must be numbers (GB)"
            return out
        try:
            ple_offload = ple_offload_option(options)
        except ValueError as e:
            out["why"] = str(e)
            return out
        ple_known = bool(fam.get("params_ple"))
        offload = ple_offload and ple_known and not need_opt and not weights_opt
        out["ple_offload"] = offload
        if ple_offload and not ple_known:
            notes.append(f"ple_offload changes nothing for {fam.get('title', base_id)}: it has no Per-Layer N-gram "
                         f"Embedding (PLE) table that Periscope knows of.")
        elif ple_offload and not offload:
            notes.append("ple_offload isn't used: the GPU memory comes from the "
                         + ("gpu_memory_gb" if need_opt else "weights_gb") + " you gave.")
        weights_gb = weights_opt or fam.get("weights_gb")
        if need_opt:
            need_gb, need_basis = need_opt, f"GPU memory needed = {need_opt:g} GB (gpu_memory_gb given)"
        elif weights_opt:     # another model's size given: it wins over the family's figure
            need_gb = round(weights_opt * HEADROOM)
            need_basis = (f"GPU memory needed = 16-bit weights ({weights_opt:g} GB, weights_gb given) x {HEADROOM} for "
                          f"activations, LoRA weights, optimizer state and CUDA overhead (cloud_train.estimate's "
                          f"overhead)")
        elif fam:
            key = "_ple_offload" if offload else ""
            need_gb = fam["need_gb" + key]
            need_basis = (f"GPU memory needed = {fam['need_basis' + key]}: activations, LoRA weights, optimizer state "
                          f"and CUDA overhead on top of the weights; the 'ssh' provider uses the same figure")
            if offload:
                notes.append(f"ple_offload: the GPU is sized for {fam['title']}'s {fam['params_main'] / 1e9:g}B main "
                             f"parameters (~{fam['need_gb_ple_offload']:g} GB), leaving out its "
                             f"{fam['params_ple'] / 1e9:g}B-parameter PLE table. Your trainer must really keep that "
                             f"table off the GPU: Periscope's train_lora.py loads it onto the GPU with the rest of the "
                             f"model, and then needs ~{fam['need_gb']:g} GB, so expect it to run out of memory.")
            elif ple_known:
                need_basis += (f". With ple_offload (a trainer that keeps the PLE table off the GPU) it would be "
                               f"~{fam['need_gb_ple_offload']:g} GB")
        else:
            need_gb, need_basis = None, None
        disk_gb = round(float(weights_gb) * 1.1 + DISK_EXTRA_GB) if weights_gb else None
        flavors, hw_source, hw_problem = self.hardware()
        out["hardware_source"] = hw_source
        if hw_problem:
            notes.append(f"Couldn't read Hugging Face's live flavor list ({hw_problem}); using {hw_source}.")
        by_name = {f["name"]: f for f in flavors}
        flavor = None
        if options.get("flavor"):
            flavor = by_name.get(str(options["flavor"]))
            if flavor is None:
                gpu_names = ", ".join(f["name"] for f in flavors if f["gpus"])
                out["why"] = f"Hugging Face has no flavor called {options['flavor']!r}; GPU flavors: {gpu_names}"
                return out
            if not flavor["gpus"]:
                out["why"] = f"{flavor['name']} has no GPU; LoRA training needs one"
                return out
            if need_gb and flavor["gpu_memory_gb"] < need_gb:
                hint = (f" (with ple_offload, a trainer that keeps the PLE table off the GPU needs "
                        f"~{fam['need_gb_ple_offload']:g} GB)" if ple_known and not offload and not need_opt
                        and not weights_opt and flavor["gpu_memory_gb"] >= fam["need_gb_ple_offload"] else "")
                notes.append(f"You chose {flavor['name']} ({flavor['gpu_memory_gb']:g} GB of GPU memory), less than "
                             f"the ~{need_gb:g} GB a 16-bit LoRA of {fam.get('title', base_id)} needs: expect it to run "
                             f"out of memory{hint}.")
        else:
            if not need_gb:
                out["why"] = ("Periscope doesn't know how big this base model is: pass weights_gb (its 16-bit size in "
                              "GB) or gpu_memory_gb, or choose a flavor yourself.")
                return out
            gpus = int(options["gpus"]) if options.get("gpus") else None
            flavor, fits = choose_flavor(flavors, float(need_gb), disk_gb, gpus)
            out["candidates"] = [{k: f[k] for k in ("name", "gpus", "gpu", "gpu_memory_gb", "usd_per_hour",
                                                     "availability")} for f in fits[:6]]
            if flavor is None:
                biggest = max((f for f in flavors if f["gpus"]), key=lambda f: f["gpu_memory_gb"], default=None)
                have = (f" (the biggest is {biggest['name']}, {biggest['gpu_memory_gb']:g} GB)" if biggest else "")
                smaller = (f" (or ~{fam['need_gb_ple_offload']:g} GB with ple_offload, if your trainer keeps the PLE "
                           f"table off the GPU)" if ple_known and not offload and not need_opt and not weights_opt
                           else "")
                out["why"] = (f"a 16-bit LoRA of {fam.get('title', base_id)} needs ~{need_gb:g} GB of GPU memory"
                              f"{smaller} and no Hugging Face Jobs flavor"
                              f"{' with ' + str(gpus) + ' GPUs' if gpus else ''} has that{have}. Rent "
                              f"{fam.get('rent', 'a bigger machine')} and use the 'ssh' provider.")
                return out
            if flavor.get("availability") == "not_available":
                notes.append(f"Hugging Face reports {flavor['name']} as not available right now: the job may wait "
                             f"for hardware.")
        out["hardware"] = flavor["name"]
        if need_gb and flavor["gpu_memory_gb"] >= need_gb and is_tight(flavor, need_gb):
            notes.append(f"Memory is tight on {flavor['name']}: {flavor['gpu_memory_gb']:g} GB of GPU memory for about "
                         f"{need_gb:g} GB needed (under 5% to spare); a long sequence length or a big batch may run "
                         f"out.")

        # time and cost
        est = {"flavor": flavor["name"], "gpu": flavor["gpu"], "gpus": flavor["gpus"],
               "gpu_memory_gb": flavor["gpu_memory_gb"], "need_gb": need_gb, "ple_offload": offload,
               "usd_per_hour": flavor["usd_per_hour"],
               "hours": None, "usd": None,
               "assumptions": [need_basis or "GPU memory needed: not known (you chose the flavor)",
                               "billed per minute from start to the end of the adapter upload, including the base "
                               "model download and the requirements install",
                               f"price from {hw_source}"]}
        try:
            from ..cloud_train import estimate as _estimate
            fam_params = fam if fam_is_base else {}
            ptot = options.get("params_total") or recipe.get("params_total") or fam_params.get("params_total")
            pact = options.get("params_active") or recipe.get("params_active") or fam_params.get("params_active")
            if ptot and pact:
                # cloud_train.estimate(recipe_dir, total, active, gpu, epochs, *, gpus, provider, ple_offload,
                # model_params_main, model_params_ple): 6 x active x tokens; memory as sized above
                split = ({"model_params_main": fam_params.get("params_main"),
                          "model_params_ple": fam_params.get("params_ple")}
                         if fam_params and not (options.get("params_total") or recipe.get("params_total")) else {})
                t = _estimate(recipe_dir, ptot, pact, gpu=str(flavor["gpu"]), epochs=options.get("epochs"),
                              gpus=flavor["gpus"], provider=self.name, ple_offload=offload, **split)
                est["time"] = {k: t.get(k) for k in ("gpu", "gpus", "tokens", "token_method", "epochs", "flops",
                                                     "gpu_hours", "wall_hours", "assumptions", "notes") if k in t}
                hours = _get(t, "wall_hours", "hours")
                if hours is None and _get(t, "gpu_hours") is not None:
                    hours = float(_get(t, "gpu_hours")) / max(1, flavor["gpus"])
                if hours is not None:
                    est["hours"] = float(f"{float(hours):.3g}")       # 3 significant figures, never rounded to 0
                if fam_params and not (options.get("params_total") or recipe.get("params_total")):
                    ple_words = (f" ({fam['params_main'] / 1e9:g}B main + {fam['params_ple'] / 1e9:g}B PLE table)"
                                 if fam.get("params_ple") else "")
                    est["assumptions"].append(f"parameters: {fam['title']}'s {fam['params_total'] / 1e9:g}B total"
                                              f"{ple_words} / {fam['params_active'] / 1e9:g}B active (see FAMILIES "
                                              f"for the sources)")
            else:
                est["assumptions"].append("no time estimate: the model's active parameter count isn't known "
                                          "(pass params_total and params_active)")
        except Exception as e:  # noqa: BLE001 — the time estimate is optional; say why it's missing
            est["assumptions"].append(f"no time estimate for {flavor['gpu']} ({type(e).__name__}: {e})")
        setup_h = round(1 + float(weights_gb) / 200, 1) if weights_gb else 1.0
        est["setup_hours"] = setup_h
        est["assumptions"].append(f"plus ~{setup_h:g} h to start, install, download and load the base model "
                                  f"(~{weights_gb or '?'} GB at ~200 GB/hour, conservative), which the compute "
                                  f"estimate leaves out; on a small dataset this is most of the bill")
        if est["hours"] is not None and flavor["usd_per_hour"] is not None:
            est["usd"] = float(f"{(est['hours'] + setup_h) * flavor['usd_per_hour']:.3g}")
            est["usd_includes"] = "training estimate + setup hours, at the flavor's hourly price"
        out["estimate"] = est

        timeout, timeout_from = default_timeout(est["hours"], setup_h, fam, options.get("timeout"))
        th = _parse_timeout_hours(timeout)
        if th is None or th <= 0:
            out["why"] = (f"timeout {timeout!r} isn't a duration Hugging Face Jobs takes: a number of seconds, or a "
                          f"number with s, m, h or d (e.g. '8h')")
            return out
        max_usd = round(th * flavor["usd_per_hour"], 2) if flavor["usd_per_hour"] is not None else None
        out.update(timeout=timeout, timeout_hours=th, timeout_from=timeout_from, max_cost_usd=max_usd)
        est.update(timeout_hours=th, max_usd=max_usd,
                   max_usd_note=(f"the most this job can cost: Hugging Face stops it at the timeout ({timeout}), "
                                 f"billed per minute at {flavor['name']}'s price" if max_usd is not None else
                                 f"{flavor['name']} has no price in {hw_source}, so the cap in dollars isn't known"))
        cost_cap = (f", so it costs at most ~${max_usd:,.2f} on {flavor['name']} (${flavor['usd_per_hour']:g}/hour)"
                    if max_usd is not None else "")
        notes.append(f"The job stops after {timeout} ({timeout_from}){cost_cap}; Hugging Face's own default would be "
                     f"30 minutes. Change it with timeout.")
        if flavor["gpus"] > 1:
            launcher = options.get("launcher") or "python"
            notes.append(f"{flavor['name']} has {flavor['gpus']} GPUs in one container: train_lora.py runs as "
                         + ("one process that spreads the model over all of them (naive model parallel)"
                            if launcher == "python" else f"one process per GPU ({launcher})") + ".")
        if fam.get("note"):
            notes.append(fam["note"])

        # what leaves the machine
        cfg = self._job_config(recipe, recipe_dir, options, out)
        out["job_config"] = cfg
        _, args_from, args_notes = _train_args_and_source(recipe, recipe_dir, options)
        notes.append(f"train_lora.py runs with {args_from}: {' '.join(cfg['train_args'])}")
        notes += args_notes
        try:
            config_path = write_job_config(cfg)
            out["config_file"] = str(config_path)
        except OSError as e:
            config_path = None
            notes.append(f"Couldn't write periscope_job.json to Periscope's data folder ({e}): the plan lists it by "
                         f"name, so the uploads ledger can't hash it until it is written at submit.")
        uploads = self._upload_set(recipe_dir, cfg, config_path, req_path)
        to = f"Hugging Face dataset repo {data_repo} (private)"
        out["uploads"] = [{"path": u["path"], "bytes": u["bytes"], "sha256": u["sha256"], "what": u["what"],
                           "to": to, **({"generated": True} if u.get("generated") else {})} for u in uploads]
        out["downloads"] = [f"Hugging Face model repo {adapter_repo} (private): the PEFT adapter "
                            f"(adapter_config.json, adapter_model.safetensors), train_manifest.json, {LOG_NAME} and "
                            f"{DONE_NAME} -> <recipe>/cloud/results/hf-jobs-<job id>/adapter/",
                            f"the base model {base_id}, downloaded by the job inside Hugging Face (not to this machine)"]
        log_words = ("only progress lines and errors go to the job log (train_lora.py prints a few decoded training "
                     "examples; those stay in the full log inside the private adapter repo)" if job_log == "progress"
                     else "the job log shows all of train_lora.py's output, which includes a few decoded training "
                          "examples (its mask check)")
        out["keeps_data_until"] = (
            f"Your files stay in the private dataset repo {data_repo}, which submit creates for this job alone, until "
            f"you run forget, which deletes it. The adapter, its train_manifest.json and the full training log (they "
            f"quote a few of your training examples) stay in the private model repo {adapter_repo}, also made for "
            f"this job, until you delete it (forget with delete_adapter, or on huggingface.co). Hugging Face keeps "
            f"each job's record and log with no API to delete them; {log_words}.")
        if private and privacy.get("why"):
            notes.append(f"{privacy['why']}: uploading it needs your second, separate yes.")
        elif private:
            notes.append("This recipe holds text from books you own (" + "; ".join(privacy["from"]) + "): uploading "
                         "it needs your second, separate yes.")
        kept_home = [f"{k} ({v})" for k, v in LOCAL_DATA_FILES.items() if (recipe_dir / k).is_file()]
        if kept_home:
            notes.append("Not uploaded: " + "; ".join(kept_home) + ".")
        notes.append(f"In the job: {out['image']} image; " + (
            f"{req_name} installed with pip on top (keeping the image's own {', '.join(KEEP_IMAGE_PACKAGES)})."
            if req_name else "no requirements file in the recipe, so only the image's packages."))
        out["supported"] = True
        # A flavor you chose may be smaller than the need (a note says so): the summary mustn't call it a fit.
        verdict = ("fits" if not need_gb or not is_tight(flavor, need_gb)
                   else "holds, with under 5% to spare," if flavor["gpu_memory_gb"] >= need_gb
                   else "is smaller than")
        out["why"] = (f"{flavor['name']} ({flavor['gpus']}x {flavor['gpu']}, {flavor['gpu_memory_gb']:g} GB GPU "
                      f"memory) {verdict} a 16-bit LoRA of {fam.get('title', base_id)}" + (
                          f" (needs ~{need_gb:g} GB{' with ple_offload' if offload else ''})" if need_gb else "")
                      + f"; the job stops after {timeout}"
                      + (f", so it costs at most ~${max_usd:,.2f}" if max_usd is not None else ""))
        return out

    def _job_config(self, recipe: dict, recipe_dir: Path, options: dict, plan: dict) -> dict:
        """periscope_job.json for the job (no secrets, no timestamps: the same plan gives the same bytes)."""
        return {"format": CONFIG_FORMAT, "recipe": plan["slug"], "base_model_id": plan["base_model_id"],
                "adapter_repo": plan["adapter_repo"], "dataset_repo": plan["dataset_repo"],
                "train_script": "train_lora.py", "data_dir": "data",
                "train_args": train_args(recipe, recipe_dir, options),
                "launcher": options.get("launcher") or ((recipe.get("cloud") or {}).get("launcher")
                                                        if isinstance(recipe.get("cloud"), dict) else None) or "python",
                "requirements": _requirements(recipe_dir, options),
                "install_requirements": options.get("install_requirements", "auto"),
                "keep_image_packages": list(options.get("keep_image_packages") or KEEP_IMAGE_PACKAGES),
                "job_log": plan["job_log"], "private_data": plan["private_data"]}

    @staticmethod
    def _config_bytes(cfg: dict) -> bytes:
        return config_bytes(cfg)

    def _upload_set(self, recipe_dir: Path, cfg: dict, config_path: Path | None = None,
                    requirements_path: Path | None = None) -> list[dict]:
        """Every file the dataset repo receives: {"path" (absolute; the generated config's file, or its bare name
        when it couldn't be written), "repo_path", "bytes", "sha256", "what"}."""
        items = []
        data = recipe_dir / "data"
        for p in sorted(x for x in data.rglob("*") if x.is_file()):
            rel = p.relative_to(recipe_dir).as_posix()
            if rel in LOCAL_DATA_FILES:          # training never reads them: they stay on this machine
                continue
            if any(part.startswith(".") for part in p.relative_to(data).parts):
                continue                         # hidden files (editor and OS leftovers), as the 'ssh' provider does
            items.append({"path": str(p), "repo_path": rel, "bytes": p.stat().st_size, "sha256": _sha256(p),
                          "what": "training data" if p.suffix == ".jsonl" else "other files in the recipe's data/"})
        tl = recipe_dir / "train_lora.py"
        items.append({"path": str(tl), "repo_path": "train_lora.py", "bytes": tl.stat().st_size,
                      "sha256": _sha256(tl), "what": "the recipe's training script"})
        if cfg.get("requirements"):
            rp = Path(requirements_path) if requirements_path else recipe_dir / cfg["requirements"]
            if rp.is_file():
                items.append({"path": str(rp), "repo_path": cfg["requirements"], "bytes": rp.stat().st_size,
                              "sha256": _sha256(rp), "what": "the Python packages training needs"})
        items.append({"path": str(ENTRY_FILE), "repo_path": ENTRY_FILE.name, "bytes": ENTRY_FILE.stat().st_size,
                      "sha256": _sha256(ENTRY_FILE), "what": "Periscope's job script (no data from you)"})
        cb = config_bytes(cfg)
        items.append({"path": str(config_path) if config_path else CONFIG_NAME, "repo_path": CONFIG_NAME,
                      "bytes": len(cb), "sha256": _sha256_bytes(cb),
                      "what": "job settings: base model id, repo names, train_lora.py arguments (no token)",
                      "generated": True})
        return items

    def _create_private(self, api, repo: str, repo_type: str, token: str) -> None:
        """Create `repo` as a NEW private repo. create_repo(exist_ok=False) makes "Periscope created it" the server's
        answer: a 409 means the repo already exists, and Periscope stops rather than share or later delete it."""
        what = "dataset_repo" if repo_type == "dataset" else "adapter_repo"
        try:
            api.create_repo(repo_id=repo, repo_type=repo_type, private=True, exist_ok=False)
        except Exception as e:  # noqa: BLE001 — sorted into plain messages
            if _is_conflict(e):
                raise HFJobsError(
                    f"the {repo_type} repo {repo} already exists at Hugging Face. Periscope only uploads into repos "
                    f"it creates for the job (so forget can delete them without touching anything else, and two jobs "
                    f"never share files): plan again so it picks a free name, or choose another {what}") from None
            raise HFJobsError(f"Hugging Face creating the private {repo_type} repo {repo} failed: {type(e).__name__}: "
                              f"{scrub(e, token)} (if {repo} shows up on huggingface.co anyway, delete it "
                              f"there)") from None

    def _check_private(self, api, repo: str, repo_type: str, token: str) -> None:
        info = self._safe(f"reading the {repo_type} repo {repo}",
                          lambda: api.repo_info(repo_id=repo, repo_type=repo_type), token)
        if _get(info, "private") is not True:
            raise HFJobsError(f"the {repo_type} repo {repo} isn't private although Periscope asked for a private "
                              f"repo (an organization setting?), so Periscope won't put anything there")

    def _check_base(self, api, base_id: str, token: str) -> list[str]:
        """Make sure the token can read the base model before anything is created or uploaded. auth_check (since
        huggingface_hub 0.26) raises GatedRepoError for a gated model whose terms the account hasn't accepted;
        repo_info doesn't, so without auth_check a gated base only gets a warning. Returns notes for the record."""
        fn = getattr(api, "auth_check", None)
        try:
            if callable(fn):
                fn(base_id, repo_type="model")
                return []
            info = api.repo_info(repo_id=base_id, repo_type="model")
        except Exception as e:  # noqa: BLE001 — sorted into plain messages
            if _is_gated(e):
                raise HFJobsError(f"your token can't read the gated model {base_id}: accept its terms on "
                                  f"https://huggingface.co/{base_id} (signed in as the token's account), then submit "
                                  f"again. Nothing was uploaded.") from None
            raise HFJobsError(f"Hugging Face opening the base model {base_id} failed: {type(e).__name__}: "
                              f"{scrub(e, token)}. Nothing was uploaded.") from None
        if _get(info, "gated"):
            return [f"{base_id} is gated and this huggingface_hub has no auth_check, so Periscope couldn't confirm "
                    f"your token may read it: if the job fails downloading it, accept its terms on huggingface.co."]
        return []

    def submit(self, recipe_dir: Path, plan: dict, creds: dict, options: dict) -> dict:
        """Create this job's own private repos, upload the recipe, start the job. Call through
        cloud_train.submit_job, which holds the consent. Returns the job record (no token in it). If anything fails
        after a repo was created, the repos created in this call (and only those) are deleted again."""
        recipe_dir = Path(recipe_dir)
        options = dict(options or {})
        if not plan.get("supported"):
            raise HFJobsError(f"Hugging Face Jobs can't train this recipe: {plan.get('why') or 'plan not supported'}")
        token = self._token(creds)
        api = self._client(token)
        ns = plan.get("namespace") or options.get("namespace")
        if not ns:
            me = self._safe("whoami", lambda: api.whoami(), token)
            ns = me.get("name") if isinstance(me, dict) else _get(me, "name")
        base_id = plan["base_model_id"]
        notes = self._check_base(api, base_id, token)

        # The repo names: the plan's, unless the plan couldn't check them (then the first free run number now).
        slug = plan.get("slug") or _slug(recipe_dir.name)
        chosen = plan.get("repos_chosen_by") or {}
        mine = {"dataset": chosen.get("dataset") == "you", "adapter": chosen.get("adapter") == "you"}
        data_repo, adapter_repo = str(plan.get("dataset_repo") or ""), str(plan.get("adapter_repo") or "")
        run = int(plan.get("run") or 1)
        placeholder = "<" in data_repo or "<" in adapter_repo
        if (placeholder or not plan.get("repos_checked")) and not (mine["dataset"] and mine["adapter"]):
            free = self._free_run(api, ns, slug, token)
            if free["run"] is None and free["checked"]:
                raise HFJobsError(f"{free['why']}. Nothing was uploaded.")
            if free["run"] is not None:
                run = free["run"]
            dname, aname = run_repo_names(slug, run)
            if not mine["dataset"]:
                data_repo = f"{ns}/{dname}"
            if not mine["adapter"]:
                adapter_repo = f"{ns}/{aname}"
        for repo in (data_repo, adapter_repo):
            if not _REPO_ID.match(repo):
                raise HFJobsError(f"{repo!r} isn't a Hugging Face repo id (owner/name). Nothing was uploaded.")
        # A name you chose that already exists: stop before creating anything (create_repo's 409 stays the final
        # word when Hugging Face can't say).
        for repo, rtype, what in ((data_repo, "dataset", "dataset"), (adapter_repo, "model", "adapter")):
            if mine[what] and self._repo_exists(api, repo, rtype, token)[0]:
                raise HFJobsError(f"{what}_repo {repo} already exists at Hugging Face. Periscope only uploads into "
                                  f"repos it creates for the job (so forget can delete them without touching anything "
                                  f"else, and two jobs never share files): choose a new name, or leave {what}_repo "
                                  f"out. Nothing was uploaded.")

        # The requirements file: must still be inside the recipe, under the name the config gives it.
        cfg = dict(plan.get("job_config") or {})
        if not cfg:
            recipe = json.loads((recipe_dir / "recipe.json").read_text(encoding="utf-8"))
            cfg = self._job_config(recipe, recipe_dir, options, {**plan, "adapter_repo": adapter_repo,
                                                                 "dataset_repo": data_repo})
        cfg.update({"adapter_repo": adapter_repo, "dataset_repo": data_repo, "base_model_id": base_id})
        req_path = None
        if cfg.get("requirements"):
            raw = plan.get("requirements_path") or cfg["requirements"]
            name, req_path, problem = _requirements_file(recipe_dir, {"requirements": raw})
            if problem or name != cfg["requirements"]:
                raise HFJobsError(f"the requirements file can't be uploaded: {problem or 'it changed since the plan'}. "
                                  f"Plan again. Nothing was uploaded.")
        planned_sha = next((u.get("sha256") for u in plan.get("uploads") or [] if u.get("generated")), None)
        if planned_sha and _sha256_bytes(config_bytes(cfg)) != planned_sha:
            notes.append(f"{CONFIG_NAME} differs from the plan's copy: the repo names were filled in at submit "
                         f"({data_repo}, {adapter_repo}). remote.uploaded has the hash of what was sent.")
        try:
            config_path = write_job_config(cfg)
        except OSError:
            config_path = None

        made = []
        try:
            self._create_private(api, data_repo, "dataset", token)
            made.append((data_repo, "dataset"))
            self._create_private(api, adapter_repo, "model", token)
            made.append((adapter_repo, "model"))
            self._check_private(api, data_repo, "dataset", token)
            self._check_private(api, adapter_repo, "model", token)
            uploaded = self._stage_and_upload(api, recipe_dir, cfg, data_repo, token, config_path, req_path)
            flavor = options.get("flavor") or plan["hardware"]
            timeout = options.get("timeout") or plan.get("timeout") or "6h"
            image = plan.get("image") or DEFAULT_IMAGE
            command = ["python", "-c", BOOTSTRAP, data_repo]
            env = {"HF_HUB_DISABLE_TELEMETRY": "1", "PYTHONUNBUFFERED": "1"}
            if self.base_url and self.base_url != "https://huggingface.co":
                env["HF_ENDPOINT"] = self.base_url
            info = self._safe("starting the job", lambda: _call(
                api.run_job, image=image, command=command, env=env, secrets={"HF_TOKEN": token}, flavor=flavor,
                timeout=timeout, name=f"periscope-{slug}"[:60],
                labels={"app": "periscope", "kind": "lora", "recipe": slug[:60]}), token)
        except Exception as e:  # noqa: BLE001 — whatever failed, delete what this call created, then explain
            msg = str(e) if isinstance(e, HFJobsError) else f"{type(e).__name__}: {scrub(e, token)}"
            cleaned, left = [], []
            for repo, rtype in made:
                try:
                    api.delete_repo(repo_id=repo, repo_type=rtype, missing_ok=True)
                    cleaned.append(repo)
                except Exception:  # noqa: BLE001 — reported in the message
                    left.append(repo)
            extra = (f" Periscope deleted the repo(s) it had just created: {', '.join(cleaned)}." if cleaned else "")
            if left:
                extra += f" Couldn't delete {', '.join(left)}: delete it on huggingface.co."
            if not made:
                extra += " Nothing was uploaded."
            raise HFJobsError(f"{scrub(msg, token).rstrip('.')}.{extra}") from None

        jid = str(_get(info, "id"))
        owner = _get(_get(info, "owner", default={}), "name") or ns
        record = {"provider": self.name, "job_id": jid, "created": _now(),
                  "remote": {"namespace": owner, "dataset_repo": data_repo, "adapter_repo": adapter_repo,
                             "base_model_id": base_id, "flavor": flavor, "image": image, "timeout": timeout,
                             "url": _get(info, "url") or f"{self.base_url or 'https://huggingface.co'}/jobs/{owner}/{jid}",
                             "command": ["python", "-c", "<periscope bootstrap>", data_repo],
                             "launcher": cfg.get("launcher"), "job_log": cfg.get("job_log"),
                             "uploaded": uploaded, "status_label": STATUS_LABEL, "run": run,
                             "created_repos": [{"repo": r, "type": t} for r, t in made],
                             "delete_adapter_on_forget": bool(options.get("delete_adapter")), "notes": notes}}
        stage = str(getattr(_get(_get(info, "status", default={}), "stage"), "value",
                            _get(_get(info, "status", default={}), "stage")) or "SCHEDULING").upper()
        record["state"] = STATES.get(stage, "queued")
        return record

    def _stage_and_upload(self, api, recipe_dir: Path, cfg: dict, data_repo: str, token: str,
                          config_path: Path | None = None, requirements_path: Path | None = None) -> list[dict]:
        """Copy exactly the planned files into a temporary folder and upload it to the dataset repo. Every file
        lands inside that folder (a path that would leave it is refused), and the folder is always removed."""
        uploaded = []
        tmp = Path(tempfile.mkdtemp(prefix="periscope-hf-")).resolve()
        try:
            for item in self._upload_set(recipe_dir, cfg, config_path, requirements_path):
                dest = (tmp / item["repo_path"]).resolve()
                if tmp not in dest.parents:
                    raise HFJobsError(f"{item['repo_path']!r} would be written outside the upload folder; refused")
                dest.parent.mkdir(parents=True, exist_ok=True)
                if item.get("generated"):
                    dest.write_bytes(config_bytes(cfg))
                else:
                    shutil.copy2(item["path"], dest)
                uploaded.append({"path": item["path"], "repo_path": item["repo_path"], "bytes": dest.stat().st_size,
                                 "sha256": _sha256(dest), "to": f"hf dataset {data_repo}"})
            self._safe(f"uploading the recipe to {data_repo}", lambda: api.upload_folder(
                repo_id=data_repo, repo_type="dataset", folder_path=str(tmp),
                commit_message="Periscope: recipe for a private LoRA training job"), token)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)
        return uploaded

    def _job_info(self, api, job: dict, token: str):
        return self._safe("reading the job's status", lambda: api.inspect_job(
            job_id=job["job_id"], namespace=(job.get("remote") or {}).get("namespace")), token)

    @staticmethod
    def _info_dict(info) -> dict:
        """The parts of a JobInfo worth keeping (no env, no secrets), JSON-friendly."""
        status = _get(info, "status", default={})
        stage = _get(status, "stage")
        stage = str(getattr(stage, "value", stage) or "").upper()
        dur = _get(info, "durations")
        out = {"id": _get(info, "id"), "stage": stage, "message": _get(status, "message"),
               "flavor": str(getattr(_get(info, "flavor"), "value", _get(info, "flavor")) or "") or None,
               "url": _get(info, "url")}
        for key, raw_key in (("created_at", "createdAt"), ("started_at", "startedAt"), ("finished_at", "finishedAt")):
            v = _get(info, key, raw_key)
            out[key] = v.isoformat() if hasattr(v, "isoformat") else v
        if dur is not None:
            out["durations"] = {k: _get(dur, k) for k in ("scheduling_secs", "running_secs", "total_secs")}
        return out

    def status(self, job: dict, creds: dict) -> dict:
        """inspect_job, with the stage mapped: SCHEDULING -> queued, RUNNING -> running, COMPLETED -> succeeded,
        ERROR -> failed, CANCELED/DELETED -> cancelled. Progress isn't reported by the Jobs API (None)."""
        token = self._token(creds)
        info = self._job_info(self._client(token), job, token)
        raw = self._info_dict(info)
        stage = raw["stage"]
        state = STATES.get(stage)
        hub_msg = scrub(raw.get("message") or "", token)
        if state is None:
            state, message = "running", f"Hugging Face reports stage {stage!r}, which Periscope doesn't know yet"
        else:
            message = {"queued": "waiting for hardware", "running": "training (see logs)",
                       "succeeded": "finished: fetch brings the adapter home",
                       "failed": "the job failed: logs show the '[periscope] FAILED' line and why",
                       "cancelled": "cancelled" if stage == "CANCELED" else "deleted at Hugging Face"}[state]
        if hub_msg:
            message += f" (Hugging Face: {hub_msg})"
        raw["message"] = hub_msg or None
        return {"state": state, "progress": None, "message": message, "raw": raw}

    def logs(self, job: dict, creds: dict, tail: int = 200) -> str:
        """The last `tail` lines of the job's log (fetch_job_logs without following; tail 0 or None = all of it),
        token scrubbed."""
        token = self._token(creds)
        tail = int(tail) if tail and int(tail) > 0 else None
        api = self._client(token)
        fn = api.fetch_job_logs
        ns = (job.get("remote") or {}).get("namespace")
        if not _accepts(fn, "follow"):
            # Releases before 1.6 stream until the job ends, which would block on a running job.
            raw = self._info_dict(self._job_info(api, job, token))
            if raw["stage"] not in TERMINAL:
                url = (job.get("remote") or {}).get("url") or "huggingface.co/jobs"
                return (f"(This huggingface_hub can only stream a running job's log until it ends. Upgrade to "
                        f"huggingface_hub>=1.6 to read it now, or open {url}.)")
        lines = self._safe("reading the job's logs", lambda: list(
            _call(fn, job_id=job["job_id"], namespace=ns, follow=False, tail=tail)), token)
        lines = [str(x).rstrip("\n") for x in lines]
        if tail:
            lines = lines[-tail:]
        return scrub("\n".join(lines), token)

    def cancel(self, job: dict, creds: dict) -> dict:
        """cancel_job. Billing stops when the job stops; the repos stay (forget deletes them)."""
        token = self._token(creds)
        api = self._client(token)
        self._safe("cancelling the job", lambda: api.cancel_job(
            job_id=job["job_id"], namespace=(job.get("remote") or {}).get("namespace")), token)
        return {"cancelled": True, "job_id": job["job_id"],
                "note": "Hugging Face stops the job and its billing; your data is still in the private dataset repo "
                        "until you run forget."}

    def fetch(self, job: dict, creds: dict, dest: Path) -> dict:
        """Download the private adapter repo into dest/adapter (a fresh copy each time). adapter_dir is that PEFT
        folder (adapter_config.json + adapter weights) only when the done marker names THIS job and every file it
        lists matches its sha256; otherwise None, with the reason in note. Files another job left in the repo are
        moved to dest/adapter-other-job, so they can't be mistaken for this job's adapter."""
        token = self._token(creds)
        api = self._client(token)
        repo = job["remote"]["adapter_repo"]
        jid = str(job.get("job_id"))
        dest = Path(dest)
        target = dest / "adapter"
        if target.exists():
            shutil.rmtree(target)        # no files left over from an earlier fetch
        target.mkdir(parents=True)
        if hasattr(api, "snapshot_download"):
            got = self._safe(f"downloading {repo}", lambda: api.snapshot_download(
                repo_id=repo, repo_type="model", local_dir=str(target)), token)
        else:  # very old huggingface_hub: the module-level function
            from huggingface_hub import snapshot_download
            got = self._safe(f"downloading {repo}", lambda: snapshot_download(
                repo_id=repo, repo_type="model", local_dir=str(target), token=token), token)
        root = Path(got) if got else target

        def listing(folder: Path) -> list[str]:
            return sorted(p.relative_to(folder).as_posix() for p in folder.rglob("*")
                          if p.is_file() and ".cache" not in p.relative_to(folder).parts)

        files = listing(root)
        marker = None
        if (root / DONE_NAME).is_file():
            try:
                marker = json.loads((root / DONE_NAME).read_text(encoding="utf-8"))
            except ValueError:
                marker = None
            if not isinstance(marker, dict):
                marker = None
        weights = next((n for n in ("adapter_model.safetensors", "adapter_model.bin") if (root / n).is_file()), None)
        has_adapter = (root / "adapter_config.json").is_file() and weights is not None
        adapter_dir, target_modules = None, []
        if marker is not None and str(marker.get("job_id")) != jid:
            other = marker.get("job_id")
            aside = dest / "adapter-other-job"
            if aside.exists():
                shutil.rmtree(aside)
            shutil.move(str(root), str(aside))
            files = listing(aside)
            whose = (f"job {other}" if other else
                     "a run outside Hugging Face Jobs (its done marker has no job id)")
            note = (f"The files in {repo} come from {whose}, not job {jid}, so Periscope didn't take them as this "
                    f"job's adapter (if you reran this job on huggingface.co, the rerun got a new job id). They are in "
                    f"{aside} if you know they're right.")
        elif marker is not None:
            listed = marker.get("files") if isinstance(marker.get("files"), dict) else {}
            bad = []
            for rel, digest in sorted(listed.items()):
                f = (root / str(rel)).resolve()
                if root.resolve() not in f.parents or not f.is_file() or _sha256(f) != digest:
                    bad.append(str(rel))
            if bad:
                note = (f"The adapter from {repo} doesn't match its done marker ({', '.join(bad)}: missing or a "
                        f"different sha256), so Periscope didn't take it. Fetch again; if it persists, the upload "
                        f"was interrupted: run the job again.")
            elif not has_adapter:
                note = f"{repo} has a done marker for job {jid} but no adapter_config.json + adapter weights."
            else:
                adapter_dir = str(root)
                note = (f"Adapter from the private model repo {repo} (job {jid}, trained on "
                        f"{marker.get('base_model_id')}, {marker.get('gpus')} GPU(s), {marker.get('seconds')} s; "
                        f"every file matches its done marker). It stays on Hugging Face until you delete it (forget "
                        f"with delete_adapter).")
        elif has_adapter:
            note = (f"{repo} has adapter files but no done marker ({DONE_NAME}, uploaded last): the upload may not "
                    f"have finished, so Periscope didn't take them. Check status, and fetch again when the job has "
                    f"succeeded.")
        elif LOG_NAME in files:
            note = (f"No adapter in {repo}: the training run failed. Its full log is {LOG_NAME} in {root}.")
        else:
            note = f"No adapter in {repo} yet: the job hasn't uploaded one (check status)."
        if adapter_dir:
            try:
                tm = json.loads((root / "adapter_config.json").read_text(encoding="utf-8")).get("target_modules")
            except ValueError:
                tm = None
            target_modules = sorted(tm) if isinstance(tm, list) else ([tm] if tm else [])
            if weights == "adapter_model.bin":
                note += " The weights are in the older .bin format, not safetensors."
        return {"adapter_dir": adapter_dir, "merged_dir": None, "files": files, "target_modules": target_modules,
                "note": note, "marker": marker, "repo": repo}

    def _delete_files(self, api, repo: str, repo_type: str, paths: list[str], token: str) -> None:
        """Delete exactly `paths` from `repo` (delete_files with each path escaped, so it matches only itself)."""
        fn = getattr(api, "delete_files", None)
        if callable(fn):
            self._safe(f"deleting this job's files from {repo}", lambda: fn(
                repo_id=repo, delete_patterns=[glob.escape(p) for p in paths], repo_type=repo_type,
                commit_message="Periscope: forget a training job's files"), token)
            return
        for path in paths:
            try:
                api.delete_file(path_in_repo=path, repo_id=repo, repo_type=repo_type,
                                commit_message="Periscope: forget a training job's file")
            except Exception as e:  # noqa: BLE001
                if "EntryNotFoundError" in _class_names(e):
                    continue
                raise HFJobsError(f"Hugging Face deleting {path} from {repo} failed: {type(e).__name__}: "
                                  f"{scrub(e, token)}") from None

    def forget(self, job: dict, creds: dict, options: dict | None = None) -> dict:
        """Delete what this job left at Hugging Face, where the API allows: the private dataset repo (your data)
        and, with delete_adapter=True, the adapter repo, but only repos this job's submit CREATED (the record's
        remote.created_repos). A repo it didn't create is never deleted: from a dataset repo only the files this job
        uploaded are removed, and the repo is listed under kept. delete_adapter comes from `options`, else the
        provider's cfg (get_provider('hf-jobs', delete_adapter=True)), else the options the job was submitted with."""
        token = self._token(creds)
        api = self._client(token)
        remote = job.get("remote") or {}
        submitted = job.get("options") if isinstance(job.get("options"), dict) else {}
        default = self.cfg.get("delete_adapter", submitted.get("delete_adapter",
                                                               remote.get("delete_adapter_on_forget", False)))
        opts = {"delete_adapter": default, **(options or {})}
        created = {(c.get("repo"), c.get("type")) for c in remote.get("created_repos") or [] if isinstance(c, dict)}
        targets = [(remote.get("dataset_repo"), "dataset", "your training files")]
        if opts.get("delete_adapter"):
            targets.append((remote.get("adapter_repo"), "model", "the adapter, its manifest and training log"))
        deleted, kept = [], []
        for repo, rtype, what in targets:
            if not repo:
                continue
            if (repo, rtype) in created:
                try:
                    self._safe(f"deleting {repo}", lambda: api.delete_repo(repo_id=repo, repo_type=rtype,
                                                                           missing_ok=True), token)
                    deleted.append(f"Hugging Face {rtype} repo {repo} ({what})")
                except HFJobsError as e:
                    kept.append(f"Hugging Face {rtype} repo {repo} ({what}): couldn't delete it: {e}. Delete it on "
                                f"huggingface.co.")
                continue
            why_kept = ("this job's submit didn't create it" if "created_repos" in remote else
                        "this job record is older than Periscope's note of which repos it created")
            if rtype == "dataset":
                paths = sorted({str(u.get("repo_path")) for u in remote.get("uploaded") or []
                                if isinstance(u, dict) and u.get("repo_path")
                                and str(u.get("to") or f"hf dataset {repo}") == f"hf dataset {repo}"})
                if paths:
                    try:
                        self._delete_files(api, repo, rtype, paths, token)
                        deleted.append(f"the {len(paths)} file(s) this job uploaded to the Hugging Face dataset repo "
                                       f"{repo} ({', '.join(paths)})")
                    except HFJobsError as e:
                        if "RepositoryNotFoundError" in str(e) or "404" in str(e):
                            deleted.append(f"Hugging Face dataset repo {repo}: already gone")
                            continue
                        kept.append(f"the files this job uploaded to the Hugging Face dataset repo {repo}: couldn't "
                                    f"delete them: {e}. Delete them on huggingface.co.")
                kept.append(f"Hugging Face dataset repo {repo} itself and anything else in it: {why_kept}, so "
                            f"Periscope left the repo alone")
            else:
                kept.append(f"Hugging Face model repo {repo} ({what}): {why_kept}, so Periscope left it alone; delete "
                            f"the adapter files there yourself if you want them gone")
        if not opts.get("delete_adapter") and remote.get("adapter_repo"):
            kept.append(f"Hugging Face model repo {remote['adapter_repo']} (private): the adapter, its "
                        f"train_manifest.json and training log, which quote a few training examples. Run forget "
                        f"with delete_adapter, or delete it on huggingface.co.")
        kept.append(f"the job's record and log at Hugging Face (job {job.get('job_id')}): the Jobs API has no delete "
                    + ("call; only progress lines were logged." if remote.get("job_log") == "progress"
                       else "call; the log holds train_lora.py's output, including a few decoded training examples."))
        return {"deleted": deleted, "kept": kept,
                "note": "Deleted what the Hugging Face API allows; the rest is listed under kept."}


PROVIDER = HFJobsProvider
