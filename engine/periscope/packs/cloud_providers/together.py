"""Together AI: train a recipe's LoRA on Together's managed fine-tuning service and bring the adapter home.

    from periscope.packs.cloud_providers.together import TogetherProvider
    tg = TogetherProvider()                                  # base_url defaults to https://api.together.xyz/v1
    creds = {"TOGETHER_API_KEY": "..."}
    tg.check(creds)                                          # {"ok": True, "problems": [], "account": None}
    plan = tg.plan(recipe, recipe_dir, {"creds": creds})     # what leaves the machine, the request, the warnings
    job = tg.submit(recipe_dir, plan, creds, {"consent": {"provider": "together", "uploads_ok": True}})
    tg.status(job, creds)                                    # {"state": "running", "progress": 0.4, ...}
    tg.fetch(job, creds, recipe_dir / "cloud" / "results" / f"together-{job['job_id']}")
    tg.forget(job, creds)                                    # deletes the uploaded file and the job's outputs

IMPLEMENTED FROM DOCS, NOT YET RUN AGAINST THE REAL SERVICE. Together's hosts were unreachable from the machine this
was written on, so every request below is copied from Together's official Python SDKs and tested against a local
stub that answers the same way. Every path is in `PATHS` and can be overridden (`paths=` in the constructor), and
`base_url` can point anywhere. The sources read:

- together-python (the v1 SDK), github.com/togethercomputer/together-python, commit 37da5cd6f46b (2026-12-09):
  src/together/resources/finetune.py (create, retrieve, list, cancel, delete, events, checkpoints, download),
  src/together/resources/files.py + filemanager.py (the signed-URL upload), src/together/types/finetune.py
  (job statuses, events, LoRATrainingType, TrainingMethodSFT/DPO), src/together/utils/files.py (the dataset rules).
- together-py (the v2 SDK), github.com/togethercomputer/together-py, commit 4a5ebe74f59d (2026-12-18):
  src/together/resources/fine_tuning.py, src/together/lib/resources/fine_tuning.py (the request body),
  src/together/lib/resources/files.py (upload with a sha256 checksum, 409 when the file already exists),
  src/together/types/finetune_model_limits.py (max rank, target modules, sequence lengths),
  src/together/types/fine_tuning_estimate_price_response.py.

How a job goes (the same steps the SDKs take):

1. Upload: POST /files with multipart form fields purpose=fine-tune, file_name, file_type=jsonl and checksum (sha256
   of the file). Together answers 302 with a signed storage URL in `Location` and the file id in
   `X-Together-File-Id` (or 409 with {"file_id"} when it already holds a file with that checksum). The file is PUT
   to the signed URL WITHOUT the API key (the URL is its own credential), then POST /files/{id}/preprocess. A
   storage redirect during the PUT is followed only to https (http only when base_url itself is http) and never
   to a private or loopback address literal: together-py's _validate_upload_redirect_url, copied below. If the
   PUT or the preprocess call fails once Together has issued the file id, that file is deleted again (DELETE
   /files/{id}) and the error says whether the delete worked.
2. Price: POST /fine-tunes/estimate-price with the uploaded file id (asked again a few times while Together says
   the file isn't validated yet). A job Together says you can't afford, one over `options["max_price_usd"]`, or
   one with `max_price_usd` set and no estimate at all (unless `options["ignore_price_limit"]`) is not started,
   and the uploaded file is deleted again.
3. Create: POST /fine-tunes with the body the SDK builds: training_type {"type": "Lora", lora_r, lora_alpha,
   lora_dropout, lora_trainable_modules (comma-separated, or "all-linear")}, training_method {"method": "sft",
   train_on_inputs} or {"method": "dpo", ...}, n_epochs, learning_rate, lr_scheduler, batch_size, max_seq_length...
4. Watch: GET /fine-tunes/{id} (status pending|queued|running|compressing|uploading|cancel_requested|cancelled|error|
   user_error|completed) and GET /fine-tunes/{id}/events for the log. A status outside that list is read by its
   words (error/fail -> failed, cancelled -> cancelled, complete/succeed -> succeeded, delete/expire/timeout ->
   failed) or else reported as 'unknown status X, treated as running', with a logged warning.
5. Download: GET /finetune/download?ft_id={id}&checkpoint=adapter (redirects checked like upload redirects): a
   compressed archive (the SDK names it .tar.gz
   when the content type says x-tar, else .tar.zst). This module looks at the archive's first bytes instead
   (gzip, zstd, zip or plain tar), unpacks it safely and finds the PEFT folder (adapter_config.json +
   adapter_model.safetensors). zstd needs the `zstandard` package, Python 3.14's compression.zstd or the `zstd`
   tool; without one the archive is kept and the note says what to install.
6. Forget: DELETE /files/{id} for every upload and DELETE /fine-tunes/{id} (which removes the trained model and its
   checkpoints from your Together account). What the API wouldn't delete is listed.

Data. The recipe's data/train.jsonl rows carry "source" and "weight" next to "messages"; Together refuses extra
columns, so the plan writes a converted copy (only "messages", plus "tools" when present) to
<recipe>/cloud/staging/together/ and that copy is what's uploaded: the plan lists its size and sha256. ShareGPT
("conversations") and Alpaca ("instruction"/"input"/"output") rows are converted too. Every chat is checked against
Together's conversational rules before anything leaves: roles system|user|assistant|tool, a system message only
first, no role twice in a row, at least one assistant message, text content, weight 0 or 1. Problems are listed by
line; nothing is dropped unless `options["drop_invalid_rows"]` says so, and then the count is recorded.
data/prefs.jsonl (TRL's {"prompt", "chosen", "rejected"}) becomes Together's preference format ({"input":
{"messages"}, "preferred_output", "non_preferred_output"}) for `options["method"] = "dpo"`; Together supports DPO
(training_method "dpo"). A DPO job can continue an earlier Together job: `options["from_checkpoint"] = "ft-..."`.

Training settings. plan() reads the recipe's own settings from recipe.json "hyperparameters" (what
packs/lora_recipe.py writes: r, alpha, dropout, lr, epochs, max_seq, batch, grad_accum, seed, targets, train_on),
then older spellings (lora.*, train.*, training.*), then plan options. targets 'attention' becomes the attention
modules of that model family that Together offers (FAMILIES[...]["attention_targets"]), so an attention-only
recipe stays attention-only and its Qwen4 adapter can still come home through llama.cpp. train_on 'last' (learn
only each chat's last answer) sends earlier assistant answers with weight 0; 'last' and 'all' both mean
train_on_inputs false. Every value Together makes us change (rank over the model's max, fractional epochs,
a batch outside its range...) is changed in the open: plan's notes list each one. Settings Together can't take
at all (rank below 1, alpha 0, no offered module matches) are blockers, not quiet substitutions.

Models. Together's /fine-tunes API has no endpoint that lists the models it can fine-tune (neither SDK has one);
it answers GET /fine-tunes/models/limits?model_name=... for one model at a time. So `models()` asks the limits
endpoint about the candidates below (and any GLM / Qwen4 ids GET /models returns) and lists the ones that answer.
(Together's separate RL post-training service does list its models, GET /v1/rl/supported-models in together-py
resources/post_training/supported_models.py, but that is a different API, which this module doesn't drive.) The
candidate ids come from Together's model pages as read in Dec 2026 and are guesses until the limits endpoint
confirms them, so a plan made without a key (limits from the docs) is never 'ready to submit': it says to confirm
with your key first. Qwen4 35B A3B was announced (Dec 16 2026) for LoRA *post-training*; it may be offered only
by that RL service and not by /fine-tunes at all. Together listed LoRA fine-tuning of `zai-org/GLM-5.3` (rank at
most 16, attention modules only) — that is GLM-5.3, NOT GLM-5.3-Flash, the model your Spark serves. An adapter
trained on one doesn't fit the other, so a GLM recipe is refused unless Together offers a Flash model, or you pass
`options["allow_different_base"] = True` knowingly.

Consent. submit() is a second lock behind cloud_train's: it needs consent naming 'together' with uploads_ok True,
and private_data_ok True when the plan says the data is private (text from books you own, or data whose manifest
can't vouch for it: cloud_train.recipe_privacy's rule, which plan() uses so both locks agree). It takes
that consent from options["consent"]; or from the plan's own consent block when that block says uploads_ok True
(cloud_train.consent_for's answer stored in the plan); or, for a call from cloud_train.submit_job (which checks
the user's consent and then calls submit without passing it on), from the matching entry submit_job has just
written to <recipe>/cloud/uploads.json: same provider, status 'uploading', the same files and sha256s, uploads_ok
(and private_data_ok) True, written in the last 10 minutes. A plan from plan_job without any of those uploads
nothing.

Credentials. The API key goes in the Authorization header of requests to `base_url` and nowhere else: not to the
signed upload URL, not to a download redirect on another host, not into job records, plans, logs, notes or errors
(every message is scrubbed of the key before it leaves this module).
"""
from __future__ import annotations

import hashlib
import ipaddress
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import zipfile
from datetime import datetime, timedelta, timezone
from pathlib import Path, PurePosixPath
from typing import Any, Callable, Iterable
from urllib.parse import urljoin, urlsplit

import httpx

try:
    from . import register              # the provider registry (cloud_providers/__init__.py)
except ImportError:                      # a copy without it: cloud_train finds PROVIDER below instead
    def register(cls):
        return cls

logger = logging.getLogger(__name__)

DEFAULT_BASE_URL = "https://api.together.xyz/v1"
KEY_ENV = "TOGETHER_API_KEY"
SDK_SOURCES = {
    "together-python": "github.com/togethercomputer/together-python@37da5cd6f46bd88ac163d70ecdf8371d360f23c7",
    "together-py": "github.com/togethercomputer/together-py@4a5ebe74f59d597d13c3d0f8245a86ef4f609ee8",
}
LABEL = "implemented from Together's SDK sources and docs; not yet run against the real service"

# Paths relative to base_url (which ends in /v1). From the SDKs named above.
PATHS = {
    "files": "files",                                  # POST: start an upload (302 to a signed URL)
    "file": "files/{id}",                              # GET / DELETE
    "file_preprocess": "files/{id}/preprocess",        # POST: after the PUT to the signed URL
    "models": "models",                                # GET: serverless models (used to find candidate ids)
    "limits": "fine-tunes/models/limits",              # GET ?model_name=
    "estimate": "fine-tunes/estimate-price",           # POST
    "jobs": "fine-tunes",                              # GET list / POST create
    "job": "fine-tunes/{id}",                          # GET / DELETE ?force=false
    "events": "fine-tunes/{id}/events",                # GET
    "checkpoints": "fine-tunes/{id}/checkpoints",      # GET
    "cancel": "fine-tunes/{id}/cancel",                # POST
    "download": "finetune/download",                   # GET ?ft_id=&checkpoint=adapter
}

ROLES = ("system", "user", "assistant", "tool")        # together-py lib/constants.py POSSIBLE_ROLES_CONVERSATION
MAX_SINGLE_UPLOAD = 5 * 2 ** 30                        # MULTIPART_THRESHOLD_GB: bigger files need multipart upload
_SAFE_FILE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")   # together-py lib/resources/files.py
_STATE = {"pending": "queued", "queued": "queued", "running": "running", "compressing": "running",
          "uploading": "running", "cancel_requested": "running", "cancelled": "cancelled", "error": "failed",
          "user_error": "failed", "completed": "succeeded"}
_RAW_FIELDS = ("id", "status", "model", "model_output_name", "adapter_output_name", "created_at", "updated_at",
               "started_at", "total_steps", "steps_completed", "epochs_completed", "n_epochs", "queue_depth",
               "token_count", "param_count", "total_price", "training_type", "training_method", "train_on_inputs",
               "progress", "n_checkpoints", "batch_size", "learning_rate", "from_checkpoint")

# The models a recipe may name, what "the same model" means for each, and Together ids to ask about.
# `must`: tokens that must all appear in a Together id (lower case, '.', '-', '_' and '/' removed) for it to be the
# model the Spark serves. `docs`: what Together's pages said in Dec 2026, used only when the API can't be asked.
# The candidates are the models' Hugging Face repo ids (cloud_train.MODEL_FACTS, kept equal by
# engine/tests/cloud_train_test.py ModelFactsTest): Qwen/Qwen4-35B-A3B (Hugging Face's Qwen4 post,
# https://raw.githubusercontent.com/huggingface/blog/main/qwen4.md; ~35B main parameters, ~3.8B active, plus a ~20.5B
# Per-Layer N-gram Embedding table, ~56B in total) and zai-org/GLM-5.3-Flash
# (https://huggingface.co/zai-org/GLM-5.3-Flash, https://docs.z.ai/guides/vlm/glm-5.3-flash.md; 320B total / 18B
# active), plus zai-org/GLM-5.3, which Together listed and which is NOT the Flash model.
FAMILIES = {
    "glm": {
        "spark_model": "GLM-5.3-Flash",
        "must": ("glm53", "flash"),
        "match": ("glm",),
        "candidates": ("zai-org/GLM-5.3-Flash", "zai-org/GLM-5.3"),
        "attention_targets": ("q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"),
    },
    "qwen4": {
        "spark_model": "Qwen4-35B-A3B",
        "must": ("qwen4", "35b", "a3b"),
        "match": ("qwen4",),
        "candidates": ("Qwen/Qwen4-35B-A3B",),
        "attention_targets": ("q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"),
    },
}
# What Together's pages said in Dec 2026. Never enough on its own to submit: plan() made from these says to confirm
# with your key first. `service`: which Together API the page was about ("fine-tunes" is the one this module drives;
# "post-training" may be the separate RL service at /v1/rl/..., see the module docstring).
DOCS_MODELS = {
    "zai-org/GLM-5.3": {"family": "glm", "max_rank": 16, "default_rank": 16, "context": 50688,
                        "targets": ["q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj", "o_proj"],
                        "service": "fine-tunes",
                        "source": "Together's fine-tuning model list (Dec 2026): SFT context 50,688, LoRA rank "
                                  "default and max 16, attention modules only"},
    "Qwen/Qwen4-35B-A3B": {"family": "qwen4", "max_rank": 64, "default_rank": None, "context": None,
                           "targets": [], "service": "post-training",
                           "source": "Together's announcement (Dec 16 2026): Qwen4 35B A3B for text-only LoRA "
                                     "post-training, rank up to 64. The id is Qwen's Hugging Face repo "
                                     "(huggingface.co/Qwen/Qwen4-35B-A3B, linked from Hugging Face's Qwen4 post); "
                                     "that Together uses the same id isn't confirmed, the targets weren't listed, "
                                     "and 'post-training' may mean Together's RL service, not /fine-tunes"},
}
_EXPERT_HINTS = ("expert", "gate_proj", "up_proj", "down_proj", "w_up", "w_gate", "w_down", "w1", "w2", "w3",
                 "shared_expert")
_QWEN4_RL_NOTE = ("Together announced Qwen4 35B A3B (Dec 16 2026) for LoRA post-training; that may be its separate "
                  "RL post-training service (GET /v1/rl/supported-models in together-py), a different API this "
                  "module doesn't drive, so Qwen4 may not be offered by /fine-tunes at all. To train Qwen4 "
                  "yourself and keep the weights, use the 'hf-jobs' or 'ssh' providers.")
# Leaf names of attention-like projections, the same list as the recipe's trainer (lora_templates/train_lora.py
# ATTENTION_LEAVES): used for targets 'attention' when the model is neither GLM nor Qwen4.
ATTENTION_LEAVES = ("q_proj", "k_proj", "v_proj", "o_proj", "qkv_proj", "in_proj_qkv", "in_proj_z", "out_proj",
                    "q_a_proj", "q_b_proj", "kv_a_proj_with_mqa", "kv_b_proj")
# How long a cloud_train ledger entry counts as the consent for the submit() call that follows it (submit_job
# writes the entry and calls submit() straight away; a stale entry from a crashed run must not count).
LEDGER_CONSENT_WINDOW = timedelta(minutes=10)
_REDIRECTS = (301, 302, 303, 307, 308)
# estimate-price reasons that mean "ask again in a moment" (the file was just uploaded and is still being checked)
_TRANSIENT_ESTIMATE = re.compile(r"not[_\s-]*validated|validat|process|pending|not[_\s-]*ready", re.I)


class TogetherError(RuntimeError):
    """A Together request failed or a step was refused. The message never contains the API key."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _norm(s: str) -> str:
    return re.sub(r"[\s._/\-]+", "", str(s).lower())


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _state_of(status: Any) -> tuple[str, str | None]:
    """Together's job status as one of the protocol's five states, and a note when the status isn't one of the ten
    the SDKs list (together-python types/finetune.py FinetuneJobStatus; together-py's finetune_response.py lacks
    'user_error', so the lists already drift). An unknown status is read by its words; one that says nothing we
    recognise is 'running', and the note says so plainly."""
    st = str(status or "").strip().lower()
    if not st:
        return "queued", None
    if st in _STATE:
        return _STATE[st], None
    if "error" in st or "fail" in st:
        state = "failed"
    elif st in ("cancelled", "canceled") or (st.startswith("cancel") and st.endswith("ed")) or "stopped" in st:
        state = "cancelled"
    elif any(w in st for w in ("complete", "succeed", "success", "finished")):
        state = "succeeded"
    elif any(w in st for w in ("delete", "expire", "timeout", "timed_out", "abort", "killed")):
        state = "failed"
    else:
        return "running", f"unknown status {st!r}, treated as running"
    return state, f"Together reports {st!r}, a status this module doesn't know; read as {state}"


# --- redirect checks, copied from together-py 4a5ebe74 src/together/lib/resources/files.py
# (_parse_ipv4_component, _parse_posix_ipv4, _parse_hostname_ip, _ip_is_non_public, _validate_upload_redirect_url)

def _ipv4_part(part: str) -> int | None:
    try:
        if part[:2].lower() == "0x":
            return int(part, 16) if len(part) > 2 else None
        if len(part) > 1 and part[0] == "0" and all(c in "01234567" for c in part):
            return int(part, 8)
        if part.isdecimal():
            return int(part, 10)
    except ValueError:
        return None
    return None


def _ip_literal(host: str):
    """The IP address `host` spells, in any form getaddrinfo accepts (127.1, 0177.0.0.1, 2130706433, 0x7f000001,
    ::ffff:127.0.0.1...), or None for a name."""
    try:
        return ipaddress.ip_address(host)
    except ValueError:
        pass
    parts = host.lower().split(".")
    if not parts or len(parts) > 4:
        return None
    nums = [_ipv4_part(p) for p in parts]
    if any(n is None for n in nums):
        return None
    try:
        if len(nums) == 1:
            return ipaddress.IPv4Address(nums[0])
        if len(nums) == 2:
            return None if nums[0] > 0xFF or nums[1] > 0xFFFFFF else ipaddress.IPv4Address((nums[0] << 24) | nums[1])
        if len(nums) == 3:
            if nums[0] > 0xFF or nums[1] > 0xFF or nums[2] > 0xFFFF:
                return None
            return ipaddress.IPv4Address((nums[0] << 24) | (nums[1] << 16) | nums[2])
        if any(n > 0xFF for n in nums):
            return None
        return ipaddress.IPv4Address((nums[0] << 24) | (nums[1] << 16) | (nums[2] << 8) | nums[3])
    except (ValueError, ipaddress.AddressValueError):
        return None


def redirect_refusal(url: str, allow_http: bool) -> str | None:
    """Why a redirect to `url` must not be followed (None when it may): it isn't https (unless `allow_http`, which
    is when base_url itself is http), it has no host, or it names localhost, a cloud metadata host, or a private,
    loopback or link-local address literal (unless `allow_http`). Like the SDK, this doesn't resolve DNS names."""
    parts = urlsplit(url)
    if not (parts.scheme == "https" or (parts.scheme == "http" and allow_http)):
        return f"it isn't https ({parts.scheme or 'no scheme'})"
    host = (parts.hostname or "").lower()
    if not host:
        return "it names no host"
    if host == "metadata.google.internal":
        return "it points at a cloud metadata host"
    if not allow_http:
        if host == "localhost" or host.endswith(".localhost"):
            return "it points at localhost"
        ip = _ip_literal(host)
        if ip is not None:
            cand = ip.ipv4_mapped if isinstance(ip, ipaddress.IPv6Address) and ip.ipv4_mapped else ip
            if not cand.is_global:
                return f"it points at a non-public address ({host})"
    return None


def _sentence(text: str) -> str:
    """`text` ending in a full stop, so more can follow it."""
    text = text.rstrip()
    return text if not text or text.endswith((".", "!", "?")) else text + "."


def _show_url(url: str) -> str:
    """scheme://host/path of `url`, without its query (a signed URL's query is its signature)."""
    p = urlsplit(url)
    return f"{p.scheme}://{p.hostname or ''}{p.path}"


def _rget(d: dict, *paths, default=None):
    """The first value found at any of the dotted `paths` in nested dict `d` (recipe.json spellings vary)."""
    for p in paths:
        cur: Any = d
        for part in p.split("."):
            if isinstance(cur, dict) and part in cur:
                cur = cur[part]
            else:
                cur = None
                break
        if cur is not None:
            return cur
    return default


def _setting(options: dict, opt: str | None, recipe: dict, *paths) -> tuple[Any, str | None]:
    """One training setting and where it came from: options[opt] when given (not None), else the first recipe.json
    path in `paths` that holds a value (lora_recipe.py writes "hyperparameters.*", listed first by the callers;
    older spellings follow), else (None, None)."""
    if opt and (options or {}).get(opt) is not None:
        return options[opt], f"plan option {opt}"
    for p in paths:
        v = _rget(recipe, p)
        if v is not None:
            return v, f"recipe.json {p}"
    return None, None


def _number(v: Any) -> float | None:
    """`v` as a finite float, or None (bools, text that isn't a number, NaN and infinity are not numbers here)."""
    if isinstance(v, bool):
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _write_atomic(path: Path, text: str):
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as f:
            f.write(text)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# ------------------------------------------------------------------------------------------------ dataset rules

def check_messages(messages, require_assistant: bool = True) -> list[str]:
    """Why a chat breaks Together's conversational rules (an empty list when it doesn't). The rules are the v1 SDK's
    validate_messages (utils/files.py), which Together now runs on its servers after upload: a non-empty list of
    {"role", "content"} dicts; roles system, user, assistant or tool; no role twice in a row; at least one assistant
    message (for training data); "weight" 0 or 1 when present. Two more checks of our own, because a chat that
    passes them still trains badly: a system message only first, and text that isn't empty. Content as a list of
    parts (images) is refused: the LoRA routes here are text-only."""
    if not isinstance(messages, list):
        return [f"'messages' must be a list, not {type(messages).__name__}"]
    if not messages:
        return ["'messages' is empty"]
    problems, prev, has_assistant = [], None, False
    for i, m in enumerate(messages):
        where = f"message {i + 1}"
        if not isinstance(m, dict):
            problems.append(f"{where} is not an object")
            continue
        role = m.get("role")
        if not isinstance(role, str) or role not in ROLES:
            problems.append(f"{where} has role {role!r}; Together accepts {', '.join(ROLES)}")
        elif prev is not None and role == prev:
            problems.append(f"{where} repeats the role {role!r}: roles must alternate (user, assistant, user...)")
        if role == "system" and i > 0:
            problems.append(f"{where} is a system message after the start of the chat")
        if "weight" in m and (not isinstance(m["weight"], int) or isinstance(m["weight"], bool)
                              or m["weight"] not in (0, 1)):
            problems.append(f"{where} has weight {m['weight']!r}; Together accepts 0 or 1")
        content = m.get("content")
        if isinstance(content, list):
            problems.append(f"{where} has multimodal content; only text is trained here")
        elif not isinstance(content, str) or not content.strip():
            if not (role == "assistant" and m.get("tool_calls")):
                problems.append(f"{where} ({role}) has no text")
        has_assistant |= role == "assistant"
        prev = role if isinstance(role, str) else prev
    if require_assistant and not has_assistant:
        problems.append("no assistant message (nothing to learn from)")
    return problems


_SHAREGPT_ROLE = {"system": "system", "human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant",
                  "model": "assistant", "bot": "assistant", "tool": "tool", "function": "tool"}


def _sharegpt(conv) -> list:
    if not isinstance(conv, list):
        return conv
    out = []
    for t in conv:
        if isinstance(t, dict) and "from" in t:
            out.append({"role": _SHAREGPT_ROLE.get(str(t.get("from")).lower(), t.get("from")),
                        "content": t.get("value")})
        else:
            out.append(t)
    return out


def _alpaca(row: dict) -> list:
    msgs = []
    if str(row.get("system") or "").strip():
        msgs.append({"role": "system", "content": row["system"]})
    for pair in row.get("history") or []:
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            msgs += [{"role": "user", "content": pair[0]}, {"role": "assistant", "content": pair[1]}]
    user = str(row.get("instruction") or "")
    if str(row.get("input") or "").strip():
        user = f"{user}\n\n{row['input']}" if user else str(row["input"])
    msgs.append({"role": "user", "content": user})
    if "output" in row:
        msgs.append({"role": "assistant", "content": row.get("output")})
    return msgs


def to_together_chat(row: dict, train_on: str = "all") -> tuple[dict | None, list[str]]:
    """One train.jsonl row as a Together conversational record ({"messages"} plus "tools" when present), and the
    problems with it. Periscope's own "source" and "weight" columns are left out: Together refuses columns it doesn't
    know (v1 SDK _check_jsonl: 'Found extra column').

    `train_on`: "all" (default) leaves the messages as they are, so Together trains every assistant answer; "last"
    (the recipe trainer's default: learn only each chat's last answer) gives every earlier assistant message
    "weight": 0, Together's per-message switch for 'don't train on this one' (0 or 1, v1 SDK utils/files.py
    _check_message_weight; our reading of Together's data-preparation page). A weight already on a message is
    kept."""
    if not isinstance(row, dict):
        return None, ["the line is not a JSON object"]
    if "messages" in row:
        msgs = row["messages"]
    elif "conversations" in row:
        msgs = _sharegpt(row["conversations"])
    elif "instruction" in row:
        msgs = _alpaca(row)
    else:
        return None, [f"no 'messages', 'conversations' or 'instruction' (keys: {', '.join(sorted(row)) or 'none'})"]
    if isinstance(msgs, list):
        msgs = [{k: v for k, v in m.items() if k in ("role", "content", "weight", "tool_calls", "tool_call_id")}
                if isinstance(m, dict) else m for m in msgs]
    problems = check_messages(msgs)
    if not problems and train_on == "last":
        answers = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
        msgs = [({**m, "weight": 0} if i in answers[:-1] and "weight" not in m else m) for i, m in enumerate(msgs)]
    rec = {"messages": msgs}
    if isinstance(row.get("tools"), list):
        rec["tools"] = row["tools"]
    return (None if problems else rec), problems


def _assistant_turn(x) -> list | None:
    """A preference answer as Together wants it: a list holding exactly one assistant message."""
    if isinstance(x, str):
        return [{"role": "assistant", "content": x}]
    if isinstance(x, dict):
        x = [x]
    if isinstance(x, list) and len(x) == 1 and isinstance(x[0], dict):
        m = x[0]
        if "from" in m:
            m = {"role": _SHAREGPT_ROLE.get(str(m["from"]).lower(), m["from"]), "content": m.get("value")}
        return [{"role": m.get("role"), "content": m.get("content")}]
    return None


def to_together_preference(row: dict) -> tuple[dict | None, list[str]]:
    """One prefs.jsonl row (TRL's {"prompt": [messages], "chosen": [...], "rejected": [...]}, or the ShareGPT /
    Alpaca variants train_export writes) as Together's preference record {"input": {"messages"},
    "preferred_output": [assistant], "non_preferred_output": [assistant]} (v1 SDK validate_preference_openai: the
    input must not end with an assistant message; each output is exactly one assistant message with content)."""
    if not isinstance(row, dict):
        return None, ["the line is not a JSON object"]
    if isinstance(row.get("prompt"), list):
        msgs = row["prompt"]
    elif isinstance(row.get("prompt"), str):
        msgs = [{"role": "user", "content": row["prompt"]}]
    elif "conversations" in row:
        msgs = _sharegpt(row["conversations"])
    elif "instruction" in row:
        msgs = _alpaca({k: v for k, v in row.items() if k != "output"})
    else:
        return None, ["no 'prompt', 'conversations' or 'instruction'"]
    problems = [f"prompt: {p}" for p in check_messages(msgs, require_assistant=False)]
    if isinstance(msgs, list) and msgs and isinstance(msgs[-1], dict) and msgs[-1].get("role") == "assistant":
        problems.append("the prompt ends with an assistant message")
    outs = {}
    for src, dst in (("chosen", "preferred_output"), ("rejected", "non_preferred_output")):
        turn = _assistant_turn(row.get(src))
        if turn is None:
            problems.append(f"'{src}' must be one assistant answer")
        elif turn[0].get("role") != "assistant" or not isinstance(turn[0].get("content"), str) \
                or not turn[0]["content"].strip():
            problems.append(f"'{src}' must be an assistant message with text")
        outs[dst] = turn
    if problems:
        return None, problems
    return {"input": {"messages": msgs}, **outs}, []


def stage_jsonl(src: Path, dst: Path, convert: Callable[[dict], tuple[dict | None, list[str]]],
                drop_invalid: bool) -> dict:
    """Convert every line of `src` with `convert` and write the result to `dst` (only when there are no problems,
    or `drop_invalid` is set). Returns {"rows", "written", "dropped", "problems": [{"line", "problems"}], "chars",
    "path", "bytes", "sha256"}. Nothing is cut silently: every bad line is listed with its line number."""
    out_lines, problems, chars, rows = [], [], 0, 0
    with open(src, encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            rows += 1
            try:
                row = json.loads(line)
            except ValueError as e:
                problems.append({"line": n, "problems": [f"not JSON ({e.msg})"]})
                continue
            rec, why = convert(row)
            if why:
                problems.append({"line": n, "problems": why})
                continue
            text = json.dumps(rec, ensure_ascii=False, sort_keys=True)
            chars += sum(len(str(m.get("content") or "")) for m in _all_messages(rec))
            out_lines.append(text)
    res = {"rows": rows, "written": len(out_lines), "dropped": len(problems), "problems": problems,
           "chars": chars, "path": None, "bytes": 0, "sha256": None}
    if out_lines and (not problems or drop_invalid):
        _write_atomic(dst, "\n".join(out_lines) + "\n")
        res.update(path=str(dst), bytes=dst.stat().st_size, sha256=_sha256(dst))
    else:
        dst.unlink(missing_ok=True)        # an earlier plan's copy must not look ready to upload
    return res


def _all_messages(rec: dict) -> Iterable[dict]:
    if "messages" in rec:
        yield from (m for m in rec["messages"] if isinstance(m, dict))
    else:
        yield from (m for m in rec.get("input", {}).get("messages", []) if isinstance(m, dict))
        yield from rec.get("preferred_output") or []
        yield from rec.get("non_preferred_output") or []


# ------------------------------------------------------------------------------------------------- archives

def _zstd_opener() -> Callable[[Path], Any] | None:
    """A function that opens a .zst file as a readable stream, from whatever this machine has: the `zstandard`
    package, Python 3.14's compression.zstd, or the `zstd` command. None when there's nothing."""
    try:
        import zstandard  # type: ignore

        return lambda p: zstandard.ZstdDecompressor().stream_reader(open(p, "rb"), closefd=True)
    except ImportError:
        pass
    try:
        from compression import zstd as _z  # type: ignore

        return lambda p: _z.open(p, "rb")
    except ImportError:
        pass
    exe = shutil.which("zstd")
    if exe:
        def _cli(p):
            proc = subprocess.Popen([exe, "-dc", str(p)], stdout=subprocess.PIPE)
            return proc.stdout
        return _cli
    return None


def archive_kind(path: Path) -> str:
    """'gzip', 'zstd', 'zip', 'tar' or 'unknown', from the file's first bytes (not its name or content type)."""
    with open(path, "rb") as f:
        head = f.read(512)
    if head[:2] == b"\x1f\x8b":
        return "gzip"
    if head[:4] == b"\x28\xb5\x2f\xfd":
        return "zstd"
    if head[:4] == b"PK\x03\x04":
        return "zip"
    if len(head) >= 262 and head[257:262] == b"ustar":
        return "tar"
    return "unknown"


def _safe_member(name: str) -> bool:
    """Would an archive entry called `name` stay inside the folder it's unpacked into?"""
    if not name or name.startswith(("/", "\\")) or re.match(r"^[A-Za-z]:", name):
        return False
    return ".." not in PurePosixPath(name.replace("\\", "/")).parts


def unpack_archive(path: Path, out: Path, zstd_opener=None) -> list[str]:
    """Unpack a downloaded archive into `out` and return the files written (relative paths). Refuses members that
    would land outside `out` (absolute paths, '..', links, devices): tarfile's 'data' filter plus our own check."""
    kind = archive_kind(path)
    out.mkdir(parents=True, exist_ok=True)
    if kind == "zip":
        with zipfile.ZipFile(path) as z:
            for name in z.namelist():
                if not _safe_member(name):
                    raise TogetherError(f"the archive holds an unsafe path {name!r}; nothing was unpacked from it")
            z.extractall(out)
    elif kind in ("gzip", "tar", "zstd"):
        if kind == "zstd":
            opener = zstd_opener if zstd_opener is not None else _zstd_opener()
            if opener is None:
                raise TogetherError("zstd-missing")
            stream = opener(path)
            tf = tarfile.open(fileobj=stream, mode="r|")
        else:
            stream = None
            tf = tarfile.open(path, mode="r:*")
        try:
            members = []
            for m in tf:
                if not _safe_member(m.name) or m.issym() or m.islnk() or m.isdev():
                    raise TogetherError(f"the archive holds an unsafe entry {m.name!r}; unpacking stopped")
                tf.extract(m, out, filter="data")
                members.append(m.name)
        finally:
            tf.close()
            if stream is not None:
                stream.close()
    else:
        raise TogetherError(f"the download isn't an archive this module knows (first bytes {path.read_bytes()[:8]!r})")
    return sorted(str(p.relative_to(out)) for p in out.rglob("*") if p.is_file())


def find_adapter_dir(root: Path) -> Path | None:
    """The folder under `root` holding adapter_config.json, preferring one that also has adapter_model.safetensors
    (then adapter_model.bin); the shallowest such folder when there are several."""
    found = sorted(root.rglob("adapter_config.json"), key=lambda p: (len(p.parts), str(p)))
    best = None
    for cfg in found:
        d = cfg.parent
        if (d / "adapter_model.safetensors").is_file():
            return d
        if best is None and (d / "adapter_model.bin").is_file():
            best = d
    return best or (found[0].parent if found else None)


# ------------------------------------------------------------------------------------------------- the provider

@register
class TogetherProvider:
    """Together AI managed fine-tuning (LoRA SFT, and DPO from preference data) for a lora-recipe/1 folder."""

    name = "together"
    title = "Together AI"
    key_env = (KEY_ENV,)
    docs = [
        "https://docs.together.ai/docs/fine-tuning-overview",
        "https://docs.together.ai/docs/fine-tuning-data-preparation",
        "https://docs.together.ai/docs/fine-tuning-models",
        "https://docs.together.ai/reference/post-fine-tunes",
        "https://docs.together.ai/reference/get-finetune-download",
        "https://docs.together.ai/docs/preference-fine-tuning",
        "https://github.com/togethercomputer/together-python/blob/37da5cd6f46bd88ac163d70ecdf8371d360f23c7/src/together/resources/finetune.py",
        "https://github.com/togethercomputer/together-py/blob/4a5ebe74f59d597d13c3d0f8245a86ef4f609ee8/src/together/lib/resources/files.py",
    ]
    label = LABEL

    def __init__(self, base_url=None, client=None, runner=None, **cfg):
        """`base_url`: the API root (default https://api.together.xyz/v1; a stub's URL in tests). `client`: an
        httpx.Client to send requests with (tests pass one built on httpx.MockTransport). `runner` isn't used
        (Together runs the training). Other settings in `cfg`: `paths` (override entries of PATHS), `retries`
        (transient failures on reads, default 2), `sleep` (the wait function, for tests), `timeout` (seconds,
        default 60), `candidates` (more model ids to ask the limits endpoint about), `offline` (plan() never calls
        the API), `creds` (used by plan() when its options carry none; never written anywhere), `now` (clock)."""
        self.base_url = (base_url or cfg.pop("base", None) or DEFAULT_BASE_URL).rstrip("/")
        self._client = client
        self._own_client = client is None
        self.runner = runner
        self.paths = {**PATHS, **(cfg.pop("paths", None) or {})}
        self.retries = int(cfg.pop("retries", 2))
        self._sleep = cfg.pop("sleep", time.sleep)
        self.timeout = float(cfg.pop("timeout", 60))
        self.extra_candidates = tuple(cfg.pop("candidates", ()) or ())
        self.offline = bool(cfg.pop("offline", False))
        self._creds = cfg.pop("creds", None)
        self._clock = cfg.pop("now", _now)
        self.cfg = cfg
        self._models_cache: list[dict] | None = None
        self._models_note = ""

    def __repr__(self):
        return f"TogetherProvider(base_url={self.base_url!r})"

    # ------------------------------------------------------------------ HTTP plumbing (the key stays in here)

    @property
    def client(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=httpx.Timeout(self.timeout, read=max(self.timeout, 600.0)),
                                        follow_redirects=False)
        return self._client

    def close(self):
        if self._own_client and self._client is not None:
            self._client.close()
            self._client = None

    @staticmethod
    def _key(creds: dict | None) -> str:
        key = (creds or {}).get(KEY_ENV) or (creds or {}).get("api_key") or ""
        if not key:
            raise TogetherError(f"{KEY_ENV} isn't set: save your Together API key first (lora cloud login together)")
        return str(key)

    @staticmethod
    def _secrets(creds: dict | None) -> list[str]:
        return [str(v) for v in (creds or {}).values() if v and len(str(v)) >= 6]

    def _redact(self, text: Any, creds: dict | None) -> str:
        """`text` with every credential value replaced by '***' (and any 'Bearer xyz' too)."""
        s = str(text)
        for v in sorted(self._secrets(creds), key=len, reverse=True):
            s = s.replace(v, "***")
        return re.sub(r"(?i)(bearer\s+)[^\s\"',;]+", r"\1***", s)

    def _url(self, name: str, **ids) -> str:
        return f"{self.base_url}/{self.paths[name].format(**ids).lstrip('/')}"

    def _same_origin(self, url: str) -> bool:
        a, b = urlsplit(url), urlsplit(self.base_url)
        return (a.scheme, a.hostname, a.port) == (b.scheme, b.hostname, b.port)

    def _allow_http(self) -> bool:
        """Plain-http redirects are allowed only when base_url itself is http (a local stub or proxy)."""
        return urlsplit(self.base_url).scheme == "http"

    def _next_hop(self, current: str, location: str, what: str, creds: dict | None = None) -> str:
        """The absolute URL a redirect points to, after checking it may be followed (redirect_refusal, and it
        mustn't carry a credential value: requesting it would put the key in URLs and HTTP logs); a TogetherError
        otherwise. The message shows the target without its query (a signed URL's signature)."""
        nxt = urljoin(current, location)
        why = redirect_refusal(nxt, self._allow_http())
        if not why and any(v in nxt for v in self._secrets(creds)):
            why = "the URL contains your credentials"
            nxt = self._redact(nxt, creds)
        if why:
            raise TogetherError(f"refused to follow a redirect during {what} to {_show_url(nxt)}: {why}; nothing "
                                f"was sent there")
        return nxt

    def _request(self, method: str, name_or_url: str, creds: dict, *, ids: dict | None = None,
                 params=None, json_body=None, files=None, headers=None, auth: bool = True,
                 ok=(200,), stream_to: Path | None = None, follow: int = 0,
                 retry: bool | None = None) -> httpx.Response:
        """Send one request. `name_or_url`: a PATHS key or an absolute URL. The key is added only when `auth` and
        the URL is on base_url's origin. Reads (GET/DELETE, or any request with `retry=True`, such as the
        read-only price estimate) are retried on 429/5xx and connection errors; creates and uploads are not (a
        retry could start a second job). Redirects (at most `follow`) are checked with redirect_refusal before
        they're followed. Status codes outside `ok` raise TogetherError with a scrubbed message. With
        `stream_to`, the body is written to that file."""
        url = name_or_url if "://" in name_or_url else self._url(name_or_url, **(ids or {}))
        hdrs = {"User-Agent": "periscope-cloud-train/1", **(headers or {})}
        if auth and self._same_origin(url):
            hdrs["Authorization"] = f"Bearer {self._key(creds)}"
        retried = retry if retry is not None else method in ("GET", "DELETE")
        attempts = 1 + (self.retries if retried else 0)
        last_exc = None
        for attempt in range(attempts):
            try:
                if stream_to is not None:
                    with self.client.stream(method, url, params=params, headers=hdrs,
                                            follow_redirects=False) as r:
                        if r.status_code in _REDIRECTS and follow > 0 and r.headers.get("location"):
                            nxt = self._next_hop(url, r.headers["location"], f"{method} {urlsplit(url).path}", creds)
                            return self._request(method, nxt, creds, headers=headers, auth=auth, ok=ok,
                                                 stream_to=stream_to, follow=follow - 1, retry=retry)
                        if r.status_code in ok:
                            stream_to.parent.mkdir(parents=True, exist_ok=True)
                            with open(stream_to, "wb") as f:
                                for chunk in r.iter_bytes(1 << 20):
                                    f.write(chunk)
                            return r
                        r.read()
                        resp = r
                else:
                    resp = self.client.request(method, url, params=params, json=json_body, files=files,
                                               headers=hdrs, follow_redirects=False)
                if resp.status_code in ok:
                    return resp
                if resp.status_code in _REDIRECTS and follow > 0 and resp.headers.get("location"):
                    nxt = self._next_hop(url, resp.headers["location"], f"{method} {urlsplit(url).path}", creds)
                    return self._request(method, nxt, creds, params=None, json_body=json_body, files=files,
                                         headers=headers, auth=auth, ok=ok, follow=follow - 1, retry=retry)
                if resp.status_code in (429, 500, 502, 503, 504) and attempt + 1 < attempts:
                    self._sleep(min(8.0, 1.0 * 2 ** attempt))
                    continue
                raise TogetherError(self._redact(self._http_error(method, url, resp), creds))
            except httpx.TransportError as e:
                last_exc = e
                if attempt + 1 < attempts:
                    self._sleep(min(8.0, 1.0 * 2 ** attempt))
                    continue
                raise TogetherError(self._redact(f"{method} {urlsplit(url).path}: couldn't reach Together "
                                                 f"({type(e).__name__}: {e})", creds)) from None
        raise TogetherError(self._redact(f"{method} {_show_url(url)}: gave up ({last_exc})", creds))

    @staticmethod
    def _http_error(method: str, url: str, resp: httpx.Response) -> str:
        try:
            body = resp.json()
            msg = body.get("error", body) if isinstance(body, dict) else body
            if isinstance(msg, dict):
                msg = msg.get("message") or json.dumps(msg)[:500]
        except (ValueError, UnicodeDecodeError):
            msg = resp.text[:500] if resp.text else ""
        hint = {401: " (the API key was refused: check TOGETHER_API_KEY)", 403: " (not allowed for this key)",
                404: " (not found)", 429: " (rate limited: try again in a minute)"}.get(resp.status_code, "")
        return f"Together {method} {urlsplit(url).path} answered HTTP {resp.status_code}{hint}: {msg}".rstrip(": ")

    def _json(self, resp: httpx.Response, creds: dict) -> Any:
        try:
            return resp.json()
        except ValueError:
            raise TogetherError(self._redact(f"Together sent something that isn't JSON from "
                                             f"{urlsplit(str(resp.request.url)).path}: {resp.text[:200]!r}",
                                             creds)) from None

    # ------------------------------------------------------------------------------------- check and models

    def check(self, creds: dict) -> dict:
        """Is the key there, and does Together accept it? (GET /fine-tunes, which needs a valid key.) Together's
        API has no 'who am I' call, so `account` stays None."""
        if not ((creds or {}).get(KEY_ENV) or (creds or {}).get("api_key")):
            return {"ok": False, "problems": [f"{KEY_ENV} isn't set"], "account": None}
        try:
            self._request("GET", "jobs", creds)
        except TogetherError as e:
            return {"ok": False, "problems": [str(e)], "account": None}
        return {"ok": True, "problems": [], "account": None,
                "note": "the key works for fine-tuning (Together has no account lookup in its API)"}

    def limits(self, model_id: str, creds: dict) -> dict | None:
        """Together's fine-tuning limits for one model (GET /fine-tunes/models/limits?model_name=), or None when
        Together doesn't fine-tune it (404/400/422)."""
        try:
            r = self._request("GET", "limits", creds, params={"model_name": model_id}, ok=(200,))
        except TogetherError as e:
            if re.search(r"HTTP (400|404|422)\b", str(e)):
                return None
            raise
        data = self._json(r, creds)
        return data if isinstance(data, dict) else None

    def models(self, creds: dict) -> list[dict]:
        """The GLM and Qwen4 models Together will LoRA-train, confirmed one by one with the limits endpoint
        (Together can't list fine-tunable models in one call). Each entry: {"id", "name", "lora": {"max_rank",
        "default_rank", "targets"}, "context", "family", "same_as_spark_model", "confirmed": True, "limits"}.
        `self.models_note` says how the list was made and what was asked about but not offered."""
        ids, notes = [], []
        for fam in FAMILIES.values():
            ids += list(fam["candidates"])
        ids += list(self.extra_candidates)
        try:
            r = self._request("GET", "models", creds)
            listed = self._json(r, creds)
            listed = listed.get("data", []) if isinstance(listed, dict) else listed
            for m in listed or []:
                mid = m.get("id") if isinstance(m, dict) else None
                if mid and any(all(t in _norm(mid) for t in fam["match"]) for fam in FAMILIES.values()):
                    ids.append(mid)
        except TogetherError as e:
            notes.append(f"GET /models failed, so only the known candidate ids were asked about: {e}")
        out, not_offered = [], []
        for mid in sorted(set(ids), key=str.lower):
            lim = self.limits(mid, creds)
            lt = (lim or {}).get("lora_training")
            if not isinstance(lt, dict):
                not_offered.append(mid)
                continue
            fam = _family_of_id(mid)
            out.append({
                "id": mid, "name": lim.get("model_name") or mid,
                "lora": {"max_rank": lt.get("max_rank"), "default_rank": lt.get("default_rank"),
                         "targets": list(lt.get("target_modules") or [])},
                "context": lim.get("max_seq_length_sft"), "family": fam,
                "same_as_spark_model": bool(fam and _is_spark_model(mid, fam)),
                "confirmed": True, "limits": lim,
            })
        notes.insert(0, "Together has no endpoint that lists fine-tunable models; each id here answered "
                        "GET /fine-tunes/models/limits. Ids are candidates from Together's pages (Dec 2026) plus "
                        "any GLM/Qwen4 ids from GET /models.")
        if not_offered:
            notes.append("asked about but not offered for LoRA: " + ", ".join(not_offered))
        if not any(m["family"] == "qwen4" for m in out):
            notes.append(_QWEN4_RL_NOTE)
        self._models_note = " ".join(notes)
        self._models_cache = out
        return out

    @property
    def models_note(self) -> str:
        return self._models_note

    # ------------------------------------------------------------------------------------------------ plan

    def plan(self, recipe: dict, recipe_dir: Path, options: dict) -> dict:
        """What a Together run of this recipe would do, before anything is sent: the model id, the LoRA settings
        Together allows (a rank above the model's max is lowered to it, with a note), the converted data written
        to <recipe>/cloud/staging/together/ (path, bytes, sha256: exactly what submit uploads), the request body,
        a rough token count, the warnings (above all: Together's GLM is GLM-5.3, not GLM-5.3-Flash).

        The training settings come from the recipe: recipe.json "hyperparameters" first (r, alpha, dropout, lr,
        epochs, max_seq, batch, grad_accum, seed, targets, train_on: what packs/lora_recipe.py writes), then older
        spellings (lora.*, train.*, training.*). `settings_from` in the plan says where each one came from, and
        every value Together makes us change is in the notes.

        Options: "base_model_id" (a Together id; else picked from models()), "method" ("sft" default, or "dpo"
        from prefs.jsonl), "from_checkpoint" (DPO: continue a Together job), "dpo_beta", "allow_different_base"
        (train on a Together model that isn't the recipe's model, knowingly), "drop_invalid_rows", and overrides
        of the recipe's settings: "rank", "alpha", "epochs", "learning_rate", "batch_size" (int or "max"),
        "max_seq_length", "suffix"; "creds" (used to ask Together about models; never stored). Without "creds",
        the key cloud_train would use (environment, then the saved credentials file) is used. With none, the
        limits from Together's docs fill the plan in, and the plan is NOT ready to submit: those limits are
        unconfirmed until Together's API is asked."""
        options = dict(options or {})
        creds = options.pop("creds", None) or self._creds or (None if self.offline else _saved_creds())
        recipe_dir = Path(recipe_dir)
        recipe = recipe or {}
        notes, warnings, blockers = [LABEL[0].upper() + LABEL[1:] + "."], [], []
        consent_warnings: list[str] = []
        method = str(options.get("method") or "sft").lower()
        if method not in ("sft", "dpo"):
            blockers.append(f"method {method!r} isn't one Together offers here (sft or dpo)")
            method = "sft"

        # ---- the data
        data_dir = Path(_rget(recipe, "data_dir", "data.dir", default=None)
                        or (recipe.get("data") if isinstance(recipe.get("data"), str) else None)
                        or recipe_dir / "data")
        if not data_dir.is_absolute():
            data_dir = recipe_dir / data_dir
        privacy = _privacy(recipe, recipe_dir, data_dir)
        private, book_text = privacy["private"], privacy["book_text"]
        train_on, _ = _setting({}, None, recipe, "hyperparameters.train_on", "train_on", "train.train_on",
                               "training.train_on")
        train_on = str(train_on).strip().lower() if train_on is not None else None
        stage_dir = recipe_dir / "cloud" / "staging" / "together"
        src = data_dir / ("prefs.jsonl" if method == "dpo" else "train.jsonl")
        staged = None
        problems: list[dict] = []
        masked = [0]
        if not src.is_file():
            blockers.append(f"{src} doesn't exist" + (" (export the recipe with preference data first)"
                                                      if method == "dpo" else ""))
        else:
            if method == "dpo":
                conv = to_together_preference
            else:
                mode = "last" if train_on == "last" else "all"

                def conv(row, _mode=mode):
                    rec, why = to_together_chat(row, train_on=_mode)
                    if rec is not None and _mode == "last" and sum(
                            1 for m in rec["messages"] if isinstance(m, dict) and m.get("role") == "assistant") > 1:
                        masked[0] += 1
                    return rec, why
            dst = stage_dir / ("prefs.together.jsonl" if method == "dpo" else "train.together.jsonl")
            staged = stage_jsonl(src, dst, conv, bool(options.get("drop_invalid_rows")))
            problems = staged["problems"]
            if problems and not options.get("drop_invalid_rows"):
                blockers.append(f"{len(problems)} of {staged['rows']} rows in {src.name} break Together's format "
                                f"(see data_problems); fix them or pass drop_invalid_rows to leave them out")
            elif problems:
                notes.append(f"{len(problems)} of {staged['rows']} rows in {src.name} broke Together's format and "
                             f"are left out of the upload (listed in data_problems)")
            if staged["written"] == 0:
                blockers.append(f"no usable rows in {src.name}")
            elif staged["bytes"] > MAX_SINGLE_UPLOAD:
                blockers.append(f"the converted file is {staged['bytes'] / 2 ** 30:.1f} GB; uploads over 5 GB need "
                                f"Together's multipart upload, which this module doesn't do yet")
        if method == "sft" and (data_dir / "prefs.jsonl").is_file():
            notes.append("data/prefs.jsonl isn't used by this SFT job. Together supports DPO: plan again with "
                         "method 'dpo' and from_checkpoint set to this job's id to continue from its adapter")
        if book_text:
            notes.append("The data holds text from books you own (" + "; ".join(privacy["from"]) + "): uploading "
                         "it needs a second, explicit opt-in")
        elif private:
            notes.append(f"{privacy['why']}: uploading it needs a second, explicit opt-in")
        else:
            notes.append("No book text in the data (" + "; ".join(privacy["from"]) + "), so the upload needs one yes, "
                         "not two" + (". (recipe.json's own 'private': true means 'for your private training'.)"
                                      if recipe.get("private") is True else ""))

        # ---- the model
        family = _family_of_recipe(recipe)
        limits_src = "docs"
        known = None
        if not self.offline and creds and (creds.get(KEY_ENV) or creds.get("api_key")):
            try:
                known = self._models_cache if self._models_cache is not None else self.models(creds)
                limits_src = "api"
            except TogetherError as e:
                notes.append(f"Couldn't ask Together about its models ({e}); using the limits from its docs")
        elif self._models_cache is not None:
            known, limits_src = self._models_cache, "api"
        if known is None:
            known = [_docs_entry(mid) for mid in DOCS_MODELS]
            notes.append("Model limits are from Together's pages as read in Dec 2026, not confirmed with the API "
                         "(give plan your key, or run 'lora cloud models together', to confirm them)")
        base_id = options.get("base_model_id")
        entry = None
        if base_id:
            entry = next((m for m in known if m["id"] == base_id), None)
            if entry is None and limits_src == "api" and creds:
                lim = self.limits(base_id, creds)
                if lim and isinstance(lim.get("lora_training"), dict):
                    entry = _entry_from_limits(base_id, lim)
            if entry is None:
                entry = _docs_entry(base_id) if base_id in DOCS_MODELS else {
                    "id": base_id, "name": base_id, "lora": {"max_rank": None, "default_rank": None, "targets": []},
                    "context": None, "family": _family_of_id(base_id), "confirmed": False}
                if limits_src == "api":
                    blockers.append(f"Together didn't confirm {base_id!r} for LoRA fine-tuning (the limits endpoint "
                                    f"doesn't know it)")
        elif family:
            fam_models = [m for m in known if m.get("family") == family]
            same = [m for m in fam_models if _is_spark_model(m["id"], family)]
            if same:
                entry = sorted(same, key=lambda m: (_norm(m["id"]) != _norm(FAMILIES[family]["spark_model"]),
                                                    len(m["id"]), m["id"]))[0]
            elif fam_models:
                entry = sorted(fam_models, key=lambda m: (len(m["id"]), m["id"]))[0]
            else:
                blockers.append(f"Together offers no {FAMILIES[family]['spark_model']} model for LoRA "
                                f"({'confirmed with the API' if limits_src == 'api' else 'per its docs'}); "
                                f"pass base_model_id if you know one"
                                + (". " + _QWEN4_RL_NOTE if family == "qwen4" else ""))
        else:
            blockers.append("the recipe's model isn't GLM or Qwen4; pass base_model_id (a Together model id)")

        lora_plan, request, sources = {}, {}, {}
        if entry is not None:
            base_id = entry["id"]
            fam = family or entry.get("family")
            if limits_src != "api":
                doc = DOCS_MODELS.get(base_id) or {}
                why = (f"{base_id} isn't confirmed for LoRA fine-tuning at Together: the limits in this plan come "
                       f"from its pages, not its API. Give plan your key (or run 'lora cloud models together') to "
                       f"confirm it")
                if doc.get("service") == "post-training":
                    why += ". " + _QWEN4_RL_NOTE
                blockers.append(why)
            if fam and not _is_spark_model(base_id, fam):
                want = FAMILIES[fam]["spark_model"]
                msg = (f"WARNING: Together's model is {base_id!r}, which is not {want} — the model your Spark "
                       f"serves. A LoRA adapter only fits the model it was trained on: one trained on {base_id} "
                       f"won't load on {want} (different weights, and different shapes where the models differ). "
                       f"You'd get a {base_id} variant, usable only where {base_id} itself runs (at Together, or "
                       f"anywhere else that serves {base_id}).")
                warnings.append(msg)
                # The same thing in the consent sentence itself (cloud_train puts plan["consent_warnings"] there),
                # so a yes given with allow_different_base is a yes to THIS: not only a line in plan["warnings"].
                recipe_base = _recipe_base_name(recipe, want)
                consent_warnings.append(
                    f"The adapter will be trained on {base_id} and won't fit {recipe_base}, the recipe's base"
                    + (f" ({want}, the model your Spark serves)" if recipe_base != want else
                       " and the model your Spark serves")
                    + f": you'd get a {base_id} variant, usable only where {base_id} runs (at Together, or anywhere "
                      f"else that serves it)")
                if not options.get("allow_different_base"):
                    blockers.append(f"Together offers {base_id}, not {want}; to train it anyway, knowing the adapter "
                                    f"won't fit {want}, pass allow_different_base. To train {want} itself, rent "
                                    f"GPUs instead (the 'ssh' or 'hf-jobs' providers)")
            lora_plan, request, more_notes, more_blockers, sources = self._lora_and_request(
                recipe, entry, fam, method, options, staged, recipe_dir, train_on=train_on, masked=masked[0])
            notes += more_notes
            blockers += more_blockers

        # ---- what leaves, what comes back
        uploads = []
        if staged and staged.get("path"):
            what = (f"{staged['written']} preference pairs from prefs.jsonl in Together's preference format"
                    if method == "dpo" else
                    f"{staged['written']} training chats from train.jsonl in Together's conversational format")
            label = (" (includes text from your books)" if book_text else
                     f" (treated as holding text from your books: {privacy['from'][0]})" if private else "")
            # "from"/"data" mark the converted copy as training data for cloud_train (its consent and the
            # private-data opt-in); it lives under cloud/ so providers that send the whole recipe folder skip it
            uploads.append({"path": staged["path"], "bytes": staged["bytes"], "sha256": staged["sha256"],
                            "from": f"data/{src.name}", "data": True, "what": what + label,
                            "to": f"Together AI Files API ({urlsplit(self.base_url).hostname}), purpose 'fine-tune', "
                                  f"in your Together account"})
        approx_tokens = (staged or {}).get("chars", 0) // 4
        epochs = request.get("n_epochs") or 1
        estimate = {
            "rows": (staged or {}).get("written", 0), "characters": (staged or {}).get("chars", 0),
            "tokens_approx": approx_tokens, "epochs": epochs, "billed_tokens_approx": approx_tokens * epochs,
            "price_usd": None,
            "how": "tokens ~ characters / 4 (a rough rule; the model's tokenizer decides). Together bills "
                   "fine-tuning by tokens processed (training tokens x epochs, plus any evaluation tokens). The "
                   "exact count and price come from Together's estimate-price endpoint after the upload and "
                   "before the job starts: submit records them and stops if Together says you can't proceed, "
                   "the price is over max_price_usd, or max_price_usd is set and Together gives no price.",
        }
        supported = not blockers
        plan = {
            "provider": self.name, "supported": supported,
            "why": "ready to submit" if supported else "; ".join(blockers),
            "base_model_id": base_id or "", "family": family, "method": method,
            "hardware": "chosen by Together (managed fine-tuning: you don't pick or see the GPUs)",
            "estimate": estimate, "uploads": uploads,
            "downloads": [f"the LoRA adapter (checkpoint 'adapter') from GET /{self.paths['download']}: a "
                          f"compressed archive holding adapter_config.json and adapter_model.safetensors"],
            "targets": lora_plan.get("targets", []), "lora": lora_plan, "request": request,
            "settings_from": sources,
            "notes": notes, "warnings": warnings, "consent_warnings": consent_warnings,
            "data_problems": problems[:200],
            "data_problems_total": len(problems), "private_data": private, "book_text": book_text,
            "limits_from": limits_src,
            "keeps_data_until": "until you delete it: Together keeps uploaded files and fine-tuned models in your "
                                "account until they're deleted (our reading of Together's docs). 'forget' deletes "
                                "the uploaded file and the job's model and checkpoints.",
            "label": LABEL,
        }
        if len(problems) > 200:
            plan["notes"].append(f"data_problems shows the first 200 of {len(problems)} bad rows")
        return plan

    def _lora_and_request(self, recipe, entry, family, method, options, staged, recipe_dir, *, train_on=None,
                          masked=0):
        """The LoRA settings (clamped to Together's limits, every change noted), the POST /fine-tunes body
        without training_file (submit adds it), the notes, the blockers (settings Together can't take at all)
        and where each setting came from."""
        notes, blockers, src = [], [], {}
        H = "hyperparameters."
        lim = entry.get("limits") or {}
        lt = lim.get("lora_training") or {}
        max_rank = entry["lora"].get("max_rank")
        available = list(entry["lora"].get("targets") or [])

        # ---- rank and alpha
        fallback_rank = int(entry["lora"].get("default_rank") or max_rank or 16)
        rank_raw, src["rank"] = _setting(options, "rank", recipe, H + "r", H + "rank", H + "lora_r", "lora.r",
                                         "lora.rank", "lora.lora_r", "rank", "lora_r", "hyper.rank",
                                         "training.lora_r", "train.lora_r")
        if rank_raw is None:
            rank, src["rank"] = fallback_rank, "default"
            notes.append(f"the recipe names no LoRA rank: using {rank}")
        else:
            r = _number(rank_raw)
            if r is None or r < 1 or r != int(r):
                blockers.append(f"LoRA rank {rank_raw!r} ({src['rank']}) isn't a whole number of at least 1")
                rank = fallback_rank
            else:
                rank = int(r)
        alpha_raw, src["alpha"] = _setting(options, "alpha", recipe, H + "alpha", H + "lora_alpha", "lora.alpha",
                                           "lora.lora_alpha", "alpha", "lora_alpha", "hyper.alpha",
                                           "training.lora_alpha", "train.lora_alpha")
        if alpha_raw is None:
            alpha, src["alpha"] = float(rank * 2), "default"
            notes.append(f"the recipe names no LoRA alpha: using 2 x rank = {alpha:g}")
        else:
            a = _number(alpha_raw)
            if a is None or a <= 0:
                blockers.append(f"LoRA alpha {alpha_raw!r} ({src['alpha']}) must be a number above 0")
                alpha = float(rank)
            else:
                alpha = a
        scale = alpha / rank
        if max_rank and rank > int(max_rank):
            new_alpha = scale * int(max_rank)
            notes.append(f"rank {rank} asked, but Together allows at most {max_rank} for {entry['id']}: using "
                         f"rank {max_rank} with alpha {new_alpha:g} (keeping the recipe's alpha/rank scale of "
                         f"{scale:g})")
            rank, alpha = int(max_rank), new_alpha
        if alpha != int(round(alpha)) or round(alpha) < 1:
            whole = max(1, int(round(alpha)))
            notes.append(f"Together takes a whole-number alpha: {alpha:g} becomes {whole}")
            alpha = float(whole)
        alpha = int(round(alpha))
        dropout_raw, src["dropout"] = _setting({}, None, recipe, H + "dropout", H + "lora_dropout", "lora.dropout",
                                               "lora.lora_dropout", "lora_dropout", "training.lora_dropout")
        dropout = _number(dropout_raw) if dropout_raw is not None else 0.0
        if dropout is None or not 0 <= dropout < 1:
            notes.append(f"LoRA dropout {dropout_raw!r} isn't a number in [0, 1): using 0")
            dropout = 0.0

        # ---- target modules
        wanted, src["targets"] = _setting({}, None, recipe, H + "targets", H + "target_modules",
                                          "lora.target_modules", "lora.targets", "target_modules", "targets",
                                          "training.target_modules")
        targets, modules, t_notes, t_blockers = _resolve_targets(wanted, available, family, entry["id"])
        notes += t_notes
        blockers += t_blockers

        touches_experts: bool | None = any(any(h in t.lower() for h in _EXPERT_HINTS) for t in targets)
        if modules == "all-linear":
            touches_experts = None             # Together decides what 'all-linear' covers on a MoE model
        if family == "glm":
            if touches_experts is False:
                notes.append("Together's GLM adapters touch attention only. That suits the GLM route home: "
                             "'lora merge' into the 16-bit weights, then 'lora exl3-command' and your Spark repo's "
                             "'scripts/variant.sh use'")
            else:
                notes.append("GLM adapters come home by 'lora merge', 'lora exl3-command' and your Spark repo's "
                             "'scripts/variant.sh use'")
        elif family == "qwen4":
            if touches_experts is None:
                notes.append("Whether 'all-linear' includes the MoE experts is Together's choice: after fetch, the "
                             "adapter's target_modules decide the route home (attention only: llama.cpp; experts: "
                             "the merge route, since llama.cpp can't convert expert LoRAs, issue #34019)")
            elif touches_experts:
                notes.append("This adapter touches the MoE experts: llama.cpp can't convert expert LoRAs (issue "
                             "#34019), so it comes home by the merge route (lora merge, then a new GGUF)")
            else:
                notes.append("An attention-only Qwen4 adapter comes home through llama.cpp: convert_lora_to_gguf.py, "
                             "then 'lora fuse' for the fused attn_qkv_gate tensor, then llama-server --lora")

        # ---- epochs, learning rate, batch, sequence length: Together's limits win, every change noted
        ep_raw, src["epochs"] = _setting(options, "epochs", recipe, H + "epochs", H + "num_train_epochs",
                                         H + "n_epochs", "epochs", "train.epochs", "training.epochs",
                                         "training.num_train_epochs", "hyper.epochs", "num_train_epochs")
        if ep_raw is None:
            epochs, src["epochs"] = 1, "default"
            notes.append("the recipe names no number of epochs: using 1")
        else:
            e = _number(ep_raw)
            if e is None or e <= 0:
                blockers.append(f"epochs {ep_raw!r} ({src['epochs']}) must be a number above 0")
                epochs = 1
            else:
                epochs = max(1, int(math.floor(e + 0.5)))
                if epochs != e:
                    notes.append(f"Together trains whole epochs: {e:g} ({src['epochs']}) becomes {epochs}")
        if lim.get("max_num_epochs") and epochs > int(lim["max_num_epochs"]):
            notes.append(f"{epochs} epochs asked; Together allows {lim['max_num_epochs']}: using that")
            epochs = int(lim["max_num_epochs"])

        lr_raw, src["learning_rate"] = _setting(options, "learning_rate", recipe, H + "lr", H + "learning_rate",
                                                "learning_rate", "lr", "train.learning_rate",
                                                "training.learning_rate", "hyper.learning_rate", "train.lr")
        lr = _number(lr_raw) if lr_raw is not None else None
        if lr_raw is None:
            lr, src["learning_rate"] = 1e-4, "default"
            notes.append("the recipe names no learning rate: using 1e-4 (a common LoRA rate; Together's own "
                         "default of 1e-5 is meant for full fine-tuning)")
        elif lr is None or lr <= 0:
            blockers.append(f"learning rate {lr_raw!r} ({src['learning_rate']}) must be a number above 0")
            lr = 1e-4
        lo, hi = lim.get("min_learning_rate"), lim.get("max_learning_rate")
        if hi is not None and lr > float(hi):
            notes.append(f"learning rate {lr:g} is above Together's maximum {hi}: using {hi}")
            lr = float(hi)
        if lo is not None and lr < float(lo):
            notes.append(f"learning rate {lr:g} is below Together's minimum {lo}: using {lo}")
            lr = float(lo)

        batch: Any = options.get("batch_size")
        if batch is not None:
            src["batch_size"] = "plan option batch_size"
        else:
            per, per_src = _setting({}, None, recipe, H + "batch", H + "batch_size",
                                    H + "per_device_train_batch_size", "batch_size", "train.batch_size",
                                    "training.batch_size", "training.per_device_train_batch_size", "hyper.batch_size")
            acc, acc_src = _setting({}, None, recipe, H + "grad_accum", H + "gradient_accumulation_steps",
                                    "grad_accum", "gradient_accumulation_steps", "train.grad_accum",
                                    "training.gradient_accumulation_steps", "hyper.grad_accum")
            pn = _number(per) if per is not None else None
            an = _number(acc) if acc is not None else None
            if pn is not None and pn >= 1:
                an = int(an) if an is not None and an >= 1 else 1
                batch = int(pn) * an
                src["batch_size"] = per_src + (f" x {acc_src}" if acc_src else "")
                if an != 1:
                    notes.append(f"Together's batch_size is the whole batch per optimizer step: the recipe's batch "
                                 f"{int(pn)} x gradient accumulation {an} = {batch}")
            else:
                batch, src["batch_size"] = "max", "default"
        mn = lt.get("min_batch_size")
        mx = lt.get("max_batch_size_dpo" if method == "dpo" else "max_batch_size")
        if isinstance(batch, str) and batch.strip().lower() == "max":
            batch = "max"
        else:
            b = _number(batch)
            if b is None or b < 1:
                notes.append(f"batch size {batch!r} isn't usable: letting Together pick ('max')")
                batch = "max"
            else:
                batch = int(b)
                if mn and batch < int(mn):
                    notes.append(f"batch size {batch} is below Together's minimum of {mn} for this model: using {mn}")
                    batch = int(mn)
                elif mx and batch > int(mx):
                    notes.append(f"batch size {batch} is above Together's maximum of {mx} for this model: using "
                                 f"{mx}")
                    batch = int(mx)
        if batch == "max":
            notes.append("batch size 'max': Together uses the largest batch the model allows")

        seq_raw, src["max_seq_length"] = _setting(options, "max_seq_length", recipe, H + "max_seq",
                                                  H + "max_seq_length", H + "max_seq_len", "max_seq_length",
                                                  "max_seq_len", "train.max_seq_len", "training.max_seq_length",
                                                  "hyper.max_seq_len", "train.max_seq_length")
        seq_max = lim.get("max_seq_length_dpo" if method == "dpo" else "max_seq_length_sft") or entry.get("context")
        seq = None
        if seq_raw is None:
            src["max_seq_length"] = "default"
            notes.append("the recipe names no maximum sequence length: Together's default for the model applies")
        else:
            v = _number(seq_raw)
            if v is None or v < 1:
                notes.append(f"max sequence length {seq_raw!r} isn't usable: Together's default for the model "
                             f"applies")
            else:
                seq = int(v)
                if seq_max and seq > int(seq_max):
                    notes.append(f"max sequence length {seq} is above Together's {seq_max}: using {seq_max}")
                    seq = int(seq_max)
                if lim.get("min_max_seq_length") and seq < int(lim["min_max_seq_length"]):
                    seq = int(lim["min_max_seq_length"])
                    notes.append(f"max sequence length raised to Together's minimum {seq}")

        slug = recipe_dir.name or "recipe"
        suffix = options.get("suffix") or ("periscope-" + hashlib.sha256(slug.encode()).hexdigest()[:8])
        suffix = re.sub(r"[^A-Za-z0-9._-]", "-", str(suffix))[:40]
        warmup = _number(_rget(recipe, H + "warmup_ratio", "warmup_ratio", "train.warmup_ratio",
                               "training.warmup_ratio", default=0.0))
        decay = _number(_rget(recipe, H + "weight_decay", "weight_decay", "train.weight_decay",
                              "training.weight_decay", default=0.0))

        request: dict = {
            "model": entry["id"],
            "n_epochs": epochs,
            "learning_rate": lr,
            "lr_scheduler": {"lr_scheduler_type": "cosine",
                             "lr_scheduler_args": {"min_lr_ratio": 0.0, "num_cycles": 0.5}},
            "warmup_ratio": warmup if warmup is not None and 0 <= warmup < 1 else 0.0,
            "max_grad_norm": 1.0,
            "weight_decay": decay if decay is not None and decay >= 0 else 0.0,
            "n_checkpoints": 1,
            "n_evals": 0,
            "batch_size": batch,
            "packing": True,
            "suffix": suffix,
            "training_type": {"type": "Lora", "lora_r": rank, "lora_alpha": alpha,
                              "lora_dropout": dropout, "lora_trainable_modules": modules},
        }
        if seq is not None:
            request["max_seq_length"] = seq
        seed, src["seed"] = _setting({}, None, recipe, H + "seed", "seed", "train.seed", "training.seed")
        if isinstance(seed, int) and not isinstance(seed, bool):
            request["random_seed"] = seed
        elif seed is not None:
            notes.append(f"seed {seed!r} isn't a whole number: not sent (Together picks one)")
        if method == "sft":
            on_inputs, on_src = _setting({}, None, recipe, H + "train_on_inputs", "train_on_inputs",
                                         "train.train_on_inputs")
            only_answers, oa_src = _setting({}, None, recipe, "assistant_only_loss", "train.assistant_only_loss",
                                            "training.assistant_only_loss", "train_on_responses_only",
                                            "train.train_on_responses_only")
            if on_inputs is not None:
                toi: Any = bool(on_inputs)
                src["train_on_inputs"] = on_src
            elif train_on in ("last", "all"):
                toi = False
                src["train_on_inputs"] = "recipe.json hyperparameters.train_on"
                if train_on == "last":
                    notes.append("train_on 'last' (the recipe's trainer learns only each chat's last answer): "
                                 + (f"{masked} chat{' has' if masked == 1 else 's have'} earlier assistant answers, "
                                    f"sent with weight 0 so Together doesn't train on them" if masked else
                                    "every chat has one assistant answer, so nothing needs masking")
                                 + "; train_on_inputs false (the user turns aren't trained on)")
                else:
                    notes.append("train_on 'all': every assistant answer is trained and the user turns aren't "
                                 "(train_on_inputs false)")
            elif train_on is not None:
                toi = "auto"
                notes.append(f"train_on {train_on!r} isn't 'last' or 'all': using train_on_inputs 'auto'")
            elif only_answers is not None:
                toi = not bool(only_answers)
                src["train_on_inputs"] = oa_src
            else:
                toi = "auto"
                notes.append("train_on_inputs 'auto': for chats Together masks the user turns, so the loss is on "
                             "the assistant's answers only (as the recipe's own trainer does)")
            request["training_method"] = {"method": "sft", "train_on_inputs": toi}
        else:
            tm: dict = {"method": "dpo", "dpo_normalize_logratios_by_length": False, "dpo_reference_free": False}
            beta, src["dpo_beta"] = _setting(options, "dpo_beta", recipe, H + "dpo_beta", "dpo_beta", "dpo.beta",
                                             "train.dpo_beta")
            if beta is not None:
                bv = _number(beta)
                if bv is None or bv <= 0:
                    blockers.append(f"dpo_beta {beta!r} must be a number above 0")
                else:
                    tm["dpo_beta"] = bv
            request["training_method"] = tm
            if options.get("from_checkpoint"):
                request["from_checkpoint"] = str(options["from_checkpoint"])
                request.pop("model", None)            # the SDK: a model or a checkpoint, not both
                request.pop("training_type", None)    # inherited from the parent job (together-py lib)
                notes.append(f"DPO continues Together job {options['from_checkpoint']}: its adapter settings "
                             f"(rank, modules) carry over")
        lora_plan = {"rank": rank, "alpha": alpha, "dropout": dropout, "targets": targets,
                     "modules": modules, "max_rank": max_rank, "touches_experts": touches_experts,
                     "scale": alpha / rank}
        return lora_plan, request, notes, blockers, {k: v for k, v in src.items() if v}

    # ------------------------------------------------------------------------------------------ submit

    def upload(self, path: Path, creds: dict, file_name: str | None = None) -> dict:
        """Upload one JSONL file the way the SDKs do (see the module docstring, step 1) and return
        {"file_id", "bytes", "sha256", "reused": bool, "file": <Together's FileResponse>}.

        Once Together has issued a file id, any failure (the signed URL refused, a storage redirect refused, the
        PUT failing or cut off, the preprocess call failing) deletes that file id again before the error is
        raised, and the error says whether the delete worked, so nothing is left behind that no job record knows
        about."""
        path = Path(path)
        checksum = _sha256(path)
        size = path.stat().st_size
        name = file_name or path.name
        fields = {"purpose": (None, "fine-tune"), "file_name": (None, name), "file_type": (None, "jsonl"),
                  "checksum": (None, checksum)}
        r = self._request("POST", "files", creds, files=fields, ok=(302, 303, 307, 409, 200, 201))
        if r.status_code == 409:
            fid = (self._json(r, creds) or {}).get("file_id")
            if not fid or not _SAFE_FILE_ID.match(str(fid)):
                raise TogetherError(self._redact(f"Together said the file exists but gave no usable id: "
                                                 f"{r.text[:200]}", creds))
            logger.info("together: Together already holds this file (same sha256): reusing %s", fid)
            return {"file_id": fid, "bytes": size, "sha256": checksum, "reused": True, "file": {"id": fid}}
        if r.status_code in (200, 201):
            raise TogetherError("Together answered the upload request without a signed URL; this module follows "
                                "the SDKs' signed-URL upload (302 + Location) and can't go on")
        loc, fid = r.headers.get("location"), r.headers.get("x-together-file-id")
        if not fid or not _SAFE_FILE_ID.match(fid):
            raise TogetherError(f"Together's upload answer lacks a usable X-Together-File-Id "
                                f"(HTTP {r.status_code}); nothing was uploaded")
        try:
            if not loc:
                raise TogetherError(f"Together's upload answer lacks Location (HTTP {r.status_code}); nothing was "
                                    f"uploaded")
            loc = urljoin(self._url("files"), loc)
            if urlsplit(loc).scheme != "https" and not self._allow_http():
                raise TogetherError("Together's signed upload URL isn't https; nothing was uploaded")
            if any(v in loc for v in self._secrets(creds)):
                raise TogetherError("Together's signed upload URL contains your credentials; nothing was uploaded")
            # PUT the bytes to the signed URL: no API key (the URL carries its own signature). A storage redirect
            # gets the whole file again, still without the key, and only after redirect_refusal allows it.
            put_url = loc
            for _hop in range(6):
                with open(path, "rb") as f:
                    chunks = iter(lambda: f.read(1 << 20), b"")
                    resp = self.client.put(put_url, content=chunks, headers={"Content-Length": str(size)},
                                           follow_redirects=False)
                if resp.status_code in _REDIRECTS and resp.headers.get("location"):
                    put_url = self._next_hop(put_url, resp.headers["location"], "the upload to Together's storage",
                                             creds)
                    continue
                break
            if resp.status_code not in (200, 201, 204):
                raise TogetherError(self._redact(f"the upload to Together's storage failed: HTTP "
                                                 f"{resp.status_code} {resp.text[:200]}", creds))
            r = self._request("POST", "file_preprocess", creds, ids={"id": fid}, ok=(200, 201))
            info = self._json(r, creds) or {}
        except BaseException as e:
            gone, how = self.delete_file(fid, creds)
            extra = (f" The file id {fid} Together had issued was deleted again ({how})." if gone else
                     f" The file id {fid} Together had issued could NOT be deleted ({how}): delete it in "
                     f"Together's console (Files) or with DELETE /files/{fid}.")
            if not gone:
                logger.warning("together: upload failed and file %s could not be deleted", fid)
            if isinstance(e, TogetherError):
                raise TogetherError(self._redact(_sentence(str(e)) + extra, creds)) from None
            if isinstance(e, httpx.HTTPError):
                raise TogetherError(self._redact(f"the upload to Together's storage failed ({type(e).__name__}: "
                                                 f"{e}).{extra}", creds)) from None
            raise
        logger.info("together: uploaded %s (%d bytes) as %s", name, size, fid)
        return {"file_id": fid, "bytes": size, "sha256": checksum, "reused": False,
                "file": {k: info.get(k) for k in ("id", "object", "filename", "bytes", "purpose", "LineCount",
                                                  "Processed", "created_at") if k in info}}

    def delete_file(self, file_id: str, creds: dict) -> tuple[bool, str]:
        """DELETE /files/{id}: (deleted, how it went). 404 counts as already gone."""
        try:
            r = self._request("DELETE", "file", creds, ids={"id": file_id}, ok=(200, 204, 404))
        except TogetherError as e:
            return False, str(e)
        if r.status_code == 404:
            return True, "already gone"
        body = {}
        try:
            body = r.json() if r.content else {}
        except ValueError:
            pass
        if isinstance(body, dict) and body.get("deleted") is False:
            return False, "Together answered deleted: false"
        return True, "deleted"

    def _consent(self, recipe_dir: Path, plan: dict, options: dict) -> dict:
        """The consent this submit runs on, or a TogetherError (nothing sent). Looked for in this order:
        options["consent"] (direct use; if given, it is the one checked, never skipped over); the plan's own
        consent block when it says uploads_ok True (cloud_train.consent_for's answer stored in the plan); the
        entry cloud_train.submit_job has just written to <recipe>/cloud/uploads.json after checking the user's
        consent (see _ledger_consent). Whichever it is must name 'together' with uploads_ok exactly True, and
        private_data_ok exactly True when the plan (or its consent block) says the data is private."""
        core = plan.get("consent") if isinstance(plan.get("consent"), dict) else {}
        private = bool(plan.get("private_data") or core.get("private_data"))
        given = options.get("consent")
        if given is None and core.get("uploads_ok") is True:
            given = core
        if given is None:
            given = self._ledger_consent(recipe_dir, plan)
        c = given if isinstance(given, dict) else {}
        if c.get("provider") != self.name or c.get("uploads_ok") is not True:
            raise TogetherError("nothing was uploaded: consent must name 'together' and say uploads_ok "
                                "(lora cloud submit ... --i-understand-this-uploads-my-data)")
        if private or c.get("private_data") is True:
            if c.get("private_data_ok") is not True:
                if plan.get("book_text") or (core.get("private_books") or []):
                    raise TogetherError("nothing was uploaded: the data holds text from your books, which needs "
                                        "its own opt-in (--allow-private-data)")
                raise TogetherError("nothing was uploaded: the data may hold text from your books (Periscope can't "
                                    "tell, so it treats it as if it does), which needs its own opt-in "
                                    "(--allow-private-data)")
        agreed = c.get("uploads")
        if isinstance(agreed, list) and agreed:
            ours = {u.get("sha256") for u in plan.get("uploads") or [] if isinstance(u, dict)}
            if not ours or not ours <= {a.get("sha256") for a in agreed if isinstance(a, dict)}:
                raise TogetherError("nothing was uploaded: the consent covers different files from this plan's "
                                    "(their sha256 differ); plan again and agree to what's actually sent")
        return c

    def _ledger_consent(self, recipe_dir: Path, plan: dict) -> dict | None:
        """Consent recorded by cloud_train.submit_job, which checks the user's answers and writes an entry to
        <recipe>/cloud/uploads.json just before it calls submit() (it doesn't pass the consent on itself). The
        entry counts only if it is for 'together', still 'uploading' with no job id, lists exactly the files and
        sha256s of this plan's consent block (which lists this plan's upload), says uploads_ok True, and was
        written in the last LEDGER_CONSENT_WINDOW. Returns {"provider", "uploads_ok", "private_data_ok",
        "private_data", "via"} or None."""
        block = plan.get("consent") if isinstance(plan.get("consent"), dict) else {}
        if block.get("provider") != self.name:
            return None

        def key(rows):
            return sorted((str(r.get("path")), str(r.get("sha256"))) for r in rows or [] if isinstance(r, dict))
        want = key(block.get("uploads"))
        ours = {u.get("sha256") for u in plan.get("uploads") or [] if isinstance(u, dict)}
        if not want or not ours or not ours <= {s for _, s in want}:
            return None
        try:
            data = json.loads((recipe_dir / "cloud" / "uploads.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None
        now = datetime.now(timezone.utc)
        for e in reversed((data or {}).get("uploads") or [] if isinstance(data, dict) else []):
            if not isinstance(e, dict) or e.get("provider") != self.name or e.get("status") != "uploading" \
                    or e.get("job_id"):
                continue
            agreed = e.get("consent") if isinstance(e.get("consent"), dict) else {}
            if agreed.get("uploads_ok") is not True or key(e.get("files")) != want:
                continue
            try:
                when = datetime.fromisoformat(str(e.get("when")).replace("Z", "+00:00"))
                if when.tzinfo is None:
                    when = when.replace(tzinfo=timezone.utc)
            except ValueError:
                continue
            if abs(now - when) > LEDGER_CONSENT_WINDOW:
                continue
            return {"provider": self.name, "uploads_ok": True,
                    "private_data_ok": agreed.get("private_data_ok") is True,
                    "private_data": bool(e.get("private_data")), "via": f"cloud_train ledger entry {e.get('id')}"}
        return None

    def submit(self, recipe_dir: Path, plan: dict, creds: dict, options: dict) -> dict:
        """Upload the plan's converted data, check the price, start the job and return the job record
        {"provider", "job_id", "remote": {...}, "created"} (no credentials in it).

        Consent, a second lock behind cloud_train's (see _consent): it refuses, before any request, unless it
        finds consent naming 'together' with uploads_ok True, and private_data_ok True when the plan says the data
        is private. If anything fails after the upload, the uploaded file is deleted again (upload() cleans up
        its own failures; this cleans up after a refused price or a failed create)."""
        options = dict(options or {})
        options.pop("creds", None)
        if not plan or not plan.get("supported"):
            raise TogetherError(f"the plan says this can't run at Together: {(plan or {}).get('why', 'no plan')}")
        if plan.get("provider", self.name) != self.name:
            raise TogetherError(f"that plan is for {plan.get('provider')!r}, not Together")
        self._consent(Path(recipe_dir), plan, options)
        self._key(creds)
        ups = plan.get("uploads") or []
        if len(ups) != 1:
            raise TogetherError(f"the plan should list exactly one file to upload, not {len(ups)}")
        up = ups[0]
        path = Path(up["path"])
        if not path.is_file():
            raise TogetherError(f"{path} is gone; plan again")
        if up.get("sha256") and _sha256(path) != up["sha256"]:
            raise TogetherError(f"{path.name} changed since the plan (its sha256 differs); plan again so the "
                                f"consent covers what's actually sent")
        is_dpo = plan.get("method") == "dpo"
        uploaded = self.upload(path, creds, file_name="periscope-prefs.jsonl" if is_dpo else "periscope-train.jsonl")
        fid = uploaded["file_id"]
        try:
            body = dict(plan.get("request") or {})
            body["training_file"] = fid
            estimate = self._estimate(body, creds, options)
            r = self._request("POST", "jobs", creds, json_body=body, ok=(200, 201))
            job = self._json(r, creds) or {}
            job_id = job.get("id") or job.get("job_id")
            if not job_id:
                raise TogetherError(f"Together started something but returned no job id: {list(job)}")
        except BaseException as e:
            if not uploaded["reused"]:
                gone, how = self.delete_file(fid, creds)
                extra = (f" The uploaded file {fid} was deleted again." if gone else
                         f" The uploaded file {fid} could NOT be deleted ({how}): no job exists for 'forget' to "
                         f"find it by, so delete it in Together's console (Files) or with DELETE /files/{fid}.")
                if not gone:
                    logger.warning("together: the job didn't start and file %s could not be deleted", fid)
            else:
                extra = ""
            if isinstance(e, TogetherError):
                raise TogetherError(self._redact(_sentence(str(e)) + extra, creds)) from None
            raise
        record = {
            "provider": self.name, "job_id": job_id, "created": self._clock(),
            "remote": {
                "base_url": self.base_url, "model": plan.get("base_model_id"), "method": plan.get("method"),
                "training_file": fid, "file_ids": [fid],
                "uploaded": [{"path": str(path), "file_id": fid, "bytes": uploaded["bytes"],
                              "sha256": uploaded["sha256"], "reused": uploaded["reused"]}],
                "output_name": job.get("model_output_name") or job.get("output_name"),
                "status": job.get("status"), "lora": plan.get("lora"), "request": {k: v for k, v in body.items()},
                "price_estimate": estimate, "label": LABEL,
            },
        }
        logger.info("together: started job %s on %s", job_id, plan.get("base_model_id"))
        return json.loads(self._redact(json.dumps(record), creds))

    def _estimate(self, body: dict, creds: dict, options: dict) -> dict | None:
        """POST /fine-tunes/estimate-price (read-only, so 429/5xx answers are retried). While Together says the
        file isn't validated yet, it is asked again (cfg `estimate_tries`, default 3, waiting 2 s, then 4 s...).
        Refuses (raises) when Together says you can't proceed (unless options['ignore_price_limit']), when the
        price is over options['max_price_usd'], and when max_price_usd is set but no estimate came back (unless
        ignore_price_limit): a spending cap can't be checked against an unknown price. Without a cap, an
        unavailable estimate is recorded, not fatal."""
        est_body = {k: body[k] for k in ("training_file", "model", "n_epochs", "n_evals", "training_type",
                                         "training_method", "from_checkpoint") if k in body}
        tries = max(1, int(self.cfg.get("estimate_tries", 3)))
        est, failure = None, None
        for attempt in range(tries):
            try:
                r = self._request("POST", "estimate", creds, json_body=est_body, ok=(200,), retry=True)
                est = self._json(r, creds)
            except TogetherError as e:
                est, failure = None, str(e)
                break
            if isinstance(est, dict) and est.get("estimation_available") is False and attempt + 1 < tries \
                    and _TRANSIENT_ESTIMATE.search(str(est.get("unavailable_reason") or "")):
                self._sleep(2.0 * 2 ** attempt)
                continue
            break
        unavailable = None
        if est is None:
            unavailable = {"available": False, "why": failure}
        elif not isinstance(est, dict):
            unavailable = {"available": False, "why": "unexpected answer"}
        elif est.get("estimation_available") is False:
            unavailable = {"available": False, "why": est.get("unavailable_reason")}
        cap = options.get("max_price_usd")
        if unavailable is not None:
            if cap is not None and not options.get("ignore_price_limit"):
                raise TogetherError(self._redact(
                    f"you set a price limit of ${cap}, but Together gave no price estimate "
                    f"({unavailable['why'] or 'no reason given'}), so the job wasn't started; pass "
                    f"ignore_price_limit to start it without a price", creds))
            logger.info("together: no price estimate (%s)", self._redact(unavailable["why"], creds))
            return unavailable
        price = est.get("estimated_total_price")
        if est.get("allowed_to_proceed") is False and not options.get("ignore_price_limit"):
            raise TogetherError(f"Together estimates ${price} for this job and says your balance and credit limit "
                                f"(${est.get('user_limit')}) don't cover it; the job wasn't started")
        if cap is not None:
            if price is None and not options.get("ignore_price_limit"):
                raise TogetherError(f"you set a price limit of ${cap}, but Together's estimate has no total price, "
                                    f"so the job wasn't started; pass ignore_price_limit to start it anyway")
            if price is not None and float(price) > float(cap):
                raise TogetherError(f"Together estimates ${price}, over your limit of ${cap}; the job wasn't started")
        return {"available": True, **{k: est.get(k) for k in ("estimated_total_price", "user_limit",
                                                                "estimated_train_token_count",
                                                                "estimated_eval_token_count",
                                                                "allowed_to_proceed")}}

    # ------------------------------------------------------------------------------- status, logs, cancel

    def _job_id(self, job: dict) -> str:
        jid = (job or {}).get("job_id")
        if not jid:
            raise TogetherError("that job record has no job_id")
        return str(jid)

    def retrieve(self, job: dict, creds: dict) -> dict:
        r = self._request("GET", "job", creds, ids={"id": self._job_id(job)})
        data = self._json(r, creds)
        return data if isinstance(data, dict) else {}

    def status(self, job: dict, creds: dict) -> dict:
        """The job's state ('queued', 'running', 'succeeded', 'failed' or 'cancelled'), progress (steps done /
        total steps, else epochs), a plain message (the last error event when it failed) and the raw fields that
        matter. A status Together reports that isn't one of the known ten is read by its words; the message says
        so (see _state_of), and a warning is logged."""
        data = self.retrieve(job, creds)
        st = str(data.get("status") or "").lower()
        state, unknown = _state_of(st)
        if unknown:
            logger.warning("together: job %s: %s", self._redact(self._job_id(job), creds),
                           self._redact(unknown, creds))
        progress = None
        total, done = data.get("total_steps"), data.get("steps_completed")
        if isinstance(total, (int, float)) and total > 0 and isinstance(done, (int, float)):
            progress = max(0.0, min(1.0, done / total))
        elif isinstance(data.get("n_epochs"), (int, float)) and data.get("n_epochs") and \
                isinstance(data.get("epochs_completed"), (int, float)):
            progress = max(0.0, min(1.0, data["epochs_completed"] / data["n_epochs"]))
        if state == "succeeded":
            progress = 1.0
        if st in ("pending", "queued"):
            qd = data.get("queue_depth")
            message = f"waiting at Together ({st}{f', position {qd}' if qd else ''})"
        elif st == "running":
            message = (f"training: step {done} of {total}" if total else "training")
        elif st in ("compressing", "uploading"):
            message = f"training finished; Together is {st} the result"
        elif st == "cancel_requested":
            message = "cancel requested; Together is stopping the job"
        elif unknown:
            message = unknown
            if state == "failed":
                last = self._last_error(data, job, creds)
                message += f": {last}" if last else ""
        elif state == "succeeded":
            message = "done: the adapter is ready to fetch"
        elif state == "failed":
            last = self._last_error(data, job, creds)
            message = f"failed ({st})" + (f": {last}" if last else "")
        elif state == "cancelled":
            message = "cancelled"
        else:
            message = st or "no status yet"
        raw = {k: data[k] for k in _RAW_FIELDS if k in data}
        out = {"state": state, "progress": progress, "message": message, "raw": raw}
        return json.loads(self._redact(json.dumps(out), creds))

    def _last_error(self, data: dict, job: dict, creds: dict) -> str:
        """The message of the job's last error event. Both SDKs' spellings count: v1's 'JOB_ERROR' /
        level 'Error', v2's 'job_error' / level 'error' or 'legacy_ierror' (together-py types/finetune_event.py);
        a v2 event whose level is None is still an error when its type says so."""
        events = data.get("events")
        if not isinstance(events, list):
            try:
                events = self._events(job, creds)
            except TogetherError:
                events = []
        for e in reversed(events or []):
            if not isinstance(e, dict):
                continue
            level, kind = str(e.get("level") or "").lower(), str(e.get("type") or "").lower()
            if level.endswith("error") or "error" in kind:
                return str(e.get("message") or e.get("type"))
        return ""

    def _events(self, job: dict, creds: dict) -> list:
        r = self._request("GET", "events", creds, ids={"id": self._job_id(job)})
        data = self._json(r, creds)
        return (data.get("data") if isinstance(data, dict) else data) or []

    def logs(self, job: dict, creds: dict, tail: int = 200) -> str:
        """The job's events (GET /fine-tunes/{id}/events) as text, one line each, the last `tail` lines (all when
        tail <= 0); the first line says how many were left out."""
        events = self._events(job, creds)
        lines = []
        for e in events:
            if not isinstance(e, dict):
                continue
            bits = [str(e.get("created_at") or ""), str(e.get("level") or "").lower() or "info",
                    str(e.get("type") or "")]
            msg = str(e.get("message") or "")
            lines.append(" ".join(b for b in bits if b) + (f": {msg}" if msg else ""))
        if not lines:
            return "(no events yet)"
        if tail and tail > 0 and len(lines) > tail:
            lines = [f"({len(lines) - tail} earlier events not shown)"] + lines[-tail:]
        return self._redact("\n".join(lines), creds)

    def cancel(self, job: dict, creds: dict) -> dict:
        """POST /fine-tunes/{id}/cancel. Together may take a while to stop (status cancel_requested)."""
        r = self._request("POST", "cancel", creds, ids={"id": self._job_id(job)}, ok=(200, 201))
        data = self._json(r, creds) or {}
        st = str(data.get("status") or "cancel_requested").lower()
        state, unknown = _state_of(st)
        out = {"state": state, "message": f"Together says: {st}" + (f" ({unknown})" if unknown else ""),
               "raw": {k: data[k] for k in _RAW_FIELDS if k in data}}
        return json.loads(self._redact(json.dumps(out), creds))

    # ------------------------------------------------------------------------------------------ fetch

    def fetch(self, job: dict, creds: dict, dest: Path, checkpoint: str = "adapter") -> dict:
        """Download the trained adapter (GET /finetune/download?ft_id=...&checkpoint=adapter) into `dest`, unpack
        it and return {"adapter_dir", "merged_dir", "files", "target_modules", "note", "archive"}. Only a job
        that finished can be fetched. A redirect to storage on another host is followed without the API key."""
        dest = Path(dest)
        jid = self._job_id(job)
        st = self.status(job, creds)
        if st["state"] != "succeeded":
            return {"adapter_dir": None, "merged_dir": None, "files": [], "target_modules": [],
                    "note": f"the job is {st['state']} ({st['message']}); fetch it once it has succeeded"}
        dest.mkdir(parents=True, exist_ok=True)
        archive = dest / f"together-{checkpoint}.download"
        self._request("GET", "download", creds, params={"ft_id": jid, "checkpoint": checkpoint},
                      headers={"Accept": "application/octet-stream"}, stream_to=archive, follow=5)
        kind = archive_kind(archive)
        ext = {"gzip": ".tar.gz", "zstd": ".tar.zst", "zip": ".zip", "tar": ".tar"}.get(kind, ".bin")
        final = archive.with_name(f"together-{checkpoint}{ext}")
        os.replace(archive, final)
        unpack_dir = dest / "unpacked"
        if unpack_dir.exists():
            shutil.rmtree(unpack_dir)
        try:
            unpack_archive(final, unpack_dir)
        except TogetherError as e:
            if str(e) == "zstd-missing":
                return {"adapter_dir": None, "merged_dir": None, "files": [str(final)], "target_modules": [],
                        "archive": str(final),
                        "note": f"Together sent a zstd-compressed archive and this machine can't open zstd. It's "
                                f"saved at {final}. Install the 'zstandard' package (pip install zstandard) or the "
                                f"zstd tool and fetch again, or unpack it yourself: zstd -dc {final.name} | tar -x"}
            raise
        found = find_adapter_dir(unpack_dir)
        if found is None:
            files = [str(p) for p in sorted(unpack_dir.rglob("*")) if p.is_file()]
            return {"adapter_dir": None, "merged_dir": None, "files": [str(final)] + files, "target_modules": [],
                    "archive": str(final),
                    "note": "the archive holds no adapter_config.json, so it isn't a PEFT adapter folder; the files "
                            "are listed as they came"}
        adapter = dest / "adapter"
        if adapter.exists():
            shutil.rmtree(adapter)
        shutil.copytree(found, adapter)
        shutil.rmtree(unpack_dir, ignore_errors=True)
        cfg = {}
        try:
            cfg = json.loads((adapter / "adapter_config.json").read_text(encoding="utf-8"))
        except ValueError:
            pass
        tm = cfg.get("target_modules") or []
        targets = sorted(tm) if isinstance(tm, list) else [str(tm)]
        notes = [f"the adapter from Together job {jid}, unpacked as a PEFT folder"]
        if not (adapter / "adapter_model.safetensors").is_file():
            notes.append("it has no adapter_model.safetensors (only " +
                         ", ".join(sorted(p.name for p in adapter.iterdir())) + ")")
        base = str(cfg.get("base_model_name_or_path") or "")
        fam = _family_of_id((job.get("remote") or {}).get("model") or base)
        other_base = bool(fam and base and not _is_spark_model(base, fam))
        if other_base:
            notes.append(f"WARNING: it was trained on {base}, not {FAMILIES[fam]['spark_model']}: it won't load on "
                         f"your Spark's model")
        elif fam == "glm":
            notes.append("next for GLM: 'lora merge' into GLM-5.3-Flash's weights (written as bf16), 'lora "
                         "exl3-command', then your Spark repo's 'scripts/variant.sh use'")
        files = sorted(str(p) for p in adapter.rglob("*") if p.is_file())
        out = {"adapter_dir": str(adapter), "merged_dir": None, "files": files + [str(final)],
               "target_modules": targets, "archive": str(final), "base_model": base or None,
               "note": "; ".join(notes)}
        return json.loads(self._redact(json.dumps(out), creds))

    # ------------------------------------------------------------------------------------------ forget

    def forget(self, job: dict, creds: dict, keep_model: bool = False) -> dict:
        """Delete what this job left at Together: every uploaded file (DELETE /files/{id}) and, unless
        `keep_model`, the job itself with its trained model and checkpoints (DELETE /fine-tunes/{id}). A job still
        running is cancelled first. Returns {"deleted": [...], "kept": [...], "note"}; fetch the adapter before
        forgetting, or it's gone."""
        remote = (job or {}).get("remote") or {}
        deleted, kept = [], []
        for fid in remote.get("file_ids") or ([remote["training_file"]] if remote.get("training_file") else []):
            ok, how = self.delete_file(fid, creds)
            (deleted if ok else kept).append(f"file {fid}" + ("" if how == "deleted" else f" ({how})"))
        jid = (job or {}).get("job_id")
        if jid and not keep_model:
            try:
                r = self._request("GET", "job", creds, ids={"id": jid}, ok=(200, 404))
                if r.status_code == 404:
                    deleted.append(f"fine-tune job {jid} (already gone)")
                else:
                    st = str((self._json(r, creds) or {}).get("status") or "").lower()
                    if _state_of(st)[0] in ("queued", "running") and st != "cancel_requested":
                        self.cancel(job, creds)
                    r = self._request("DELETE", "job", creds, ids={"id": jid}, params={"force": "false"},
                                      ok=(200, 204, 404))
                    deleted.append(f"fine-tune job {jid} and its model/checkpoints"
                                   + (" (already gone)" if r.status_code == 404 else ""))
            except TogetherError as e:
                kept.append(f"fine-tune job {jid} ({e})")
        elif jid:
            kept.append(f"fine-tune job {jid} and its model (keep_model)")
        note = ("Deleted at Together: " + (", ".join(deleted) or "nothing") + ". " +
                ("Still there: " + ", ".join(kept) + ". " if kept else "") +
                "Together's own logs and billing records of the job aren't something its API lets us delete.")
        return json.loads(self._redact(json.dumps({"deleted": deleted, "kept": kept, "note": note}), creds))


# ------------------------------------------------------------------------------------------------ helpers

def _recipe_base_name(recipe: dict, fallback: str) -> str:
    """The recipe's base as a model id ('zai-org/GLM-5.3-Flash') when recipe.json names one; a folder on some
    machine says nothing to Together, so then `fallback` (the family's model name)."""
    for key in ("base_hf", "base.hf", "base_model_id", "base_model"):
        v = _rget(recipe, key, default=None)
        if isinstance(v, str) and re.fullmatch(r"[A-Za-z0-9][\w.-]*/[\w.-]+", v.strip()) \
                and not Path(v).expanduser().exists():
            return v.strip()
    return fallback


def _family_of_id(model_id: str) -> str | None:
    n = _norm(model_id or "")
    for fam, spec in FAMILIES.items():
        if all(t in n for t in spec["match"]):
            return fam
    return None


def _family_of_recipe(recipe: dict) -> str | None:
    """'glm' or 'qwen4' from the recipe's model / arch / base names (recipe.json spellings vary): the first of
    those fields that names one of the two wins."""
    for key in ("model.family", "family", "model.name", "model", "arch", "model.arch", "base.arch", "base_hf",
                "model.base_hf", "base.hf"):
        v = _rget(recipe, key)
        if not isinstance(v, str):
            continue
        n = _norm(v)
        if "glm" in n:
            return "glm"
        if "qwen4" in n:
            return "qwen4"
    return None


def _is_spark_model(model_id: str, family: str) -> bool:
    """Is `model_id` the model the Spark serves for `family` (GLM-5.3-Flash / Qwen4-35B-A3B)?"""
    n = _norm(model_id)
    return all(t in n for t in FAMILIES[family]["must"])


def _docs_entry(mid: str) -> dict:
    d = DOCS_MODELS[mid]
    return {"id": mid, "name": mid, "lora": {"max_rank": d["max_rank"], "default_rank": d["default_rank"],
                                              "targets": list(d["targets"])},
            "context": d["context"], "family": d["family"],
            "same_as_spark_model": _is_spark_model(mid, d["family"]), "confirmed": False,
            "limits": {"max_seq_length_sft": d["context"]} if d["context"] else {}, "source": d["source"]}


def _entry_from_limits(mid: str, lim: dict) -> dict:
    lt = lim.get("lora_training") or {}
    fam = _family_of_id(mid)
    return {"id": mid, "name": lim.get("model_name") or mid,
            "lora": {"max_rank": lt.get("max_rank"), "default_rank": lt.get("default_rank"),
                     "targets": list(lt.get("target_modules") or [])},
            "context": lim.get("max_seq_length_sft"), "family": fam,
            "same_as_spark_model": bool(fam and _is_spark_model(mid, fam)), "confirmed": True, "limits": lim}


def _resolve_targets(wanted, available: list, family: str | None, model_id: str):
    """(targets, modules, notes, blockers): the recipe's target modules as Together's lora_trainable_modules for a
    model whose trainable modules Together lists as `available` (empty when not known here).

    `wanted` is what the recipe says: 'attention' (lora_recipe's default: the family's attention modules,
    FAMILIES[...]["attention_targets"], that Together offers), 'attention+shared' (attention only here, with a note:
    Together names modules by their last part, so a shared expert's MLP can't be picked apart from the routed
    experts'), 'regex:PATTERN' (matched against Together's module names), a list or comma-separated names, or
    nothing ('all-linear' / everything Together offers). Nothing is widened quietly: when none of what the recipe
    asks for is offered, that's a blocker."""
    notes: list[str] = []
    blockers: list[str] = []
    attn = list(FAMILIES[family]["attention_targets"]) if family in FAMILIES else list(ATTENTION_LEAVES)
    symbolic = None
    if isinstance(wanted, str):
        w = wanted.strip()
        if w.lower() in ("attention", "attention+shared"):
            symbolic = w.lower()
        elif w.lower().startswith("regex:"):
            symbolic = w
        else:
            wanted = [x.strip() for x in w.split(",") if x.strip()]
    if symbolic in ("attention", "attention+shared"):
        if symbolic == "attention+shared":
            notes.append("targets 'attention+shared': Together names modules by their last part only, so the shared "
                         "expert's MLP can't be told apart from the routed experts' (the same gate/up/down names); "
                         "training attention only, which also keeps the llama.cpp route home open")
        if not available:
            notes.append(f"targets '{symbolic}' (the recipe's choice): Together's module list for {model_id} isn't "
                         f"known here, so asking for the attention modules {', '.join(attn)} (Together refuses the "
                         f"job if it can't train them)")
            return attn, ",".join(attn), notes, blockers
        targets = [t for t in available if t in attn]
        if not targets:
            blockers.append(f"the recipe trains attention only, and Together offers none of the attention modules "
                            f"for {model_id} (it offers {', '.join(available)})")
            return [], "", notes, blockers
        missing = [t for t in attn if t not in available] if family in FAMILIES else []
        notes.append(f"targets '{symbolic}' (the recipe's choice): training {', '.join(targets)}, the attention "
                     f"modules Together offers for {model_id}"
                     + (f"; {', '.join(missing)} aren't offered there and stay frozen" if missing else ""))
        return targets, ",".join(targets), notes, blockers
    if symbolic is not None:                      # regex:PATTERN
        pattern = symbolic[len("regex:"):]
        try:
            rx = re.compile(pattern)
        except re.error as e:
            blockers.append(f"targets {symbolic!r}: not a valid regular expression ({e})")
            return [], "", notes, blockers
        if not available:
            blockers.append(f"targets {symbolic!r} is a pattern, and Together's module list for {model_id} isn't "
                            f"known here to match it against (confirm with your key, or name the modules)")
            return [], "", notes, blockers
        targets = [t for t in available if rx.search(t)]
        if not targets:
            blockers.append(f"targets {symbolic!r} matches none of the modules Together offers for {model_id} "
                            f"({', '.join(available)})")
            return [], "", notes, blockers
        notes.append(f"targets {symbolic!r} matched against Together's module names (their last part only, not the "
                     f"full paths the recipe's trainer matches): {', '.join(targets)}")
        return targets, ",".join(targets), notes, blockers
    if wanted in (None, [], ["all-linear"]):
        modules = ",".join(available) if available else "all-linear"
        notes.append("the recipe names no target modules: training every module Together offers for this model"
                     + (f" ({modules})" if available else " ('all-linear', Together's default)"))
        return (list(available) or ["all-linear"]), modules, notes, blockers
    if not isinstance(wanted, (list, tuple)):
        blockers.append(f"targets {wanted!r} isn't a list of modules, 'attention', 'attention+shared' or "
                        f"'regex:PATTERN'")
        return [], "", notes, blockers
    wanted = [str(t) for t in wanted]
    if not available:
        notes.append(f"Together's list of target modules for {model_id} isn't known here: asking for "
                     f"{','.join(wanted)} (Together refuses the job if it can't train them)")
        return wanted, ",".join(wanted), notes, blockers
    targets = [t for t in wanted if t in available]
    dropped = [t for t in wanted if t not in available]
    if not targets:
        blockers.append(f"none of the recipe's target modules ({', '.join(wanted)}) are offered for {model_id} "
                        f"(Together offers {', '.join(available)})")
        return [], "", notes, blockers
    if dropped:
        notes.append(f"Together can't train {', '.join(dropped)} on {model_id} (it offers {', '.join(available)}): "
                     f"left out")
    return targets, ",".join(targets), notes, blockers


def _privacy(recipe: dict, recipe_dir: Path, data_dir: Path) -> dict:
    """Does the recipe's data hold text from books you own? {"private", "book_text", "from": [reasons], "why",
    "books", "rule"}. "private" is what needs the second opt-in; "book_text" is True when something says so outright
    (False when the data is only treated as private to be safe, "why" then says so).

    The rule is cloud_train.recipe_privacy's when that imports, so this module's own consent check never asks for
    more (or less) than the consent cloud_train asked the user for. Otherwise the same rules, mirrored: any of
    data/manifest.json "private": true, its "personal_copy_packs" or a pack marked "personal_copy"; recipe.json
    "personal_copies" (a non-empty list), a pack with "personal_copies": true, "data.export.private": true or
    "data.private": true says yes. recipe.json's top-level "private" isn't read: lora_recipe writes it on every
    recipe, meaning 'for your private training'. Then an explicit "private": false in the manifest (or
    data.export) says no; a missing, unreadable or silent manifest means yes, to be safe."""
    try:
        from .. import cloud_train  # type: ignore
        got = cloud_train.recipe_privacy(recipe, recipe_dir)
    except Exception as e:           # no core module (or an older one): the mirrored rules below
        logger.debug("together: cloud_train.recipe_privacy unavailable (%s)", type(e).__name__)
        got = None
    if isinstance(got, dict) and isinstance(got.get("private"), bool):
        reasons = [str(x) for x in got.get("from") or []]
        return {"private": got["private"], "book_text": got["private"] and not got.get("why"),
                "from": reasons or ["cloud_train.recipe_privacy"], "why": got.get("why"),
                "books": [str(b) for b in got.get("books") or []], "rule": "cloud_train.recipe_privacy"}
    state, manifest = "missing", {}
    mpath = data_dir / "manifest.json"
    if mpath.is_file():
        try:
            manifest = json.loads(mpath.read_text(encoding="utf-8"))
            state = "ok" if isinstance(manifest, dict) else "unreadable"
        except (OSError, ValueError):
            state = "unreadable"
        manifest = manifest if isinstance(manifest, dict) else {}
    export = _rget(recipe, "data.export")
    export = export if isinstance(export, dict) else {}
    said = []
    if manifest.get("private") is True:
        said.append('data/manifest.json says "private": true')
    if manifest.get("personal_copy_packs"):
        said.append("data/manifest.json lists personal-copy packs")
    if any(isinstance(e, dict) and e.get("personal_copy") for e in manifest.get("packs") or []):
        said.append("a pack in data/manifest.json is a personal copy")
    pc = recipe.get("personal_copies")
    if isinstance(pc, (list, tuple)) and pc:
        said.append("recipe.json lists personal copies: " + ", ".join(str(x) for x in pc))
    if any(isinstance(x, dict) and x.get("personal_copies") is True for x in recipe.get("packs") or []):
        said.append("a pack in recipe.json holds personal copies")
    if export.get("private") is True or export.get("personal_copy_packs"):
        said.append("recipe.json's data.export says the data is private")
    if _rget(recipe, "data.private") is True:
        said.append("recipe.json says data.private")
    books = [str(t) for e in manifest.get("packs") or [] if isinstance(e, dict) and e.get("personal_copy")
             for t in e.get("books") or [] if t]
    if said:
        return {"private": True, "book_text": True, "from": said, "why": None, "books": books, "rule": "mirrored"}
    if isinstance(manifest.get("private"), bool) or isinstance(export.get("private"), bool):
        return {"private": False, "book_text": False, "why": None, "books": [], "rule": "mirrored",
                "from": ['data/manifest.json says "private": false' if isinstance(manifest.get("private"), bool)
                         else "recipe.json's data.export says the data isn't private"]}
    where = {"missing": "data/manifest.json is missing", "unreadable": "data/manifest.json can't be read",
             "ok": "data/manifest.json doesn't say"}[state]
    return {"private": True, "book_text": False, "from": [where], "books": [], "rule": "mirrored",
            "why": f"{where}, so Periscope can't tell whether the data holds text from books you own and treats it "
                   f"as if it does"}


PROVIDER = TogetherProvider


def _saved_creds() -> dict | None:
    """Together's credentials as cloud_train finds them (the environment, then the 0600 credentials file), for
    plan() to ask Together about models; None when there are none or cloud_train can't be loaded."""
    if os.environ.get(KEY_ENV):
        return {KEY_ENV: os.environ[KEY_ENV]}
    try:
        from .. import cloud_train  # type: ignore
        got = cloud_train.credentials(TogetherProvider.name)
    except Exception as e:           # no core module, or an unreadable credentials file: plan uses the docs limits
        logger.debug("together: no saved credentials for plan (%s)", type(e).__name__)
        return None
    return got if got.get(KEY_ENV) else None
