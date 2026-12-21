"""Fireworks AI: train a recipe's LoRA on Fireworks' managed fine-tuning, over plain HTTPS (httpx, no SDK needed).

Status: implemented from docs, not yet run against the real service. Every request below was copied from Fireworks'
own generated Python SDK and tested against a local stub server that answers in the same shapes; nothing here has
talked to api.fireworks.ai yet. All paths can be changed without editing code (`FireworksProvider(paths={...})`)
in case Fireworks moves them, and `base_url` points the whole provider somewhere else (the tests use that).

Where the requests come from (read these if Fireworks changes something):

- fireworks-ai 1.2.46 on PyPI = github.com/fw-ai-external/python-sdk tag v1.2.46, commit
  87a3a6257eb99beafe0844cedd2f8bd9f54d3eed ("generated from our OpenAPI spec by Stainless"):
  src/fireworks/resources/datasets.py (create, get, delete, list, :getUploadEndpoint, :upload, :validateUpload),
  src/fireworks/lib/dataset_upload.py (the signed-URL upload: which headers the URL signature covers, that the
  PUT must carry no Fireworks credentials, an example count when creating the dataset, then validateUpload),
  src/fireworks/resources/supervised_fine_tuning_jobs.py (create with ?supervisedFineTuningJobId=, get, :cancel,
  delete), src/fireworks/resources/models.py (get, delete, list, :getDownloadEndpoint),
  src/fireworks/resources/accounts.py (get), src/fireworks/resources/lora.py (deployedModels: loading a LoRA onto
  a deployment), and the field names (camelCase aliases) in src/fireworks/types/*.py.
- api_specifications/fireworks.swagger.yaml in github.com/fw-ai-external/reward-kit (field descriptions).

What happens, step by step:

1. plan() (local, nothing leaves the machine): reads data/train.jsonl and writes the exact file that would be
   uploaded to <recipe>/cloud/staging/fireworks/train.jsonl, in Fireworks' chat format (one {"messages": [{"role",
   "content"}, ...]} per line; the source/weight bookkeeping fields stay on your machine). Periscope's messages,
   ShareGPT and alpaca exports are all read. The recipe's train_on 'last' (learn only the final answer) becomes
   Fireworks' per-message weight 0 on earlier assistant turns. The plan's upload entry names data/train.jsonl
   itself (so cloud_train's consent, its uploads ledger and its book-text check cover the data) and carries the
   converted file's size and sha256 (sent_bytes, sent_sha256); submit checks both before anything is sent. It also
   fixes the exact names the dataset, model and job will get at Fireworks (a time stamp keeps them unique), so the
   uploads ledger names the real remote dataset even if submit is interrupted. It picks the base model (yours, or
   the matching one in Fireworks' tunable list: GLM-5.3-Flash for a 'glm' recipe and Qwen4 35B-A3B for a 'qwen4'
   one, the models the Spark serves; another size or plain GLM-5.3 only when you name it, with a warning), rounds
   the LoRA rank to what Fireworks takes, checks every training setting (a bad one blocks the plan instead of
   being cut), and says what would leave the machine, where it goes and how long it stays. The only network call
   plan() may make is a read-only look at Fireworks' public model list, and only when it has your key and you
   didn't name a base.
2. submit() (needs consent naming 'fireworks'; book text needs a second yes): creates a dataset record with the
   example count, uploads the file (to a signed upload URL, or directly in one request), asks Fireworks to validate
   it, waits for it to be READY, and creates a supervised fine-tuning job (dataset, baseModel, outputModel,
   loraRank, epochs, learningRate, maxContextLength). If anything fails after the upload, including Ctrl-C, it
   deletes the dataset again and says whether that worked. Book text is decided by data/manifest.json ('private',
   'personal_copy_packs') and the recipe's personal_copies, not by recipe.json's general 'private' marker (every
   recipe carries that one).
3. status()/logs()/cancel(): the job's state and progress; trainer logs when Fireworks hands out a signed log URL
   for your account (trainerLogsSignedUrl), otherwise a plain summary of the job.
4. fetch(): reads the trained model (peftDetails: base, rank, target modules) and asks for a download
   (models/{id}:getDownloadEndpoint, which the SDK has). If Fireworks hands out the files, they land in
   dest/adapter/. If it doesn't, adapter_dir is None and the note says so plainly: the variant stays hosted at
   Fireworks; you call it by its model name at their OpenAI-compatible endpoint, which is also how 'lora eval' can
   score it against the base.
5. forget(): deletes the uploaded dataset and every copy Fireworks lists as made from it (the Dataset type's
   splitted.sourceDatasetId and transformed.sourceDatasetId, followed through copies of copies; sourceJobName;
   the job's evaluationDataset, which Periscope never sets, so Fireworks made it), and, if you ask, the trained
   model and the job record; it lists whatever it couldn't delete.

What Fireworks decides, not you: the GPUs, and which layers the LoRA trains (the fine-tuning API has no target
module setting). fetch() reports the modules from the trained model so next steps know whether the adapter touched
routed experts (llama.cpp can't convert those: issue #34019) and pick the merge route if it did.

Credentials: FIREWORKS_API_KEY (secret) and FIREWORKS_ACCOUNT_ID. The key travels only in the Authorization header
of requests to the API; it is never put in a URL, a job record, a plan, a log, an error or a note, and never sent
to the signed upload/download URLs. The account id isn't a password, but it is kept out of job records, logs and
errors too (shown as <account>) so those can be shared; it appears only in the 'hosted' entry fetch() hands
back (the full model name and the deployment call), because that name is the address you call the variant by.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath

import httpx

LABEL = "implemented from docs, not yet run against the real service"
SDK_SOURCE = ("fireworks-ai 1.2.46 (github.com/fw-ai-external/python-sdk v1.2.46, "
              "commit 87a3a6257eb99beafe0844cedd2f8bd9f54d3eed)")

DEFAULT_BASE_URL = "https://api.fireworks.ai/v1"
# The OpenAI-compatible inference endpoint (SDK resources/chat/completions.py: .../inference/v1/chat/completions).
INFERENCE_URL = "https://api.fireworks.ai/inference/v1"
# Fireworks' own public models live under this account (accounts/fireworks/models/...).
PUBLIC_ACCOUNT = "fireworks"

# Paths under base_url (which ends in /v1). Copied from the SDK's resources/*.py (see the module docstring).
PATHS = {
    "account": "/accounts/{account}",
    "models": "/accounts/{account}/models",
    "model": "/accounts/{account}/models/{model}",
    "model_download": "/accounts/{account}/models/{model}:getDownloadEndpoint",
    "datasets": "/accounts/{account}/datasets",
    "dataset": "/accounts/{account}/datasets/{dataset}",
    "dataset_upload_endpoint": "/accounts/{account}/datasets/{dataset}:getUploadEndpoint",
    "dataset_upload": "/accounts/{account}/datasets/{dataset}:upload",
    "dataset_validate": "/accounts/{account}/datasets/{dataset}:validateUpload",
    "sft_jobs": "/accounts/{account}/supervisedFineTuningJobs",
    "sft_job": "/accounts/{account}/supervisedFineTuningJobs/{job}",
    "sft_cancel": "/accounts/{account}/supervisedFineTuningJobs/{job}:cancel",
    "deployed_models": "/accounts/{account}/deployedModels",
}

# LoRA rank: Fireworks' fine-tuning takes a power of two up to 32 (its fine-tuning docs). The model schema's
# peftDetails.r says 4..64 for imported addons, so the floor is 4. Both can be changed per provider.
MAX_RANK = 32
MIN_RANK = 4
# datasets.upload() handles files up to 150 MB in one request (SDK docstring); bigger ones need the signed URL.
DIRECT_UPLOAD_LIMIT = 150 * 1024 * 1024
# The headers a signed upload URL's signature covers (SDK lib/dataset_upload.py).
_PLAINTEXT_ENCRYPTION_STATES = {"", "ENCRYPTION_STATE_UNSPECIFIED", "ENCRYPTION_STATE_PLAINTEXT"}

# Fireworks job states (types/supervised_fine_tuning_job.py) -> the five states Periscope uses.
STATE_MAP = {
    "JOB_STATE_UNSPECIFIED": "queued", "JOB_STATE_CREATING": "queued", "JOB_STATE_PENDING": "queued",
    "JOB_STATE_VALIDATING": "queued", "JOB_STATE_CREATING_INPUT_DATASET": "queued",
    "JOB_STATE_RE_QUEUEING": "queued", "JOB_STATE_IDLE": "queued", "JOB_STATE_PAUSED": "queued",
    "JOB_STATE_RUNNING": "running", "JOB_STATE_WRITING_RESULTS": "running",
    "JOB_STATE_COMPLETED": "succeeded", "JOB_STATE_EARLY_STOPPED": "succeeded",
    "JOB_STATE_FAILED": "failed", "JOB_STATE_EXPIRED": "failed",
    "JOB_STATE_CANCELLED": "cancelled",
    # Still winding down: not terminal, so callers keep polling (and forget() leaves the data alone meanwhile).
    "JOB_STATE_CANCELLING": "running",
    # The job record is being removed. map_state() keeps the last known end state (a finished job stays
    # succeeded); with none known, a job that's being deleted will never finish, so it counts as cancelled.
    "JOB_STATE_DELETING": "cancelled", "JOB_STATE_DELETING_CLEANING_UP": "cancelled",
}
_DELETING_STATES = {"JOB_STATE_DELETING", "JOB_STATE_DELETING_CLEANING_UP"}
_END_STATES = {"succeeded", "failed", "cancelled"}
_STATE_WORDS = {
    "JOB_STATE_PAUSED": "paused by Fireworks (usually an account suspension or a manual hold)",
    "JOB_STATE_EARLY_STOPPED": "finished early (validation loss stopped improving)",
    "JOB_STATE_EXPIRED": "expired before it could run",
    "JOB_STATE_WRITING_RESULTS": "writing the trained model",
    "JOB_STATE_CANCELLING": "cancelling (Fireworks is still stopping it; check again in a minute)",
    "JOB_STATE_DELETING": "being deleted at Fireworks",
    "JOB_STATE_DELETING_CLEANING_UP": "being deleted at Fireworks (cleaning up)",
}

# Fields dropped from anything Periscope keeps or shows: personal data and short-lived signed URLs (capabilities).
_PRIVATE_FIELDS = {"createdBy", "email", "trainerLogsSignedUrl", "metricsFileSignedUrl", "filenameToSignedUrls"}
_ERROR_TEXT_LIMIT = 600
_ROLE_ALIASES = {"system": "system", "user": "user", "human": "user", "assistant": "assistant", "gpt": "assistant",
                 "model": "assistant", "bot": "assistant"}
_ID_OK = re.compile(r"^[a-z0-9]([a-z0-9-]{0,61}[a-z0-9])?$")


class FireworksError(RuntimeError):
    """A Fireworks call failed, or a step was refused. The message is plain English and never holds a credential.

    `status` is the HTTP status when there was one. After a failed submit, `uploaded` lists what had already been
    uploaded ({"path", "bytes", "sha256", "to"}) and `cleanup` says whether it was deleted again, so the caller can
    record it in the uploads ledger."""

    def __init__(self, message: str, status: int | None = None, uploaded: list | None = None,
                 cleanup: dict | None = None):
        super().__init__(message)
        self.status = status
        self.uploaded = list(uploaded or [])
        self.cleanup = cleanup


class ConsentError(PermissionError):
    """submit() was called without the consent it needs. Nothing was uploaded."""


# ------------------------------------------------------------------------------------------------ small helpers

def round_lora_rank(rank, max_rank: int = MAX_RANK, min_rank: int = MIN_RANK) -> tuple[int | None, str | None]:
    """Fireworks takes a LoRA rank that is a power of two between `min_rank` and `max_rank` (4..32 by default).

    Returns (rank to send, note or None). A rank that isn't a power of two goes to the nearest one (measured on a
    log scale, so 24 -> 32 and 12 -> 16); one outside the range goes to the nearest end. None stays None (Fireworks
    then uses its own default). The note says what changed and why; nothing is changed silently. Raises
    ValueError for a rank that isn't a positive whole number."""
    if rank is None or rank == "":
        return None, None
    try:
        r = float(rank)
    except (TypeError, ValueError):
        raise ValueError(f"LoRA rank must be a whole number, not {rank!r}") from None
    if r <= 0 or r != int(r):
        raise ValueError(f"LoRA rank must be a positive whole number, not {rank!r}")
    r = int(r)
    p = 2 ** int(round(math.log2(r)))
    new = min(max(p, min_rank), max_rank)
    if new == r:
        return r, None
    if r > max_rank:
        why = f"{r} is above Fireworks' maximum of {max_rank}"
    elif r < min_rank:
        why = f"{r} is below the smallest rank Fireworks takes ({min_rank})"
    else:
        why = f"Fireworks takes a power of two from {min_rank} to {max_rank}"
    return new, f"LoRA rank {r} -> {new}: {why}."


def map_state(fireworks_state: str | None, last_known: str | None = None) -> str:
    """Fireworks' JOB_STATE_* -> queued | running | succeeded | failed | cancelled (unknown states count as
    queued, and status() names them in its message).

    JOB_STATE_CANCELLING counts as running: the job is still stopping, so callers keep polling. While Fireworks
    deletes a job (JOB_STATE_DELETING, ..._CLEANING_UP) the end state Periscope last saw (`last_known`:
    succeeded, failed or cancelled) is kept, so deleting a finished job doesn't turn it into 'cancelled'; with
    none known it counts as cancelled (a job that is being deleted won't finish)."""
    fw = str(fireworks_state or "JOB_STATE_UNSPECIFIED")
    if fw in _DELETING_STATES and last_known in _END_STATES:
        return str(last_known)
    return STATE_MAP.get(fw, "queued")


def _content_text(content) -> tuple[str | None, str | None]:
    """A message's content as plain text, or (None, why). OpenAI-style lists of text parts are joined."""
    if isinstance(content, str):
        return content, None
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, str):
                parts.append(p)
            elif isinstance(p, dict) and p.get("type") in (None, "text") and isinstance(p.get("text"), str):
                parts.append(p["text"])
            else:
                return None, "has non-text content (images or other parts)"
        return "".join(parts), None
    return None, "a message has no text content"


def chat_messages(rec) -> tuple[list | None, str | None]:
    """One training row -> Fireworks chat messages [{"role", "content"}...], or (None, why it can't be used).

    Reads {"messages": [...]} (Periscope's export), ShareGPT {"conversations": [{"from", "value"}]}, alpaca
    {"instruction", "input", "output", "system", "history"} (train_export's 'alpaca' format) and {"prompt",
    "completion"} strings. Alpaca rows become: system -> a system message; each [user, assistant] pair in history
    -> those two turns; instruction, then input on the next line when there is one -> the user turn (the way
    LLaMA-Factory's alpaca converter joins them); output -> the assistant answer. Fireworks' chat format wants
    system (first only), user and assistant turns, at least one user turn, and an assistant answer last. Tool
    turns are left out with a reason (Fireworks needs a tools list alongside them, which the export doesn't have).
    A per-message "weight" of 0 or 1 (Fireworks' way of saying 'don't learn this turn') is kept; everything else
    in the row stays on your machine."""
    if not isinstance(rec, dict):
        return None, "not a JSON object"
    raw = rec.get("messages")
    if raw is None and isinstance(rec.get("conversations"), list):
        raw = [{"role": m.get("from"), "content": m.get("value")} for m in rec["conversations"] if isinstance(m, dict)]
    if raw is None and isinstance(rec.get("instruction"), str) and isinstance(rec.get("output"), str):
        raw, why = _alpaca_messages(rec)
        if why:
            return None, why
    if raw is None and isinstance(rec.get("prompt"), str) and isinstance(rec.get("completion"), str):
        raw = [{"role": "user", "content": rec["prompt"]}, {"role": "assistant", "content": rec["completion"]}]
    if not isinstance(raw, list) or not raw:
        return None, "no messages"
    out = []
    for i, m in enumerate(raw):
        if not isinstance(m, dict):
            return None, "a message isn't an object"
        role_in = str(m.get("role") or "").strip().lower()
        if role_in in ("tool", "function", "ipython"):
            return None, "has tool turns (Fireworks needs a tools list with them; the export has none)"
        role = _ROLE_ALIASES.get(role_in)
        if not role:
            return None, f"unknown role {role_in or '(none)'!r}"
        if role == "system" and i != 0:
            return None, "a system message that isn't first"
        text, why = _content_text(m.get("content"))
        if why:
            return None, why
        msg = {"role": role, "content": text}
        w = m.get("weight")
        if w in (0, 1) and not isinstance(w, bool) and role == "assistant":
            msg["weight"] = int(w)
        out.append(msg)
    if not any(m["role"] == "user" for m in out):
        return None, "no user message"
    if out[-1]["role"] != "assistant":
        return None, "doesn't end with an assistant answer"
    if not out[-1]["content"].strip():
        return None, "the last assistant answer is empty"
    return out, None


def _alpaca_messages(rec: dict) -> tuple[list | None, str | None]:
    """An alpaca row as role/content messages (see chat_messages), or (None, why)."""
    out = []
    system = rec.get("system")
    if system is not None and not isinstance(system, str):
        return None, "alpaca 'system' isn't text"
    if isinstance(system, str) and system.strip():
        out.append({"role": "system", "content": system})
    hist = rec.get("history")
    if hist not in (None, ""):
        if not isinstance(hist, list):
            return None, "alpaca 'history' isn't a list of [user, assistant] pairs"
        for pair in hist:
            if not (isinstance(pair, (list, tuple)) and len(pair) == 2 and all(isinstance(x, str) for x in pair)):
                return None, "alpaca 'history' has an entry that isn't a [user, assistant] pair of texts"
            out += [{"role": "user", "content": pair[0]}, {"role": "assistant", "content": pair[1]}]
    inp = rec.get("input")
    if inp is not None and not isinstance(inp, str):
        return None, "alpaca 'input' isn't text"
    user = rec["instruction"] + (f"\n{inp}" if isinstance(inp, str) and inp.strip() else "")
    out += [{"role": "user", "content": user}, {"role": "assistant", "content": rec["output"]}]
    return out, None


TRAIN_ON = ("last", "all")


def prepare_chat_jsonl(src: Path, train_on: str | None = None) -> dict:
    """Read a JSONL training file and build the Fireworks chat JSONL that would be uploaded (see
    prepare_chat_bytes)."""
    return prepare_chat_bytes(Path(src).read_bytes(), train_on=train_on)


def prepare_chat_bytes(raw: bytes, train_on: str | None = None) -> dict:
    """The Fireworks chat JSONL built from the bytes of a JSONL training file.

    `train_on` is the recipe's setting of the same name (train_lora.py --train-on). "last" learns only each
    chat's final answer, as train_lora.py does: earlier assistant turns get weight 0 (Fireworks' 'don't learn
    this turn') and the final answer is learned whatever weight the row gave it. "all" or None keeps the row's own
    per-message weights (Fireworks learns every assistant turn without one, which is what "all" means). Any other
    value raises ValueError.

    Returns {"data": bytes, "rows": kept rows, "dropped": [{"line", "reason"}] (every row left out, none cut
    silently), "blank_lines": n, "chars": characters of message text, "max_chars": the longest row's,
    "masked_turns": earlier assistant turns given weight 0 for train_on "last"}. Output is deterministic: the
    same input gives the same bytes (and so the same sha256)."""
    if train_on not in (None, *TRAIN_ON):
        raise ValueError(f"train_on must be 'last' or 'all', not {train_on!r}")
    rows, dropped, blank, chars, max_chars, masked = [], [], 0, 0, 0, 0
    text = raw.decode("utf-8")
    for n, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            blank += 1
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as e:
            dropped.append({"line": n, "reason": f"not JSON ({e.msg})"})
            continue
        msgs, why = chat_messages(rec)
        if why:
            dropped.append({"line": n, "reason": why})
            continue
        if train_on == "last":
            last = len(msgs) - 1            # chat_messages guarantees the last message is the assistant answer
            for i, m in enumerate(msgs):
                if m["role"] != "assistant":
                    continue
                if i == last:
                    m.pop("weight", None)
                elif m.get("weight") != 0:
                    m["weight"] = 0
                    masked += 1
        c = sum(len(m["content"]) for m in msgs)
        chars += c
        max_chars = max(max_chars, c)
        rows.append(json.dumps({"messages": msgs}, ensure_ascii=False, separators=(",", ":")))
    data = ("\n".join(rows) + "\n").encode("utf-8") if rows else b""
    return {"data": data, "rows": len(rows), "dropped": dropped, "blank_lines": blank, "chars": chars,
            "max_chars": max_chars, "masked_turns": masked}


def _norm(s: str) -> str:
    """Model ids compared loosely: lower case, Fireworks' 'p' for a decimal point (glm-5p3 = glm-5.3), '_' = '-'."""
    s = str(s or "").lower().replace("_", "-")
    return re.sub(r"(\d)p(\d)", r"\1.\2", s)


def _tail(name: str) -> str:
    return str(name or "").rstrip("/").rsplit("/", 1)[-1]


def _slug(s: str, limit: int = 20) -> str:
    s = re.sub(r"[^a-z0-9]+", "-", str(s or "").lower()).strip("-")
    return (s[:limit].strip("-") or "recipe")


def _base36(n: int) -> str:
    digits = "0123456789abcdefghijklmnopqrstuvwxyz"
    n = max(int(n), 0)
    out = ""
    while True:
        n, r = divmod(n, 36)
        out = digits[r] + out
        if not n:
            return out


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-", suffix=path.suffix)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _read_json(path: Path) -> dict:
    try:
        v = json.loads(Path(path).read_text(encoding="utf-8"))
        return v if isinstance(v, dict) else {}
    except (OSError, ValueError):
        return {}


def _dig(d, *keys):
    """The first value found at any of the dotted `keys` in nested dicts (None if none)."""
    for k in keys:
        cur = d
        for part in k.split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
            if cur is None:
                break
        if cur not in (None, ""):
            return cur
    return None


def _now_iso(clock) -> str:
    return clock().astimezone(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


_MLP_LEAVES = {"gate_proj", "up_proj", "down_proj", "gate_up_proj", "w1", "w2", "w3", "fc1", "fc2", "mlp"}


def _maybe_expert_or_mlp(module: str) -> bool:
    """True when a LoRA target module name could reach an MLP or a routed expert (a PEFT target given by leaf name
    like 'down_proj' matches every expert's too). The shared expert alone is not a routed expert."""
    segs = [s for s in re.split(r"[.\[\]]", str(module)) if s]
    if any(s == "experts" or re.fullmatch(r"expert\d*", s) for s in segs):
        return True
    return bool(segs) and segs[-1] in _MLP_LEAVES and not any(s.startswith("shared_expert") for s in segs)


def _safe_relpath(name: str) -> PurePosixPath | None:
    """A download's file name as a safe relative path (no absolute paths, no '..', no backslashes), else None."""
    if not isinstance(name, str) or not name or "\\" in name or "\x00" in name:
        return None
    p = PurePosixPath(name)
    if not p.parts or p.is_absolute() or any(part in ("..", "") for part in p.parts) or name.startswith("~"):
        return None             # no parts: '.' would name the download folder itself
    return p


# Which Fireworks base models match the models Periscope's recipes are for (lora_recipe.MODELS / MODEL_TITLES):
# 'qwen4' recipes are Qwen4 35B-A3B and 'glm' recipes are GLM-5.3-Flash, the builds the Spark serves. An adapter
# trained on another size, the vision model or plain GLM-5.3 doesn't load on those. The models as their makers
# publish them (cloud_train.MODEL_FACTS): Qwen/Qwen4-35B-A3B on Hugging Face, ~35B main parameters with ~3.8B active
# plus a ~20.5B Per-Layer N-gram Embedding table, ~56B in total (Hugging Face's Qwen4 post,
# https://raw.githubusercontent.com/huggingface/blog/main/qwen4.md; "35B-A3B" in the name counts neither the table
# nor the exact active figure), and zai-org/GLM-5.3-Flash, 320B total / 18B active
# (https://huggingface.co/zai-org/GLM-5.3-Flash, https://docs.z.ai/guides/vlm/glm-5.3-flash.md).
# Fireworks names them its own way (accounts/fireworks/models/qwen4-35b-a3b..., glm-5p3-flash...), hence the regexes.
_QWEN4 = re.compile(r"qwen-?4(?![\d.])")
_QWEN4_35B = re.compile(r"(?<![\d.])35b(?![\d])")
_A3B = re.compile(r"(?<![a-z\d])a3b(?!\d)")
_VL = re.compile(r"(?<![a-z])vl(?![a-z])")
_GLM53 = re.compile(r"glm-?5\.3(?![\d])")


def _is_qwen4_spark_model(model_id: str) -> bool:
    """True for a Qwen4 35B-A3B text model id (qwen4-35b-a3b...), not 235B, not another size, not the VL one."""
    n = _norm(_tail(model_id))
    return bool(_QWEN4.search(n) and _QWEN4_35B.search(n) and _A3B.search(n) and not _VL.search(n))


def _is_glm_flash_model(model_id: str) -> bool:
    """True for a GLM-5.3-Flash id (glm-5p3-flash..., glm-5.3-flash...)."""
    n = _norm(_tail(model_id))
    return bool(_GLM53.search(n) and "flash" in n)


def _safetensors_problem(path: Path) -> str | None:
    """None when `path` is a complete safetensors file (8-byte little-endian header length, a JSON header, and
    tensor data that exactly fills the rest, as the safetensors format requires), else what's wrong. Reads only
    the header."""
    try:
        size = path.stat().st_size
        with open(path, "rb") as f:
            head = f.read(8)
            if len(head) < 8:
                return "it's shorter than a safetensors header"
            n = int.from_bytes(head, "little")
            if n <= 1 or n > 100 * 1024 * 1024 or 8 + n > size:
                return "its header length doesn't fit the file (not a safetensors file)"
            try:
                header = json.loads(f.read(n).decode("utf-8"))
            except (UnicodeDecodeError, ValueError):
                return "its header isn't JSON (not a safetensors file)"
    except OSError as e:
        return f"it can't be read ({type(e).__name__})"
    if not isinstance(header, dict):
        return "its header isn't a JSON object (not a safetensors file)"
    body = size - 8 - n
    ends = []
    for name, entry in header.items():
        if name == "__metadata__":
            continue
        offs = entry.get("data_offsets") if isinstance(entry, dict) else None
        if not (isinstance(offs, list) and len(offs) == 2 and all(isinstance(o, int) and not isinstance(o, bool)
                                                                   for o in offs)):
            return "a tensor entry has no data offsets (not a safetensors file)"
        if not 0 <= offs[0] <= offs[1] <= body:
            return "a tensor's data runs past the end of the file (a cut-off download?)"
        ends.append(offs[1])
    if not ends:
        return "it holds no tensors"
    if max(ends) != body:
        return "its size doesn't match its header (a cut-off or padded download?)"
    return None


def _torch_bin_problem(path: Path) -> str | None:
    """None when `path` starts like a torch.save file (a zip archive or a pickle), else what's wrong."""
    try:
        with open(path, "rb") as f:
            head = f.read(4)
    except OSError as e:
        return f"it can't be read ({type(e).__name__})"
    if head.startswith(b"PK\x03\x04") or head[:1] == b"\x80":
        return None
    return "it isn't a torch.save file (no zip or pickle header)"


def _positive_int(value, what: str) -> tuple[int | None, str | None]:
    """A setting as a positive whole number: (n, None), (None, None) when unset, or (None, why it's refused).
    Never rounds or cuts: 0.5 or '1.5' epochs is refused, not turned into 0 or 1."""
    if value is None or value == "":
        return None, None
    if isinstance(value, bool):
        return None, f"{what} must be a positive whole number, not {value!r}"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None, f"{what} must be a positive whole number, not {value!r}"
    if not math.isfinite(f) or f <= 0 or f != int(f):
        return None, f"{what} must be a positive whole number, not {value!r}"
    return int(f), None


def _positive_float(value, what: str) -> tuple[float | None, str | None]:
    """A setting as a positive number: (x, None), (None, None) when unset, or (None, why it's refused)."""
    if value is None or value == "":
        return None, None
    if isinstance(value, bool):
        return None, f"{what} must be a positive number, not {value!r}"
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None, f"{what} must be a positive number, not {value!r}"
    if not math.isfinite(f) or f <= 0:
        return None, f"{what} must be a positive number, not {value!r}"
    return f, None


def _first_set(*pairs):
    """(value, key) for the first (key, value) pair whose value is set; (None, None) when none is."""
    for key, value in pairs:
        if value is not None and value != "":
            return value, key
    return None, None


def holds_book_text(recipe_dir: Path, recipe: dict | None = None) -> tuple[bool, str | None]:
    """Does the recipe's training data hold text from books you own? (yes/no, a note or None).

    Decided by data/manifest.json, which the training export writes: 'private' true, or a non-empty
    'personal_copy_packs'; and by recipe.json's 'personal_copies' (or a pack marked personal_copies). Not by
    recipe.json's top-level 'private', which every Periscope recipe carries ('for your private training') whether
    or not a book is in it. A missing or unreadable manifest counts as book text (the safe choice) and the note
    says so."""
    recipe_dir = Path(recipe_dir)
    recipe = recipe if isinstance(recipe, dict) else _read_json(recipe_dir / "recipe.json")
    personal = bool(recipe.get("personal_copies")) or any(
        isinstance(p, dict) and p.get("personal_copies") is True for p in (recipe.get("packs") or []))
    path = recipe_dir / "data" / "manifest.json"
    if not path.is_file():
        return True, ("data/manifest.json is missing, so the data is treated as holding text from books you own "
                      "(the safe choice): uploading it needs the second yes.")
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        manifest = None
    if not isinstance(manifest, dict):
        return True, ("data/manifest.json can't be read, so the data is treated as holding text from books you "
                      "own (the safe choice): uploading it needs the second yes.")
    return bool(manifest.get("private") or manifest.get("personal_copy_packs") or personal), None


# ------------------------------------------------------------------------------------------------------ provider

class FireworksProvider:
    """Fireworks AI managed LoRA fine-tuning (supervised), as a Periscope cloud provider.

    `base_url` (default https://api.fireworks.ai/v1) and `paths` change where requests go; `client` is an
    httpx.Client to use (tests pass one); `runner` is accepted for the common provider signature and not used
    (nothing here runs a program). Other settings (`cfg`): max_rank, min_rank, upload_mode ("signed", the
    default, or "direct"), require_https_signed_urls (True), output_model_form ("name" or "id"), inference_url,
    timeout (seconds), dataset_ready_wait (seconds, default 300), poll_every (seconds), models_filter
    ("tunable=true"), max_pages (25), forget_model / forget_job (False), clock and sleep (for tests)."""

    name = "fireworks"
    title = "Fireworks AI"
    key_env = ("FIREWORKS_API_KEY", "FIREWORKS_ACCOUNT_ID")
    # For cloud_train's redactor: the key is the secret. The account id is an identifier (it is part of every
    # Fireworks resource name); this module keeps it out of records and logs itself.
    secret_keys = ("FIREWORKS_API_KEY",)
    label = LABEL
    docs = [
        "https://docs.fireworks.ai/fine-tuning/fine-tuning-models",
        "https://docs.fireworks.ai/api-reference/introduction",
        "https://github.com/fw-ai-external/python-sdk/blob/v1.2.46/src/fireworks/resources/datasets.py",
        "https://github.com/fw-ai-external/python-sdk/blob/v1.2.46/src/fireworks/lib/dataset_upload.py",
        "https://github.com/fw-ai-external/python-sdk/blob/v1.2.46/src/fireworks/resources/"
        "supervised_fine_tuning_jobs.py",
        "https://github.com/fw-ai-external/python-sdk/blob/v1.2.46/src/fireworks/resources/models.py",
        "https://github.com/fw-ai-external/python-sdk/blob/v1.2.46/src/fireworks/resources/lora.py",
    ]

    def __init__(self, base_url=None, client=None, runner=None, **cfg):
        self.base_url = str(base_url or DEFAULT_BASE_URL).rstrip("/")
        self._client = client
        self.runner = runner
        self.paths = {**PATHS, **dict(cfg.pop("paths", None) or {})}
        self.max_rank = int(cfg.pop("max_rank", MAX_RANK))
        self.min_rank = int(cfg.pop("min_rank", MIN_RANK))
        self.upload_mode = str(cfg.pop("upload_mode", "signed"))
        if self.upload_mode not in ("signed", "direct"):
            raise ValueError("upload_mode must be 'signed' or 'direct'")
        self.require_https_signed_urls = bool(cfg.pop("require_https_signed_urls", True))
        self.output_model_form = str(cfg.pop("output_model_form", "name"))
        if self.output_model_form not in ("name", "id"):
            raise ValueError("output_model_form must be 'name' or 'id'")
        self.inference_url = str(cfg.pop("inference_url", INFERENCE_URL)).rstrip("/")
        self.timeout = float(cfg.pop("timeout", 120))
        self.dataset_ready_wait = float(cfg.pop("dataset_ready_wait", 300))
        self.poll_every = float(cfg.pop("poll_every", 5))
        self.models_filter = cfg.pop("models_filter", "tunable=true")
        self.max_pages = int(cfg.pop("max_pages", 25))
        # Settings that would make a wait endless or a request impossible are refused here, not discovered later.
        for name, ok, rule in (("poll_every", self.poll_every > 0, "more than 0 seconds"),
                               ("dataset_ready_wait", self.dataset_ready_wait >= 0, "0 seconds or more"),
                               ("timeout", self.timeout > 0, "more than 0 seconds"),
                               ("max_pages", self.max_pages >= 1, "at least 1"),
                               ("min_rank", 1 <= self.min_rank <= self.max_rank, "between 1 and max_rank")):
            if not ok or not math.isfinite(float(getattr(self, name))):
                raise ValueError(f"{name} must be {rule}")
        self.forget_model = bool(cfg.pop("forget_model", False))
        self.forget_job = bool(cfg.pop("forget_job", False))
        self._clock = cfg.pop("clock", None) or (lambda: datetime.now(timezone.utc))
        self._sleep = cfg.pop("sleep", None) or time.sleep
        self.cfg = cfg
        self._models_cache: list | None = None
        self.last_models_note: str = ""

    # ------------------------------------------------------------------------------------------- plumbing

    def _http(self) -> httpx.Client:
        if self._client is None:
            self._client = httpx.Client(timeout=self.timeout, follow_redirects=False)
        return self._client

    @staticmethod
    def _creds(creds) -> tuple[str, str]:
        creds = creds or {}
        key = creds.get("FIREWORKS_API_KEY") or creds.get("api_key") or ""
        account = creds.get("FIREWORKS_ACCOUNT_ID") or creds.get("account_id") or ""
        missing = [n for n, v in (("FIREWORKS_API_KEY", key), ("FIREWORKS_ACCOUNT_ID", account)) if not v]
        if missing:
            raise FireworksError(f"Fireworks needs {' and '.join(missing)} (run 'lora cloud login fireworks', or "
                                 "set them in the environment).")
        return str(key), str(account)

    @staticmethod
    def _scrub(text, creds) -> str:
        """`text` with the API key removed and the account id replaced by <account>."""
        text = str(text)
        creds = creds or {}
        key = creds.get("FIREWORKS_API_KEY") or creds.get("api_key")
        account = creds.get("FIREWORKS_ACCOUNT_ID") or creds.get("account_id")
        if key and len(str(key)) >= 4:
            text = text.replace(str(key), "[redacted]")
        if account:
            text = re.sub(rf"(?<![A-Za-z0-9_-]){re.escape(str(account))}(?![A-Za-z0-9_-])", "<account>", text)
        return text

    def _public(self, obj, creds):
        """A JSON value as safe to keep: no personal fields, no signed URLs, no key, account id as <account>."""
        if isinstance(obj, dict):
            return {k: self._public(v, creds) for k, v in obj.items() if k not in _PRIVATE_FIELDS}
        if isinstance(obj, list):
            return [self._public(v, creds) for v in obj]
        if isinstance(obj, str):
            return self._scrub(obj, creds)
        return copy.deepcopy(obj)

    def _path(self, which: str, **kw) -> str:
        return self.paths[which].format(**kw)

    @staticmethod
    def _error_text(r: httpx.Response) -> str:
        try:
            body = r.json()
        except ValueError:
            body = None
        msg = ""
        if isinstance(body, dict):
            err = body.get("error") if isinstance(body.get("error"), dict) else body
            msg = str(err.get("message") or err.get("status") or err.get("code") or "") if isinstance(err, dict) \
                else ""
            if not msg and isinstance(body.get("error"), str):
                msg = body["error"]
        if not msg:
            msg = (r.text or "").strip() or r.reason_phrase or "no details"
        if len(msg) > _ERROR_TEXT_LIMIT:
            msg = msg[:_ERROR_TEXT_LIMIT] + f"... (cut at {_ERROR_TEXT_LIMIT} of {len(msg)} characters)"
        return msg

    def _api(self, method: str, path: str, creds, *, params=None, json_body=None, files=None,
             allow: tuple = ()) -> httpx.Response:
        """One request to the Fireworks API, with the key in the Authorization header only. 2xx and statuses in
        `allow` come back as responses; anything else (a redirect too: it isn't followed, so the key never goes to
        another address) becomes a FireworksError with a scrubbed message."""
        key, _account = self._creds(creds)
        headers = {"Authorization": f"Bearer {key}", "Accept": "application/json"}
        kw = {"params": params, "headers": headers}
        if json_body is not None:
            kw["json"] = json_body
        if files is not None:
            kw["files"] = files
        try:
            r = self._http().request(method, self.base_url + path, **kw)
        except httpx.HTTPError as e:
            raise FireworksError(self._scrub(f"couldn't reach Fireworks for {method} {path}: "
                                             f"{type(e).__name__}: {e}", creds)) from None
        if r.status_code in allow or 200 <= r.status_code < 300:
            return r
        if 300 <= r.status_code < 400:
            raise FireworksError(self._scrub(f"Fireworks answered {r.status_code} (a redirect) to {method} {path}. "
                                             "Periscope doesn't follow redirects with your key; if Fireworks moved "
                                             "this endpoint, set base_url or paths.", creds), status=r.status_code)
        hint = {401: " (the API key was refused: check FIREWORKS_API_KEY)",
                403: " (the key isn't allowed to do this for this account)",
                404: " (not found: check FIREWORKS_ACCOUNT_ID and the names)",
                429: " (rate limited: try again in a minute)"}.get(r.status_code, "")
        raise FireworksError(self._scrub(f"Fireworks answered {r.status_code} to {method} {path}: "
                                         f"{self._error_text(r)}{hint}", creds), status=r.status_code)

    def _signed(self, method: str, url: str, creds, **kw) -> httpx.Response:
        """A request to a signed URL Fireworks handed out: no Authorization header, ever (the URL is the
        permission). Only a 2xx counts: a redirect isn't followed and isn't taken as the file (or as an upload
        that worked). Errors never repeat the URL, which is a short-lived capability."""
        scheme = httpx.URL(url).scheme
        if self.require_https_signed_urls and scheme != "https":
            raise FireworksError("Fireworks handed out a signed URL that isn't https; refusing to send data to it.")
        try:
            r = self._http().request(method, url, **kw)
        except httpx.HTTPError as e:
            raise FireworksError(self._scrub(f"the signed {method} failed: {type(e).__name__}", creds)) from None
        if 300 <= r.status_code < 400:
            raise FireworksError(f"the signed {method} answered {r.status_code} (a redirect), which isn't followed; "
                                 "nothing from it was used", status=r.status_code)
        if not 200 <= r.status_code < 300:
            raise FireworksError(f"the signed {method} was refused with {r.status_code}", status=r.status_code)
        return r

    def _lookup_creds(self) -> dict:
        """Credentials for read-only lookups in plan(): Periscope's credential store when it's there, else the
        environment. Never stored on the provider."""
        try:
            from .. import cloud_train  # the core; optional at import time
            got = cloud_train.credentials(self.name)
            if isinstance(got, dict):
                return got
        except Exception:
            pass
        return {k: os.environ[k] for k in self.key_env if os.environ.get(k)}

    # ------------------------------------------------------------------------------------- check / models

    def check(self, creds: dict) -> dict:
        """Is the account reachable with this key? {"ok", "problems", "account"} (account = its display name)."""
        problems = []
        creds = creds or {}
        key = creds.get("FIREWORKS_API_KEY") or creds.get("api_key")
        account = creds.get("FIREWORKS_ACCOUNT_ID") or creds.get("account_id")
        if not key:
            problems.append("FIREWORKS_API_KEY is missing (create one at fireworks.ai, Settings > API keys).")
        if not account:
            problems.append("FIREWORKS_ACCOUNT_ID is missing (your account id, shown in the Fireworks console).")
        elif not _ID_OK.match(str(account)):
            problems.append("FIREWORKS_ACCOUNT_ID doesn't look like a Fireworks account id (lower-case letters, "
                            "digits and hyphens).")
        if problems:
            return {"ok": False, "problems": problems, "account": None}
        try:
            r = self._api("GET", self._path("account", account=account), creds)
            body = r.json() if r.content else {}
        except FireworksError as e:
            return {"ok": False, "problems": [str(e)], "account": None}
        except ValueError:
            return {"ok": False, "problems": ["Fireworks answered with something that isn't JSON."], "account": None}
        state = str(body.get("state") or "")
        if state in ("DELETING",):
            problems.append("Fireworks says this account is being deleted.")
        suspend = str(body.get("suspendState") or "")
        if suspend and suspend not in ("UNSUSPENDED", "SUSPEND_STATE_UNSPECIFIED"):
            problems.append(f"Fireworks says the account is suspended ({suspend}); jobs won't run until that's "
                            "sorted out.")
        return {"ok": not problems, "problems": problems,
                "account": self._scrub(body.get("displayName") or "(no display name)", creds)}

    def models(self, creds: dict) -> list[dict]:
        """Fireworks' tunable base models (accounts/fireworks/models, filter tunable=true), as
        [{"id", "name", "lora": {"max_rank", "targets"}, "context", ...}]. "targets" is [] because Fireworks picks
        the LoRA layers itself. Lists every page up to `max_pages` and says so in last_models_note if it stopped
        there. Returns [] with a note when the list can't be read."""
        self.last_models_note = ""
        notes = []
        path = self._path("models", account=PUBLIC_ACCOUNT)
        params = {"pageSize": 200}
        if self.models_filter:
            params["filter"] = self.models_filter
        found, token, pages = [], None, 0
        try:
            while True:
                q = dict(params, **({"pageToken": token} if token else {}))
                r = self._api("GET", path, creds, params=q, allow=(400,))
                if r.status_code == 400 and "filter" in params:
                    notes.append("Fireworks refused the tunable=true filter, so the whole list was read and "
                                 "filtered here.")
                    params.pop("filter")
                    found, token, pages = [], None, 0
                    continue
                if r.status_code == 400:
                    raise FireworksError(f"Fireworks answered 400 to the model list: {self._error_text(r)}", 400)
                body = r.json()
                found.extend(m for m in (body.get("models") or []) if isinstance(m, dict))
                pages += 1
                token = body.get("nextPageToken")
                if not token:
                    break
                if pages >= self.max_pages:
                    notes.append(f"Stopped after {pages} pages ({len(found)} models); more exist. Pass "
                                 "base_model_id yourself if yours isn't listed.")
                    break
        except (FireworksError, ValueError) as e:
            self.last_models_note = self._scrub(f"Couldn't list Fireworks' models: {e}", creds)
            return []
        out = []
        for m in found:
            details = m.get("baseModelDetails") or {}
            tunable = bool(m.get("tunable") or details.get("tunable"))
            if not tunable or str(m.get("kind") or "HF_BASE_MODEL") not in ("HF_BASE_MODEL", "KIND_UNSPECIFIED"):
                continue
            mid = str(m.get("name") or "")
            if not mid:
                continue
            out.append({
                "id": mid, "name": m.get("displayName") or _tail(mid),
                "lora": {"max_rank": self.max_rank, "targets": []},
                "context": m.get("trainingContextLength") or m.get("contextLength"),
                "tunable": True, "supports_lora": m.get("supportsLora"),
                "moe": details.get("moe"), "parameters": details.get("parameterCount"),
                "serverless": m.get("supportsServerless"),
            })
        out.sort(key=lambda d: d["id"])
        if not out:
            notes.append("Fireworks listed no tunable base models.")
        self.last_models_note = " ".join(notes)
        self._models_cache = out
        return out

    # ------------------------------------------------------------------------------------------------ plan

    @staticmethod
    def _family(recipe: dict, options: dict) -> tuple[str | None, bool]:
        """('qwen4' | 'glm' | None, needs GLM-5.3-Flash). The recipe's 'model' (lora_recipe.MODELS) decides; other
        fields are only read when it's missing. Periscope's 'glm' always means GLM-5.3-Flash, the model the Spark
        serves (lora_recipe.MODEL_TITLES), whatever its base path is called: a local bf16 copy such as
        /data/models/glm-5.3-bf16 is still Flash. Plain GLM-5.3 is used only when you name it as base_model_id."""
        for key in (options.get("model"), recipe.get("model")):
            if isinstance(key, str) and key.strip().lower() in ("qwen4", "glm"):
                fam = key.strip().lower()
                return fam, fam == "glm"
        bits = [options.get("model"), recipe.get("model"), recipe.get("family"),
                _dig(recipe, "model.family", "model.key", "model.id", "model.name", "base.hf", "base.name"),
                recipe.get("base_hf"), recipe.get("hf_id"), recipe.get("base")]
        text = " ".join(_norm(b) for b in bits if isinstance(b, str))
        if _QWEN4.search(text):
            return "qwen4", False
        if "glm" in text:
            return "glm", True
        return None, False

    @staticmethod
    def _match_base(models: list, family: str | None) -> tuple[dict | None, dict | None]:
        """(match, near miss) in Fireworks' tunable list. Only the Spark's own model matches: Qwen4 35B-A3B (not
        235B or another size, not the VL model) for 'qwen4', GLM-5.3-Flash for 'glm'. Another model of the same
        family is a near miss: plan() names it and refuses to pick it by itself."""
        def best(cands):
            return sorted(cands, key=lambda m: (len(m["id"]), m["id"]))[0] if cands else None

        if family == "qwen4":
            fam = [m for m in models if _QWEN4.search(_norm(_tail(m["id"])))]
            hit = [m for m in fam if _is_qwen4_spark_model(m["id"])]
            return best(hit), best([m for m in fam if m not in hit])
        if family == "glm":
            fam = [m for m in models if _GLM53.search(_norm(_tail(m["id"])))]
            hit = [m for m in fam if _is_glm_flash_model(m["id"])]
            return best(hit), best([m for m in fam if m not in hit])
        return None, None

    def plan(self, recipe: dict, recipe_dir: Path, options: dict) -> dict:
        """What training this recipe at Fireworks would do, without uploading anything.

        Writes the exact upload file to <recipe>/cloud/staging/fireworks/train.jsonl (local) so its size and
        sha256 are known before you agree, and fixes the names the dataset, model and job will get at Fireworks
        (settings dataset_id, output_model_id, job_id; the upload's 'to' names the dataset). Options:
        base_model_id (accounts/fireworks/models/...), models (a list from models()), lora_rank, epochs,
        learning_rate, max_context_length, price_per_million_tokens. A setting Fireworks can't take as given
        (epochs that aren't a whole number, a rank that isn't a number, ...) blocks the plan with a plain reason;
        nothing is rounded or cut without a note saying so."""
        recipe_dir = Path(recipe_dir)
        options = dict(options or {})
        recipe = dict(recipe or _read_json(recipe_dir / "recipe.json"))
        notes, blockers = [], []
        consent_warnings: list[str] = []
        # Training settings may sit under any of these keys in recipe.json; options override them all.
        hyper = {}
        for k in ("hyperparameters", "train", "training", "lora"):
            if isinstance(recipe.get(k), dict):
                hyper.update(recipe[k])

        # train_on: "last" (lora_recipe's default: learn only the final answer) or "all".
        train_on = options.get("train_on", hyper.get("train_on"))
        if train_on in (None, ""):
            train_on = None
        elif str(train_on) not in TRAIN_ON:
            blockers.append(f"train_on must be 'last' or 'all', not {train_on!r}")
            train_on = None
        else:
            train_on = str(train_on)

        # The data: what would be uploaded, exactly.
        private, book_note = holds_book_text(recipe_dir, recipe)
        if book_note:
            notes.append(book_note)
        src = recipe_dir / "data" / "train.jsonl"
        staged = recipe_dir / "cloud" / "staging" / "fireworks" / "train.jsonl"
        prep = {"data": b"", "rows": 0, "dropped": [], "blank_lines": 0, "chars": 0, "max_chars": 0,
                "masked_turns": 0}
        src_raw = b""
        if not src.is_file():
            blockers.append(f"there is no {src.relative_to(recipe_dir)} in the recipe")
        else:
            src_raw = src.read_bytes()
            try:
                prep = prepare_chat_bytes(src_raw, train_on=train_on)
            except UnicodeDecodeError:
                blockers.append("data/train.jsonl isn't UTF-8 text")
            if prep["dropped"]:
                first = ", ".join(f"line {d['line']}: {d['reason']}" for d in prep["dropped"][:5])
                more = f" (and {len(prep['dropped']) - 5} more)" if len(prep["dropped"]) > 5 else ""
                notes.append(f"{len(prep['dropped'])} row(s) of data/train.jsonl can't go to Fireworks and are left "
                             f"out: {first}{more}.")
            if prep["blank_lines"]:
                notes.append(f"{prep['blank_lines']} blank line(s) in data/train.jsonl were skipped.")
            if not prep["rows"] and not blockers:
                blockers.append("no row of data/train.jsonl is a chat Fireworks can train on")
            elif prep["rows"]:
                _write_atomic(staged, prep["data"])
        sha = _sha256(prep["data"]) if prep["rows"] else ""
        notes.append("Only the training chats are uploaded (role and content of each message). prefs.jsonl isn't "
                     "(this is supervised training only), and heldout.json stays here so 'lora eval' stays fair.")
        if train_on == "last":
            notes.append("train_on 'last': only each chat's final answer is learned, as train_lora.py does; "
                         f"{prep['masked_turns']} earlier assistant turn(s) are sent with weight 0 (Fireworks' "
                         "'don't learn this turn').")
        elif train_on == "all":
            notes.append("train_on 'all': every assistant turn is learned (Fireworks' default for turns without "
                         "a weight).")
        else:
            notes.append("The recipe doesn't set train_on, so Fireworks learns every assistant turn without a "
                         "weight of 0.")

        # The base model.
        family, needs_flash = self._family(recipe, options)
        base = str(options.get("base_model_id") or "").strip()
        models_list = options.get("models") if isinstance(options.get("models"), list) else self._models_cache
        if not base and models_list is None:
            creds = self._lookup_creds()
            if creds.get("FIREWORKS_API_KEY") and creds.get("FIREWORKS_ACCOUNT_ID"):
                models_list = self.models(creds)
                notes.append("Looked up Fireworks' tunable models (a read-only call; nothing was uploaded)."
                             + (f" {self.last_models_note}" if self.last_models_note else ""))
        if models_list is not None:
            models_list = [m for m in models_list if isinstance(m, dict) and isinstance(m.get("id"), str)]
        base_info = None
        if base:
            if "/" not in base:
                base = f"accounts/{PUBLIC_ACCOUNT}/models/{base}"
            base_info = next((m for m in (models_list or []) if m.get("id") == base), None)
            if models_list and not base_info:
                notes.append(f"{base} isn't in Fireworks' tunable list as read; the job may be refused.")
            other = None
            if family == "glm" and needs_flash and not _is_glm_flash_model(base):
                other = "GLM-5.3-Flash"
                notes.append(f"{base} isn't GLM-5.3-Flash, the model your Spark serves: an adapter trained on it "
                             "only works on that model (hosted at Fireworks), not on your Spark's Flash build.")
            if family == "qwen4" and not _is_qwen4_spark_model(base):
                other = "Qwen4 35B-A3B"
                notes.append(f"{base} isn't Qwen4 35B-A3B, the model your Spark serves: an adapter trained on it "
                             "only works on that model (hosted at Fireworks), not on your Spark's Qwen4 35B-A3B.")
            if other:
                # Said in the consent sentence itself too (cloud_train puts plan["consent_warnings"] there).
                recipe_base = next((v.strip() for v in (recipe.get("base_hf"), _dig(recipe, "base.hf"))
                                    if isinstance(v, str) and re.fullmatch(r"[A-Za-z0-9][\w.-]*/[\w.-]+", v.strip())
                                    and not Path(v).expanduser().exists()), other)
                consent_warnings.append(
                    f"The adapter will be trained on {base} and won't fit {recipe_base}, the recipe's base"
                    + (f" ({other}, the model your Spark serves)" if recipe_base != other else
                       " and the model your Spark serves")
                    + ": it only works on that model, hosted at Fireworks")
        elif models_list:
            base_info, near = self._match_base(models_list, family)
            if base_info:
                base = base_info["id"]
                notes.append(f"Base model {base} chosen from Fireworks' tunable list for this recipe ({family}).")
            elif near and family == "glm":
                blockers.append(f"Fireworks lists {near['id']} (GLM-5.3) but not GLM-5.3-Flash, and an adapter "
                                "trained on GLM-5.3 won't load on the Flash model your Spark serves. Pass "
                                f"base_model_id={near['id']} only if you want the variant hosted at Fireworks")
            elif near and family == "qwen4":
                blockers.append(f"Fireworks lists {near['id']} but not Qwen4 35B-A3B, and an adapter trained on "
                                "another Qwen4 size or the vision model won't load on the Qwen4 35B-A3B your Spark "
                                f"serves. Pass base_model_id={near['id']} only if you want the variant hosted at "
                                "Fireworks")
            elif family:
                blockers.append("Fireworks' tunable list has no "
                                f"{'Qwen4 35B-A3B' if family == 'qwen4' else 'GLM-5.3-Flash'} model as read; pass "
                                "base_model_id if you know its id")
            else:
                blockers.append("the recipe doesn't say which model it's for; pass base_model_id "
                                "(accounts/fireworks/models/...)")
        elif models_list is not None:
            blockers.append("Fireworks' tunable model list came back empty"
                            + (f" ({self.last_models_note})" if self.last_models_note else "")
                            + "; pass base_model_id (accounts/fireworks/models/...)")
        else:
            blockers.append("no base model: pass base_model_id (accounts/fireworks/models/...), or set your "
                            "Fireworks credentials so the tunable list can be read")
        if base_info and base_info.get("supports_lora") is False:
            blockers.append(f"Fireworks says {base} doesn't support LoRA")

        # The settings. Each one is checked; a value Fireworks can't take blocks the plan with the reason.
        rank_in, _ = _first_set(("lora_rank", options.get("lora_rank")), ("lora_rank", hyper.get("lora_rank")),
                                ("rank", hyper.get("rank")), ("r", hyper.get("r")))
        try:
            rank, rank_note = round_lora_rank(rank_in, self.max_rank, self.min_rank)
        except ValueError as e:
            rank, rank_note = None, None
            blockers.append(str(e))
        if rank_note:
            notes.append(rank_note)
        if rank is None and rank_in in (None, ""):
            notes.append("The recipe sets no LoRA rank, so Fireworks uses its default.")
        alpha = hyper.get("alpha") if hyper.get("alpha") is not None else hyper.get("lora_alpha")
        if alpha is not None:
            notes.append(f"Fireworks sets LoRA alpha itself; the recipe's alpha ({alpha}) isn't sent.")
        epochs_in, _ = _first_set(("epochs", options.get("epochs")), ("epochs", hyper.get("epochs")),
                                  ("num_epochs", hyper.get("num_epochs")))
        epochs, why = _positive_int(epochs_in, "epochs (Fireworks trains whole epochs)")
        if why:
            blockers.append(why)
        lr_in, _ = _first_set(("learning_rate", options.get("learning_rate")),
                              ("learning_rate", hyper.get("learning_rate")), ("lr", hyper.get("lr")))
        lr, why = _positive_float(lr_in, "the learning rate")
        if why:
            blockers.append(why)
        ctx_in, ctx_key = _first_set(("max_context_length", options.get("max_context_length")),
                                     *((k, hyper.get(k)) for k in ("max_context_length", "max_seq", "max_seq_len",
                                                                   "max_seq_length", "max_length")))
        ctx, why = _positive_int(ctx_in, f"the context length ({ctx_key})")
        if why:
            blockers.append(why)
        if ctx and ctx_key not in (None, "max_context_length"):
            notes.append(f"The recipe's {ctx_key} ({ctx}) is sent as Fireworks' maxContextLength.")
        limit, _ = _positive_int((base_info or {}).get("context"), "context")
        if ctx and limit and ctx > limit:
            notes.append(f"max context {ctx} -> {limit}: that's the most Fireworks trains {base} on.")
            ctx = limit
        approx_tokens = int(math.ceil(prep["chars"] / 4))
        longest = int(math.ceil(prep["max_chars"] / 4))
        if ctx and longest > ctx:
            notes.append(f"The longest chat is roughly {longest} tokens, over the {ctx}-token context: Fireworks "
                         "will cut or refuse it.")
        notes.append("Fireworks picks the LoRA's layers itself (its fine-tuning API has no setting for them); "
                     "fetch() reads them from the trained model.")
        hyper_targets = hyper.get("targets") or recipe.get("targets")
        if hyper_targets:
            notes.append(f"The recipe asks for targets {hyper_targets!r}; Fireworks may train others.")
        unsent = [f"{k} ({hyper[k]!r})" for k in ("batch", "batch_size", "grad_accum", "gradient_accumulation_steps",
                                                   "dropout", "lora_dropout", "seed", "thinking")
                  if hyper.get(k) is not None]
        if unsent:
            notes.append("Not sent to Fireworks, which picks these itself: " + ", ".join(unsent) + ". The recipe's "
                         "batch settings are sized for one Spark's memory, not for Fireworks' GPUs.")

        # Names, fixed here so the consent and the uploads ledger name the real remote dataset: the same data
        # gives the same stem, and a time stamp keeps each submission's names unique.
        slug = _slug(recipe.get("slug") or recipe_dir.name)
        stem = f"pscope-{slug}-{sha[:8] or 'nodata'}"
        name = f"{stem}-{self._stamp()}"[:63].rstrip("-")
        epochs_used = epochs or 1
        price = options.get("price_per_million_tokens")
        estimate = {
            "rows": prep["rows"], "approx_tokens": approx_tokens, "longest_chat_tokens": longest,
            "epochs": epochs, "approx_training_tokens": approx_tokens * epochs_used,
            "token_rule": "characters of message text / 4 (rough; the real count depends on the tokenizer)",
            "cost": None,
            "cost_note": ("Fireworks bills fine-tuning per training token, priced by model size (fireworks.ai/"
                          "pricing). Once the job exists, 'lora cloud status' shows Fireworks' own estimate."),
        }
        if epochs is None:
            estimate["epochs_note"] = "epochs not set: Fireworks' default applies; tokens counted for 1 epoch"
        if price not in (None, ""):
            p, why = _positive_float(price, "price_per_million_tokens")
            if why:
                notes.append(f"No cost estimate: {why}.")
            else:
                estimate["cost"] = round(approx_tokens * epochs_used / 1e6 * p, 2)
                estimate["cost_note"] = (f"at the {price} per million training tokens you gave; " +
                                         estimate["cost_note"])
        what = (f"{prep['rows']} training chats from data/train.jsonl" +
                (" (includes text from books you own)" if private else "") +
                f", sent as Fireworks chat JSONL with only each message's role and content ({len(prep['data'])} "
                f"bytes, sha256 {sha[:16]}...; that exact file is cloud/staging/fireworks/train.jsonl)")
        to = f"a private Fireworks AI dataset '{name}' in your Fireworks account (api.fireworks.ai)"
        # The entry names the source file (so the consent, the ledger and the book-text check cover data/), and
        # carries the size and sha256 of the converted bytes that actually go; submit checks both.
        uploads = [{"path": str(src), "bytes": len(src_raw), "sha256": _sha256(src_raw), "what": what, "to": to,
                    "sent_bytes": len(prep["data"]), "sent_sha256": sha, "sent_copy": str(staged)}] \
            if prep["rows"] else []
        supported = not blockers
        why = ("Fireworks can train this recipe's LoRA on " + base + "." if supported
               else "Can't train this at Fireworks: " + "; ".join(blockers) + ".")
        return {
            "provider": self.name, "label": LABEL, "supported": supported, "why": why,
            "base_model_id": base or None, "hardware": "Fireworks-managed GPUs (Fireworks chooses them)",
            "estimate": estimate, "uploads": uploads,
            "downloads": [f"the trained LoRA (Fireworks model '{name}') if Fireworks offers a download for it; if "
                          "not, nothing comes back and the variant stays hosted at Fireworks"],
            "targets": [], "notes": notes, "consent_warnings": consent_warnings, "private_data": private,
            "keeps_data_until": ("Fireworks keeps the uploaded dataset and the trained model until they're deleted: "
                                 "'lora cloud forget JOB' deletes the dataset (and, if you ask, the model)."),
            "settings": {"dataset_id": name, "output_model_id": name, "job_id": name, "name_stem": stem,
                         "lora_rank": rank, "epochs": epochs, "learning_rate": lr, "max_context_length": ctx,
                         "train_on": train_on, "rows": prep["rows"], "dropped_rows": len(prep["dropped"]),
                         "upload_mode": self.upload_mode, "sent_sha256": sha, "sent_bytes": len(prep["data"])},
        }

    # ---------------------------------------------------------------------------------------------- submit

    def _from_plan_job(self, core, plan: dict) -> bool:
        """Is `core` the consent block cloud_train.plan_job puts on a plan for this provider (naming 'fireworks',
        with its consent text and the very files, by sha256, this plan would upload)? A hand-made block such as
        {"provider": "fireworks", "uploads_ok": False} is not."""
        if not isinstance(core, dict) or core.get("provider") != self.name:
            return False
        if not (isinstance(core.get("text"), str) and core["text"].strip()) or not isinstance(core.get("uploads"),
                                                                                             list):
            return False
        theirs = sorted(str(u.get("sha256")) for u in core["uploads"] if isinstance(u, dict))
        ours = sorted(str(u.get("sha256")) for u in plan.get("uploads") or [] if isinstance(u, dict))
        return bool(ours) and theirs == ours

    def _require_consent(self, plan: dict, options: dict, private: bool) -> None:
        """The second lock (cloud_train.submit_job checks first). Accepted, in this order:

        - options["consent"] naming 'fireworks' with uploads_ok True (and private_data_ok True for book text);
        - the plan's consent block once you agreed to it (cloud_train.consent_for put on the plan, uploads_ok True);
        - the plan's consent block exactly as cloud_train.plan_job made it, with no options["consent"]: that's how
          cloud_train.submit_job calls submit (it re-plans, checks the consent you gave it against that plan, and
          doesn't pass the consent on). For book text the block must say private_data True, which means
          submit_job demanded your second yes before calling here.

        An options["consent"] that says anything else is refused, even when the plan carries a block."""
        c = options.get("consent")
        core = plan.get("consent") if isinstance(plan.get("consent"), dict) else None
        if c is None and core is not None and core.get("uploads_ok") is True:
            c = core
        elif c is None and self._from_plan_job(core, plan):
            if private and core.get("private_data") is not True:
                raise ConsentError("Nothing was uploaded: this data holds text from books you own, but the consent "
                                   "this plan carries didn't ask for the second yes (private_data_ok, "
                                   "'--allow-private-data'). Plan again and agree to both.")
            return
        if not isinstance(c, dict) or c.get("provider") != self.name or c.get("uploads_ok") is not True:
            raise ConsentError("Nothing was uploaded: sending your data to Fireworks AI needs your explicit consent "
                               "naming 'fireworks' (consent={'provider': 'fireworks', 'uploads_ok': True}, which "
                               "'lora cloud submit --i-understand-this-uploads-my-data' gives).")
        if private and c.get("private_data_ok") is not True:
            raise ConsentError("Nothing was uploaded: this data holds text from books you own, which needs a second "
                               "explicit yes (private_data_ok, '--allow-private-data').")

    def _stamp(self) -> str:
        return _base36(int(self._clock().timestamp()))

    def _wait_dataset_ready(self, account: str, dataset_id: str, creds) -> str:
        """Poll the dataset until it's READY, at most dataset_ready_wait seconds' worth of polls (counted, so a
        slow clock or a fake sleep can't make it endless). Returns the last state seen."""
        polls_left = int(math.ceil(self.dataset_ready_wait / self.poll_every))
        while True:
            r = self._api("GET", self._path("dataset", account=account, dataset=dataset_id), creds)
            state = str((r.json() or {}).get("state") or "")
            if state == "READY" or polls_left <= 0:
                return state or "STATE_UNSPECIFIED"
            self._sleep(self.poll_every)
            polls_left -= 1

    def _upload(self, account: str, dataset_id: str, data: bytes, creds) -> str:
        """Send the bytes; returns the way used ("direct" or "signed")."""
        filename = "train.jsonl"
        if self.upload_mode == "direct" and len(data) <= DIRECT_UPLOAD_LIMIT:
            self._api("POST", self._path("dataset_upload", account=account, dataset=dataset_id), creds,
                      files={"file": (filename, data, "application/jsonl")})
            return "direct"
        # Signed-URL flow (SDK lib/dataset_upload.py): refuse CMEK datasets (this doesn't encrypt), get a URL,
        # PUT with exactly the signed headers and no Fireworks credentials.
        r = self._api("GET", self._path("dataset", account=account, dataset=dataset_id), creds)
        enc = str((r.json() or {}).get("encryptionState") or "")
        if enc not in _PLAINTEXT_ENCRYPTION_STATES:
            raise FireworksError(f"the dataset needs client-side encryption ({enc}); this uploader doesn't encrypt, "
                                 "so it refuses to send plain text")
        r = self._api("POST", self._path("dataset_upload_endpoint", account=account, dataset=dataset_id), creds,
                      json_body={"filenameToSize": {filename: str(len(data))}})
        urls = (r.json() or {}).get("filenameToSignedUrls") or {}
        if not urls.get(filename) or set(urls) - {filename}:
            raise FireworksError("Fireworks didn't hand out exactly one upload URL for train.jsonl")
        self._signed("PUT", urls[filename], creds, content=data,
                     headers={"Content-Type": "application/octet-stream",
                              "X-Goog-Content-Length-Range": f"{len(data)},{len(data)}",
                              "X-Goog-If-Generation-Match": "0"})
        return "signed"

    def submit(self, recipe_dir: Path, plan: dict, creds: dict, options: dict) -> dict:
        """Upload the planned file and start the fine-tuning job; returns the job record (no credentials in it).

        Refuses unless the consent is there (see _require_consent: options["consent"], an agreed plan consent
        block, or the block cloud_train.plan_job made when cloud_train.submit_job is the caller), the plan is
        supported, and the source and converted files still have the sha256 you agreed to. Uses the names the plan
        fixed (so the uploads ledger already names the dataset). If anything fails after the upload, Ctrl-C
        included, the dataset is deleted again and the error says whether that worked; Ctrl-C and SystemExit are
        then re-raised unchanged."""
        recipe_dir = Path(recipe_dir)
        options = dict(options or {})
        private_now, _note = holds_book_text(recipe_dir)
        private = bool(plan.get("private_data") or private_now)
        self._require_consent(plan, options, private)
        if not plan.get("supported"):
            raise FireworksError("Nothing was uploaded: " + str(plan.get("why") or "the plan isn't supported."))
        _key, account = self._creds(creds)
        if not plan.get("uploads"):
            raise FireworksError("Nothing was uploaded: the plan has nothing to upload.")
        up = plan["uploads"][0]
        path = Path(up["path"])
        if not path.is_absolute():
            path = recipe_dir / path
        s = plan.get("settings") or {}
        try:
            raw = path.read_bytes()
        except OSError:
            raise FireworksError("Nothing was uploaded: the planned file is gone; plan again.") from None
        if _sha256(raw) != up.get("sha256"):
            raise FireworksError("Nothing was uploaded: the data changed since the plan you agreed to; plan again.")
        try:
            data = prepare_chat_bytes(raw, train_on=s.get("train_on"))["data"]
        except ValueError as e:
            raise FireworksError(f"Nothing was uploaded: {e}; plan again.") from None
        sha = _sha256(data)
        if sha != (up.get("sent_sha256") or s.get("sent_sha256")):
            raise FireworksError("Nothing was uploaded: the file Fireworks would get isn't the one the plan showed "
                                 "(this copy of Periscope converts it differently); plan again.")
        dataset_id, model_id, job_id = (str(s.get(k) or "") for k in ("dataset_id", "output_model_id", "job_id"))
        if not all(_ID_OK.match(x) for x in (dataset_id, model_id, job_id)):
            raise FireworksError("Nothing was uploaded: the plan's dataset/model/job names aren't valid Fireworks ids "
                                 "(lower-case letters, digits and hyphens, up to 63); plan again.")
        base = plan["base_model_id"]
        dataset_name = f"accounts/{account}/datasets/{dataset_id}"
        model_name = f"accounts/{account}/models/{model_id}"
        label = s.get("name_stem") or dataset_id
        record_upload = [{"path": str(path), "bytes": len(raw), "sha256": up["sha256"], "sent_bytes": len(data),
                          "sent_sha256": sha, "to": f"Fireworks AI dataset {dataset_id}"}]

        # 1. The dataset record, with its example count (SDK lib/dataset_upload.py usage). No bytes yet.
        r = self._api("POST", self._path("datasets", account=account), creds, allow=(409,), json_body={
            "datasetId": dataset_id,
            "dataset": {"displayName": f"Periscope {label}"[:63], "exampleCount": str(s.get("rows") or 0),
                        "userUploaded": {}, "format": "CHAT"}})
        if r.status_code == 409:
            raise FireworksError(f"Nothing was uploaded: Fireworks already has a dataset named {dataset_id} (this "
                                 "plan was submitted before); plan again for fresh names.", status=409)
        # From here on bytes may have reached Fireworks, so any failure (Ctrl-C too) deletes the dataset.
        try:
            # 2. The bytes. 3. Validation. 4. Wait for READY.
            mode = self._upload(account, dataset_id, data, creds)
            self._api("POST", self._path("dataset_validate", account=account, dataset=dataset_id), creds,
                      json_body={})
            ds_state = self._wait_dataset_ready(account, dataset_id, creds)
            # 5. The job.
            body = {"dataset": dataset_name, "baseModel": base,
                    "outputModel": model_name if self.output_model_form == "name" else model_id,
                    "displayName": f"Periscope {label}"[:63]}
            for field, value in (("loraRank", s.get("lora_rank")), ("epochs", s.get("epochs")),
                                 ("learningRate", s.get("learning_rate")),
                                 ("maxContextLength", s.get("max_context_length"))):
                if value is not None:
                    body[field] = value
            r = self._api("POST", self._path("sft_jobs", account=account), creds,
                          params={"supervisedFineTuningJobId": job_id}, json_body=body)
            job = r.json() if r.content else {}
        except BaseException as e:
            cleanup = self._delete_dataset_quietly(account, dataset_id, creds)
            what = ("The dataset was deleted again." if cleanup["deleted"] else
                    f"Deleting the dataset again failed ({cleanup['why']}): delete Fireworks dataset {dataset_id} "
                    "yourself (Fireworks console > Datasets).")
            if not isinstance(e, Exception):          # KeyboardInterrupt, SystemExit: cleaned up, passed on as is
                if hasattr(e, "add_note"):
                    e.add_note(f"Fireworks job not started. {what}")
                raise
            msg = self._scrub(str(e), creds)
            raise FireworksError(f"Fireworks job not started: {msg} {what}",
                                 status=getattr(e, "status", None), uploaded=record_upload,
                                 cleanup=cleanup) from None
        real_job_id = _tail(job.get("name") or "") or job_id
        real_model = str(job.get("outputModel") or model_name)
        notes = [LABEL]
        if mode != self.upload_mode:
            notes.append(f"The file is over {DIRECT_UPLOAD_LIMIT // (1024 * 1024)} MB, the most a direct upload "
                         "takes, so it went to a signed upload URL instead.")
        if ds_state != "READY":
            notes.append(f"The dataset was still {ds_state} after waiting {int(self.dataset_ready_wait)} s; the "
                         "job was started anyway and Fireworks will report if it can't use it.")
        return {
            "provider": self.name, "job_id": real_job_id, "created": _now_iso(self._clock),
            "remote": {"dataset_id": dataset_id, "output_model_id": _tail(real_model), "job_id": real_job_id,
                       "base_model": base, "lora_rank": s.get("lora_rank"), "epochs": s.get("epochs"),
                       "learning_rate": s.get("learning_rate"), "max_context_length": s.get("max_context_length"),
                       "train_on": s.get("train_on"), "upload_mode": mode, "dataset_state": ds_state,
                       "sent": {"file": "train.jsonl", "bytes": len(data), "sha256": sha, "rows": s.get("rows")},
                       "state": str(job.get("state") or "")},
            "uploads": record_upload, "private_data": private, "notes": notes,
        }

    def _delete_dataset_quietly(self, account: str, dataset_id: str, creds) -> dict:
        try:
            r = self._api("DELETE", self._path("dataset", account=account, dataset=dataset_id), creds, allow=(404,))
            return {"deleted": True, "why": "already gone" if r.status_code == 404 else ""}
        except FireworksError as e:
            return {"deleted": False, "why": self._scrub(str(e), creds)}

    # -------------------------------------------------------------------------------------- status / logs

    def _job(self, job: dict, creds) -> dict:
        _key, account = self._creds(creds)
        jid = (job.get("remote") or {}).get("job_id") or job.get("job_id")
        r = self._api("GET", self._path("sft_job", account=account, job=jid), creds)
        return r.json() if r.content else {}

    def status(self, job: dict, creds: dict) -> dict:
        """{"state", "progress" (0..1 or None), "message", "raw"} for the job; raw has no personal fields,
        signed URLs or account id. While Fireworks deletes the job, the end state the record last saw (job
        "state") is kept (see map_state)."""
        return self._status_of(self._job(job, creds), creds, job.get("state"))

    def _status_of(self, j: dict, creds, last_known: str | None = None) -> dict:
        fw = str(j.get("state") or "JOB_STATE_UNSPECIFIED")
        state = map_state(fw, last_known)
        prog = (j.get("jobProgress") or {}).get("percent")
        progress = max(0.0, min(1.0, float(prog) / 100.0)) if isinstance(prog, (int, float)) else None
        if state == "succeeded" and progress is None:
            progress = 1.0
        words = _STATE_WORDS.get(fw) or fw.replace("JOB_STATE_", "").replace("_", " ").lower()
        parts = [f"Fireworks job {words}"]
        if fw not in STATE_MAP:
            parts[0] += " (a state Periscope doesn't know; counted as queued)"
        elif fw in _DELETING_STATES:
            parts[0] += (f" (it had {state}; that stays its result)" if last_known in _END_STATES else
                         " (its result before that isn't known here; counted as cancelled)")
        if progress is not None and state == "running":
            parts.append(f"{round(progress * 100)}% done")
        st = j.get("status") or {}
        if st.get("message") and st.get("code") not in (None, "OK"):
            parts.append(f"{st.get('code')}: {st.get('message')}")
        cost = j.get("estimatedCost") or {}
        if cost.get("units") is not None or cost.get("nanos") is not None:
            amount = int(cost.get("units") or 0) + int(cost.get("nanos") or 0) / 1e9
            parts.append(f"Fireworks' cost estimate {amount:.2f} {cost.get('currencyCode') or ''}".rstrip())
        return {"state": state, "progress": progress, "message": self._scrub("; ".join(parts), creds),
                "raw": self._public(j, creds)}

    def logs(self, job: dict, creds: dict, tail: int = 200) -> str:
        """The trainer's log (last `tail` lines) when Fireworks hands out a signed log URL for this account
        (trainerLogsSignedUrl; only some accounts have trainer log reading), else a summary of the job."""
        j = self._job(job, creds)
        url = j.get("trainerLogsSignedUrl")
        note = "(Fireworks doesn't hand out trainer logs for this account; this is the job's state)\n"
        if url:
            try:
                r = self._signed("GET", url, creds)
                lines = r.text.splitlines()
                head = f"(the last {tail} of {len(lines)} lines)\n" if tail and len(lines) > tail else ""
                return self._scrub(head + "\n".join(lines[-tail:] if tail else lines), creds)
            except FireworksError as e:
                note = f"(couldn't read the trainer log: {e}; this is the job's state)\n"
        s = self._status_of(j, creds)
        prog = j.get("jobProgress") or {}
        extra = [f"{k}: {prog[k]}" for k in ("epoch", "percent", "inputTokens") if prog.get(k) is not None]
        text = note + s["message"] + ("\n" + "\n".join(extra) if extra else "")
        return self._scrub(text, creds)

    # ------------------------------------------------------------------------------------------------ fetch

    def _hosted(self, model_name: str, base: str, creds) -> dict:
        """How to use the variant where it is: at Fireworks' OpenAI-compatible endpoint, by model name."""
        _key, account = self._creds(creds)
        url = self.inference_url
        return {
            "model": model_name, "base_model": base, "inference_url": url, "api_key_env": "FIREWORKS_API_KEY",
            "deploy": [
                "A LoRA has to be loaded on a deployment before it answers. Fireworks' SDK (resources/lora.py) "
                "says LoRA models need a dedicated deployment of the base, which bills per GPU-hour while it's up: "
                "create one for " + base + " in the Fireworks console (or with firectl), then load the LoRA: "
                f"POST {self.base_url}" + self._path("deployed_models", account=account) +
                ' {"model": "' + model_name + '", "deployment": "accounts/' + account + '/deployments/<id>"}.',
                "Delete the deployment when you're done so it stops billing.",
            ],
            "eval": {"url": url, "model": base, "adapter_url": url, "adapter_model": model_name,
                     "api_key_env": "FIREWORKS_API_KEY", "adapter_api_key_env": "FIREWORKS_API_KEY"},
            "eval_note": ("POST /lora/eval with these fields scores the variant against the base at Fireworks; or "
                          "point url/model at your own base server (e.g. the Spark) and keep the adapter side here."),
        }

    def fetch(self, job: dict, creds: dict, dest: Path) -> dict:
        """Bring the trained LoRA home when Fireworks allows it (models/{id}:getDownloadEndpoint), into
        dest/adapter/. adapter_dir is set only when the files check out: adapter_config.json is a JSON object and
        adapter_model.safetensors is a complete safetensors file (or adapter_model.bin starts like a torch.save
        file). When Fireworks doesn't hand the files out, or they don't check out, adapter_dir is None and the note
        says why and that the variant stays hosted at Fireworks, and how to call it (the 'hosted' entry: model
        name, endpoint, deployment steps, 'lora eval' fields)."""
        dest = Path(dest)
        _key, account = self._creds(creds)
        remote = job.get("remote") or {}
        j = self._job(job, creds)
        fw = str(j.get("state") or "")
        now = map_state(fw, job.get("state"))
        if now != "succeeded":
            return {"adapter_dir": None, "merged_dir": None, "files": [], "target_modules": [],
                    "note": f"Nothing to fetch{' yet' if now in ('queued', 'running') else ''}: the Fireworks "
                            f"job is {now} ({fw or 'no state'})."}
        model_name = str(j.get("outputModel") or "")
        if model_name and "/" not in model_name:
            model_name = f"accounts/{account}/models/{model_name}"
        model_name = model_name or f"accounts/{account}/models/{remote.get('output_model_id')}"
        model_id = _tail(model_name)
        r = self._api("GET", self._path("model", account=account, model=model_id), creds)
        model = r.json() if r.content else {}
        peft = model.get("peftDetails") or {}
        targets = [str(t) for t in (peft.get("targetModules") or [])]
        base = str(peft.get("baseModel") or remote.get("base_model") or j.get("baseModel") or "")
        hosted = self._hosted(model_name, base, creds)
        dest.mkdir(parents=True, exist_ok=True)
        _write_atomic(dest / "fireworks_model.json",
                      (json.dumps(self._public(model, creds), indent=1, sort_keys=True) + "\n").encode())
        files = [str(dest / "fireworks_model.json")]
        stays = ("This variant stays hosted at Fireworks; use it through their API (model "
                 f"accounts/<your account id>/models/{model_id} at {self.inference_url}, once it's loaded on a "
                 "deployment; the full name, deployment steps and 'lora eval' fields are under 'hosted'), or train "
                 "elsewhere (Hugging Face Jobs, a rented GPU box) to keep the weights.")
        r = self._api("GET", self._path("model_download", account=account, model=model_id), creds,
                      allow=(400, 403, 404, 405, 501))
        urls = {}
        if r.status_code < 400:
            try:
                urls = (r.json() or {}).get("filenameToSignedUrls") or {}
            except ValueError:
                urls = {}
        if not urls:
            why = (f"Fireworks refused the download ({r.status_code}: {self._error_text(r)})" if r.status_code >= 400
                   else "Fireworks handed out no files for this model")
            return {"adapter_dir": None, "merged_dir": None, "files": files, "target_modules": targets,
                    "hosted": hosted, "label": LABEL, "note": self._scrub(f"{why}. {stays}", creds)}
        out_root = dest / "adapter"
        got = []
        for fname in sorted(urls):
            rel = _safe_relpath(fname)
            if rel is None:
                raise FireworksError("Fireworks offered a file with an unsafe name; nothing more was downloaded.")
            target = out_root.joinpath(*rel.parts)
            resp = self._signed("GET", urls[fname], creds)
            _write_atomic(target, resp.content)
            got.append(target)
        files += [str(p) for p in got]
        cfgs = sorted((p for p in got if p.name == "adapter_config.json"), key=lambda p: len(p.parts))
        adapter_dir, broken = None, None
        if cfgs:
            d = cfgs[0].parent
            weights = d / "adapter_model.safetensors"
            if not weights.is_file() and (d / "adapter_model.bin").is_file():
                weights = d / "adapter_model.bin"
            if weights.is_file():
                # Check the files really are what their names say before calling the folder an adapter.
                ac = None
                try:
                    ac = json.loads(cfgs[0].read_text(encoding="utf-8"))
                except (OSError, UnicodeDecodeError, ValueError):
                    pass
                if not isinstance(ac, dict):
                    broken = "adapter_config.json isn't a JSON object"
                else:
                    why = (_safetensors_problem(weights) if weights.suffix == ".safetensors" else
                           _torch_bin_problem(weights))
                    if why:
                        broken = f"{weights.name} isn't usable: {why}"
                    else:
                        adapter_dir = d
                        tm = ac.get("target_modules")
                        if isinstance(tm, list) and tm:
                            targets = [str(t) for t in tm]
                        elif isinstance(tm, str) and tm:
                            targets = [tm]
        if adapter_dir is None:
            what = (f"but {broken}, so Periscope won't treat them as an adapter" if broken else
                    "but they aren't a PEFT adapter folder (adapter_config.json + adapter_model.safetensors), so "
                    "Periscope can't convert or merge them as they are")
            return {"adapter_dir": None, "merged_dir": None, "files": files, "target_modules": targets,
                    "hosted": hosted, "label": LABEL,
                    "note": self._scrub(f"Downloaded {len(got)} file(s) into {out_root}, {what}. {stays}", creds)}
        mlp = [t for t in targets if _maybe_expert_or_mlp(t)]
        return {"adapter_dir": str(adapter_dir), "merged_dir": None, "files": files, "target_modules": targets,
                "hosted": hosted, "label": LABEL,
                "note": (f"Downloaded the LoRA ({len(got)} file(s)) into {adapter_dir}. " +
                         (f"It trains MLP/expert layers ({', '.join(mlp)}); if those include routed experts, "
                          "llama.cpp can't convert it (issue #34019) and the merge route applies." if mlp else
                          "It trains attention layers only (" + ", ".join(targets) + ")." if targets else
                          "Its adapter_config.json names no target modules."))}

    # -------------------------------------------------------------------------------------- cancel / forget

    def cancel(self, job: dict, creds: dict) -> dict:
        """Ask Fireworks to cancel the job. {"ok", "state", "message"}."""
        _key, account = self._creds(creds)
        jid = (job.get("remote") or {}).get("job_id") or job.get("job_id")
        r = self._api("POST", self._path("sft_cancel", account=account, job=jid), creds, json_body={},
                      allow=(400, 409))
        if r.status_code in (400, 409):
            st = self.status(job, creds)
            return {"ok": False, "state": st["state"],
                    "message": self._scrub(f"Fireworks wouldn't cancel it ({self._error_text(r)}); the job is "
                                           f"{st['state']}.", creds)}
        st = self.status(job, creds)
        return {"ok": True, "state": st["state"], "message": "Cancel requested. " + st["message"]}

    def forget(self, job: dict, creds: dict, delete_model: bool | None = None,
               delete_job: bool | None = None) -> dict:
        """Delete what this job left at Fireworks: always the uploaded dataset and every copy Fireworks lists as
        made from it; the trained model and the job record only when asked (delete_model / delete_job, default
        from the provider's forget_model / forget_job settings). {"deleted", "kept", "note"}.

        Copies are found in Fireworks' dataset list by the lineage fields its Dataset type documents
        (types/dataset.py, splitted.py, transformed.py in fireworks-ai 1.2.46): splitted.sourceDatasetId and
        transformed.sourceDatasetId naming our dataset (by id or full resource name), followed through copies of
        copies; sourceJobName naming this job; the job's evaluationDataset (Periscope never sets one, so an
        auto-carved evaluation split is Fireworks' copy of your data); and names starting '<our dataset>-'.

        A job that's still queued, running or cancelling is left alone: cancel it first and wait for it to stop."""
        delete_model = self.forget_model if delete_model is None else bool(delete_model)
        delete_job = self.forget_job if delete_job is None else bool(delete_job)
        _key, account = self._creds(creds)
        remote = job.get("remote") or {}
        dataset_id = remote.get("dataset_id")
        model_id = remote.get("output_model_id")
        jid = remote.get("job_id") or job.get("job_id")
        deleted, kept, notes = [], [], []
        j = {}
        try:
            j = self._job(job, creds)
            st = self._status_of(j, creds, job.get("state"))["state"]
        except FireworksError as e:
            st = "unknown"
            if e.status == 404:
                notes.append("Fireworks no longer has the job record.")
            else:
                notes.append(f"Couldn't read the job's state ({e}).")
        if st in ("queued", "running"):
            kept.append(f"dataset {dataset_id}: the job is still {st} ({str(j.get('state') or '')}); cancel it first "
                        "('lora cloud cancel JOB'), wait until it has stopped, then forget")
            return {"deleted": deleted, "kept": [self._scrub(k, creds) for k in kept],
                    "note": self._scrub(" ".join(notes + ["Nothing was deleted because the job is still using the "
                                                          "data."]), creds)}

        def delete(which, label, **kw):
            try:
                r = self._api("DELETE", self._path(which, account=account, **kw), creds, allow=(404,))
                deleted.append(label + (" (already gone)" if r.status_code == 404 else ""))
            except FireworksError as e:
                kept.append(f"{label}: {e}")

        if dataset_id:
            delete("dataset", f"dataset {dataset_id}", dataset=dataset_id)
        # Copies Fireworks made from our data (an evaluation split, a format conversion, ...).
        prefix = f"accounts/{account}/datasets/"
        job_name = f"accounts/{account}/supervisedFineTuningJobs/{jid}"
        listed: dict[str, dict] = {}
        try:
            token, pages, scanned_all = None, 0, True
            while True:
                q = {"pageSize": 200, **({"pageToken": token} if token else {})}
                r = self._api("GET", self._path("datasets", account=account), creds, params=q)
                body = r.json() or {}
                for d in body.get("datasets") or []:
                    did = _tail(d.get("name") or "") if isinstance(d, dict) else ""
                    if did and did != dataset_id:
                        listed[did] = d
                pages += 1
                token = body.get("nextPageToken")
                if not token:
                    break
                if pages >= self.max_pages:
                    scanned_all = False
                    break
            if not scanned_all:
                notes.append(f"Looked through the first {pages} pages of datasets for copies made from this job's "
                             "data; check the Fireworks console for any beyond that.")
        except (FireworksError, ValueError) as e:
            notes.append(f"Couldn't list datasets to look for copies made from this job's data ({e}).")

        def source_of(d):
            for field, how in (("splitted", "split from"), ("transformed", "converted from")):
                src = d.get(field).get("sourceDatasetId") if isinstance(d.get(field), dict) else None
                if isinstance(src, str) and src:
                    return (src[len(prefix):] if src.startswith(prefix) else src), how
            return None, None

        found: dict[str, str] = {}               # dataset id -> why it's ours
        if dataset_id:
            for did in listed:
                if did.startswith(dataset_id + "-"):
                    found[did] = "named after it"
        for did, d in listed.items():
            if d.get("sourceJobName") == job_name:
                found.setdefault(did, "made by this job")
        evald = j.get("evaluationDataset") if isinstance(j, dict) else None
        if isinstance(evald, str) and evald.startswith(prefix) and _tail(evald) != dataset_id:
            found.setdefault(_tail(evald), "the evaluation split Fireworks made for this job")
        changed = True
        while changed:                            # copies of copies
            changed = False
            for did, d in listed.items():
                if did in found:
                    continue
                src, how = source_of(d)
                if src and (src == dataset_id or src in found):
                    found[did] = f"{how} {'your upload' if src == dataset_id else src}"
                    changed = True
        for did in sorted(found):
            delete("dataset", f"dataset {did} (a copy of this job's data: {found[did]})", dataset=did)
        if model_id:
            if delete_model:
                delete("model", f"model {model_id}", model=model_id)
            else:
                kept.append(f"model {model_id}: the trained LoRA (learned from your data). Forget with "
                            "delete_model to remove it too")
        if jid:
            if delete_job:
                delete("sft_job", f"job {jid}", job=jid)
            else:
                kept.append(f"job {jid}: Fireworks' record of the run (settings, progress, the dataset's name; no "
                            "training text)")
        notes.append("Fireworks may also keep backups or logs under its own retention policy, which this API "
                     "can't reach.")
        return {"deleted": [self._scrub(x, creds) for x in deleted], "kept": [self._scrub(k, creds) for k in kept],
                "note": self._scrub(" ".join(notes), creds)}


Provider = FireworksProvider
PROVIDER = FireworksProvider     # the registry also finds the class by this name (cloud_providers/__init__.py)

try:  # the provider registry (cloud_providers/__init__.py); a copy without it still finds PROVIDER above
    from . import register as _register
except ImportError:  # pragma: no cover - older layout
    _register = None
if callable(_register):
    _register(FireworksProvider)
