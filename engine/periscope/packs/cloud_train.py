"""Train a LoRA recipe on rented GPUs or a hosted fine-tuning service, then bring the adapter home. An alternative to
training on this computer (packs/variant.py, method "local-lora"), for when that takes too long.

    from periscope.packs import cloud_train as ct

    ct.providers()                         # [{name, title, key_env, docs, configured, available, reason}, ...]
    ct.save_credentials("together", {"TOGETHER_API_KEY": "..."})     # ~/.periscope/credentials.json, mode 0600
    est = ct.estimate("~/KnowledgePacks/godot/lora/godot-qwen4", gpu="h200")   # Qwen4's counts from MODEL_FACTS
    plan = ct.plan_job(recipe_dir, "hf-jobs", {"flavor": "h100"})
    print(plan["consent"]["text"])         # "This uploads 3 files (2.1 MB of training examples, including text from
                                           #  2 books you own) to Hugging Face (private dataset repo ...). They stay
                                           #  there until you run forget."
    consent = ct.consent_for(plan, uploads_ok=True, private_data_ok=True)   # bound to what the plan showed
    job = ct.submit_job(recipe_dir, "hf-jobs", {"flavor": "h100"}, consent)  # same options, or it's refused
    ct.job_status(job)                     # {"state": "running", "progress": 0.4, "message": ...}
    got = ct.fetch_job(job)                # adapter into <recipe>/cloud/results/hf-jobs-<job id>/
    for step in got["next_steps"]:         # exact commands to get it onto the Spark and test it
        print(step["what"], step["command"])
    ct.forget_job(job)                     # delete the uploaded data and artifacts where the provider allows it

A recipe folder (made by `lora recipe`, format lora-recipe/1) holds recipe.json, data/ (train.jsonl, prefs.jsonl,
heldout.json, manifest.json), train_lora.py and the rest. This module trains THAT recipe somewhere else. Everything
provider-specific lives in cloud_providers/<name>.py (Hugging Face Jobs, Together AI, Fireworks AI, any machine over
SSH); this file is the part that is the same for all of them: the registry, credentials, the cost estimate, consent,
the upload ledger, job records, and what to do with the adapter once it's home.

**The Provider protocol** (each cloud_providers/<module>.py defines one class and registers it, see
cloud_providers/__init__.py):

    name: str                 # 'hf-jobs' | 'together' | 'fireworks' | 'ssh'
    title: str                # 'Hugging Face Jobs' ...
    key_env: tuple[str, ...]  # env vars holding credentials; () for ssh
    docs: list[str]           # official doc URLs the implementation followed
    __init__(base_url=None, client=None, runner=None, **cfg)
    check(creds) -> {"ok", "problems", "account"}
    models(creds) -> [{"id", "name", "lora": {"max_rank", "targets"}, "context"}]
    plan(recipe, recipe_dir, options) -> {"supported", "why", "base_model_id", "hardware", "estimate", "uploads":
        [{"path", "bytes", "what", "to"}], "downloads", "targets", "notes", "keeps_data_until"}
    submit(recipe_dir, plan, creds, options) -> {"provider", "job_id", "remote": {...}, "created"}
    status(job, creds) -> {"state": queued|running|succeeded|failed|cancelled, "progress", "message", "raw"}
    logs(job, creds, tail=200) -> str
    fetch(job, creds, dest) -> {"adapter_dir", "merged_dir", "files", "target_modules", "note"}
    cancel(job, creds) -> dict
    forget(job, creds) -> {"deleted", "kept", "note"}

A class may also set `secret_keys` (which of its credential names are secrets, for redaction; by default any name
with TOKEN, SECRET, PASSWORD, API_KEY, ACCESS_KEY, CREDENTIAL or AUTH in it), `requires` (optional Python packages) and
`unavailable_reason()`. Providers must never upload <recipe>/cloud/ (job records and results stay local).

**Privacy, enforced here, not left to the providers:**

- Nothing is submitted without consent that names the provider: `consent["provider"]` must equal the provider and
  `consent["uploads_ok"]` must be exactly True. Once checked, the consent is handed to the provider's submit as
  options["consent"] (for the providers' own second lock); it is never written into the job record's options.
- If the recipe's data holds text from books you own, a second, separate opt-in is needed:
  `consent["private_data_ok"]` exactly True. Book text is decided by data/manifest.json (`"private": true`,
  `personal_copy_packs`, packs marked `personal_copy`, all written by train_export) and by recipe.json's
  `personal_copies` / `data.export.private`; NOT by recipe.json's top-level `"private"`, which lora_recipe writes on
  every recipe to mean "for private training". When none of them can be read, the data is treated as holding book
  text and the consent sentence says why.
- The consent plan_job makes is bound to the plan: the files (path and sha256, including files a provider generates,
  by the hash it gives), where each one goes (`to`), the job settings (options) and the provider's endpoint
  (base_url and connection settings). Submitting with a consent whose files, destination, settings or endpoint
  differ from the new plan is refused until you plan and agree again. Destinations are compared exactly, except
  that a Unix time stamp inside a name (base-36 or decimal, within 30 days of now) is ignored: Fireworks gives each
  plan's dataset a fresh time-stamped name.
- Some files never leave the machine with any provider (HOME_ONLY_FILES): data/manifest.json (pack names, book
  titles, and the export's own "nothing was uploaded anywhere" note, which would become untrue), data/heldout.json
  (the held-out tests), data/dropped.jsonl and recipe.json. Training reads none of them. A plan that would send one,
  as it is or as a converted copy, is marked unsupported here, whatever the provider says.
- The consent sentence names what stays home ("Kept on this machine, not sent: data/heldout.json,
  data/manifest.json") and carries the provider's warnings that change what you'd get (plan["consent_warnings"],
  e.g. an adapter trained on another model than the recipe's base), or the core's own when the plan's base_model_id
  is clearly another model than recipe.json's base (trained_on_other_base).
- Every submission is written to <recipe>/cloud/uploads.json first (when, provider, job, every file with its size
  and sha256, where it went, the data files kept home, the consent sentence you agreed to), then updated with the
  job id or the failure. forget_job adds what was deleted remotely and what the provider wouldn't or couldn't
  delete.
- Credentials are read from the environment first, then from <data>/credentials.json (mode 0600; <data> is
  $PERISCOPE_DATA, else ~/.periscope); surrounding whitespace is stripped and a value with a control character
  inside is refused. They are passed to the provider and nowhere else: every plan, job record, ledger entry, recipe
  history line, log text and error message is scrubbed of every secret value (also in its URL-encoded and escaped
  forms) before it is returned, written or raised, even if a provider echoes one back. Errors come back without the
  provider's original exception attached.
- Credentials are only ever sent for jobs THIS machine submitted. A job record can arrive inside someone else's pack
  (a .kpack holding lora/<x>/cloud/jobs/<y>.json), so a record file is never trusted on its own: status, logs,
  fetch, cancel and forget act only on a record listed in your private <data>/cloud-jobs.json index (mode 0600),
  sitting where it was written and unchanged since (a fingerprint of everything but its progress fields). The
  provider's endpoint settings (base_url, host, ...) live in that index, never in the record. Anything else is
  listed by list_jobs as foreign, with a warning, and refused; adopt_job(path) takes a record in after you've
  checked where it points (for a recipe folder you moved, or a lost <data> folder).

**The estimate** (estimate()) is arithmetic with every assumption listed in its result; it never invents a price.
Prices per GPU-hour come only from <data>/cloud_prices.json, which you fill in from your provider's price page, and
a single cost needs provider= (one provider's prices are never mixed with another's). Parameter counts for Qwen4
35B-A3B (~35B main + ~20.5B Per-Layer N-gram Embedding table = ~56B in total, ~3.8B active per token) and
GLM-5.3-Flash (320B / 18B) are in MODEL_FACTS, with their sources. The time counts the active parameters; the memory
counts every parameter on the GPU: all ~56B for Qwen4 (~134 GB for a 16-bit LoRA), or only the ~35B main ones
(~84 GB) with ple_offload=True, for a trainer that really keeps the PLE table off the GPU.

**Not yet run against the real services**: the providers were implemented from the services' documentation and SDK
sources and tested against local stubs (see each provider module). This core is provider-independent and fully
tested here with a fake provider (engine/tests/cloud_train_test.py).
"""
from __future__ import annotations

import datetime as _dt
import functools
import hashlib
import json
import logging
import math
import os
import re
import shlex
import tempfile
from contextlib import contextmanager
from pathlib import Path

from . import cloud_providers as _registry
from .cloud_providers import ProviderUnavailable, UnknownProvider

logger = logging.getLogger(__name__)

#: The registry (provider name -> class); the same dict as cloud_providers.REGISTRY. Provider modules add
#: themselves with register(cls) (also spelled register_provider), see cloud_providers/__init__.py.
PROVIDERS = _registry.REGISTRY
register = register_provider = _registry.register

FORMAT_JOB = "cloud-job/1"
FORMAT_LEDGER = "cloud-uploads/1"
FORMAT_INDEX = "cloud-jobs-index/1"
FORMAT_ESTIMATE = "cloud-estimate/1"

CREDENTIALS_FILE = "credentials.json"
PRICES_FILE = "cloud_prices.json"
GPUS_FILE = "cloud_gpus.json"
INDEX_FILE = "cloud-jobs.json"        # <data>/cloud-jobs.json: every job this machine submitted, for lookups by id
LOCAL_ONLY_DIRS = ("cloud",)          # folders of a recipe that never leave the machine (records, results)

STATES = ("queued", "running", "succeeded", "failed", "cancelled")
FORGET_HINT = "python -m periscope.packs lora cloud forget JOB"

#: Files of a recipe that never leave the machine, whatever the provider: none of them is training input, and each
#: says things about you that the training doesn't need. plan_job refuses a plan that would upload one (or a copy
#: made from one), so a provider can't start sending them unnoticed.
HOME_ONLY_FILES = {
    "data/manifest.json": "the export's manifest: your pack names, book titles and its own note that nothing was "
                          "uploaded anywhere; training never reads it",
    "data/heldout.json": "the held-out tests: 'lora eval' uses them here, so the score stays fair",
    "data/dropped.jsonl": "the rows the export left out of training",
    "recipe.json": "Periscope's own settings (pack names, folders on this machine, the export's notes); providers "
                   "read it here",
}

#: The two models Periscope ships recipes for, as their makers publish them. The providers keep their own copies
#: (cloud_providers can't import this module at load time: it imports them); engine/tests/cloud_train_test.py
#: ModelFactsTest checks that every copy agrees with this table.
#: params_total counts every parameter in the checkpoint; params_active the ones each token's forward pass multiplies
#: by (the time estimate uses these); params_ple the Per-Layer N-gram Embedding (PLE) table, a lookup table each
#: token reads 16 rows of (frozen during LoRA, but Periscope's train_lora.py loads it onto the GPU with the rest);
#: params_main everything but that table. The memory estimate counts params_total, or params_main with ple_offload.
MODEL_FACTS = {
    "qwen4": {
        "title": "Qwen4 35B-A3B", "hf_id": "Qwen/Qwen4-35B-A3B",
        "params_main": 35e9, "params_ple": 20.5e9, "params_total": 56e9, "params_active": 3.8e9,
        "source": "Hugging Face's Qwen4 post (https://raw.githubusercontent.com/huggingface/blog/main/qwen4.md): "
                  "~35B main parameters with ~3.8B active per token, plus ~20.5B Per-Layer N-gram Embedding (PLE) "
                  "parameters, ~56B in total; its vLLM and SGLang recipes serve the BF16 checkpoint on one H200 "
                  "141GB. It links huggingface.co/Qwen/Qwen4-35B-A3B (Baseten lists the same id); Apache-2.0, "
                  "released 2026-12-04 with day-0 Transformers support; GGUFs at ggml-org/Qwen4-35B-A3B-GGUF",
    },
    "glm": {
        "title": "GLM-5.3-Flash", "hf_id": "zai-org/GLM-5.3-Flash",
        "params_main": 320e9, "params_ple": 0, "params_total": 320e9, "params_active": 18e9,
        "source": "Z.ai's docs (https://docs.z.ai/guides/vlm/glm-5.3-flash.md) and the model page "
                  "(https://huggingface.co/zai-org/GLM-5.3-Flash): 320B total / 18B active parameters; vLLM's "
                  "recipe (https://recipes.vllm.ai/zai-org/GLM-5.3-Flash) says ~321B / 18B and that the default "
                  "checkpoint is FP8",
    },
}

# Serving defaults used in next_steps' commands (edit here if your setup differs).
LLAMA_SERVER_PORT = 8080
LLAMA_SERVER_MERGED_PORT = 8081
GLM_PORT = 8888                       # gnubyte/glm-5.3-flash-1210-dgx-spark serves http://0.0.0.0:8888/v1
GLM_SERVED_NAME = "GLM-5.3-Flash"     # ... with this model name (scripts/config.sh SERVED_NAME)
# The Spark repo's variant switch, as on its branch claude/private-variant @ befa38b, scripts/variant.sh: `use DIR
# [NAME]` writes MODEL_DIR and SERVED_NAME=GLM-5.3-Flash-NAME into scripts/local.sh (cmd_use: NAME defaults to the
# folder's basename and has every byte outside A-Za-z0-9._- turned into '-'; a NAME that already starts with
# GLM-5.3-Flash is kept as is), and only takes effect after `./start.sh restart` (its own "Next:" line).
GLM_VARIANT_USE = "./scripts/variant.sh use {exl3} {name}"
GLM_RESTART = "./start.sh restart"
EXL3_BITS, EXL3_HEAD_BITS = 2.5, 6
LLAMA_CPP_EXPERT_ISSUE = "https://github.com/ggml-org/llama.cpp/issues/34019"

_SECRET_NAME = re.compile(r"TOKEN|SECRET|PASSW|API_?KEY|ACCESS_?KEY|PRIVATE_?KEY|CREDENTIAL|AUTH", re.I)
_SAFE_ID = re.compile(r"[^A-Za-z0-9._-]+")


class CloudError(RuntimeError):
    """Something about a cloud job went wrong; the message is in plain words and never holds a credential."""


class ConsentError(CloudError):
    """Submission refused: the consent is missing, names another provider, lacks the second opt-in for book text, or
    no longer matches the plan (files, destination, settings, endpoint). Nothing was uploaded."""


class ForeignJobError(CloudError):
    """A job record this machine didn't submit (not in <data>/cloud-jobs.json, moved, or changed since): no
    credentials are sent for it. adopt_job(path) takes it in once you've checked where it points."""


def _fresh_errors(fn):
    """Re-raise a CloudError from `fn` as a fresh copy raised outside any except block, so what the caller gets
    carries neither the provider's original exception (__context__) nor the inner frames whose local variables hold
    the credentials: its traceback starts at this wrapper, whose locals are only the caller's own arguments."""
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        err = None
        try:
            return fn(*args, **kwargs)
        except CloudError as e:
            err = type(e)(str(e))
        raise err
    return wrapper


# ============================================================================================ small helpers


def data_dir() -> Path:
    """Periscope's data folder: $PERISCOPE_DATA, else ~/.periscope (the same rule as jobs.data_dir)."""
    return Path(os.environ.get("PERISCOPE_DATA") or Path.home() / ".periscope").expanduser()


def now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def safe_id(job_id: str) -> str:
    """A job id made safe for a file name (Fireworks ids hold slashes: accounts/x/supervisedFineTuningJobs/y)."""
    s = _SAFE_ID.sub("_", str(job_id)).strip("._") or "job"
    return s[:120]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@contextmanager
def _locked(path: Path):
    """An exclusive lock on a lock file where the platform has fcntl (nothing elsewhere). recipe.json uses the same
    lock file name (.recipe.lock) as adapter_eval, so their history appends don't race."""
    try:
        import fcntl
    except ImportError:  # pragma: no cover - Windows
        yield
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def _atomic_write(path: Path, text: str, mode: int = 0o644) -> None:
    """Write a file whole or not at all (a temporary file beside it, then a rename), with `mode` from the start."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        if hasattr(os, "fchmod"):                       # (Windows had none before Python 3.13; a user's own folder is private there)
            os.fchmod(fd, mode)
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
        os.chmod(path, mode)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _read_json(path: Path, default=None):
    try:
        return json.loads(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return default
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        raise CloudError(f"{path} can't be read as JSON: {type(e).__name__}") from None


def _dump(obj) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=False, default=str) + "\n"


def human_bytes(n: int | float | None) -> str:
    """2_100_000 -> '2.1 MB' (decimal units, as storage is sold)."""
    if n is None:
        return "an unknown size"
    n = float(n)
    if n < 1000:
        return f"{int(n)} bytes" if n != 1 else "1 byte"
    for unit, size in (("KB", 1e3), ("MB", 1e6), ("GB", 1e9), ("TB", 1e12)):
        if n < size * 1000 or unit == "TB":
            v = n / size
            return f"{v:.1f} {unit}" if v < 10 else f"{v:.0f} {unit}"
    return f"{n:.0f} bytes"  # pragma: no cover


def _plural(n: int, word: str) -> str:
    return f"{n} {word}" + ("" if n == 1 else "s")


# ============================================================================================ registry


def providers() -> list[dict]:
    """Every provider this copy knows: [{name, title, key_env, docs, configured, available, reason, sources}].
    `configured` is True when every credential the provider needs is set (environment or credentials file);
    `sources` says where each one comes from ("env", "file" or None), never its value. A provider whose module
    can't load (a missing optional package) is listed with available False and the reason."""
    out = []
    for p in _registry.discover():
        cls = p["cls"] or _registry.REGISTRY.get(p["name"])
        keys = tuple(getattr(cls, "key_env", None) or _registry.KNOWN_KEY_ENV.get(p["name"], ()))
        src = credential_sources(p["name"], keys)
        out.append({"name": p["name"],
                    "title": getattr(cls, "title", None) or _registry.KNOWN_TITLES.get(p["name"], p["name"]),
                    "key_env": list(keys), "docs": list(getattr(cls, "docs", None) or []),
                    "configured": all(src.get(k) for k in keys), "available": p["available"],
                    "reason": p["reason"], "sources": src})
    return out


def get_provider(name: str, **cfg):
    """An instance of provider `name` (cfg: base_url, client, runner and provider-specific settings). Raises
    UnknownProvider or ProviderUnavailable (with `.reason`)."""
    return _registry.load(name)(**cfg)


def _provider_class(name: str):
    cls = _registry.REGISTRY.get(name)
    if cls is None:
        try:
            cls = _registry.load(name)
        except (ProviderUnavailable, UnknownProvider):
            cls = None
    return cls


def _title(name: str, instance=None) -> str:
    cls = instance if instance is not None else _provider_class(name)
    return getattr(cls, "title", None) or _registry.KNOWN_TITLES.get(name, name)


# ============================================================================================ credentials


def credentials_path() -> Path:
    """<data>/credentials.json ($PERISCOPE_DATA respected)."""
    return data_dir() / CREDENTIALS_FILE


def _read_credentials_file() -> dict:
    p = credentials_path()
    if not p.is_file():
        return {}
    try:
        mode = p.stat().st_mode & 0o777
        if mode & 0o077 and os.name != "nt":            # (Windows says 666 of every file)
            os.chmod(p, 0o600)
            logger.warning("%s was readable by other users (mode %o); it is now 0600", p, mode)
    except OSError:
        pass
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
        # Never echo the file's content: it holds secrets.
        raise CloudError(f"{p} can't be read ({type(e).__name__}); fix or delete it and log in again") from None
    return data if isinstance(data, dict) else {}


def key_env(name: str) -> tuple[str, ...]:
    """The credential names provider `name` reads (from its class; the known defaults when it can't load)."""
    cls = _provider_class(name)
    return tuple(getattr(cls, "key_env", None) or _registry.KNOWN_KEY_ENV.get(name, ()))


_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f\u2028\u2029]")


def _clean_value(key: str, value, where: str) -> str | None:
    """A credential value with surrounding whitespace stripped (a pasted key often ends in a newline), None when
    nothing is left. A control character INSIDE the value (a line break or tab pasted in the middle) is refused with
    the name and where it came from, never the value."""
    if value is None:
        return None
    v = str(value).strip()
    if not v:
        return None
    if _CONTROL.search(v):
        raise CloudError(f"{key} ({where}) has a control character inside it (a line break or tab pasted in the "
                         f"middle?): set it again")
    return v


def credentials(name: str) -> dict:
    """Provider `name`'s credentials: for each name it needs (and any extra setting saved for it), the environment
    variable when set, else the value in <data>/credentials.json, with surrounding whitespace stripped. Values are
    only ever handed to the provider. A value with a control character inside raises CloudError (naming it, never
    showing it)."""
    keys = list(key_env(name))
    stored = _read_credentials_file().get(name)
    stored = stored if isinstance(stored, dict) else {}
    out: dict = {}
    for k in keys + [k for k in stored if k not in keys]:
        v = _clean_value(k, os.environ.get(k), "from the environment")
        if v is None:
            v = _clean_value(k, stored.get(k), f"in {credentials_path()}")
        if v is not None:
            out[k] = v
    return out


def credential_sources(name: str, keys=None) -> dict:
    """Where each credential of `name` would come from: {"HF_TOKEN": "env" | "file" | None}. No values."""
    keys = list(keys if keys is not None else key_env(name))
    try:
        stored = _read_credentials_file().get(name)
    except CloudError:
        stored = None
    stored = stored if isinstance(stored, dict) else {}
    return {k: ("env" if str(os.environ.get(k) or "").strip() else
                "file" if str(stored.get(k) or "").strip() else None) for k in keys}


def save_credentials(name: str, values: dict) -> dict:
    """Save credentials for provider `name` into <data>/credentials.json (created 0600, folder 0700). Surrounding
    whitespace is stripped (a pasted key's trailing newline); a value with a control character inside is refused
    (ValueError naming it, nothing saved). A value of None, "" or only whitespace removes that name. Returns
    {"path", "provider", "saved": [names], "removed": [names]}: never values."""
    if not isinstance(values, dict):
        raise TypeError("values must be a dict of credential name -> value")
    if name not in _registry.module_names() and name not in _registry.REGISTRY:
        raise UnknownProvider(name, sorted(set(_registry.module_names()) | set(_registry.REGISTRY)))
    clean = {}
    for k, v in values.items():
        if not isinstance(k, str) or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k):
            raise ValueError(f"credential names are environment-variable style (like HF_TOKEN), not {k!r}")
        try:
            clean[k] = _clean_value(k, v, "the value given")
        except CloudError as e:
            raise ValueError(f"{e}; nothing was saved") from None
    values = clean
    p = credentials_path()
    if not p.parent.exists():
        p.parent.mkdir(parents=True, mode=0o700)       # a folder made here is private; an existing one is left as is
    saved, removed = [], []
    with _locked(p.parent / ".credentials.lock"):
        data = _read_credentials_file()
        sect = dict(data.get(name) or {}) if isinstance(data.get(name), dict) else {}
        for k, v in values.items():
            if not isinstance(k, str) or not re.match(r"^[A-Za-z_][A-Za-z0-9_]*$", k):
                raise ValueError(f"credential names are environment-variable style (like HF_TOKEN), not {k!r}")
            if v in (None, ""):
                if k in sect:
                    del sect[k]
                    removed.append(k)
            else:
                sect[k] = str(v)
                saved.append(k)
        if sect:
            data[name] = sect
        else:
            data.pop(name, None)
        _atomic_write(p, _dump(data), mode=0o600)
    return {"path": str(p), "provider": name, "saved": sorted(saved), "removed": sorted(removed)}


def _secret_names(name: str, creds: dict, instance=None) -> list[str]:
    declared = getattr(instance, "secret_keys", None) or getattr(_provider_class(name), "secret_keys", None)
    if declared:
        return [k for k in creds if k in set(declared)]
    return [k for k in creds if _SECRET_NAME.search(k) and not re.search(r"_(PATH|FILE)$", k)]


class Redactor:
    """Replaces every secret credential value with '***' in text and in nested JSON-like objects.

    Each secret is matched as given and with surrounding whitespace stripped, and in the forms it takes inside other
    text: URL-encoded (quote, quote_plus), Python-escaped (as repr() and bytes repr() show it: an HTTP library
    refusing a header quotes b'Bearer <key>\\n'), and JSON-escaped."""

    def __init__(self, secrets=()):
        from urllib.parse import quote, quote_plus
        vals = set()
        for raw in secrets:
            if raw is None:
                continue
            raw = str(raw)
            for v in {raw, raw.strip()}:
                if len(v.strip()) < 4:
                    continue
                vals.update({v, quote(v, safe=""), quote_plus(v),          # as it appears inside a URL
                             repr(v)[1:-1], json.dumps(v)[1:-1],         # escaped in a message or JSON
                             repr(v.encode("utf-8", "backslashreplace"))[2:-1]})   # in a bytes repr
        self.values = sorted((v for v in vals if len(v) >= 4), key=len, reverse=True)

    @classmethod
    def for_provider(cls, name: str, creds: dict, instance=None) -> "Redactor":
        return cls(creds[k] for k in _secret_names(name, creds, instance))

    @classmethod
    def for_name(cls, name: str, instance=None) -> "Redactor":
        """The redactor for provider `name`'s saved credentials (an empty one if they can't be read)."""
        try:
            creds = credentials(name)
        except CloudError:
            return cls()
        return cls.for_provider(name, creds, instance)

    def text(self, s) -> str:
        s = "" if s is None else str(s)
        for v in self.values:
            if v in s:
                s = s.replace(v, "***")
        return s

    def obj(self, o):
        if isinstance(o, str):
            return self.text(o)
        if isinstance(o, dict):
            return {self.text(k) if isinstance(k, str) else k: self.obj(v) for k, v in o.items()}
        if isinstance(o, (list, tuple)):
            return [self.obj(v) for v in o]
        if isinstance(o, Path):
            return self.text(str(o))
        return o


def _call(red: Redactor, title: str, what: str, fn, *args, **kwargs):
    """Call a provider method; any error comes back as a CloudError with every secret scrubbed. It is raised after
    the except block has ended, so the provider's original exception (whose message could hold a secret) isn't
    attached as __context__."""
    msg = None
    try:
        return fn(*args, **kwargs)
    except Exception as e:  # noqa: BLE001 — every provider error is re-raised scrubbed
        msg = red.text(f"{type(e).__name__}: {e}")
    args = kwargs = fn = None                 # noqa: F841 — keep the credentials out of this frame's locals
    raise CloudError(f"{title}: {what} failed: {msg}")


# ============================================================================================ recipes


def _recipe_dir(recipe_dir) -> Path:
    p = Path(recipe_dir).expanduser()
    if p.is_file() and p.name == "recipe.json":
        p = p.parent
    return p.resolve()


def read_recipe(recipe_dir) -> dict:
    """recipe.json of a recipe folder (CloudError if missing or unreadable)."""
    d = _recipe_dir(recipe_dir)
    path = d / "recipe.json"
    if not path.is_file():
        raise CloudError(f"{d} has no recipe.json: make the recipe first (python -m periscope.packs lora recipe ...)")
    data = _read_json(path)
    if not isinstance(data, dict):
        raise CloudError(f"{path} isn't a JSON object")
    return data


def append_history(recipe_dir, entry: dict) -> None:
    """Append `entry` to recipe.json's "history" list, under the same lock adapter_eval uses."""
    d = _recipe_dir(recipe_dir)
    with _locked(d / ".recipe.lock"):
        data = read_recipe(d)
        hist = data.get("history")
        if hist is not None and not isinstance(hist, list):
            raise CloudError(f"{d / 'recipe.json'} has a \"history\" that isn't a list; fix it first")
        data.setdefault("history", []).append(entry)
        _atomic_write(d / "recipe.json", _dump(data))


def _dig(d, *paths):
    """The first non-empty value among dotted paths ('base.hf') in nested dicts."""
    for path in paths:
        cur = d
        for part in path.split("."):
            cur = cur.get(part) if isinstance(cur, dict) else None
            if cur is None:
                break
        if cur not in (None, "", [], {}):
            return cur
    return None


def recipe_arch(recipe: dict) -> str | None:
    """'qwen4', 'glm' or None, from whatever recipe.json says about the model (arch, model, family, base ids)."""
    for v in (_dig(recipe, "arch"), _dig(recipe, "model.arch", "model.family"), _dig(recipe, "family"),
              recipe.get("model") if isinstance(recipe.get("model"), str) else None,
              _dig(recipe, "model.id", "model.name", "base_hf", "base.hf", "base.id", "base_model", "base_gguf",
                   "base.gguf")):
        s = str(v or "").lower().replace("_", "").replace("-", "").replace(".", "")
        if not s:
            continue
        if "glm" in s:
            return "glm"
        # Only Qwen4 itself, as lora_recipe and every provider read it: 'Qwen3.5' (qwen35 once the dots are gone) is
        # another model, not Qwen4.
        if "qwen4" in s:
            return "qwen4"
    return None


def recipe_model_facts(recipe: dict) -> dict | None:
    """MODEL_FACTS for the recipe's model, or None: the family recipe_arch reads, unless recipe.json names a Hugging
    Face base id that clearly isn't that model (a 'glm' recipe on zai-org/GLM-4.6, say), whose size Periscope
    doesn't know."""
    facts = MODEL_FACTS.get(recipe_arch(recipe) or "")
    if facts is None:
        return None
    base = _dig(recipe, "base_hf", "base.hf", "base_model_id", "base_model", "model.base_hf")
    if isinstance(base, str) and not Path(base).expanduser().exists() \
            and trained_on_other_base(facts["hf_id"], base):
        return None
    return facts


def _recipe_epochs(recipe: dict) -> tuple[float | None, str]:
    for sect in ("hyperparameters", "hparams", "training", "train", "sft", ""):
        src = recipe.get(sect) if sect else recipe
        if not isinstance(src, dict):
            continue
        for key in ("epochs", "num_train_epochs", "num_epochs", "n_epochs"):
            v = src.get(key)
            if isinstance(v, (int, float)) and not isinstance(v, bool) and v > 0:
                return float(v), f"recipe.json {sect + '.' if sect else ''}{key}"
    return None, ""


def _manifest_state(recipe_dir: Path) -> tuple[dict, str]:
    """(data/manifest.json as a dict, "ok" | "missing" | "unreadable")."""
    try:
        m = _read_json(recipe_dir / "data" / "manifest.json", default=None)
    except CloudError:
        return {}, "unreadable"
    if m is None:
        return {}, "missing"
    return (m, "ok") if isinstance(m, dict) else ({}, "unreadable")


def _manifest(recipe_dir: Path) -> dict:
    return _manifest_state(recipe_dir)[0]


def _book_titles(manifest: dict) -> list[str]:
    titles: list[str] = []
    for e in manifest.get("packs") or []:
        if isinstance(e, dict) and e.get("personal_copy"):
            for t in e.get("books") or []:
                if t and t not in titles:
                    titles.append(str(t))
    return titles


def recipe_privacy(recipe: dict, recipe_dir) -> dict:
    """Does this recipe's training data hold text from books you own? {"private", "books", "why", "from"}.

    Decided by what train_export and lora_recipe write about the data, any one of which is enough to say yes:
    data/manifest.json's "private": true, its "personal_copy_packs", a manifest pack marked "personal_copy";
    recipe.json's "personal_copies" (a non-empty list), a recipe pack with "personal_copies": true,
    "data.export.private": true (lora_recipe's copy of the manifest's verdict) or "data.private": true.
    recipe.json's top-level "private" is NOT read: lora_recipe writes "private": true on every recipe, meaning
    "for your private training", not "holds book text".

    When nothing says yes, an explicit "private": false in the manifest (or in data.export) means no. When neither
    the manifest nor data.export says either way (missing, unreadable, or silent), the answer is yes, to be safe,
    and "why" says so in words fit for the consent sentence."""
    d = _recipe_dir(recipe_dir)
    manifest, state = _manifest_state(d)
    export = _dig(recipe, "data.export")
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
        said.append("recipe.json lists personal copies")
    if any(isinstance(p, dict) and p.get("personal_copies") is True for p in recipe.get("packs") or []):
        said.append("a pack in recipe.json holds personal copies")
    if export.get("private") is True or export.get("personal_copy_packs"):
        said.append("recipe.json's data.export says the data is private")
    if _dig(recipe, "data.private") is True:
        said.append('recipe.json says data.private')
    books = _book_titles(manifest)
    if said:
        return {"private": True, "books": books, "why": None, "from": said}
    if isinstance(manifest.get("private"), bool) or isinstance(export.get("private"), bool):
        return {"private": False, "books": [], "why": None,
                "from": ['data/manifest.json says "private": false' if isinstance(manifest.get("private"), bool)
                         else "recipe.json's data.export says the data isn't private"]}
    where = {"missing": "data/manifest.json is missing", "unreadable": "data/manifest.json can't be read",
             "ok": "data/manifest.json doesn't say"}[state]
    return {"private": True, "books": [], "from": [where],
            "why": f"{where}, so Periscope can't tell whether the data holds text from books you own and treats it "
                   f"as if it does"}


# ============================================================================================ estimate


#: Per-GPU figures (edit here, or override/add GPUs in <data>/cloud_gpus.json as
#: {"H100-80GB": {"effective_tflops": 320, "memory_gb": 80}}). peak = NVIDIA's dense BF16 tensor figure.
GPU_SPECS = {   # names are matched exactly or through GPU_ALIASES below, never by prefix
    "B200-180GB": {"memory_gb": 180, "peak_bf16_tflops": 2250,
                   "source": "NVIDIA HGX B200: 2.25 PFLOPS dense BF16 per GPU (4.5 with sparsity); DGX B200 lists "
                             "1,440 GB for 8 GPUs, 180 GB each"},
    "GH200-96GB": {"memory_gb": 96, "peak_bf16_tflops": 989,
                   "source": "NVIDIA GH200 datasheet: the H100's compute (989 TFLOPS dense BF16), 96 GB HBM3 (the "
                             "144 GB HBM3e version: add it in cloud_gpus.json)"},
    "H200-141GB": {"memory_gb": 141, "peak_bf16_tflops": 989,
                   "source": "NVIDIA H200 SXM datasheet: the H100's compute (989 TFLOPS dense BF16), 141 GB HBM3e"},
    "H100-80GB": {"memory_gb": 80, "peak_bf16_tflops": 989,
                  "source": "NVIDIA H100 SXM datasheet: 989 TFLOPS dense BF16 (1,979 with sparsity), 80 GB HBM3"},
    "A100-80GB": {"memory_gb": 80, "peak_bf16_tflops": 312,
                  "source": "NVIDIA A100 datasheet: 312 TFLOPS dense BF16, 80 GB HBM2e"},
    "A100-40GB": {"memory_gb": 40, "peak_bf16_tflops": 312,
                  "source": "NVIDIA A100 datasheet: 312 TFLOPS dense BF16, 40 GB HBM2"},
    "L40S-48GB": {"memory_gb": 48, "peak_bf16_tflops": 362,
                  "source": "NVIDIA L40S datasheet: 362 TFLOPS dense BF16 (733 with sparsity), 48 GB GDDR6"},
    "L40-48GB": {"memory_gb": 48, "peak_bf16_tflops": 181,
                 "source": "NVIDIA L40 datasheet: 181 TFLOPS dense BF16 (362 with sparsity), 48 GB GDDR6"},
    "L4-24GB": {"memory_gb": 24, "peak_bf16_tflops": 121,
                "source": "NVIDIA L4 datasheet: 242 TFLOPS BF16 with sparsity, so ~121 dense, 24 GB GDDR6"},
    "A10G-24GB": {"memory_gb": 24, "peak_bf16_tflops": 125,
                  "source": "NVIDIA A10 datasheet: 125 TFLOPS dense BF16, 24 GB; AWS's A10G runs at lower clocks, "
                            "so this is optimistic for it"},
    "T4-16GB": {"memory_gb": 16, "peak_bf16_tflops": 65,
                "source": "NVIDIA T4 datasheet: 65 TFLOPS FP16 tensor (the T4 has no BF16), 16 GB GDDR6"},
    "RTX-PRO-6000-96GB": {"memory_gb": 96, "peak_bf16_tflops": 500,
                          "source": "NVIDIA RTX PRO 6000 Blackwell, ROUGH: NVIDIA quotes about 4,000 AI TOPS (FP4 with "
                                    "sparsity); 1/8 of that is taken as dense BF16, the same rule as the GB10 row "
                                    "below. 96 GB GDDR7. Not re-fetched or measured here: put your own figure in "
                                    "cloud_gpus.json"},
    "GB10-128GB": {"memory_gb": 128, "peak_bf16_tflops": 125,
                   "source": "DGX Spark (GB10), ROUGH: NVIDIA quotes 1 PFLOP FP4 with sparsity; ~1/8 of that is "
                             "taken as dense BF16. 128 GB is unified memory shared with the CPU. Measure and put "
                             "your own figure in cloud_gpus.json"},
}
UTILIZATION = 0.30
UTILIZATION_NOTE = ("effective = 30% of peak: a middle figure for LoRA fine-tuning with gradient checkpointing in "
                    "TRL/Unsloth; MoE routing and small expert matrices usually land lower, a well-tuned dense run "
                    "higher. Put your measured numbers in cloud_gpus.json")
BYTES_PER_WEIGHT = {"bf16": 2.0, "fp16": 2.0, "fp8": 1.0, "4bit": 0.5}
MEMORY_OVERHEAD = 1.2
CHARS_PER_TOKEN = 3.5
FLOPS_PER_PARAM_TOKEN = 6


def gpu_specs() -> dict:
    """GPU_SPECS with each GPU's effective TFLOPs filled in, merged with <data>/cloud_gpus.json when present."""
    out = {}
    for k, v in GPU_SPECS.items():
        out[k] = {**v, "effective_tflops": round(v["peak_bf16_tflops"] * UTILIZATION, 1),
                  "effective_from": UTILIZATION_NOTE}
    user = _read_json(data_dir() / GPUS_FILE, default={}) or {}
    if isinstance(user, dict):
        for k, v in user.items():
            if not isinstance(v, dict):
                continue
            key = _gpu_key(k, out, fuzzy=False) or k
            base = dict(out.get(key) or {})
            base.update({kk: vv for kk, vv in v.items() if vv is not None})
            if "effective_tflops" not in v and "peak_bf16_tflops" in v:
                base["effective_tflops"] = round(float(v["peak_bf16_tflops"]) * UTILIZATION, 1)
            if "effective_tflops" in v:
                base["effective_from"] = f"your {GPUS_FILE}"
            base.setdefault("source", f"your {GPUS_FILE}")
            if base.get("memory_gb") and base.get("effective_tflops"):
                out[key] = base
    return out


#: Other names a GPU goes by -> its GPU_SPECS key. Matching is exact (ignoring case, punctuation and a leading
#: "NVIDIA"): a name that is neither a key nor listed here is unknown, never guessed by prefix ('L40' is not an L4).
GPU_ALIASES = {
    "b200": "B200-180GB", "gh200": "GH200-96GB", "h200": "H200-141GB", "h100": "H100-80GB",
    "a100": "A100-80GB",          # the 80 GB card, as Hugging Face's "A100" flavors are; say A100-40GB for the other
    "l40s": "L40S-48GB", "l40": "L40-48GB", "l4": "L4-24GB", "a10g": "A10G-24GB", "t4": "T4-16GB",
    "gb10": "GB10-128GB", "dgx-spark": "GB10-128GB", "spark": "GB10-128GB",
    "rtx-pro-6000": "RTX-PRO-6000-96GB",   # also Hugging Face's flavor name; 'NVIDIA RTX PRO 6000' matches too
    "rtx-pro-6000-blackwell": "RTX-PRO-6000-96GB",
    "rtx-pro-6000-blackwell-server-edition": "RTX-PRO-6000-96GB",          # nvidia-smi names
    "rtx-pro-6000-blackwell-workstation-edition": "RTX-PRO-6000-96GB",
    # Hugging Face Jobs flavor names for one GPU (huggingface_hub's hardware table); their 'x2', 'x4', 'x8' forms
    # ('a10g-largex4', 'h200x8', 'l40sx1') are read as that many of the GPU, see _gpu_match.
    "t4-small": "T4-16GB", "t4-medium": "T4-16GB", "a10g-small": "A10G-24GB", "a10g-large": "A10G-24GB",
    "a100-large": "A100-80GB",
}
_GPU_COUNTS = (1, 2, 4, 8, 16)


def _norm_gpu(name) -> str:
    s = re.sub(r"[^a-z0-9]", "", str(name or "").lower())
    return s[6:] if s.startswith("nvidia") and len(s) > 6 else s


def _gpu_match(name, table: dict | None = None, aliases: bool = True) -> tuple[str | None, int | None]:
    """(GPU_SPECS key, GPU count or None) for a GPU or machine name, matched exactly:

    - a key ('H100-80GB', 'h100 80gb') or an alias from GPU_ALIASES ('h100', 'NVIDIA H100', 'a10g-large') -> (key,
      None);
    - a name ending in x1/x2/x4/x8/x16 whose stem matches ('h100x8', 'a10g-largex4', 'l40sx1', Hugging Face's way of
      naming a machine with that many GPUs) -> (key, N);
    - anything else -> (None, None). aliases=False: keys only, no count suffix."""
    table = table if table is not None else GPU_SPECS
    alias_table = {_norm_gpu(a): k for a, k in GPU_ALIASES.items()} if aliases else {}

    def lookup(s: str) -> str | None:
        for k in table:
            if _norm_gpu(k) == s:
                return k
        k = alias_table.get(s)
        return k if k in table else None

    s = _norm_gpu(name)
    key = lookup(s)
    if key or not aliases:
        return key, None
    m = re.fullmatch(r"(.+?)x(\d+)", s)
    if m and int(m.group(2)) in _GPU_COUNTS:
        key = lookup(m.group(1))
        if key:
            return key, int(m.group(2))
    return None, None


def _gpu_key(name: str, table: dict | None = None, fuzzy: bool = True) -> str | None:
    """The GPU_SPECS key of ONE GPU's name: an exact key or (fuzzy=True) an alias from GPU_ALIASES. A machine name
    with a GPU count ('h100x8') or an unknown name gives None; nothing is matched by prefix."""
    key, n = _gpu_match(name, table, aliases=fuzzy)
    return key if n is None else None


def _gpu_names_known(specs: dict) -> str:
    return ", ".join(specs) + "; also " + ", ".join(sorted(a for a, k in GPU_ALIASES.items() if k in specs))


def _row_messages(row: dict) -> list[dict]:
    if isinstance(row.get("messages"), list):
        return [m for m in row["messages"] if isinstance(m, dict)]
    if isinstance(row.get("conversations"), list):
        return [{"role": m.get("from"), "content": m.get("value")} for m in row["conversations"] if isinstance(m, dict)]
    msgs = []
    if row.get("system"):
        msgs.append({"role": "system", "content": row["system"]})
    for pair in row.get("history") or []:
        if isinstance(pair, (list, tuple)) and len(pair) == 2:
            msgs += [{"role": "user", "content": pair[0]}, {"role": "assistant", "content": pair[1]}]
    prompt = "\n".join(str(row.get(k)) for k in ("instruction", "input", "prompt") if row.get(k))
    if prompt:
        msgs.append({"role": "user", "content": prompt})
    for k in ("output", "completion", "response", "text"):
        if row.get(k):
            msgs.append({"role": "assistant", "content": row[k]})
    return msgs


def _content_text(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):          # OpenAI content parts
        return "".join(str(p.get("text") or "") if isinstance(p, dict) else str(p) for p in content)
    return "" if content is None else str(content)


def count_training_tokens(recipe_dir, tokenizer=None) -> dict:
    """Tokens in <recipe>/data/train.jsonl: {"tokens", "rows", "chars", "method"}. `tokenizer` may be a function
    (text -> token count), or a path (tokenizer.json, a Hugging Face tokenizer folder or a GGUF, read with
    train_export's counter); without one, characters / 3.5 (message text only)."""
    path = _recipe_dir(recipe_dir) / "data" / "train.jsonl"
    if not path.is_file():
        raise CloudError(f"{path} doesn't exist: export the training data first (lora recipe writes it)")
    count_msgs = None
    method = f"characters / {CHARS_PER_TOKEN} (no tokenizer given; message text only, chat-template tokens not counted)"
    if tokenizer is not None and callable(tokenizer):
        count_msgs = lambda msgs: sum(int(tokenizer(_content_text(m.get("content")))) for m in msgs)  # noqa: E731
        method = "the tokenizer function given (message text only)"
    elif tokenizer is not None:
        from .train_export import _token_counter
        fn, how = _token_counter(tokenizer)
        count_msgs = lambda msgs: fn([{"role": m.get("role"), "content": _content_text(m.get("content"))}  # noqa: E731
                                      for m in msgs])
        method = how
    rows = chars = tokens = bad = 0
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                bad += 1
                continue
            if not isinstance(row, dict):
                bad += 1
                continue
            msgs = _row_messages(row)
            rows += 1
            chars += sum(len(_content_text(m.get("content"))) for m in msgs)
            if count_msgs is not None:
                tokens += int(count_msgs(msgs))
    if count_msgs is None:
        tokens = int(round(chars / CHARS_PER_TOKEN))
    out = {"tokens": tokens, "rows": rows, "chars": chars, "method": method, "file": str(path)}
    if bad:
        out["unreadable_rows"] = bad
    return out


def prices_path() -> Path:
    return data_dir() / PRICES_FILE


def read_prices() -> dict:
    """<data>/cloud_prices.json: {"<provider>": {"<GPU>": USD per GPU-hour, "per_million_tokens": USD}}. Empty
    when there is no file: Periscope never guesses a price."""
    p = _read_json(prices_path(), default={}) or {}
    return p if isinstance(p, dict) else {}


def _on_off(value, name: str) -> bool:
    """An on/off setting given as a bool, 0/1, or text from a command line or a form ("true", "no"); anything else
    raises ValueError, so a typo is never read as yes."""
    if value is None or value == "":
        return False
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    word = str(value).strip().lower()
    if word in ("1", "true", "yes", "on"):
        return True
    if word in ("0", "false", "no", "off"):
        return False
    raise ValueError(f"{name} must be true or false, not {value!r}")


def estimate(recipe_dir, model_params_total=None, model_params_active=None, gpu: str = "H100-80GB",
             epochs=None, *, tokenizer=None, weights: str = "bf16", gpus: int | None = None,
             provider: str | None = None, ple_offload=False, model_params_main=None,
             model_params_ple=None) -> dict:
    """How much compute training this recipe takes, worked out in the open. Returns a dict whose "assumptions"
    list states every assumption; nothing is capped or rounded away silently.

    - tokens: data/train.jsonl counted with `tokenizer` if given, else characters / 3.5;
    - epochs: `epochs`, else the recipe's hyperparameters (epochs / num_train_epochs), else 1 (said so);
    - FLOPs ~= 6 x active parameters x tokens x epochs. For a LoRA on a frozen base the weight-gradient
      matmuls of the base are skipped (~2N per token saved), but gradient checkpointing recomputes the forward
      (~2N added), so the usual 6N per token stays a fair figure; LoRA's own matmuls are negligible;
    - GPU-hours = FLOPs / (effective TFLOPs x 1e12) / 3600, per GPU type (GPU_SPECS, editable);
    - memory = parameters on the GPU x bytes per weight (bf16 2, fp8 1, 4-bit 0.5) x 1.2 overhead (LoRA weights,
      their optimizer state, activations at a modest sequence length with checkpointing) -> the fewest GPUs that
      hold it, per GPU type; wall-clock assumes the work spreads evenly over them. The parameters on the GPU are
      all of them, a frozen Per-Layer N-gram Embedding (PLE) table included (Periscope's train_lora.py loads it
      with the rest): Qwen4 35B-A3B's ~56B, ~134 GB in bf16. ple_offload=True counts only the main parameters
      (Qwen4's ~35B, ~84 GB), for a trainer that really keeps the PLE table off the GPU; it is listed in notes,
      and changes nothing for a model without a PLE table. memory_options gives both figures;
    - cost: only from <data>/cloud_prices.json (yours to fill in); otherwise cost is None with a note. A price
      named like a machine ('h100x8': 40, as Hugging Face bills a flavor) is divided by its GPU count, and the
      division is listed; a price name that matches no GPU is listed in notes, not used. A single cost comes only
      from ONE provider's prices: with `provider` given, the cheapest of that provider's prices; without it, prices
      of different providers are never mixed (an SSH box's price isn't a Hugging Face Jobs cost), so cost_usd is
      None, costs_by_provider holds each provider's cheapest cost and cost_note lists them.
    - gpu: a GPU_SPECS key, an alias from GPU_ALIASES ('h100', 'a10g-large'), or a machine name with a count
      ('h200x8' = 8 x H200-141GB, unless gpus says otherwise, which raises). Names are matched exactly, never by
      prefix; an unknown one raises ValueError, and an alias match is listed in the assumptions.

    model_params_total / model_params_active default to recipe.json's params_total / params_active (also read
    under "model"), then to MODEL_FACTS for a Qwen4 or GLM-5.3-Flash recipe (recipe_model_facts: ~56B in total /
    ~3.8B active for Qwen4, 320B / 18B for GLM, with their sources in the assumptions). For a dense model, give the
    same number twice. model_params_main / model_params_ple (the PLE table's size; recipe.json params_main /
    params_ple) default to MODEL_FACTS' when the counts are a known model's published ones, else to no PLE table."""
    d = _recipe_dir(recipe_dir)
    recipe = read_recipe(d)
    ple_offload = _on_off(ple_offload, "ple_offload")
    total = model_params_total if model_params_total is not None else _dig(
        recipe, "params_total", "model.params_total", "model_params_total")
    active = model_params_active if model_params_active is not None else _dig(
        recipe, "params_active", "model.params_active", "model_params_active")
    main = model_params_main if model_params_main is not None else _dig(
        recipe, "params_main", "model.params_main", "model_params_main")
    ple = model_params_ple if model_params_ple is not None else _dig(
        recipe, "params_ple", "model.params_ple", "model_params_ple")
    facts = recipe_model_facts(recipe)
    counts_from = None
    if total is None:
        if facts is None:
            raise ValueError("give model_params_total (and model_params_active for an MoE model): recipe.json names "
                             "no parameter count and isn't for a model with a recipe (Qwen4 35B-A3B, GLM-5.3-Flash). "
                             "Every other model is trained on this computer (variant build, method local-lora)")
        total, counts_from = facts["params_total"], facts
        active = active if active is not None else facts["params_active"]
    total = float(total)
    active = float(active) if active is not None else total
    if total <= 0 or active <= 0 or active > total:
        raise ValueError(f"parameter counts don't add up: total {total:g}, active {active:g}")
    # The model these counts are: the one they came from, else one whose published counts they are exactly (a
    # provider passing MODEL_FACTS' figures), so its split into main parameters and PLE table is known too.
    known = counts_from or next((f for f in ([facts] if facts else []) + list(MODEL_FACTS.values())
                                 if f["params_total"] == total and f["params_active"] == active), None)
    if known:
        main = main if main is not None else known.get("params_main")
        ple = ple if ple is not None else known.get("params_ple")
    ple = float(ple) if ple is not None else (total - float(main) if main is not None else 0.0)
    main = float(main) if main is not None else total - ple
    if ple < 0 or ple >= total or main <= 0 or main > total:
        raise ValueError(f"parameter counts don't add up: total {total:g}, main {main:g}, PLE table {ple:g}")
    params_note = None
    if counts_from:
        split = (f" ({main / 1e9:g}B main + {ple / 1e9:g}B in its Per-Layer N-gram Embedding (PLE) table)"
                 if ple else "")
        params_note = (f"parameters: {counts_from['title']} has {total / 1e9:g}B in total{split} and "
                       f"{active / 1e9:g}B active per token ({counts_from['source']}); recipe.json names no counts")
    wkey = str(weights).lower().replace("-", "").replace("_", "")
    wkey = {"4": "4bit", "int4": "4bit", "nf4": "4bit", "q4": "4bit", "bfloat16": "bf16", "float16": "fp16",
            "16": "bf16", "8": "fp8", "fp8e4m3": "fp8"}.get(wkey, wkey)
    if wkey not in BYTES_PER_WEIGHT:
        raise ValueError(f"weights must be one of {', '.join(BYTES_PER_WEIGHT)}, not {weights!r}")

    toks = count_training_tokens(d, tokenizer)
    assumptions = [params_note] if params_note else []
    if epochs is not None:
        ep, ep_from = float(epochs), "given"
        if ep <= 0:
            raise ValueError(f"epochs must be more than 0, not {epochs!r}")
    else:
        ep, ep_from = _recipe_epochs(recipe)
        if ep is None:
            ep, ep_from = 1.0, "assumed (recipe.json names no epochs)"
    assumptions.append(f"tokens: {toks['tokens']:,} in {toks['rows']:,} rows of data/train.jsonl, counted with "
                       f"{toks['method']}")
    if (d / "data" / "prefs.jsonl").is_file():
        assumptions.append("data/prefs.jsonl (preference pairs) isn't counted: this estimates the SFT pass only")
    assumptions.append(f"epochs: {ep:g} ({ep_from})")
    steps = _dig(recipe, "hyperparameters.max_steps", "training.max_steps")
    if steps:
        assumptions.append(f"recipe.json also sets max_steps={steps}; the trainer stops at whichever comes first, "
                           f"and this estimate counts epochs")
    train_tokens = toks["tokens"] * ep
    flops = FLOPS_PER_PARAM_TOKEN * active * train_tokens
    assumptions.append(f"FLOPs = {FLOPS_PER_PARAM_TOKEN} x active parameters ({active:.3g}) x tokens "
                       f"({toks['tokens']:,}) x epochs ({ep:g}) = {flops:.3g}. Frozen-base LoRA: the base's weight "
                       f"gradients are skipped but gradient checkpointing recomputes the forward pass, so ~6 FLOPs "
                       f"per active parameter per token stays a fair figure")
    bpw = BYTES_PER_WEIGHT[wkey]
    offload = ple_offload and ple > 0
    on_gpu = main if offload else total
    mem_gb = on_gpu * bpw * MEMORY_OVERHEAD / 1e9
    weights_gb = total * bpw / 1e9
    if offload:
        counted = f"main parameters ({main:.3g}; the PLE table stays off the GPU: ple_offload)"
    elif ple:
        counted = f"total parameters ({total:.3g}, the PLE table included)"
    else:
        counted = f"total parameters ({total:.3g})"
    memory_basis = f"{counted} x {bpw:g} bytes per weight ({wkey}) x {MEMORY_OVERHEAD} overhead = {mem_gb:,.1f} GB"
    assumptions.append(f"memory = {memory_basis} (LoRA weights, optimizer state and activations at a modest "
                       f"sequence length with checkpointing; long contexts need more)")
    notes = []
    memory_options = None
    if ple:
        mem_on, mem_off = total * bpw * MEMORY_OVERHEAD / 1e9, main * bpw * MEMORY_OVERHEAD / 1e9
        memory_options = {"ple_on_gpu": mem_on, "ple_offload": mem_off}
        if offload:
            notes.append(f"ple_offload: the memory leaves out the {ple / 1e9:g}B-parameter PLE table, so the trainer "
                         f"must really keep it off the GPU (in CPU memory or on disk). Periscope's train_lora.py "
                         f"doesn't: it loads the table onto the GPU with the rest of the model (frozen), and then "
                         f"needs ~{mem_on:,.0f} GB")
        else:
            assumptions.append(f"the {ple / 1e9:g}B-parameter Per-Layer N-gram Embedding (PLE) table counts: LoRA "
                               f"leaves it frozen, but Periscope's train_lora.py loads it onto the GPU with the rest "
                               f"of the model. A trainer that keeps it off the GPU needs ~{mem_off:,.0f} GB "
                               f"(ple_offload=True)")
    elif ple_offload:
        notes.append("ple_offload changes nothing here: the model has no Per-Layer N-gram Embedding (PLE) table that "
                     "Periscope knows of (Qwen4 35B-A3B has one; for another model give model_params_ple)")
    specs = gpu_specs()
    assumptions.append(UTILIZATION_NOTE.replace("effective = ", "GPU speed: effective = ") +
                       " (cloud_gpus.json overrides)")
    assumptions.append("wall-clock = GPU-hours / GPUs: the work is assumed to spread evenly; multi-GPU and "
                       "multi-node runs lose some of that to communication")
    assumptions.append(f"not included: downloading the base weights (~{weights_gb:,.0f} GB at {wkey}), loading "
                       f"them, saving and uploading the adapter, or any minimum billing period")
    if wkey == "4bit" and active < total:
        notes.append("Unsloth doesn't support 4-bit QLoRA for MoE models; plan for bf16 (16-bit LoRA)")

    key, count_in_name = _gpu_match(gpu, specs)
    if key is None:
        raise ValueError(f"unknown GPU {gpu!r}; known: {_gpu_names_known(specs)} (add others in "
                         f"{data_dir() / GPUS_FILE}; names are matched exactly, never by prefix)")
    if count_in_name is not None:
        if gpus is not None and int(gpus) != count_in_name:
            raise ValueError(f"{gpu!r} names {count_in_name} GPUs but gpus={gpus} was given: say one or the other")
        gpus = count_in_name
    if _norm_gpu(gpu) != _norm_gpu(key):
        assumptions.append(f"GPU: matched {gpu!r} as {key}" + (f" x {count_in_name}" if count_in_name else "")
                           + f" ({specs[key]['memory_gb']:g} GB, {specs[key]['effective_tflops']:g} effective "
                             f"TFLOPS each)")

    prices = read_prices()
    sections = {provider: prices.get(provider) or {}} if provider else {
        k: v for k, v in prices.items() if isinstance(v, dict)}
    # Every GPU price in cloud_prices.json, matched to one GPU exactly. A machine price ('h100x8': 40, the way
    # Hugging Face bills a flavor) is divided by its GPU count; a name that matches no GPU is reported, not dropped.
    price_by_gpu: dict[str, list[dict]] = {}
    for prov, table in sections.items():
        if not isinstance(table, dict):
            continue
        for name, usd in table.items():
            if name == "per_million_tokens":
                continue
            if isinstance(usd, bool) or not isinstance(usd, (int, float)) or usd < 0:
                notes.append(f"{PRICES_FILE}: {prov} {name!r} = {usd!r} isn't a price in USD per hour: not used")
                continue
            pkey, n = _gpu_match(name, specs)
            if pkey is None:
                notes.append(f"{PRICES_FILE}: {prov} {name!r} isn't a GPU Periscope knows (add it to {GPUS_FILE}, "
                             f"or use one of: {', '.join(specs)}): not used")
                continue
            per_gpu = float(usd) / (n or 1)
            row = {"provider": prov, "price_name": name, "usd_per_gpu_hour": per_gpu}
            if n:
                row.update(usd_per_machine_hour=float(usd), gpus_in_price=n)
                if n > 1:
                    assumptions.append(f"price: {prov} {name!r} = {float(usd):g} USD per hour for {n} GPUs, taken "
                                       f"as {per_gpu:g} USD per {pkey} GPU-hour")
                else:
                    assumptions.append(f"price: {prov} {name!r} read as one {pkey}")
            elif _norm_gpu(name) != _norm_gpu(pkey):
                assumptions.append(f"price: {prov} {name!r} read as {pkey}")
            price_by_gpu.setdefault(pkey, []).append(row)

    def price_rows(gkey: str, gpu_hours: float) -> list[dict]:
        return [{**r, "cost_usd": round(gpu_hours * r["usd_per_gpu_hour"], 6)} for r in price_by_gpu.get(gkey, [])]

    by_gpu = {}
    for gkey, spec in specs.items():
        eff = float(spec["effective_tflops"])
        hours = flops / (eff * 1e12) / 3600.0
        n = max(1, math.ceil(mem_gb / float(spec["memory_gb"])))
        by_gpu[gkey] = {"memory_gb": spec["memory_gb"], "effective_tflops": eff, "min_gpus": n,
                        "machines_of_8": math.ceil(n / 8), "gpu_hours": hours, "wall_hours": hours / n,
                        "prices": price_rows(gkey, hours)}
    chosen = by_gpu[key]
    n_used = chosen["min_gpus"]
    if gpus is not None:
        if int(gpus) < chosen["min_gpus"]:
            notes.append(f"{int(gpus)} x {key} can't hold {mem_gb:,.0f} GB; at least {chosen['min_gpus']} are needed")
        else:
            n_used = int(gpus)
    if n_used > 8:
        notes.append(f"{n_used} x {key} is more than one 8-GPU machine: a multi-node run")

    token_rows = []
    for prov, table in sections.items():
        if isinstance(table, dict) and isinstance(table.get("per_million_tokens"), (int, float)):
            token_rows.append({"provider": prov, "usd_per_million_tokens": float(table["per_million_tokens"]),
                               "cost_usd": round(train_tokens / 1e6 * float(table["per_million_tokens"]), 6)})
    gpu_rows = chosen["prices"]

    def how(r: dict) -> str:
        if "usd_per_gpu_hour" in r:
            return (f"{r['usd_per_gpu_hour']:g} USD per {key} GPU-hour"
                    + (f" ({r['usd_per_machine_hour']:g} USD per hour for {r['gpus_in_price']} GPUs as "
                       f"{r['price_name']!r})" if r.get("gpus_in_price", 1) > 1 else "")
                    + f" x {chosen['gpu_hours']:.3g} GPU-hours")
        return f"{r['usd_per_million_tokens']:g} USD per million tokens x {train_tokens / 1e6:.3g} million"

    by_provider: dict[str, list[dict]] = {}
    for r in gpu_rows + token_rows:
        by_provider.setdefault(r["provider"], []).append(r)
    costs_by_provider = {p: min(rows, key=lambda r: r["cost_usd"])["cost_usd"] for p, rows in by_provider.items()}
    if provider and (gpu_rows or token_rows):
        # One provider's prices only (sections holds just its own): the cheapest way it offers.
        cheapest = min(gpu_rows + token_rows, key=lambda r: r["cost_usd"])
        cost = cheapest["cost_usd"]
        n_prices = len(gpu_rows) + len(token_rows)
        cost_note = (f"{cheapest['provider']}: {how(cheapest)}, from your {prices_path()}"
                     + (f" (the cheapest of its {n_prices} prices there; all are under prices)" if n_prices > 1
                        else ""))
    elif gpu_rows or token_rows:
        # No provider named: an estimate for one provider must never quietly carry another's price (an SSH box's
        # hourly rate in a Hugging Face Jobs plan), so there is no single cost, only each provider's.
        cost = None
        listing = "; ".join(
            f"{p}: {costs_by_provider[p]:.4g} USD ({how(min(rows, key=lambda r: r['cost_usd']))})"
            for p, rows in sorted(by_provider.items()))
        cost_note = (f"no provider named, so no single cost: prices from different providers aren't mixed. From "
                     f"your {prices_path()}: {listing}. Pass provider= for that provider's cost; every price is "
                     f"under prices")
    else:
        cost = None
        cost_note = (f"add your provider's price to {prices_path()} to see a cost, e.g. "
                     f'{{"{provider or "hf-jobs"}": {{"{key}": 4.5}}}} (USD per GPU-hour) or '
                     f'{{"together": {{"per_million_tokens": 3.0}}}}')
    return {
        "format": FORMAT_ESTIMATE, "recipe_dir": str(d),
        "tokens": toks["tokens"], "rows": toks["rows"], "chars": toks["chars"], "token_method": toks["method"],
        "epochs": ep, "epochs_from": ep_from, "training_tokens": train_tokens,
        "params_total": total, "params_active": active, "params_main": main, "params_ple": ple,
        "ple_offload": offload, "weights": wkey,
        "flops": flops, "flops_formula": f"{FLOPS_PER_PARAM_TOKEN} x active_params x tokens x epochs",
        "memory_gb": mem_gb, "memory_params": on_gpu, "memory_basis": memory_basis, "memory_options": memory_options,
        "weights_gb": weights_gb,
        "gpu": key, "gpu_spec": specs[key], "gpus": n_used, "min_gpus": chosen["min_gpus"],
        "gpu_hours": chosen["gpu_hours"], "wall_hours": chosen["gpu_hours"] / n_used,
        "by_gpu": by_gpu, "prices": {"gpu_hour": gpu_rows, "per_token": token_rows},
        "cost_usd": cost, "cost_note": cost_note, "costs_by_provider": costs_by_provider,
        "provider": provider, "assumptions": assumptions, "notes": notes,
    }


# ============================================================================================ plan + consent


_SHA256 = re.compile(r"^[0-9a-f]{64}$")


def _given_sha(u: dict) -> str | None:
    v = str(u.get("sha256") or "").strip().lower()
    return v if _SHA256.match(v) else None


def _upload_files(recipe_dir: Path, uploads: list[dict]) -> list[dict]:
    """The plan's uploads as one entry per file, each with its size and sha256 (directories expanded, never the
    recipe's cloud/ folder). Paths are relative to the recipe folder when inside it.

    A file on disk is hashed here. A file the provider makes at submit time (marked "generated", or a path that
    isn't on disk, such as hf_jobs' periscope_job.json) keeps the sha256 and size the provider gives for the bytes it
    will send, so the consent and the ledger bind and record it too; only when the provider gives no hash is the
    entry's sha256 None, with a note saying so."""
    out = []

    def generated(rel, u, marks):
        sha = _given_sha(u)
        e = {"path": rel, "bytes": u.get("bytes"), "sha256": sha, "what": u.get("what"), "to": u.get("to"),
             "generated": True, **marks}
        if sha is None:
            e["note"] = "made at submit time; the provider gave no sha256 for it"
        return e

    for u in uploads or []:
        raw = u.get("path")
        marks = {k: u[k] for k in ("from", "data") if u.get(k) not in (None, "", False)}
        if raw in (None, ""):
            out.append(generated(None, u, marks))
            continue
        p = Path(raw).expanduser()
        if not p.is_absolute():
            p = recipe_dir / p
        if u.get("generated"):
            out.append(generated(_rel(recipe_dir, p), u, marks))      # the provider's bytes, not a stale local copy
            continue
        files = [p]
        if p.is_dir():
            files = sorted(f for f in p.rglob("*") if f.is_file()
                           and not _local_only(recipe_dir, f) and not any(part.startswith(".") for part in
                                                                         f.relative_to(p).parts))
        for f in files:
            rel = _rel(recipe_dir, f)
            if f.is_file():
                out.append({"path": rel, "bytes": f.stat().st_size, "sha256": sha256_file(f),
                            "what": u.get("what"), "to": u.get("to"), **marks})
            else:
                out.append(generated(rel, u, marks))
    return out


def _rel(root: Path, p: Path) -> str:
    try:
        return str(p.resolve().relative_to(root))
    except ValueError:
        return str(p)


def _local_only(recipe_dir: Path, f: Path) -> bool:
    try:
        parts = f.resolve().relative_to(recipe_dir).parts
    except ValueError:
        return False
    return bool(parts) and parts[0] in LOCAL_ONLY_DIRS


def _is_data(entry: dict) -> bool:
    """An upload of training data: a file under data/, or one a provider marks as made from it ("from":
    "data/train.jsonl", or "data": true), such as a copy converted to the provider's format."""
    return (str(entry.get("path") or "").replace("\\", "/").startswith("data/")
            or str(entry.get("from") or "").replace("\\", "/").startswith("data/") or entry.get("data") is True)


def _cannot(title: str, why: str) -> str:
    why = (why or "no reason given").strip().rstrip(".")
    if re.match(r"(?i)^(can't|cannot|can not)\b", why):
        return f"{why}."
    return f"{title} can't train this recipe: {why}."


def _dest_summary(tos: list[str]) -> str:
    """Where the files go, short enough to read: one or two destinations as they are; more that share a folder (the
    SSH provider names every file's path on the box) as that folder; otherwise the first few and how many more. The
    consent still binds every destination exactly (see _check_consent)."""
    if len(tos) <= 2:
        return "; ".join(tos)
    common = os.path.commonprefix(tos)
    folder = common[:common.rfind("/") + 1]
    named = folder.rstrip("/").rsplit("//", 1)[-1].strip("/:~")      # more than a scheme, a slash or a host's ':'
    if named and "/" in folder.rstrip("/") and all(len(t) > len(folder) for t in tos):
        return f"{len(tos)} files into {folder}"
    return _few(tos)


def consent_text(title: str, files: list[dict], private: bool, books: list[str], keeps: str | None,
                 supported: bool = True, why: str = "", *, private_why: str | None = None,
                 warnings: list[str] | None = None, kept: list[str] | None = None) -> str:
    """The plain-English sentence shown before anything leaves the machine. `private_why`: set when the data is
    only treated as holding book text because nothing says otherwise (the sentence then says "may" and why).
    `warnings`: what you must know before saying yes, said in the sentence itself (e.g. "The adapter will be trained
    on zai-org/GLM-5.3 and won't fit zai-org/GLM-5.3-Flash..."). `kept`: the recipe's data files that are NOT sent,
    named so the sentence says exactly what goes and what stays."""
    if not supported:
        return f"{_cannot(title, why)} Nothing would be uploaded."
    data = [f for f in files if _is_data(f)]
    other = [f for f in files if not _is_data(f)]

    def size(rows):
        known = [r["bytes"] for r in rows if isinstance(r.get("bytes"), (int, float))]
        return human_bytes(sum(known)) if known else "an unknown size"

    if private_why:
        books_clause = ", which may include text from books you own"
    elif books:
        books_clause = f", including text from {_plural(len(books), 'book')} you own"
    else:
        books_clause = ", including text from books you own"
    parts = []
    if data:
        parts.append(f"{size(data)} of training examples" + (books_clause if private else ""))
    if other:
        whats = []
        for f in other:
            w = str(f.get("what") or "other files")
            if w not in whats:
                whats.append(w)
        parts.append(f"{size(other)} of {', '.join(whats)}")
    tos = []
    for f in files:
        t = f.get("to")
        if t and t not in tos:
            tos.append(str(t))
    dest = f"{title} ({_dest_summary(tos)})" if tos else title
    # Private data the provider staged outside data/ (unmarked): the books are still named, after the list.
    tail = books_clause + "," if private and not data else ""
    text = f"This uploads {_plural(len(files), 'file')} ({'; '.join(parts) or 'nothing'}){tail} to {dest}."
    keeps = (keeps or "").strip().rstrip(".")
    stay = "It stays" if len(files) == 1 else "They stay"
    if not keeps:
        text += f" {stay} there until you run forget."
    elif re.match(r"^(until|for|after|while)\b", keeps, re.I):
        text += f" {stay} there {keeps}."
    else:
        text += f" {keeps[0].upper()}{keeps[1:]}."
    for w in warnings or []:
        w = str(w or "").strip()
        if w:
            text += f" {w[0].upper()}{w[1:]}" + ("" if w.endswith((".", "!", "?")) else ".")
    if kept:
        text += f" Kept on this machine, not sent: {', '.join(kept)}."
    they, them = ("it", "it") if len(files) == 1 else ("they", "them")
    if private and private_why:
        text += (f" Because {they} may include text from books you own ({private_why}), sending {them} needs a "
                 f"second, separate yes (--allow-private-data).")
    elif private:
        text += (f" Because {they} include{'s' if they == 'it' else ''} text from books you own, sending {them} "
                 f"needs a second, separate yes (--allow-private-data).")
    return text


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"), default=str)


def _sha_of(obj) -> str:
    return hashlib.sha256(_canon(obj).encode("utf-8")).hexdigest()


#: Options that aren't job settings: a consent some providers also accept inside options, and credentials a caller
#: may hand to plan(). Neither is part of what the consent binds.
_UNBOUND_OPTIONS = ("consent", "creds")


def _options_fingerprint(options: dict) -> str:
    return _sha_of({k: v for k, v in (options or {}).items() if k not in _UNBOUND_OPTIONS})


def _scalar_settings(cfg) -> dict:
    """The plain (str/int/float/bool) settings of a provider config, minus anything named like a secret."""
    out = {}
    for k, v in (cfg or {}).items() if isinstance(cfg, dict) else ():
        if not isinstance(k, str) or isinstance(v, (dict, list, tuple)) or v is None:
            continue
        if not isinstance(v, (str, int, float, bool)):
            continue
        if _SECRET_NAME.search(k) and not re.search(r"(?i)_(PATH|FILE)$", k):
            continue
        out[k] = v
    return out


def _endpoint(prov) -> dict:
    """What decides where a provider instance sends things: its base_url, its endpoint paths and its plain
    settings (an SSH provider's host, user, port, identity_file...). Bound by the consent, as a hash."""
    out = {}
    base = getattr(prov, "base_url", None)
    if isinstance(base, str):
        out["base_url"] = base
    paths = getattr(prov, "paths", None)
    if isinstance(paths, dict):
        out["paths"] = {str(k): str(v) for k, v in paths.items()}
    cfg = _scalar_settings(getattr(prov, "cfg", None))
    if cfg:
        out["cfg"] = cfg
    return out


_STAMP_WINDOW_S = 30 * 86400


def _is_stamp(tok: str, now: float) -> bool:
    """A Unix time within 30 days of now, written in base 36 (6 characters, as Fireworks' unique names end) or in
    decimal (10 digits)."""
    try:
        if len(tok) == 6 and tok.isalnum() and tok == tok.lower():
            t = int(tok, 36)
        elif len(tok) == 10 and tok.isdigit():
            t = int(tok)
        else:
            return False
    except ValueError:
        return False
    return abs(t - now) <= _STAMP_WINDOW_S


def _dest_key(to) -> str:
    """A destination for comparing consent with a new plan: the text as given, with time stamps (see _is_stamp)
    replaced, since a provider that names each submission afresh gives every plan a new name."""
    now = _dt.datetime.now(_dt.timezone.utc).timestamp()
    return re.sub(r"[A-Za-z0-9]+", lambda m: "<time>" if _is_stamp(m.group(0), now) else m.group(0), str(to or ""))


def _binding(files: list[dict], options: dict, prov) -> dict:
    return {"files": sorted([str(f.get("path")), f.get("sha256")] for f in files),
            "to": sorted({str(f.get("to")) for f in files if f.get("to")}),
            "options_sha256": _options_fingerprint(options),
            "endpoint_sha256": _sha_of(_endpoint(prov))}


def _recipe_rel(p) -> str:
    s = str(p or "").replace("\\", "/")
    return s[2:] if s.startswith("./") else s


def _home_only_uploads(files: list[dict]) -> list[str]:
    """The HOME_ONLY_FILES a plan would send, as a file or as the source of a converted copy ("from")."""
    return sorted({r for f in files for r in (_recipe_rel(f.get("path")), _recipe_rel(f.get("from")))
                   if r in HOME_ONLY_FILES})


def _kept_home(recipe_dir: Path, files: list[dict]) -> list[str]:
    """The recipe's data files (data/, not hidden) that the plan doesn't send, neither as they are nor as a copy."""
    sent = {r for f in files for r in (_recipe_rel(f.get("path")), _recipe_rel(f.get("from"))) if r}
    data = recipe_dir / "data"
    if not data.is_dir():
        return []
    out = []
    for f in sorted(data.rglob("*")):
        try:
            rel = f.relative_to(recipe_dir)
        except ValueError:
            continue
        if f.is_file() and not any(part.startswith(".") for part in rel.parts) and rel.as_posix() not in sent:
            out.append(rel.as_posix())
    return out


def _consent_warnings(plan: dict, recipe: dict) -> list[str]:
    """What the consent sentence itself must say before you agree. The provider's own plan["consent_warnings"]
    first (e.g. Together training zai-org/GLM-5.3 for a GLM-5.3-Flash recipe); without one, the core's check that
    the plan trains the recipe's base: a plan whose base_model_id is clearly another model than recipe.json's base
    (trained_on_other_base: both named like service ids, the recipe's model name not part of the other's) gives an
    adapter that won't fit the recipe's base, and the sentence says so."""
    own = [str(w).strip() for w in plan.get("consent_warnings") or [] if str(w or "").strip()]
    if own:
        return own
    _, recipe_base = _base_hf(recipe)
    trained = plan.get("base_model_id")
    if recipe_base and trained and trained_on_other_base(recipe_base, str(trained)):
        return [f"The adapter will be trained on {trained} and won't fit {recipe_base}, recipe.json's base: a LoRA "
                f"adapter only fits the model it was trained on, so it is usable only where {trained} runs"]
    return []


@_fresh_errors
def plan_job(recipe_dir, provider: str, options: dict | None = None, *, instance=None,
             provider_cfg: dict | None = None) -> dict:
    """The provider's plan for training this recipe, plus a "consent" block saying exactly what would leave the
    machine: {"provider", "provider_title", "uploads": [{path, bytes, sha256, what, to}], "bytes", "private_data",
    "private_books", "private_why", "uploads_ok": False, "private_data_ok": False, "keeps_data_until", "text",
    "binding"}. Nothing is uploaded. To submit, send the consent back with uploads_ok (and private_data_ok for book
    text) set True: consent_for(plan, ...).

    "binding" is what the consent is tied to: the files with their sha256, every destination, a hash of the job
    settings (options) and a hash of the provider's endpoint settings. Providers may read your saved credentials
    while planning (to list models or flavors), so the plan, and any error, is scrubbed of them."""
    d = _recipe_dir(recipe_dir)
    recipe = read_recipe(d)
    options = dict(options or {})
    prov = instance if instance is not None else get_provider(provider, **(provider_cfg or {}))
    title = _title(provider, prov)
    red = Redactor.for_name(provider, prov)
    plan = _call(red, title, "planning", prov.plan, recipe, d, dict(options))
    if not isinstance(plan, dict):
        raise CloudError(f"{title}: plan returned {type(plan).__name__}, not a dict")
    plan = red.obj(dict(plan))
    plan.setdefault("supported", False)
    for k in ("uploads", "downloads", "targets", "notes"):
        plan.setdefault(k, [])
    files = _upload_files(d, plan.get("uploads") or [])
    home = _home_only_uploads(files)
    if home and plan.get("supported"):
        plan["supported"] = False
        plan["why"] = (f"its plan would send {', '.join(home)}, which Periscope keeps on this machine ("
                       + "; ".join(f"{h}: {HOME_ONLY_FILES[h]}" for h in home) + ")")
    privacy = recipe_privacy(recipe, d)
    # Conservative: when the recipe's data holds book text, ANY upload needs the second yes (a provider may send
    # a converted copy of the data from outside data/ without marking it).
    private = privacy["private"] and bool(files)
    books = privacy["books"] if private else []
    private_why = privacy["why"] if private else None
    warnings = _consent_warnings(plan, recipe) if plan.get("supported") else []
    kept = _kept_home(d, files) if files else []
    plan["consent"] = {
        "provider": provider, "provider_title": title, "uploads": files,
        "bytes": sum(f["bytes"] for f in files if isinstance(f.get("bytes"), (int, float))),
        "private_data": private, "private_books": books, "private_why": private_why,
        "uploads_ok": False, "private_data_ok": False,
        "keeps_data_until": plan.get("keeps_data_until") or "until you run forget",
        "forget_command": FORGET_HINT, "warnings": warnings, "kept_home": kept,
        "text": consent_text(title, files, private, books, plan.get("keeps_data_until"),
                             bool(plan.get("supported")), str(plan.get("why") or ""), private_why=private_why,
                             warnings=warnings, kept=kept),
        "binding": _binding(files, options, prov),
    }
    plan["provider"] = provider
    plan["recipe_dir"] = str(d)
    return plan


def consent_for(plan: dict, uploads_ok: bool = False, private_data_ok: bool = False) -> dict:
    """The consent to send to submit_job for a plan you've shown: the plan's consent block (bound to the exact
    files and their sha256, where they go, the job settings and the endpoint) with your answers. For the CLI:
    --i-understand-this-uploads-my-data -> uploads_ok, --allow-private-data -> private_data_ok."""
    c = dict(plan["consent"])
    c["uploads_ok"] = uploads_ok is True
    c["private_data_ok"] = private_data_ok is True
    c["given"] = now_iso()
    return c


def _few(values, n: int = 3) -> str:
    """'a; b; c' for at most n values, else the first n-1 and how many more."""
    vals = [str(v) for v in values if v]
    if not vals:
        return "no named destination"
    if len(vals) <= n:
        return "; ".join(vals)
    return "; ".join(vals[:n - 1]) + f" (and {len(vals) - n + 1} more)"


def _check_consent(provider: str, consent, plan: dict) -> None:
    """Refuse (ConsentError, nothing sent) unless `consent` says yes to THIS plan; see the module docstring."""
    title = plan["consent"]["provider_title"]
    if not isinstance(consent, dict) or not consent:
        raise ConsentError(f"Nothing was sent. Uploading to {title} needs your consent: read the plan "
                           f"('{plan['consent']['text']}') and agree (--i-understand-this-uploads-my-data).")
    if consent.get("provider") != provider:
        raise ConsentError(f"Nothing was sent. This consent names {consent.get('provider')!r}, not {provider!r}: "
                           f"consent is given to one provider at a time.")
    if consent.get("uploads_ok") is not True:
        raise ConsentError(f"Nothing was sent. The consent doesn't say yes to uploading to {title} "
                           f"(uploads_ok must be true).")
    if plan["consent"]["private_data"] and consent.get("private_data_ok") is not True:
        books = plan["consent"]["private_books"]
        which = f" ({', '.join(books)})" if books else ""
        maybe = plan["consent"].get("private_why")
        held = (f"may hold text from books you own ({maybe})" if maybe
                else f"holds text from books you own{which}")
        raise ConsentError(f"Nothing was sent. The training data {held}; sending it to {title} needs a second, "
                           f"separate yes (--allow-private-data / private_data_ok).")
    now = plan["consent"]
    agreed = consent.get("uploads")
    if isinstance(agreed, list) and agreed:
        def files(rows):
            return sorted((str(r.get("path")), r.get("sha256")) for r in rows if isinstance(r, dict))
        if files(agreed) != files(now["uploads"]):
            raise ConsentError("Nothing was sent. The files to upload changed since you agreed (different files or "
                               "contents); look at the new plan and agree again.")

        def dests(rows):
            return sorted((str(r.get("path")), r.get("sha256"), _dest_key(r.get("to")))
                          for r in rows if isinstance(r, dict))
        if dests(agreed) != dests(now["uploads"]):
            was = sorted({str(r.get("to")) for r in agreed if isinstance(r, dict) and r.get("to")})
            new = sorted({str(r.get("to")) for r in now["uploads"] if r.get("to")})
            raise ConsentError(f"Nothing was sent. The destination changed since you agreed: you agreed to "
                               f"{_few(was)}, and this plan sends to {_few(new)}. Look at the new plan and agree "
                               f"again.")
    bound = consent.get("binding")
    if isinstance(bound, dict):
        mine = now.get("binding") or {}
        if "to" in bound and sorted(map(_dest_key, bound.get("to") or [])) != sorted(map(_dest_key, mine.get("to")
                                                                                            or [])):
            raise ConsentError(f"Nothing was sent. The destination changed since you agreed: you agreed to "
                               f"{_few(bound.get('to') or [])}, and this plan sends to {_few(mine.get('to') or [])}. "
                               f"Look at the new plan and agree again.")
        if "endpoint_sha256" in bound and bound["endpoint_sha256"] != mine.get("endpoint_sha256"):
            raise ConsentError(f"Nothing was sent. {title}'s endpoint settings (base_url or connection settings) "
                               f"changed since you agreed; look at the new plan and agree again.")
        if "options_sha256" in bound and bound["options_sha256"] != mine.get("options_sha256"):
            raise ConsentError("Nothing was sent. The job settings (options) changed since you agreed; look at the "
                               "new plan and agree again.")


# ============================================================================================ ledger, records, index


def _cloud_dir(recipe_dir: Path) -> Path:
    return recipe_dir / "cloud"


def ledger_path(recipe_dir) -> Path:
    return _cloud_dir(_recipe_dir(recipe_dir)) / "uploads.json"


def read_ledger(recipe_dir) -> dict:
    """<recipe>/cloud/uploads.json: {"format", "uploads": [...]} (empty when nothing was ever sent)."""
    data = _read_json(ledger_path(recipe_dir), default=None)
    if not isinstance(data, dict):
        data = {"format": FORMAT_LEDGER, "uploads": []}
    data.setdefault("uploads", [])
    return data


def _ledger_update(recipe_dir: Path, fn) -> dict:
    with _locked(_cloud_dir(recipe_dir) / ".lock"):
        data = read_ledger(recipe_dir)
        out = fn(data)
        _atomic_write(ledger_path(recipe_dir), _dump(data))
    return out


def _record_path(recipe_dir: Path, provider: str, job_id: str) -> Path:
    return _cloud_dir(recipe_dir) / "jobs" / f"{provider}-{safe_id(job_id)}.json"


def _index_path() -> Path:
    return data_dir() / INDEX_FILE


#: Record fields that change as the job goes on; everything else is fixed at submit and fingerprinted.
_PROGRESS_FIELDS = ("state", "last_status", "fetched", "forgotten", "history", "updated")
#: Never read from a record file: endpoint settings live in the private index (a record can come from anywhere).
_UNTRUSTED_FIELDS = ("provider_cfg",)


def record_fingerprint(record: dict) -> str:
    """sha256 of everything in a job record that is fixed at submit (provider, job id, remote ids, recipe folder,
    options, plan...), i.e. all but its progress fields; the index keeps it to notice a changed record."""
    return _sha_of({k: v for k, v in record.items() if k not in _PROGRESS_FIELDS + _UNTRUSTED_FIELDS})


def _same_path(a, b) -> bool:
    try:
        return Path(str(a)).expanduser().resolve() == Path(str(b)).expanduser().resolve()
    except (OSError, RuntimeError):
        return False


def _index_add(entry: dict) -> None:
    """Add (or replace, by record path) one job in <data>/cloud-jobs.json, written 0600: it holds the provider's
    endpoint settings for the job and the record's fingerprint, and is the only thing that makes a record trusted."""
    p = _index_path()
    if not p.parent.exists():
        p.parent.mkdir(parents=True, mode=0o700)
    with _locked(p.parent / ".cloud-jobs.lock"):
        data = _read_json(p, default=None)
        if not isinstance(data, dict):
            data = {"format": FORMAT_INDEX, "jobs": []}
        jobs = [j for j in data.get("jobs") or [] if isinstance(j, dict)
                and not _same_path(j.get("record"), entry["record"])]
        jobs.append(entry)
        data["jobs"] = jobs
        _atomic_write(p, _dump(data), mode=0o600)


def _index() -> list[dict]:
    data = _read_json(_index_path(), default=None)
    return [j for j in (data or {}).get("jobs") or [] if isinstance(j, dict)] if isinstance(data, dict) else []


def _index_entry(path: Path) -> dict | None:
    for e in _index():
        if e.get("record") and _same_path(e["record"], path):
            return e
    return None


def job_trust(record: dict, path) -> dict:
    """Whether Periscope will act on this record (send your credentials for it): {"trusted", "why", "entry"}.

    Trusted means: listed in <data>/cloud-jobs.json at this very path, with the same provider and job id, and its
    fingerprint (record_fingerprint) unchanged since submit. A record that came with someone else's pack, was
    moved, or was edited is not; "why" says which, in words for the user."""
    path = Path(path)
    entry = _index_entry(path)
    if entry is None:
        return {"trusted": False, "entry": None,
                "why": f"{path} isn't a job this machine submitted (it isn't in {_index_path()}): it may have come "
                       f"inside someone else's pack or folder, so Periscope won't send your credentials for it. If "
                       f"it is yours (you moved the recipe folder or lost {data_dir()}), check where it points and "
                       f"run adopt_job on it"}
    if entry.get("provider") != record.get("provider") or str(entry.get("job_id")) != str(record.get("job_id")):
        return {"trusted": False, "entry": None,
                "why": f"{path} names {record.get('provider')} job {record.get('job_id')!r}, but this machine "
                       f"submitted {entry.get('provider')} job {entry.get('job_id')!r} there: it was replaced, so "
                       f"Periscope won't send your credentials for it"}
    if not entry.get("fingerprint") or entry["fingerprint"] != record_fingerprint(record):
        return {"trusted": False, "entry": None,
                "why": f"{path} was changed since it was submitted (its provider, job id, remote ids, recipe folder "
                       f"or settings differ from what this machine wrote), so Periscope won't send your credentials "
                       f"for it. If you changed it on purpose, check where it points and run adopt_job on it"}
    if record.get("record_path") and not _same_path(record["record_path"], path):
        return {"trusted": False, "entry": None, "why": f"{path} says it lives at {record['record_path']}"}
    return {"trusted": True, "entry": entry, "why": None}


def _save_record(record: dict, path: Path, red: Redactor | None = None) -> dict:
    record = (red or Redactor()).obj(record)
    for k in _UNTRUSTED_FIELDS:
        record.pop(k, None)
    record["updated"] = now_iso()
    with _locked(path.parent / ".lock"):
        _atomic_write(path, _dump(record))
    return record


def load_job(job) -> tuple[dict, Path]:
    """(record, path) for a job record dict, the path of its JSON file, its job id, or '<provider>-<job id>'. Loading
    is not trusting: the actions (status, logs, fetch, cancel, forget) also check job_trust."""
    if isinstance(job, dict):
        rp = job.get("record_path") or job.get("record")
        if rp and Path(str(rp)).is_file():
            return load_job(str(rp))
        if job.get("provider") and job.get("job_id") and job.get("recipe_dir"):
            p = _record_path(Path(job["recipe_dir"]), job["provider"], job["job_id"])
            if p.is_file():
                return load_job(str(p))
        if job.get("job_id"):
            return load_job(str(job["job_id"]))
        raise CloudError("that job record has no job_id")
    s = str(job)
    p = Path(s).expanduser()
    if p.suffix == ".json" and p.is_file():
        rec = _read_json(p)
        if not isinstance(rec, dict) or rec.get("format") != FORMAT_JOB:
            raise CloudError(f"{p} isn't a cloud job record")
        return rec, p
    hits = []
    for e in _index():
        rec_p = Path(str(e.get("record") or ""))
        names = {str(e.get("job_id")), f"{e.get('provider')}-{e.get('job_id')}",
                 f"{e.get('provider')}-{safe_id(e.get('job_id') or '')}", rec_p.stem}
        if s in names and rec_p.is_file() and rec_p not in hits:
            hits.append(rec_p)
    if not hits:
        raise CloudError(f"no cloud job called {s!r} on this machine (python -m periscope.packs lora cloud status "
                         f"takes a job id, '<provider>-<job id>' or the path of its record)")
    if len(hits) > 1:
        raise CloudError(f"{s!r} matches more than one job: " + ", ".join(str(h) for h in hits)
                         + "; give the record's path")
    return load_job(str(hits[0]))


def _job_context(job, instance=None, provider_cfg=None):
    """(record, path, provider, credentials, redactor, title) for acting on a job this machine submitted. Raises
    ForeignJobError, before any credential is read, for a record job_trust doesn't accept. The provider's endpoint
    settings come from the private index (plus `provider_cfg` given by the caller), never from the record."""
    record, path = load_job(job)
    name = record.get("provider")
    if not name:
        raise CloudError(f"{path} names no provider")
    trust = job_trust(record, path)
    if not trust["trusted"]:
        raise ForeignJobError(trust["why"] + ".")
    cfg = dict(trust["entry"].get("provider_cfg") or {})
    cfg.update(provider_cfg or {})
    prov = instance if instance is not None else get_provider(name, **cfg)
    creds = credentials(name)
    red = Redactor.for_provider(name, creds, prov)
    return record, path, prov, creds, red, _title(name, prov)


@_fresh_errors
def adopt_job(job, *, provider_cfg: dict | None = None) -> dict:
    """Take in a job record this machine didn't write (or no longer knows): after this, status, logs, fetch,
    cancel and forget act on it with YOUR credentials. Only do it for a record you trust: a record decides which
    remote job, repositories or host those calls touch (forget deletes what it names). Typical cases: you moved the
    recipe folder, restored it from a backup, or lost <data>/cloud-jobs.json.

    The record must sit at <recipe>/cloud/jobs/<name>.json inside a recipe folder (one with recipe.json). Its
    recipe_dir and record_path are set to where it actually is, any provider_cfg in it is dropped (endpoint
    settings are never taken from a record; pass `provider_cfg` here if the job used a non-default endpoint), and it
    is added to the index. Returns {"record", "provider", "job_id", "remote", "note"} so you can see what it names."""
    record, path = load_job(job)
    path = path.resolve()
    name, job_id = record.get("provider"), record.get("job_id")
    if not name or not job_id:
        raise CloudError(f"{path} names no provider or job id")
    if name not in _registry.module_names() and name not in _registry.REGISTRY:
        raise UnknownProvider(name, sorted(set(_registry.module_names()) | set(_registry.REGISTRY)))
    rd = path.parent.parent.parent
    if path.parent.name != "jobs" or path.parent.parent.name != "cloud" or not (rd / "recipe.json").is_file():
        raise CloudError(f"{path} isn't inside a recipe folder's cloud/jobs/ (no {rd / 'recipe.json'}): put it back "
                         f"where its recipe is first")
    record["recipe_dir"] = str(rd)
    record["record_path"] = str(path)
    record.setdefault("history", []).append({"at": now_iso(), "what": "adopted on this machine"})
    record = _save_record(record, path, Redactor.for_name(name))
    saved = json.loads(_dump(record))
    _index_add({"provider": name, "job_id": str(job_id), "record": str(path), "recipe_dir": str(rd),
                "created": record.get("created"), "provider_cfg": _scalar_settings(provider_cfg),
                "fingerprint": record_fingerprint(saved), "adopted": now_iso()})
    return {"record": str(path), "provider": name, "job_id": str(job_id), "remote": record.get("remote") or {},
            "note": f"From now on Periscope acts on {name} job {job_id} with your credentials."}


def _remote_view(record: dict) -> dict:
    """What a provider method gets as `job`: the record minus local bookkeeping."""
    return {k: v for k, v in record.items() if k not in ("history", "consent", "plan")}


# ============================================================================================ submit and follow


@_fresh_errors
def submit_job(recipe_dir, provider: str, options: dict | None = None, consent: dict | None = None, *,
               instance=None, provider_cfg: dict | None = None) -> dict:
    """Upload the recipe to `provider` and start training, after checking consent (see the module docstring).
    Writes the ledger, <recipe>/cloud/jobs/<provider>-<job id>.json and a recipe.json history line; returns the
    job record. Raises ConsentError (nothing sent) or CloudError (with every secret scrubbed)."""
    d = _recipe_dir(recipe_dir)
    options = dict(options or {})
    prov = instance if instance is not None else get_provider(provider, **(provider_cfg or {}))
    plan = plan_job(d, provider, options, instance=prov)
    title = plan["consent"]["provider_title"]
    if not plan.get("supported"):
        why = Redactor.for_name(provider, prov).text(str(plan.get("why") or ""))
        raise CloudError(f"{_cannot(title, why)} Nothing was sent.")
    _check_consent(provider, consent, plan)
    recipe = read_recipe(d)
    creds = credentials(provider)
    missing = [k for k in key_env(provider) if k not in creds]
    if missing:
        raise CloudError(f"{title} needs {', '.join(missing)}: set it in the environment or run "
                         f"python -m periscope.packs lora cloud login {provider}. Nothing was sent.")
    red = Redactor.for_provider(provider, creds, prov)
    files = plan["consent"]["uploads"]
    entry_id = hashlib.sha256(f"{provider}|{now_iso()}|{os.getpid()}|{id(plan)}".encode()).hexdigest()[:12]
    # The sentence the user agreed to is the one in their consent (consent_for copies the plan's); a bare consent
    # ({"provider", "uploads_ok"}, from CLI flags) carries none, so the plan's sentence at submit time is recorded
    # and labelled as such.
    agreed_text = consent.get("text") if isinstance(consent.get("text"), str) and consent["text"].strip() else None
    consent_rec = {"uploads_ok": True, "private_data_ok": consent.get("private_data_ok") is True,
                   "text": red.text(agreed_text) if agreed_text else plan["consent"]["text"],
                   "text_from": "your consent" if agreed_text else
                                "the plan at submit time (the consent given carried no sentence)",
                   "bound_to_plan": isinstance(consent.get("uploads"), list) or isinstance(consent.get("binding"),
                                                                                         dict),
                   "given": str(consent.get("given") or now_iso())}
    if agreed_text and agreed_text != plan["consent"]["text"]:
        consent_rec["plan_text_at_submit"] = plan["consent"]["text"]
    ledger_entry = {
        "id": entry_id, "when": now_iso(), "provider": provider, "provider_title": title, "job_id": None,
        "status": "uploading", "files": files,
        "to": sorted({str(f["to"]) for f in files if f.get("to")}),
        "bytes": plan["consent"]["bytes"], "private_data": plan["consent"]["private_data"],
        "private_books": plan["consent"]["private_books"],
        "kept_home": plan["consent"].get("kept_home") or [],
        "consent": consent_rec,
        "keeps_data_until": plan["consent"]["keeps_data_until"],
    }
    _ledger_update(d, lambda data: data["uploads"].append(red.obj(ledger_entry)))

    def mark(status: str, **extra):
        def fn(data):
            for e in data["uploads"]:
                if e.get("id") == entry_id:
                    e.update(red.obj({"status": status, **extra}))
        _ledger_update(d, fn)

    # The consent just checked goes to the provider too (options["consent"]), so a provider's own second lock sees
    # the yes you gave instead of re-deriving it; it is never written into the job record's options.
    given = {**consent, "provider": provider, "uploads_ok": True,
             "private_data_ok": consent.get("private_data_ok") is True}
    try:
        rec = _call(red, title, "submitting the job", prov.submit, d, plan, creds, {**options, "consent": given})
    except CloudError as e:
        mark("failed", error=str(e), note="the job didn't start; some files may already have reached the "
                                          "provider: run forget on a later job or remove them in its console")
        raise
    if not isinstance(rec, dict) or not rec.get("job_id"):
        mark("failed", error="the provider returned no job id")
        raise CloudError(f"{title}: submitting returned no job id")
    job_id = str(rec["job_id"])
    path = _record_path(d, provider, job_id)
    slim_plan = {k: plan.get(k) for k in ("base_model_id", "hardware", "estimate", "targets", "downloads", "notes",
                                          "keeps_data_until")}
    record = {
        "format": FORMAT_JOB, "provider": provider, "provider_title": title, "job_id": job_id,
        "remote": rec.get("remote") or {}, "created": rec.get("created") or now_iso(),
        "recipe_dir": str(d), "recipe": recipe.get("slug") or d.name, "record_path": str(path),
        "arch": recipe_arch(recipe), "options": {k: v for k, v in options.items() if k not in _UNBOUND_OPTIONS},
        "plan": slim_plan, "uploads_entry": entry_id,
        "consent": {"text": consent_rec["text"], "text_from": consent_rec["text_from"],
                    "private_data": plan["consent"]["private_data"],
                    "private_data_ok": consent.get("private_data_ok") is True},
        "state": "queued", "last_status": None, "fetched": None, "forgotten": None,
        "history": [{"at": now_iso(), "what": "submitted"}],
    }
    for k, v in rec.items():               # anything else the provider keeps at the top level, for its later calls
        if k not in _UNTRUSTED_FIELDS:
            record.setdefault(k, v)
    record = _save_record(record, path, red)
    mark("submitted", job_id=job_id, record=_rel(d, path))
    # The endpoint settings for later calls go to the private index, never into the record (see job_trust).
    _index_add({"provider": provider, "job_id": job_id, "record": str(path), "recipe_dir": str(d),
                "created": record["created"], "provider_cfg": red.obj(_scalar_settings(provider_cfg)),
                "fingerprint": record_fingerprint(json.loads(_dump(record)))})
    try:
        append_history(d, red.obj({"at": now_iso(), "what": "cloud submit", "provider": provider, "job_id": job_id,
                                   "record": _rel(d, path), "files": len(files),
                                   "private_data": plan["consent"]["private_data"]}))
    except CloudError as e:
        logger.warning("recipe.json's history couldn't be updated: %s", e)
    return record


def _note_state(record: dict, st: dict) -> None:
    state = st.get("state")
    if state in STATES and state != record.get("state"):
        record.setdefault("history", []).append({"at": now_iso(), "what": f"state {state}",
                                                 "message": st.get("message")})
        record["state"] = state


@_fresh_errors
def job_status(job, *, instance=None, provider_cfg=None) -> dict:
    """The job's state from the provider: {"state", "progress", "message", "raw"}; the record is updated."""
    record, path, prov, creds, red, title = _job_context(job, instance, provider_cfg)
    st = _call(red, title, "reading the job's status", prov.status, _remote_view(record), creds)
    st = red.obj(dict(st or {}))
    if st.get("state") not in STATES:
        st["message"] = f"{st.get('message') or ''} (unrecognised state {st.get('state')!r})".strip()
    _note_state(record, st)
    record["last_status"] = {"at": now_iso(), **{k: st.get(k) for k in ("state", "progress", "message")}}
    _save_record(record, path, red)
    return st


@_fresh_errors
def job_logs(job, tail: int = 200, *, instance=None, provider_cfg=None) -> str:
    """The last `tail` lines of the job's log, with every secret replaced by ***."""
    record, path, prov, creds, red, title = _job_context(job, instance, provider_cfg)
    text = _call(red, title, "reading the job's logs", prov.logs, _remote_view(record), creds, tail)
    return red.text(text)


def results_dir(record: dict) -> Path:
    return Path(record["recipe_dir"]) / "cloud" / "results" / f"{record['provider']}-{safe_id(record['job_id'])}"


@_fresh_errors
def fetch_job(job, dest=None, *, instance=None, provider_cfg=None) -> dict:
    """Download the trained adapter into <recipe>/cloud/results/<provider>-<job id>/ (or `dest`). Returns the
    provider's {"adapter_dir", "merged_dir", "files", "target_modules", "note"} with target_modules read from
    adapter_config.json when present, "parts" (does it touch routed experts, whole modules), "dest" and
    "next_steps" (exact commands for getting it onto the Spark)."""
    record, path, prov, creds, red, title = _job_context(job, instance, provider_cfg)
    out = Path(dest).expanduser() if dest else results_dir(record)
    out.mkdir(parents=True, exist_ok=True)
    got = _call(red, title, "downloading the result", prov.fetch, _remote_view(record), creds, out)
    got = red.obj(dict(got or {}))
    got.setdefault("adapter_dir", None)
    got.setdefault("merged_dir", None)
    got.setdefault("files", [])
    got.setdefault("note", "")
    got["target_modules"] = list(got.get("target_modules") or [])
    ad = got.get("adapter_dir")
    if ad and (Path(ad) / "adapter_config.json").is_file():
        cfg = _read_json(Path(ad) / "adapter_config.json", default={}) or {}
        tm = cfg.get("target_modules")
        if isinstance(tm, str):
            got["target_modules"] = [tm]
        elif isinstance(tm, list):
            got["target_modules"] = sorted({str(t) for t in tm})
    got["dest"] = str(out)
    got["provider"] = record["provider"]
    got["provider_title"] = title
    got["parts"] = adapter_parts(ad, got["target_modules"])
    try:
        recipe = read_recipe(record["recipe_dir"])
    except CloudError:
        recipe = {"arch": record.get("arch")}
    got.setdefault("recipe_dir", str(record["recipe_dir"]))
    got["next_steps"] = next_steps(recipe, got)
    rd = Path(record["recipe_dir"])
    record["fetched"] = {"at": now_iso(), "dest": _rel(rd, out),
                         "adapter_dir": _rel(rd, Path(ad)) if ad else None,
                         "merged_dir": _rel(rd, Path(got["merged_dir"])) if got.get("merged_dir") else None,
                         "files": [_rel(rd, Path(f) if Path(f).is_absolute() else out / f) for f in got["files"]],
                         "target_modules": got["target_modules"],
                         "touches_experts": got["parts"]["touches_experts"], "note": got["note"]}
    record.setdefault("history", []).append({"at": now_iso(), "what": "fetched", "dest": _rel(rd, out)})
    _save_record(record, path, red)
    try:
        append_history(rd, red.obj({"at": now_iso(), "what": "cloud fetch", "provider": record["provider"],
                                    "job_id": record["job_id"], "dest": _rel(rd, out),
                                    "adapter_dir": record["fetched"]["adapter_dir"],
                                    "target_modules": got["target_modules"]}))
    except CloudError as e:
        logger.warning("recipe.json's history couldn't be updated: %s", e)
    return got


@_fresh_errors
def cancel_job(job, *, instance=None, provider_cfg=None) -> dict:
    """Ask the provider to stop the job; the record notes it."""
    record, path, prov, creds, red, title = _job_context(job, instance, provider_cfg)
    res = red.obj(dict(_call(red, title, "cancelling the job", prov.cancel, _remote_view(record), creds) or {}))
    record.setdefault("history", []).append({"at": now_iso(), "what": "cancel requested",
                                             "result": {k: res.get(k) for k in ("state", "message") if k in res}})
    if res.get("state") in STATES:
        _note_state(record, res)
    _save_record(record, path, red)
    return res


@_fresh_errors
def forget_job(job, *, instance=None, provider_cfg=None) -> dict:
    """Delete what this job left at the provider (uploaded data, artifacts) where its API allows it. Returns
    {"deleted": [...], "kept": [...], "note"}; what was kept is said plainly (and how to remove it by hand when
    the provider gave a way). The ledger and the record both note the outcome."""
    record, path, prov, creds, red, title = _job_context(job, instance, provider_cfg)
    res = red.obj(dict(_call(red, title, "deleting the job's remote copies", prov.forget, _remote_view(record),
                             creds) or {}))
    res["deleted"] = list(res.get("deleted") or [])
    res["kept"] = list(res.get("kept") or [])
    res.setdefault("note", "")
    if res["kept"] and not res["note"]:
        res["note"] = f"{title} kept {len(res['kept'])} item(s); remove them in its console if you want them gone."
    when = now_iso()
    record["forgotten"] = {"at": when, **{k: res[k] for k in ("deleted", "kept", "note")}}
    record.setdefault("history", []).append({"at": when, "what": "forget", "deleted": len(res["deleted"]),
                                             "kept": len(res["kept"])})
    _save_record(record, path, red)
    rd = Path(record["recipe_dir"])

    def fn(data):
        for e in data["uploads"]:
            if e.get("job_id") == record["job_id"] and e.get("provider") == record["provider"]:
                e["forgotten"] = red.obj({"at": when, "deleted": res["deleted"], "kept": res["kept"],
                                          "note": res["note"]})
    _ledger_update(rd, fn)
    try:
        append_history(rd, red.obj({"at": when, "what": "cloud forget", "provider": record["provider"],
                                    "job_id": record["job_id"], "deleted": res["deleted"], "kept": res["kept"]}))
    except CloudError as e:
        logger.warning("recipe.json's history couldn't be updated: %s", e)
    return res


_WARNED_FOREIGN: set[str] = set()


@_fresh_errors
def check_provider(name: str, **cfg) -> dict:
    """provider.check(credentials) with errors scrubbed: {"ok", "problems", "account"}."""
    prov = get_provider(name, **cfg)
    creds = credentials(name)
    red = Redactor.for_provider(name, creds, prov)
    missing = [k for k in key_env(name) if k not in creds]
    if missing:
        return {"ok": False, "problems": [f"{k} isn't set (environment or {credentials_path()})" for k in missing],
                "account": None}
    return red.obj(dict(_call(red, _title(name, prov), "checking the account", prov.check, creds) or {}))


@_fresh_errors
def provider_models(name: str, **cfg) -> list[dict]:
    """provider.models(credentials): the bases it can tune, with their LoRA limits."""
    prov = get_provider(name, **cfg)
    creds = credentials(name)
    red = Redactor.for_provider(name, creds, prov)
    return red.obj(list(_call(red, _title(name, prov), "listing models", prov.models, creds) or []))


#: Where job records sit under a pack store root (or any folder given to list_jobs): recipes in lora_recipe's
#: <root>/_lora/<slug>/, an earlier version's <root>/lora/<slug>/ and <root>/<pack>/lora/<slug>/, a folder of recipe
#: folders, or a recipe folder itself.
_RECORD_GLOBS = ("_lora/*/cloud/jobs/*.json", "lora/*/cloud/jobs/*.json", "*/lora/*/cloud/jobs/*.json",
                 "*/cloud/jobs/*.json", "cloud/jobs/*.json")


def list_jobs(store=None) -> list[dict]:
    """Every cloud job this machine knows: from <data>/cloud-jobs.json and, when `store` is given (a PackStore, a
    folder, or a list of folders), every job record under it (see _RECORD_GLOBS: <root>/_lora/*/cloud/jobs/*.json,
    where `lora recipe` puts recipes, and the older layouts). Newest first: [{provider, job_id, state, created,
    recipe_dir, record, base_model_id, fetched, forgotten, trusted, foreign, warning}].

    A record found by scanning that this machine didn't submit (job_trust: not in the index, moved or changed) is
    listed with trusted False, foreign True and a warning: it may have come inside someone else's pack, and no
    action sends credentials for it until you adopt_job it."""
    paths: list[Path] = [Path(str(e.get("record"))) for e in _index() if e.get("record")]
    roots: list[Path] = []
    if store is not None:
        if hasattr(store, "roots"):
            roots = [Path(r) for r in store.roots]
        elif isinstance(store, (list, tuple)):
            roots = [Path(r).expanduser() for r in store]
        else:
            roots = [Path(store).expanduser()]
    for r in roots:
        for pat in _RECORD_GLOBS:
            paths += sorted(r.glob(pat))
    seen, out = set(), []
    for p in paths:
        try:
            key = p.resolve()
        except OSError:
            continue
        if key in seen or not p.is_file():
            continue
        seen.add(key)
        try:
            rec = _read_json(p)
        except CloudError:
            continue
        if not isinstance(rec, dict) or rec.get("format") != FORMAT_JOB:
            continue
        trust = job_trust(rec, p)
        row = {"provider": rec.get("provider"), "job_id": rec.get("job_id"), "state": rec.get("state"),
               "created": rec.get("created"), "recipe_dir": rec.get("recipe_dir"), "record": str(p),
               "base_model_id": (rec.get("plan") or {}).get("base_model_id"),
               "fetched": bool(rec.get("fetched")), "forgotten": bool(rec.get("forgotten")),
               "trusted": trust["trusted"], "foreign": not trust["trusted"], "warning": trust["why"]}
        if not trust["trusted"] and str(key) not in _WARNED_FOREIGN:
            _WARNED_FOREIGN.add(str(key))            # once per record per process: list_jobs runs on every refresh
            logger.warning("foreign cloud job record: %s", trust["why"])
        out.append(row)
    out.sort(key=lambda j: str(j.get("created") or ""), reverse=True)
    return out


# ============================================================================================ after the fetch


_EXPERT_SEGMENT = re.compile(r"(^|\.)experts(\.|$)")
_EXPERT_NAMES = {"gate_proj", "up_proj", "down_proj", "gate_up_proj", "w1", "w2", "w3", "experts"}


def _name_reaches_experts(t: str) -> bool:
    """Whether a PEFT target_modules entry (a module name or a regex) would reach routed experts in an MoE model."""
    low = t.lower()
    if t == "all-linear" or t in _EXPERT_NAMES:
        return True
    if "shared" in low:                     # shared_expert / shared_experts: dense, convertible
        return False
    return "expert" in low or "mlp" in low


def safetensors_keys(path) -> list[str]:
    """Tensor names in a .safetensors file, from its JSON header only (no weights read, no torch needed)."""
    with open(path, "rb") as fh:
        head = fh.read(8)
        if len(head) != 8:
            raise ValueError(f"{path} is too short to be a safetensors file")
        n = int.from_bytes(head, "little")
        if n <= 0 or n > 100_000_000:
            raise ValueError(f"{path} doesn't look like a safetensors file")
        header = json.loads(fh.read(n).decode("utf-8"))
    return [k for k in header if k != "__metadata__"]


def adapter_parts(adapter_dir=None, target_modules=None) -> dict:
    """What a PEFT adapter changes, for choosing how it reaches the Spark: {"touches_experts", "whole_modules",
    "evidence", "expert_tensors", "target_modules"}.

    The adapter's tensor names are read when its safetensors file is there (definitive): a name with an
    `experts` segment (mlp.experts.N..., not shared_expert / shared_experts) touches routed experts; a tensor that
    is neither lora_A/lora_B nor a norm is a whole saved module (modules_to_save: embed_tokens, lm_head...), which
    convert_lora_to_gguf.py refuses (llama.cpp b12973, convert_lora_to_gguf.py get_tensors: 'Unexpected name ...
    Not a lora_A or lora_B tensor', then exit). Without the file, the names in target_modules decide,
    conservatively: gate_proj / up_proj / down_proj (and 'all-linear', target_parameters) are matched by PEFT
    inside every routed expert of an MoE model, so they count as touching the experts."""
    tm = sorted({str(t) for t in (target_modules or [])}) if not isinstance(target_modules, str) else [target_modules]
    out = {"touches_experts": False, "whole_modules": [], "evidence": "nothing to check", "expert_tensors": 0,
           "target_modules": tm}
    cfg = {}
    ad = Path(adapter_dir) if adapter_dir else None
    if ad and (ad / "adapter_config.json").is_file():
        try:
            cfg = _read_json(ad / "adapter_config.json", default={}) or {}
        except CloudError:
            cfg = {}
        t = cfg.get("target_modules")
        if t and not tm:
            tm = [t] if isinstance(t, str) else sorted({str(x) for x in t})
            out["target_modules"] = tm
    files = sorted(ad.glob("*.safetensors")) if ad and ad.is_dir() else []
    keys: list[str] = []
    for f in files:
        try:
            keys += safetensors_keys(f)
        except (OSError, ValueError, UnicodeDecodeError):
            continue
    tparams = cfg.get("target_parameters") or []
    if keys:
        experts = [k for k in keys if _EXPERT_SEGMENT.search(k)]
        whole = sorted({re.sub(r"\.weight$", "", k) for k in keys
                        if "lora_" not in k and ".base_layer." not in k and "norm" not in k})
        out.update(touches_experts=bool(experts), expert_tensors=len(experts), whole_modules=whole,
                   evidence=f"the adapter's tensor names ({len(keys)} tensors in {', '.join(f.name for f in files)})")
    elif tm or tparams:
        hit = sorted(t for t in tm if _name_reaches_experts(t))
        out.update(touches_experts=bool(hit), evidence=("target_modules names (the adapter's tensors weren't there to "
                                                        "check): " + (", ".join(hit) + " reach the routed experts"
                                                                      if hit else "attention/other modules only")))
    if any("expert" in str(p).lower() for p in tparams):
        out["touches_experts"] = True
        out["evidence"] += "; target_parameters names expert weights"
    for m in cfg.get("modules_to_save") or []:
        if m not in out["whole_modules"]:
            out["whole_modules"].append(str(m))
    return out


def _q(p) -> str:
    """A path for a shell command: quoted when needed; CAPITALISED placeholders stay as they are."""
    s = str(p)
    return s if re.fullmatch(r"[A-Z][A-Z0-9_.]*", s) else shlex.quote(s)


def _packs_arg(recipe: dict) -> str:
    """The --packs value for `lora eval`, shell-quoted (pack names can hold spaces and '&'); PACKS when unknown."""
    packs = recipe.get("packs") or _dig(recipe, "data.packs") or []
    if isinstance(packs, str):
        return _q(packs) if packs else "PACKS"
    names = []
    for p in packs:
        if isinstance(p, dict):
            p = p.get("key") or p.get("slug") or p.get("id")
        if p:
            names.append(str(p))
    return _q(",".join(names)) if names else "PACKS"


_HF_REPO_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*/[A-Za-z0-9][A-Za-z0-9._-]*$")


def _base_hf(recipe: dict) -> tuple[str, str | None]:
    """(the base checkpoint's folder for commands, its Hugging Face id when recipe.json names an id instead).

    recipe.json's base.hf may be a folder or a Hugging Face model id (`lora recipe --base-hf ID_OR_DIR`). A folder
    that exists here, or any path that isn't shaped like 'owner/name' (an absolute path on the Spark, say), is used
    as it is. An 'owner/name' that isn't a folder here is taken as an id: the commands then use the BASE_HF_DIR
    placeholder for the folder `hf download` fills. Nothing named: BASE_HF_DIR."""
    v = _dig(recipe, "base_hf", "base.hf", "base.hf_dir", "model.base_hf")
    if not v:
        return "BASE_HF_DIR", None
    s = str(v)
    if Path(s).expanduser().is_dir():
        return s, None
    if _HF_REPO_ID.match(s):
        return "BASE_HF_DIR", s
    return s, None


def _model_key(name: str) -> str:
    """A model id reduced for comparing names: its last path segment, lower case, '5p3' read as '5.3' (Fireworks'
    spelling), then letters and digits only. 'zai-org/GLM-5.3-Flash' -> 'glm53flash'."""
    last = str(name or "").rstrip("/").rsplit("/", 1)[-1].lower()
    return re.sub(r"[^a-z0-9]", "", re.sub(r"(?<=\d)p(?=\d)", ".", last))


def _hub_like(name: str) -> bool:
    """A model named the way services name it ('owner/name', 'accounts/x/models/y'), not a path on some machine."""
    s = str(name or "")
    return bool(s) and not s.startswith(("/", "~", ".")) and "\\" not in s and "/" in s and ":" not in s


def adapter_base(adapter_dir=None, fetched: dict | None = None) -> str | None:
    """The base model an adapter says it was trained on: adapter_config.json's base_model_name_or_path, else the
    provider's "base_model" in the fetch result."""
    if adapter_dir and (Path(adapter_dir) / "adapter_config.json").is_file():
        try:
            v = (_read_json(Path(adapter_dir) / "adapter_config.json", default={}) or {}).get("base_model_name_or_path")
        except CloudError:
            v = None
        if v:
            return str(v)
    v = (fetched or {}).get("base_model")
    return str(v) if v else None


def trained_on_other_base(recipe_base_id: str | None, trained_on: str | None) -> bool:
    """True when an adapter was clearly trained on a different model than the recipe's base: both are named like
    service ids, and the recipe's model name isn't part of the training base's name ('GLM-5.3' is not
    'GLM-5.3-Flash'; 'someone/GLM-5.3-Flash-bf16' still is). Paths on some machine are never compared."""
    if not recipe_base_id or not trained_on or not _hub_like(recipe_base_id) or not _hub_like(trained_on):
        return False
    want, got = _model_key(recipe_base_id), _model_key(trained_on)
    return bool(want) and want not in got


def glm_variant_name(name: str) -> str:
    """NAME as the Spark repo's `variant.sh use DIR NAME` cleans it: every byte outside A-Za-z0-9._- becomes '-'
    (cmd_use: `tr -c 'A-Za-z0-9._-' '-'`)."""
    raw = str(name).encode("utf-8")
    return "".join(chr(b) if (chr(b).isascii() and (chr(b).isalnum() or chr(b) in "._-")) else "-" for b in raw)


def glm_served_name(name: str) -> str:
    """The model name the Spark repo serves a variant as after `variant.sh use DIR NAME`: GLM-5.3-Flash-NAME, or NAME
    itself when it already is GLM-5.3-Flash or starts with 'GLM-5.3-Flash-' (cmd_use, branch claude/private-variant
    @ befa38b)."""
    n = glm_variant_name(name)
    if n == GLM_SERVED_NAME or n.startswith(GLM_SERVED_NAME + "-"):
        return n
    return f"{GLM_SERVED_NAME}-{n}"


def next_steps(recipe, fetched: dict) -> list[dict]:
    """What to do with a fetched result, as [{"what", "command"}] (command None for a step that is only advice).

    - Hosted only (no adapter_dir, no merged_dir: e.g. Fireworks keeps the weights): use it through the provider.
    - Qwen4, adapter that leaves the routed experts alone: convert_lora_to_gguf.py -> `lora fuse` (the split
      in_proj_qkv / in_proj_z adapters into the GGUF's fused attn_qkv_gate) -> llama-server --lora -> `lora eval
      --toggle-lora`.
    - Qwen4, adapter touching routed experts (or saving whole modules): llama.cpp can't load expert LoRAs (issue
      #34019), so merge -> convert_hf_to_gguf.py -> llama-quantize -> llama-server -> `lora eval`.
    - GLM: always `lora merge` -> `lora exl3-command` (run what it prints) -> the Spark repo's `scripts/variant.sh
      use EXL3 NAME` -> `./start.sh restart` -> `lora eval` against GLM-5.3-Flash-NAME (NAME: the recipe's slug).
    - When recipe.json's base.hf is a Hugging Face id rather than a folder, the merge is preceded by `hf download ID
      --local-dir BASE_HF_DIR`, and convert_lora_to_gguf.py gets --base-model-id ID (it reads only the config).
    - An adapter whose adapter_config.json says it was trained on a different model than recipe.json's base id
      (e.g. Together's zai-org/GLM-5.3 for a GLM-5.3-Flash recipe, see trained_on_other_base): one warning, no
      commands, since merging or converting it onto the recipe's base can't work.
    Every `lora eval` says --godot or --no-godot outright (--godot when a pack's name has "godot"). For GLM, one Spark
    holds one GLM at a time, so the stock model is scored first and saved as a base report (`lora eval
    --save-base-report --recipe-dir RECIPE`, before `variant.sh use`), and the variant is compared with it after the
    restart (`--against-report latest`, the same --recipe-dir).
    `recipe` is recipe.json's dict or the recipe folder; `fetched["recipe_dir"]` names its folder (fetch sets it).
    Paths not known appear as CAPITALISED placeholders (BASE_HF_DIR, BASE.gguf, LLAMA_CPP, GLM_REPO, RECIPE)."""
    if not isinstance(recipe, dict):
        recipe = read_recipe(recipe)
    fetched = dict(fetched or {})
    arch = recipe_arch(recipe) or recipe.get("arch")
    packs = _packs_arg(recipe)
    name = str(recipe.get("slug") or recipe.get("name") or "adapter")
    base_hf, base_id = _base_hf(recipe)
    base_gguf = _dig(recipe, "base_gguf", "base.gguf_path", "base.gguf", "model.base_gguf") or "BASE.gguf"
    llama = _dig(recipe, "llama_cpp", "tools.llama_cpp") or "LLAMA_CPP"
    glm_repo = _dig(recipe, "glm_repo", "tools.glm_repo", "serve.glm_repo") or "GLM_REPO"
    ad, md = fetched.get("adapter_dir"), fetched.get("merged_dir")
    res = Path(fetched.get("dest") or (Path(ad).parent if ad else Path(md).parent if md else "RESULTS"))
    py = "python -m periscope.packs"
    title = fetched.get("provider_title") or fetched.get("provider") or "the provider"
    steps: list[dict] = []
    godot = "--godot" if "godot" in packs.lower() else "--no-godot"
    rdir = _q(str(fetched.get("recipe_dir") or recipe.get("path") or "RECIPE"))

    if not ad and not md:
        note = (fetched.get("note") or
                f"This variant stays hosted at {title}; use it through their API, or train elsewhere to keep the "
                f"weights.")
        steps.append({"what": note, "command": None})
        endpoint, model = fetched.get("endpoint"), fetched.get("model")
        if endpoint and model:
            steps.append({"what": f"Compare it with the base model on the packs' held-out tests (both at {title})",
                          "command": f"{py} lora eval --url {_q(endpoint)} --model "
                                     f"{_q(fetched.get('base_model') or 'BASE_MODEL')} --adapter-url {_q(endpoint)} "
                                     f"--adapter-model {_q(model)} --packs {packs} {godot}"})
        return steps

    trained_on = adapter_base(ad, fetched)
    if ad and trained_on_other_base(base_id, trained_on):
        return [{"what": f"WARNING: this adapter was trained on {trained_on}, not {base_id} (recipe.json's base). A "
                         f"LoRA adapter only fits the model it was trained on, so it won't load on, or merge into, "
                         f"{base_id}: no commands are given for it. Use it where {trained_on} runs (at "
                         f"{title}, say), or train {base_id} itself (the 'ssh' or 'hf-jobs' providers rent the GPUs "
                         f"for that).", "command": None}]

    parts = fetched.get("parts") or adapter_parts(ad, fetched.get("target_modules"))
    merged = md or str(res / "merged")
    merge_steps: list[dict] = []
    if ad and not md:
        if base_id:
            size = (" Z.AI publishes GLM-5.3-Flash in block FP8 (about 306 GiB). lora merge keeps every tensor the "
                    "adapter doesn't touch in FP8 and writes the ones it touches in bf16, so the merged copy is about "
                    "306 GiB plus a byte a weight for those (~306-323 GiB with the recipe's attention-only targets, "
                    "towards ~640 GB if the adapter touches the routed experts): leave room for both"
                    if arch == "glm" else "")
            merge_steps.append({"what": f"recipe.json's base.hf, {base_id}, is a Hugging Face model id, not a folder "
                                        f"on this machine: download the checkpoint into a folder of your choice "
                                        f"(BASE_HF_DIR below; the merge needs all of it).{size}",
                                "command": f"hf download {_q(base_id)} --local-dir BASE_HF_DIR"})
        merge_steps.append({"what": "Merge the adapter into the base weights, shard by shard (low memory; needs disk "
                                    "for a second copy of the base)",
                            "command": f"{py} lora merge --base-hf {_q(base_hf)} --adapter {_q(ad)} "
                                       f"--out {_q(merged)} --dtype bf16"})

    if arch == "glm":
        steps += merge_steps
        exl3 = res / "exl3"
        variant = glm_variant_name(name)
        served = glm_served_name(name)
        steps.append({"what": f"Print the exllamav3 command that quantizes the merged model to EXL3 {EXL3_BITS} bpw "
                              f"for one Spark, then run what it prints (it needs a CUDA GPU)",
                      "command": f"{py} lora exl3-command --merged {_q(merged)} --out {_q(exl3)} --bits {EXL3_BITS} "
                                 f"--head-bits {EXL3_HEAD_BITS}"})
        steps.append({"what": f"Before switching, score the stock {GLM_SERVED_NAME} this Spark serves now and keep "
                              f"its report: one Spark holds one GLM at a time, so the variant is compared with this "
                              f"saved report after the restart (keep the same --recipe-dir on both)",
                      "command": f"{py} lora eval --url http://127.0.0.1:{GLM_PORT}/v1 --model {GLM_SERVED_NAME} "
                                 f"--kind tensorfold --packs {packs} {godot} --recipe-dir {rdir} --save-base-report"})
        steps.append({"what": f"Point your glm-5.3-flash-1210-dgx-spark checkout at the variant (variant.sh checks "
                              f"the folder, then writes scripts/local.sh; it will answer as model {served})",
                      "command": f"cd {_q(glm_repo)} && "
                                 + GLM_VARIANT_USE.format(exl3=_q(exl3), name=_q(variant))})
        steps.append({"what": "Restart the server so it loads the variant (variant.sh use only changes "
                              "scripts/local.sh; run ./start.sh instead when nothing is serving)",
                      "command": f"cd {_q(glm_repo)} && {GLM_RESTART}"})
        steps.append({"what": "Compare the variant with the stock model's saved report on the same held-out tests "
                              "(the packs and settings come from the report; ./scripts/variant.sh stock and a "
                              "restart put this Spark back on the stock model if the verdict says don't keep)",
                      "command": f"{py} lora eval --url http://127.0.0.1:{GLM_PORT}/v1 --model {_q(served)} "
                                 f"--kind tensorfold --recipe-dir {rdir} --against-report latest"})
        return steps

    if arch == "qwen4" and ad and not parts["touches_experts"] and not parts["whole_modules"]:
        gguf = res / "adapter.gguf"
        fused = res / "adapter-fused.gguf"
        alias = Path(str(base_gguf)).stem if base_gguf != "BASE.gguf" else "qwen4"
        if base_id:
            base_arg = f"--base-model-id {_q(base_id)}"
            how = (f"--base-model-id reads {base_id}'s config.json and tokenizer from Hugging Face; no weights are "
                   f"downloaded")
        else:
            base_arg = f"--base {_q(base_hf)}"
            how = "--base needs only the base model's config.json and tokenizer files"
        steps.append({"what": f"Turn the adapter into a GGUF LoRA (from your llama.cpp checkout; {how})",
                      "command": f"python {_q(llama)}/convert_lora_to_gguf.py {base_arg} --outfile {_q(gguf)} "
                                 f"{_q(ad)}"})
        steps.append({"what": "Fuse the split in_proj_qkv / in_proj_z adapters into the base GGUF's attn_qkv_gate "
                              "(llama.cpp refuses them otherwise; other tensors are copied as they are)",
                      "command": f"{py} lora fuse {_q(gguf)} --base {_q(base_gguf)} --out {_q(fused)}"})
        steps.append({"what": "Serve the base model with the adapter on the Spark",
                      "command": f"llama-server -m {_q(base_gguf)} --lora {_q(fused)} --alias {_q(alias)} "
                                 f"--port {LLAMA_SERVER_PORT}"})
        steps.append({"what": "Is it worth keeping? The adapter is switched off, then on, in the same server and "
                              "both are scored on the packs' held-out tests",
                      "command": f"{py} lora eval --url http://127.0.0.1:{LLAMA_SERVER_PORT}/v1 --model {_q(alias)} "
                                 f"--toggle-lora --packs {packs} {godot}"})
        return steps

    if arch == "qwen4":
        why = []
        if parts["touches_experts"]:
            why.append(f"it changes the routed experts, which llama.cpp can't load as a LoRA "
                       f"({LLAMA_CPP_EXPERT_ISSUE})")
        if parts["whole_modules"]:
            why.append(f"it saves whole modules ({', '.join(parts['whole_modules'][:4])}), which a GGUF LoRA can't "
                       f"hold")
        if md and not ad:
            why.append("the provider already merged it")
        steps.append({"what": "Merge route: " + "; ".join(why or ["the adapter goes into the weights"]) + ".",
                      "command": None})
        steps += merge_steps
        bf16 = res / "merged-bf16.gguf"
        q4 = res / "merged-Q4_K_M.gguf"
        steps.append({"what": "Convert the merged model to GGUF (from your llama.cpp checkout)",
                      "command": f"python {_q(llama)}/convert_hf_to_gguf.py {_q(merged)} --outtype bf16 "
                                 f"--outfile {_q(bf16)}"})
        steps.append({"what": "Quantize it for the Spark (pick the size class of the base GGUF you run)",
                      "command": f"llama-quantize {_q(bf16)} {_q(q4)} Q4_K_M"})
        steps.append({"what": "Serve it beside the base model (the base on its usual port)",
                      "command": f"llama-server -m {_q(q4)} --alias {_q(name)} --port {LLAMA_SERVER_MERGED_PORT}"})
        steps.append({"what": "Is it worth keeping? Base and merged model scored on the packs' held-out tests",
                      "command": f"{py} lora eval --url http://127.0.0.1:{LLAMA_SERVER_PORT}/v1 --model BASE_MODEL "
                                 f"--adapter-url http://127.0.0.1:{LLAMA_SERVER_MERGED_PORT}/v1 --adapter-model "
                                 f"{_q(name)} --packs {packs} {godot}"})
        return steps

    # A model this module has no route for: the generic merge, then the user's own server.
    steps.append({"what": "recipe.json doesn't say Qwen4 or GLM, so there is no ready-made route for this model from rented "
                          "GPUs to your server; merging always works",
                  "command": None})
    steps += merge_steps
    steps.append({"what": "Serve the merged model with your usual server, then compare it with the base",
                  "command": f"{py} lora eval --url BASE_URL --model BASE_MODEL --adapter-url ADAPTER_URL "
                             f"--adapter-model {_q(name)} --packs {packs}"})
    return steps


__all__ = [
    "CloudError", "ConsentError", "ProviderUnavailable", "UnknownProvider", "Redactor",
    "providers", "get_provider", "credentials", "credential_sources", "save_credentials", "credentials_path",
    "estimate", "count_training_tokens", "gpu_specs", "read_prices", "prices_path",
    "plan_job", "consent_for", "submit_job", "job_status", "job_logs", "fetch_job", "cancel_job", "forget_job", "load_job",
    "list_jobs", "next_steps", "adapter_parts", "safetensors_keys", "read_ledger", "ledger_path", "check_provider",
    "provider_models", "recipe_arch", "consent_text", "results_dir", "ForeignJobError", "adopt_job", "job_trust",
    "record_fingerprint", "recipe_privacy", "glm_served_name", "glm_variant_name", "GPU_SPECS", "GPU_ALIASES",
    "adapter_base", "trained_on_other_base", "MODEL_FACTS", "HOME_ONLY_FILES", "recipe_model_facts",
    "UTILIZATION",
]
