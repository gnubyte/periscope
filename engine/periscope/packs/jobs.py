"""Knowledge-pack work, written once and run two ways: in the foreground by the command line
(`python -m periscope.packs ...`, see cli.py) and in the background by the engine's HTTP routes (server.py), as jobs
the app polls at GET /jobs/{id}.

    from periscope.packs import PackStore
    from periscope.packs import jobs

    pack = PackStore().get("godot-4")
    teacher = jobs.resolve_teacher(pack)        # your override > pack.json "teacher" > Periscope's setting > Vision
    print(jobs.import_text(pack, open("notes.md").read(), "notes.md", teacher))
    print(jobs.build_tests(pack, teacher))
    card = jobs.score(pack, {"base_url": "http://spark.local:8080/v1", "model": "qwen4-35b-a3b"})

Every operation takes a `Pack`, returns a plain JSON-ready dict saying what it did (including what was dropped and
why, from the `report` the data modules fill in; see `report_summary`), and takes `log`, a function called with one
line of progress at a time. Before any long job, the teacher and the target are checked to be answering
(`ensure_reachable`), so a server that is off fails in a second with a plain message instead of after minutes of
retries.

The job runner (`start`) runs one of these on a thread and keeps a `PackJob` in the engine's job table (`wait`
blocks until one is done). Jobs on the same pack run one after another (two jobs writing the same pack's files at
once would overwrite each other's work), and a job that waited re-reads pack.json before it starts, so it builds on
what the job before it wrote (its controls, its strand, its version number) instead of putting back the pack.json
it saw when it was asked for. Jobs on different packs run side by side, except jobs that use the loaded model
(compile and promote): there is one model, so they run one at a time across all packs. One gap remains: a quick
change made by an HTTP route while a job on the same pack runs (adding a fact during a long test build) is kept,
but the job's own later write of pack.json can lose that change's history line and reuse its version number.

Nothing a teacher hiccup produced replaces something better: if the teacher's replies had errors and the new
training text (`augment`) or the new tests (`build_tests`) would be smaller than what the pack has, nothing is
written and `NotWritten` says why (pass `force=True` to write it anyway).

Making it permanent: `compile_pack` trains the pack into a loaded model (a strand: a small LoRA delta) and scores
the base and compiled models against the pack; `promote` merges it into the weights and writes a new GGUF, only if
the scorecard of that very compile said it helped (or you force it). `load_engine` loads a model for both, outside
the app.

Model inspection lives here too, because the CLI and the routes print the same thing: `fingerprint_report` (what
checkpoint a GGUF is, and how it relates to another) and `engram_rows` (which rows of a Qwen4 model's n-gram table
each token of a text reads).

The Godot path, run the same two ways (each a thin layer over its module, so the rules live in one place):

- `import_books` reads books you own (DRM-free EPUBs, PDFs, photos of pages) into a pack (packs/books.py). Book
  pages only go to a model on your machines unless you allow a hosted one; `default_book_reader` picks the first
  local one of the pack's reader, Periscope's saved reader, the pack's teacher and Periscope's Teacher setting, and
  says why it skipped any; when it picks a reader, `default_book_teacher` picks who proposes the facts.
- `seed_godot_docs` makes (or brings up to date) the "Godot 4.8 (official docs)" pack (packs/godot_docs.py).
- `godot_status`, `install_godot`, `godot_check`, `godot_run`, `verify_code` and `teach_godot` put a real Godot
  binary to work as the judge (packs/godot.py): is this script Godot 4, does it move the way the camera says, and
  which of a model's candidate scripts become behaviours.
- `variants_listing` lists your model variants (packs/variant.py) the way the app's Workshop screen reads them;
  `explain_variant` has the teacher write a plan out as instructions, never sending a private plan off your machines.
- `delete_pack_if_empty` removes a pack that holds nothing yet and hasn't been changed since it was made (a pack
  made for a book that was then refused).

The Godot tiers, the same way: `seed_godot_manual` (the manual's best practices into the official-docs pack),
`import_godot_demos` (Godot's official demo projects, each script checked by Godot in its own project),
`seed_game_feel` and `game_feel_checklist` (the "Game feel & 3Cs" pack and its review checklist),
`seed_godot_references` (the Godot suite's own reference answers as preference pairs), `godot_check_strict` (Godot's
own typed checking), `godot_lint` and `lint_pack` (static Godot 4 mistakes, no Godot needed) and
`propose_godot_manual` (a teacher reads the manual sections for what the rules missed).

Benchmarks, private LoRA and cloud training, the same way: `godot_bench` (how good is a model at Godot, and does
context fix it; Godot judges every script), `bench_reports` / `bench_report` / `bench_compare` (the saved reports,
read only from <periscope data>/godot-bench/), `godot_run_task` (one behaviour test, risky calls run only when the
task lists them and the caller opts in), `training_export` (packs as a training set for an outside trainer, into a
new or empty folder or an earlier export: `export_folder_problem`), `lora_recipe` and
`recipe_folder` (a recipe folder to copy to the Spark or a GPU box), `lora_eval` (is an adapter worth keeping) and
`cloud_jobs` / `cloud_job` (the cloud jobs this machine knows, by the id the routes take; everything else about cloud
training is cloud_train's own API, which enforces consent and keeps credentials out of every result). A benchmark
and an adapter evaluation take the one-at-a-time lock compile and promote use (HEAVY_KINDS).

The helpers a person picks in the Workshop: `teacher_settings` (Periscope's teacher, "the helper"), `reader_settings`
(Periscope's reader: the vision model that reads PDF pages and photos of pages, the same setting the Strands screen
uses), `pack_helpers` / `set_pack_helpers` (a pack's own pack.json "teacher" and "reader"), `helpers_overview` (all
of them at once, with where each runs, for GET /helpers) and `list_models` (the models a server offers, saving
nothing). API keys are only ever shown masked (`mask_key`), and a key saved for one server is never sent to another.

Text from books you own stays on your machines: `require_private_targets` refuses to send a pack built from personal
copies of books (its facts, its test questions) to a model outside them, unless you allow a hosted one; the
benchmark and the adapter evaluation check it before their first request.
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import os
import re
import shutil
import tempfile
import threading
import time
import traceback
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zipfile
from collections import Counter
from pathlib import Path

from .pack import Pack, PackStore, holds_personal_copies, now_iso
from .teacher import OLLAMA_URL, VISION_URL, Teacher

log = logging.getLogger("periscope.packs")

TEACHER_FIELDS = ("base_url", "model", "api_key", "api_key_env", "cache_dir", "max_tokens", "temperature", "timeout",
                  "retries")
DEFAULT_TEACHER = {"base_url": VISION_URL, "model": "", "api_key": "", "api_key_env": ""}
# The Strands screen's PDF reader until someone saves one (shown, never written to settings.json by itself)
DEFAULT_READER = {"base_url": OLLAMA_URL, "model": "gemma3:4b", "api_key": "", "api_key_env": ""}
REACH_TIMEOUT = 3.0      # seconds to wait for a server to answer the "are you there?" check
MODELS_TIMEOUT = 2 * REACH_TIMEOUT   # seconds to wait for a server's list of models (list_models)
ENV_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")     # what an api_key_env may be: a variable's name, never a key
# The longest each field of a helper may be (a URL, a model name, a key variable's name, a key): enough for any real
# one, and a 2 MB "model name" doesn't end up in settings.json or pack.json.
URL_MAX, MODEL_MAX, ENV_MAX, KEY_MAX = 2048, 512, 256, 8192
_SPACE_OR_CONTROL = re.compile(r"[\x00-\x20\x7f-\x9f]")   # no URL has these (a pasted line break would be a header)
_CONTROL = re.compile(r"[\x00-\x1f\x7f-\x9f]")
_KEY_CHARS = re.compile(r"[\x21-\x7e]+")      # an API key: printable ASCII, no spaces (it goes in an HTTP header)
DROPPED_SHOWN = 20       # dropped items quoted in a result; the rest are counted (the total is always given)
LOG_LINES = 200          # lines of progress a job keeps (older ones are counted as dropped)


class Unreachable(RuntimeError):
    """The teacher, the judge or the model being tested isn't answering at all (nothing listens at the URL, or the
    connection timed out). The message says what to do. The CLI exits with code 4 on it."""


class NotFound(KeyError):
    """Something a person named doesn't exist (a scorecard, a pack). A KeyError, so `except KeyError` still catches
    it; the CLI exits with code 3 on it, and the routes answer 404. Any other KeyError is a bug or a broken file."""

    def __str__(self):
        return str(self.args[0]) if self.args else "not found"


class NotWritten(RuntimeError):
    """A job kept what the pack already had instead of writing its result: the teacher's replies had errors, and
    what came back is smaller than what is there now. The message says what went wrong and how to write it anyway
    (`force=True`, --force on the command line). `report` is the job's report summary."""

    def __init__(self, message: str, report: dict | None = None):
        super().__init__(message)
        self.report = report or {}


# ====================================================================================================== settings


def data_dir() -> Path:
    """The engine's data folder: $PERISCOPE_DATA, else ~/.periscope (where settings.json and caches live)."""
    return Path(os.environ.get("PERISCOPE_DATA") or Path.home() / ".periscope").expanduser()


def engine_settings(folder: str | Path | None = None) -> dict:
    """The engine's settings.json, read without starting an engine ({} if there is none or it can't be read)."""
    p = Path(folder or data_dir()) / "settings.json"
    try:
        s = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return s if isinstance(s, dict) else {}


def mask_key(key: str | None) -> str:
    """An API key as it may be shown: dots and its last four characters ("" when there is none)."""
    return ("•" * 8 + key[-4:]) if key else ""


def _stored_helper(entry, fields) -> dict:
    """A helper as settings.json holds it, kept only when it can be used: text fields only (a number or a list in a
    hand-edited file is dropped, not shown or judged), and {} when its base_url isn't one Periscope would accept
    (not http(s), no host, a port that isn't one, spaces), so a damaged entry falls back to the default instead of being
    shown, judged or called. A user:password@ or ?query written by hand is kept (a gateway may need a query such
    as ?api-version=...): it is used as written and only ever shown without them (shown_url)."""
    if not isinstance(entry, dict):
        return {}
    out = {k: entry[k].strip() for k in fields if isinstance(entry.get(k), str)}
    url = out.get("base_url")
    if url:
        try:
            parts = urllib.parse.urlsplit(url)
            ok = parts.scheme in ("http", "https") and bool(parts.hostname) and not _SPACE_OR_CONTROL.search(url)
            parts.port                              # a port that isn't one raises
        except ValueError:
            ok = False
        if not ok:
            return {}
    return out


def stored_teacher(settings: dict | None) -> dict:
    """The teacher saved in the engine's settings (key not masked), or {} (none saved, or a damaged entry:
    _stored_helper)."""
    entry = (settings or {}).get("teacher")
    out = _stored_helper(entry, DEFAULT_TEACHER)
    if out and isinstance(entry, dict):           # numeric tuning a person may add by hand (max_tokens, timeout...)
        out.update({k: entry[k] for k in TEACHER_FIELDS if k not in DEFAULT_TEACHER and k in entry
                    and isinstance(entry[k], (int, float)) and not isinstance(entry[k], bool)})
    return out


def check_base_url(url, what: str) -> str:
    """`url`, stripped, if it can be a model server's address; else ValueError in plain words, starting with `what`
    ("The teacher's URL", "The server's address"...). The value is never quoted back: a key pasted into the wrong box
    must not come back in an error, or end up in the engine's log.

    Refused: anything but http:// or https://, spaces and control characters (a pasted line break would become an
    HTTP header), no host name, a port that isn't one, more than URL_MAX characters, and a user:password@, a ?query
    or a #fragment. Those last three are where a key hides in a URL (https://me:KEY@host, ?api_key=KEY), and every
    URL is shown and stored as plain text; they never worked for a helper anyway (the paths Periscope asks for are
    added after the whole URL). A key goes in "api_key_env" (the name of an environment variable holding it)."""
    v = str(url or "").strip()
    if not v.startswith(("http://", "https://")):
        raise ValueError(f"{what} must start with http:// or https://")
    if len(v) > URL_MAX:
        raise ValueError(f"{what} is too long (at most {URL_MAX} characters).")
    if _SPACE_OR_CONTROL.search(v):
        raise ValueError(f"{what} can't have spaces or line breaks in it.")
    try:
        parts = urllib.parse.urlsplit(v)
        parts.port                              # a port that isn't a number from 0 to 65535 raises here
    except ValueError:
        raise ValueError(f"{what} isn't an address that works: check the host name and the port.") from None
    if "@" in parts.netloc:
        raise ValueError(f"{what} can't hold a user name or password (user:password@): it would be shown and stored "
                         f"as plain text. Give the key's environment variable as \"api_key_env\" instead.")
    if "?" in v or "#" in v:
        raise ValueError(f"{what} can't have a ?query or #fragment: a key in it would be shown and stored as plain "
                         f"text. Give just the server's address, such as http://127.0.0.1:11434/v1, and the key's "
                         f"environment variable as \"api_key_env\".")
    if not parts.hostname:
        raise ValueError(f"{what} has no host name, such as 127.0.0.1 or spark.local.")
    return v


def _checked(field: str, value: str, what: str) -> str:
    """A non-empty helper field from a request, checked (ValueError in plain words, never quoting the value: it may be
    a key pasted into the wrong box). `what` is "teacher", "reader"..."""
    if field == "base_url":
        return check_base_url(value, f"The {what}'s URL")
    if field == "model":
        if len(value) > MODEL_MAX or _CONTROL.search(value):
            raise ValueError(f"The {what}'s model name must be one line of at most {MODEL_MAX} characters.")
    elif field == "api_key_env":
        if len(value) > ENV_MAX or not ENV_NAME.fullmatch(value):
            raise ValueError(f"The {what}'s key variable must be the name of an environment variable (letters, "
                             f"digits and _, such as OPENAI_API_KEY), not the key itself.")
    elif field == "api_key":
        if len(value) > KEY_MAX or not _KEY_CHARS.fullmatch(value):
            raise ValueError(f"The {what}'s API key can only hold letters, digits and punctuation, with no spaces "
                             f"(at most {KEY_MAX} characters). Was something else pasted into it?")
    return value


def _patched(current: dict, patch: dict, what: str, default_url: str) -> dict:
    """`current` (base_url, model, api_key, api_key_env) with `patch` applied by the rules Periscope's teacher and
    reader share. Each field the patch names is set (text or null, stripped; ValueError naming the field otherwise),
    after `_checked` (the base_url by `check_base_url`). An api_key that starts with "•" is the masked one shown, or a
    copy of one (the app sending back what it was given): it keeps the stored key and is never stored itself.

    Pointing it at another server forgets the stored api_key and api_key_env unless the same patch sends new ones,
    because a key is for the server it was given for. For the key variable, "new" means a different name: a patch that
    names another server with the variable already saved (a form still holding what it was filled with) forgets it
    all the same. To use the same variable on the new server, send it again once the server is changed."""
    t = dict(current)
    old_url = t.get("base_url") or default_url
    old_env = str(t.get("api_key_env") or "")
    for k in ("base_url", "model", "api_key", "api_key_env"):
        if k not in patch:
            continue
        if patch[k] is not None and not isinstance(patch[k], str):
            raise ValueError(f'"{k}" must be text')
        v = (patch[k] or "").strip()
        if k == "api_key" and v.startswith("•"):
            continue
        t[k] = _checked(k, v, what) if v else v
    t["base_url"] = t.get("base_url") or default_url
    if not _same_url(t["base_url"], old_url):
        sent_key = str(patch.get("api_key") or "").strip()
        if not sent_key or sent_key.startswith("•"):
            t["api_key"] = ""
        sent_env = str(patch.get("api_key_env") or "").strip()
        if not sent_env or sent_env == old_env:
            t["api_key_env"] = ""
    return t


def teacher_settings(E, patch: dict | None = None) -> dict:
    """The teacher Periscope uses when a pack names none (GET/POST /teacher; the Workshop calls it the helper), kept
    in the engine's settings.json like the reader. `patch` changes any of base_url, model, api_key, api_key_env; an
    api_key equal to the masked one shown (the app sending back what it was given) keeps the stored key. The key is
    always shown masked. Prefer `api_key_env` (the name of an environment variable holding the key): then the key is
    never written.

    Pointing the teacher at another server forgets the stored api_key and api_key_env unless the same patch sends
    new ones: a key is for the server it was given for, and is never sent on to a different one."""
    s = E._settings()
    t = {**DEFAULT_TEACHER, **stored_teacher(s)}
    if patch:
        t = _patched(t, patch, "teacher", VISION_URL)
        s["teacher"] = {k: t.get(k, "") for k in DEFAULT_TEACHER}
        E._save_settings(s)
    return {"base_url": shown_url(t["base_url"]), "model": t.get("model", ""), "api_key": mask_key(t.get("api_key")),
            "api_key_env": t.get("api_key_env", ""), "is_vision": is_vision_url(t["base_url"]),
            "default_url": VISION_URL}


def shown_url(url) -> str:
    """A helper's URL as it may be shown or recorded: without any user:password@, ?query or #fragment
    (evaluate.public_url), where a key could hide ("" for one that doesn't parse). Nothing Periscope saves has them
    (check_base_url); this covers a settings.json or pack.json written by hand, or before that rule."""
    from .evaluate import public_url
    return public_url(str(url or ""))


def _layer(d) -> dict:
    if not isinstance(d, dict):
        return {}
    return {k: v for k, v in d.items() if k in TEACHER_FIELDS and v not in (None, "")}


def _same_url(a: str, b: str) -> bool:
    return str(a or "").rstrip("/") == str(b or "").rstrip("/")


def resolve_teacher(pack: Pack | None = None, override: dict | None = None, settings: dict | None = None,
                    **teacher_kw) -> Teacher:
    """The teacher to use for `pack`. Later layers win, field by field:

    1. Vision's local API server with its main model (`http://127.0.0.1:8337/v1`, model "");
    2. the teacher saved in Periscope's settings (`settings` is the engine's settings dict; None reads it from
       $PERISCOPE_DATA/settings.json);
    3. the pack's own pack.json `"teacher"`;
    4. `override` (the CLI's --teacher-* flags, or a request body's "teacher").

    A layer that names a different server (base_url) starts afresh: the model and key of the server below it don't
    carry over to another one. `teacher_kw` sets other Teacher fields (retries, timeout, cache_dir...)."""
    if settings is None:
        settings = engine_settings()
    cfg = dict(DEFAULT_TEACHER)
    for layer in (stored_teacher(settings), (pack.meta.get("teacher") if pack is not None else None), override):
        layer = _layer(layer)
        if not layer:
            continue
        if layer.get("base_url") and not _same_url(layer["base_url"], cfg["base_url"]):
            cfg = {"base_url": layer["base_url"]}
        cfg.update(layer)
    cfg.update(_layer(teacher_kw))
    if cfg.get("cache_dir"):
        cfg["cache_dir"] = str(Path(cfg["cache_dir"]).expanduser())
    return Teacher(**cfg)


def describe_teacher(t: Teacher | None) -> str:
    """'<model> at <url>' for messages (no key)."""
    if t is None:
        return "no teacher"
    from .evaluate import public_url
    return f"{t.model or 'the default model'} at {public_url(t.base_url)}"


# ====================================================================================================== reachability


def is_vision_url(url: str) -> bool:
    """Whether `url` is Vision's local API server (127.0.0.1 or localhost, port 8337)."""
    try:
        p = urllib.parse.urlsplit(url or "")
        return (p.hostname or "") in ("127.0.0.1", "localhost", "::1") and (p.port or 0) == 8337
    except ValueError:
        return False


def why_unreachable(base_url: str, timeout: float = REACH_TIMEOUT) -> str | None:
    """None if something answers HTTP at `base_url` (any status: a 401 or 404 still means a server is there), else
    the reason in a few words ("connection refused", "timed out", "bad URL")."""
    if not str(base_url or "").startswith(("http://", "https://")):
        return f"not an http(s) URL: {base_url!r}"
    from .evaluate import public_url
    try:
        url = public_url(base_url).rstrip("/") + "/models"
        with urllib.request.urlopen(urllib.request.Request(url, method="GET"), timeout=timeout):
            return None
    except urllib.error.HTTPError:
        return None
    except urllib.error.URLError as e:
        reason = e.reason
        if isinstance(reason, ConnectionRefusedError):
            return "connection refused"
        if isinstance(reason, TimeoutError) or "timed out" in str(reason):
            return "timed out"
        return str(reason)
    except TimeoutError:
        return "timed out"
    except (OSError, ValueError) as e:
        return str(e) or e.__class__.__name__


def unreachable_message(base_url: str, why: str, role: str = "teacher") -> str:
    """What to tell a person when the teacher/judge/target at `base_url` doesn't answer."""
    from .evaluate import public_url
    shown = public_url(base_url) or base_url
    if is_vision_url(base_url):
        return (f"Vision's local API server isn't answering at {shown} ({why}). Turn it on in Vision ▸ Settings ▸ "
                f"General ▸ Local API server, or choose another {role} (--{role}-url on the command line).")
    if role == "target":
        return (f"The model being tested isn't answering at {shown} ({why}). Is its server running, and is the URL "
                f"right (it usually ends in /v1)?")
    return (f"The {role} at {shown} isn't answering ({why}). Is the server running? Choose another with "
            f"--{role}-url (or Periscope's Teacher setting).")


def ensure_reachable(base_url: str, role: str = "teacher", timeout: float = REACH_TIMEOUT):
    """Raise `Unreachable` with a plain message if nothing answers at `base_url`."""
    why = why_unreachable(base_url, timeout)
    if why:
        raise Unreachable(unreachable_message(base_url, why, role))


# ====================================================================================================== helpers
#
# The helpers a person picks in the Workshop: Periscope's teacher ("the helper": proposes facts, writes tests,
# explains plans, judges), Periscope's reader (reads PDF pages and photos of pages), and a pack's own pack.json
# "teacher" and "reader". GET /helpers shows them all (helpers_overview), POST /helpers/models lists a server's
# models without saving anything (list_models), POST /reader and POST /packs/{key}/helpers change them.


def stored_reader(settings: dict | None) -> dict:
    """The reader someone saved in the engine's settings.json (key not masked): {"base_url", "model", "api_key",
    "api_key_env"}, or {} when none was saved (the Strands screen's default is shown then, never written). A saved
    reader with no base_url reads at DEFAULT_READER's URL (Ollama), as the Strands screen always has."""
    r = _stored_helper((settings or {}).get("reader"), DEFAULT_READER)
    if not any(r.get(k) for k in ("base_url", "model")):
        return {}
    out = {k: r.get(k, "") for k in DEFAULT_READER}
    out["base_url"] = out["base_url"] or DEFAULT_READER["base_url"]
    return out


def reader_settings(E, patch: dict | None = None, clear: bool = False) -> dict:
    """Periscope's reader (POST /reader; the Strands screen's Reader goes through here too, so both screens show the
    same one): the vision model that reads PDF pages and photos of pages, kept in settings.json "reader". `patch`
    changes any of base_url, model, api_key, api_key_env by teacher_settings' rules (an http(s) URL; a masked key sent
    back keeps the stored one; another server forgets the stored key and key variable unless new ones are sent).
    With no reader saved yet, the patch must say which one (a base_url or a model): a key or key variable alone
    doesn't make the Strands screen's default a saved reader, which books would then hand pages to (ValueError).
    `clear` removes the saved reader: books then read pages with the teacher again, and the Strands screen shows its
    default. Returns `reader_view`."""
    s = E._settings()
    if clear:
        if "reader" in s:
            s.pop("reader")
            E._save_settings(s)
    elif patch:
        saved = stored_reader(s)
        if not saved and not any(isinstance(patch.get(k), str) and patch[k].strip() for k in ("base_url", "model")):
            raise ValueError("No reader is saved yet, so say which one: send its \"base_url\" and \"model\" (with "
                             "\"api_key_env\" if it needs a key).")
        r = _patched({**DEFAULT_READER, **saved}, patch, "reader", DEFAULT_READER["base_url"])
        s["reader"] = {k: r.get(k, "") for k in DEFAULT_READER}
        E._save_settings(s)
    return reader_view(s)


def reader_view(settings: dict | None) -> dict:
    """Periscope's reader as it may be shown: {"saved", "base_url", "model", "api_key" (masked), "api_key_env",
    "default_url", "privacy" (helper_privacy)}. With nothing saved, "saved" is false and base_url and model are the
    Strands screen's default (books then read pages with the teacher). None reads $PERISCOPE_DATA/settings.json."""
    saved = stored_reader(engine_settings() if settings is None else settings)
    r = {**DEFAULT_READER, **saved}
    return {"saved": bool(saved), "base_url": shown_url(r["base_url"]), "model": r["model"],
            "api_key": mask_key(r["api_key"]), "api_key_env": r["api_key_env"], "default_url": DEFAULT_READER["base_url"],
            "privacy": helper_privacy(r)}


def teacher_view(settings: dict | None) -> dict:
    """Periscope's teacher as it may be shown, with where it runs: teacher_settings' fields ("base_url", "model",
    "api_key" masked, "api_key_env", "is_vision", "default_url") plus "saved" (whether settings.json names one; if
    not, it is Vision's local API server with its main model) and "privacy" (helper_privacy). None reads
    $PERISCOPE_DATA/settings.json."""
    settings = engine_settings() if settings is None else settings
    t = resolve_teacher(None, None, settings)
    return {"saved": bool(stored_teacher(settings)), "base_url": shown_url(t.base_url), "model": t.model or "",
            "api_key": mask_key(t.api_key), "api_key_env": t.api_key_env or "", "is_vision": is_vision_url(t.base_url),
            "default_url": VISION_URL, "privacy": helper_privacy(t)}


def helper_privacy(who) -> dict:
    """Where a helper or reader (a Teacher, or a {"base_url", "model"} dict) runs, judged from its URL and model name
    alone (books.reader_privacy, no network call): {"where", "local", "host", "warning", "via"}.

    "where" is "this computer" (loopback), "your network" (a LAN address, your tailnet, a name like *.local or
    `spark`), "vision" (Vision's local API server with a model name that isn't a hosted one: book pages go there only
    if Vision says the route is private) or "hosted" (anything reader_privacy says isn't local: a URL off your
    machines, or a local server forwarding a hosted model's name, such as a Vision route to claude-…; "via" then
    says which: "vision" or "gateway"). "local" and "warning" are reader_privacy's; "host" is the URL's host."""
    from . import books
    pv = books.reader_privacy(who)
    url = pv.get("url") or ""
    vision = books._is_vision(who)
    if not pv["local"]:
        where = "hosted"
    elif vision:
        where = "vision"
    elif books.url_location(url) == "on this computer":
        where = "this computer"
    else:
        where = "your network"
    via = ("vision" if vision else "gateway") if where == "hosted" and books.is_local_url(url) else None
    return {"where": where, "local": bool(pv["local"]), "host": pv.get("host"), "warning": pv.get("warning"),
            "via": via}


PACK_HELPER_FIELDS = ("base_url", "model", "api_key_env")
_BOOK_READER_ROLES = {"the pack's reader": "pack_reader", "Periscope's reader": "reader",
                      "the pack's teacher": "pack_teacher", "Periscope's teacher": "teacher"}


def _pack_layer(pack: Pack, role: str) -> dict | None:
    """pack.json's own "teacher" or "reader" as it may be shown: base_url (shown_url), model and api_key_env only (an
    API key written there by hand is never shown, nor one hidden in its URL), or None when the pack names none."""
    d = pack.meta.get(role)
    if not isinstance(d, dict):
        return None
    out = {k: str(d.get(k) or "").strip() for k in PACK_HELPER_FIELDS}
    out["base_url"] = shown_url(out["base_url"]) if out["base_url"] else ""
    return out


def pack_helpers(pack: Pack, settings: dict | None = None) -> dict:
    """A pack's own helpers, as GET /helpers?pack= and POST /packs/{key}/helpers return them (no network call):

        {"slug", "name", "personal_copy": bool,
         "teacher": null | {"base_url", "model", "api_key_env", "effective": {"base_url", "model"}, "privacy"},
         "reader": null | {"base_url", "model", "api_key_env", "privacy"},
         "book_readers": [{"label", "role", "base_url", "model", "privacy"}]}

    "teacher" and "reader" are pack.json's own fields as written. The teacher's "effective" is what commands use for
    this pack (resolve_teacher: the pack's fields over Periscope's setting, so a model left empty on the same server
    as Periscope's teacher is Periscope's model), and its privacy is judged on that. A reader with no base_url (one
    books skip) has privacy null. "book_readers" is who would be offered a book's pages when the import names no
    reader, in the order default_book_reader tries them, each server-and-model once; "role" is "pack_reader",
    "reader" (Periscope's saved reader), "pack_teacher" or "teacher"."""
    settings = engine_settings() if settings is None else settings
    out = {"slug": pack.slug, "name": pack.name, "personal_copy": holds_personal_copies(pack.meta),
           "teacher": None, "reader": None, "book_readers": []}
    t = _pack_layer(pack, "teacher")
    if t is not None:
        eff = resolve_teacher(pack, None, settings)
        out["teacher"] = {**t, "effective": {"base_url": shown_url(eff.base_url), "model": eff.model or ""},
                          "privacy": helper_privacy(eff)}
    r = _pack_layer(pack, "reader")
    if r is not None:
        out["reader"] = {**r, "privacy": helper_privacy(r) if r["base_url"] else None}
    candidates, _notes = _book_reader_candidates(pack, settings, True)
    out["book_readers"] = [{"label": label, "role": _BOOK_READER_ROLES.get(label, ""),
                            "base_url": shown_url(who.base_url), "model": who.model or "",
                            "privacy": helper_privacy(who)} for label, who in candidates]
    return out


def _pack_helper(value, role: str) -> dict | None:
    """A pack's "teacher" or "reader" from a request: None (clear it), or {"base_url", "model", "api_key_env"}.
    ValueError, in plain words, for anything else; an API key is refused (pack.json goes with the pack)."""
    what = "helper" if role == "teacher" else "reader"
    if value is None:
        return None
    if not isinstance(value, dict):
        raise ValueError(f'"{role}" must be an object such as {{"base_url": "{VISION_URL}", "model": ""}}, or null '
                         f"to stop using the pack's own {what}")
    if value.get("api_key") not in (None, ""):
        raise ValueError(f"A pack can't keep an API key: pack.json goes with the pack when it's exported or backed up. "
                         f"Give the name of an environment variable that holds the key instead (\"api_key_env\"), or "
                         f"set the key on Periscope's own {what}, which keeps it in Periscope's settings on this "
                         f"computer.")
    bad = [k for k in PACK_HELPER_FIELDS if value.get(k) is not None and not isinstance(value[k], str)]
    if bad:
        raise ValueError(f'"{role}": {", ".join(bad)} must be text')
    url = (value.get("base_url") or "").strip()
    if not url:
        raise ValueError(f'"{role}" needs a base_url: the server\'s address, such as "{VISION_URL}" for Vision')
    url = check_base_url(url, f'"{role}": the base_url')       # never quoted back: it may be a pasted key
    model = (value.get("model") or "").strip()
    if len(model) > MODEL_MAX or _CONTROL.search(model):
        raise ValueError(f'"{role}": the model name must be one line of at most {MODEL_MAX} characters.')
    env = (value.get("api_key_env") or "").strip()
    if env and (len(env) > ENV_MAX or not ENV_NAME.fullmatch(env)):        # never echoed: it may be a pasted key
        raise ValueError(f'"{role}": api_key_env must be the name of an environment variable (letters, digits and '
                         f"_, such as OPENAI_API_KEY), not the key itself.")
    return {"base_url": url, "model": model, "api_key_env": env}


def _carried_key_env(pack: Pack, role: str, value: dict, settings: dict) -> str | None:
    """Where the key variable of `value` (a pack's new "teacher" or "reader") is already saved for another server:
    with the pack's own one of that role, or with Periscope's own (the helper for "teacher", the reader for
    "reader"), as words such as "Periscope's helper at api.example.com"; else None. That is a form still holding the
    variable it was filled with after its server was changed, and the variable's key is for that other server."""
    env = value.get("api_key_env") or ""
    if not env:
        return None
    what = "helper" if role == "teacher" else "reader"
    own = pack.meta.get(role) if isinstance(pack.meta.get(role), dict) else {}
    periscope = {**DEFAULT_TEACHER, **stored_teacher(settings)} if role == "teacher" else stored_reader(settings)
    for whose, saved in ((f"this pack's {what}", own), (f"Periscope's {what}", periscope)):
        url = str(saved.get("base_url") or "")
        if str(saved.get("api_key_env") or "").strip() == env and url and not _same_url(url, value["base_url"]):
            host = urllib.parse.urlsplit(shown_url(url)).netloc or "another server"
            return f"{whose} at {host}"
    return None


def set_pack_helpers(pack: Pack, body: dict, by: str = "user", settings: dict | None = None) -> list[str]:
    """Set or clear a pack's own pack.json "teacher" and "reader" from `body` ({"teacher": {...} | null, "reader":
    {...} | null}: a field left out is unchanged, null removes it). Only base_url, model and api_key_env are written;
    an "api_key" is refused (ValueError), since pack.json goes with the pack when it is exported or backed up, and so
    is a base_url with a user:password@, ?query or #fragment (check_base_url). So is an api_key_env that is the one
    saved for another server, with the pack's own helper of that role or with Periscope's (`_carried_key_env`): its
    key is for that server. (To move the pack's own helper to another server with the same variable, remove it
    first.) Both are checked before either is written. A change is recorded like any pack.json change (Pack.touch:
    version + 1, a history line); nothing changing writes nothing. `settings`: the engine's settings dict (None reads
    $PERISCOPE_DATA/settings.json). Returns what changed (e.g. ["teacher set", "reader removed"])."""
    if not isinstance(body, dict) or not any(k in body for k in ("teacher", "reader")):
        raise ValueError('Send "teacher" and/or "reader": an object such as {"base_url": "...", "model": "..."}, or '
                         "null to stop using the pack's own one")
    settings = engine_settings() if settings is None else settings
    wanted = {role: _pack_helper(body[role], role) for role in ("teacher", "reader") if role in body}
    for role, value in wanted.items():
        whose = _carried_key_env(pack, role, value, settings) if value else None
        if whose:
            host = urllib.parse.urlsplit(value["base_url"]).netloc
            raise ValueError(f'"{role}": that key variable is the one saved for {whose}. A key is for the server it '
                             f"was given for, so it isn't used for {host}: name the environment variable that holds "
                             f'this server\'s key, or leave "api_key_env" empty.')
    changed = []
    for role, value in wanted.items():
        if value is None:
            if role in pack.meta:
                pack.meta.pop(role)
                changed.append(f"{role} removed")
        elif pack.meta.get(role) != value:
            pack.meta[role] = value
            changed.append(f"{role} set")
    if changed:
        pack.touch(by, "helpers: " + ", ".join(changed))
    return changed


def helpers_overview(settings: dict | None = None, pack: Pack | None = None) -> dict:
    """Every helper at once, for GET /helpers (no network call): {"vision_url", "teacher" (teacher_view), "reader"
    (reader_view), "pack" (pack_helpers, or null with no pack)}. `settings` is the engine's settings dict (None reads
    $PERISCOPE_DATA/settings.json)."""
    settings = engine_settings() if settings is None else settings
    return {"vision_url": VISION_URL, "teacher": teacher_view(settings), "reader": reader_view(settings),
            "pack": pack_helpers(pack, settings) if pack is not None else None}


def _origin(url: str) -> tuple:
    """(scheme, host, port) of `url`, the port filled in from the scheme: what must stay the same for a key to go
    along (a redirect from https:// to http:// on the same host would send it unencrypted)."""
    try:
        p = urllib.parse.urlsplit(url)
        return (p.scheme.lower(), (p.hostname or "").lower(), p.port or {"http": 80, "https": 443}.get(p.scheme.lower()))
    except ValueError:
        return ("", url, None)


class _KeepKeyHome(urllib.request.HTTPRedirectHandler):
    """Follow a redirect only without the Authorization header when it leads anywhere but the same scheme, host and
    port: a key is for the server it was given for, and never goes out over plain http when given for https."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        new = super().redirect_request(req, fp, code, msg, headers, newurl)
        if new is not None and _origin(new.full_url) != _origin(req.full_url):
            new.headers.pop("Authorization", None)
            new.unredirected_hdrs.pop("Authorization", None)
        return new


def _scrub_key(text: str, key: str) -> str:
    """`text` with the key (and anything that looks like a bearer token or an API key) replaced by dots: the key as
    it is, and as a server may quote it back (JSON-escaped, with "/" as "\\/", or URL-encoded)."""
    text = str(text or "")
    if key:
        forms = {key, json.dumps(key)[1:-1], json.dumps(key)[1:-1].replace("/", "\\/"),
                 urllib.parse.quote(key, safe=""), urllib.parse.quote_plus(key, safe="")}
        for form in sorted(forms, key=len, reverse=True):
            text = text.replace(form, "•••")
    text = re.sub(r"(?i)bearer\s+\S+", "Bearer •••", text)
    return re.sub(r"\b(sk|pk|rk|hf|gsk|xai|fw|tgp|nvapi|ak)[-_][A-Za-z0-9_\-]{8,}", "•••", text)


def list_models(base_url, api_key=None, api_key_env=None, for_: str | None = None, settings: dict | None = None,
                timeout: float = MODELS_TIMEOUT) -> dict:
    """The models a server offers (GET <base_url>/models), saving nothing: {"base_url", "reachable", "error",
    "models", "routes"}. For POST /helpers/models, where the Workshop fills its model lists.

    The key: `api_key` (typed: used for this one request, never stored or returned), else the environment variable
    `api_key_env`, else, when `for_` names a saved helper ("teacher" or "reader") on the same server, that helper's
    saved key or key variable; a saved key is never sent to another server (and a redirect to another server, or
    from https to http, drops it). A masked key sent back counts as no key typed. A key variable that is the one
    saved for that helper while the server is another one (a form still holding what it was filled with) counts as
    not given, and the error says so; leave out `for_` to use it on purpose.

    `reachable` is false only when nothing answered (refused, timed out, a name that doesn't resolve); a server that
    answered with an error (a key it wants, no model list at that URL) is reachable with `error` saying so in plain
    words, with any key scrubbed out (and none of the server's own text when a key was sent). `models` is the list
    of model ids, in the server's order, or None when there is no list. `routes` is set for Vision's local API server (whose list carries route names): [{"id", "name",
    "main", "private"}]. ValueError for a missing URL or one check_base_url refuses, a `for_` that isn't teacher or
    reader, or a key variable or typed key that can't be one (never quoting it)."""
    import http.client
    from .evaluate import public_url
    url = str(base_url or "").strip()
    if not url:
        raise ValueError("Give the server's address (\"base_url\"), such as http://127.0.0.1:11434/v1")
    url = check_base_url(url, "The server's address")
    role = {"helper": "teacher"}.get(for_ or "", for_ or "")
    if role not in ("", "teacher", "reader"):
        raise ValueError('"for" must be "teacher" (the helper) or "reader"')
    env = str(api_key_env or "").strip()
    if env and (len(env) > ENV_MAX or not ENV_NAME.fullmatch(env)):
        raise ValueError("The key variable must be the name of an environment variable (letters, digits and _, such "
                         "as OPENAI_API_KEY), not the key itself.")
    typed = str(api_key or "").strip()
    if typed and not typed.startswith("•") and (len(typed) > KEY_MAX or not _KEY_CHARS.fullmatch(typed)):
        raise ValueError(f"An API key can only hold letters, digits and punctuation, with no spaces (at most {KEY_MAX} "
                         f"characters). Was something else pasted into it?")
    settings = engine_settings() if settings is None else settings
    saved = (stored_teacher if role == "teacher" else stored_reader)(settings) if role else {}
    saved_url = (saved.get("base_url") or (VISION_URL if role == "teacher" else "")) if saved else ""
    same = bool(saved) and _same_url(saved_url, url)
    carried = None          # the saved helper's key variable, sent along with another server: not used for it
    if env and saved and not same and env == str(saved.get("api_key_env") or "").strip():
        carried = urllib.parse.urlsplit(shown_url(saved_url)).netloc or "another server"
        env = ""
    key, missing_env = "", None
    if typed and not typed.startswith("•"):
        key = typed
    elif env:
        key = os.environ.get(env, "")
        missing_env = None if key else env
    elif same:
        key = saved.get("api_key") or ""
        if not key and saved.get("api_key_env"):
            key = os.environ.get(saved["api_key_env"], "")
            missing_env = None if key else saved["api_key_env"]
    shown = public_url(url) or url
    out = {"base_url": shown, "reachable": False, "error": None, "models": None, "routes": None}
    vision = is_vision_url(url)
    headers = {"Accept": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    opener = urllib.request.build_opener(_KeepKeyHome())
    try:
        with opener.open(urllib.request.Request(shown.rstrip("/") + "/models", headers=headers),
                         timeout=timeout) as r:
            raw = r.read(8 << 20)
    except urllib.error.HTTPError as e:
        out["reachable"] = True
        detail = ""
        if not key:      # with a key sent, the server's own text is left out: it may quote the key in any form
            try:
                detail = _scrub_key(e.read(600).decode("utf-8", "replace"), key).strip()
            except Exception:  # noqa: BLE001 — the status says enough
                detail = ""
        if e.code in (401, 403):
            msg = (f"The server at {shown} wants an API key, or didn't accept the one given (HTTP {e.code}).")
            if missing_env:
                msg += f" The key variable {missing_env} isn't set where Periscope runs."
            elif carried:
                msg += (f" The key variable given is the one saved for the {'helper' if role == 'teacher' else role} "
                        f"at {carried}, so it wasn't sent to this server: name the variable that holds this "
                        f"server's key.")
            elif not key:
                msg += " Give the name of the environment variable that holds its key, or type the key."
        elif e.code == 404:
            msg = (f"The server at {shown} answered, but has no list of models there (HTTP 404). Is the address "
                   f"right? It usually ends in /v1.")
        else:
            msg = f"The server at {shown} answered with an error (HTTP {e.code})" + (f": {detail[:300]}" if detail
                                                                                      else ".")
        out["error"] = _scrub_key(msg, key)
        return out
    except (urllib.error.URLError, OSError, ValueError, http.client.HTTPException) as e:
        reason = getattr(e, "reason", e)
        if isinstance(reason, ConnectionRefusedError):
            why = "connection refused"
        elif isinstance(reason, TimeoutError) or "timed out" in str(reason):
            why = "timed out"
        else:
            why = str(reason) or e.__class__.__name__
        where = urllib.parse.urlsplit(shown).netloc or shown
        if vision:
            msg = (f"Vision isn't answering at {where} ({why}). Is it running, with the Local API server on "
                   f"(Vision ▸ Settings ▸ General ▸ Local API server)?")
        else:
            msg = (f"Nothing is answering at {shown} ({why}). Is the server running, and is the address right? It "
                   f"usually ends in /v1.")
        out["error"] = _scrub_key(msg, key)
        return out
    out["reachable"] = True
    try:
        data = json.loads(raw)
    except ValueError:
        data = None
    items = data.get("data", data.get("models")) if isinstance(data, dict) else data
    if not isinstance(items, list):
        out["error"] = (f"The server at {shown} answered, but not with a list of models. Is the address right? It "
                        f"usually ends in /v1.")
        return out
    names, routes = [], []
    for m in items:
        name = None
        if isinstance(m, str):
            name = m
        elif isinstance(m, dict):
            name = next((m[k] for k in ("id", "name", "model") if isinstance(m.get(k), str) and m[k].strip()), None)
        if not name or not name.strip():
            continue
        name = name.strip()
        if name not in names:
            names.append(name)
        if isinstance(m, dict) and ("route_id" in m or (vision and isinstance(m.get("name"), str))):
            routes.append({"id": name, "name": m.get("name") if isinstance(m.get("name"), str) else None,
                           "main": m.get("main") is True,
                           "private": m.get("private") if isinstance(m.get("private"), bool) else None})
    out["models"] = names
    out["routes"] = routes or None
    return out


# ====================================================================================================== reports


def report_summary(rep: dict | None) -> dict:
    """The part of a data module's report worth showing: counts, drops by reason, notes and errors, and the first
    DROPPED_SHOWN dropped items (with how many there were in all, so nothing is hidden)."""
    rep = rep or {}
    dropped = rep.get("dropped") or []
    out = {"counts": dict(rep.get("counts") or {}), "dropped_by_reason": dict(rep.get("dropped_by_reason") or {}),
           "dropped_total": len(dropped), "dropped": dropped[:DROPPED_SHOWN], "notes": list(rep.get("notes") or []),
           "errors": list(rep.get("errors") or [])}
    if len(dropped) > DROPPED_SHOWN:
        out["dropped_not_shown"] = len(dropped) - DROPPED_SHOWN
    return out


def _say(log_fn, text: str):
    if log_fn is not None:
        log_fn(text)
    log.info(text)


def _new_facts(pack: Pack, facts: list[dict], by: str) -> tuple[list[dict], int]:
    """Add `facts`; returns (the ones that are new, how many were already in the pack)."""
    before = {f.get("id") for f in pack.all_facts()}
    stored = pack.add_facts(facts, by=by) if facts else []
    new = [f for f in stored if f.get("id") not in before]
    return new, len(stored) - len(new)


def pack_summary(pack: Pack) -> dict:
    """Pack.summary() with the last scorecard cut down to its headline (no per-question items)."""
    s = pack.summary()
    if s.get("last_scorecard"):
        s["last_scorecard"] = brief_card(s["last_scorecard"])
    s["controls"] = len((pack.meta.get("controls") or {}).get("fact_ids") or [])
    return s


def compiled_summary(pack: Pack) -> list[dict]:
    """The pack's compiled artefacts (compiled/<fingerprint>/<compiler>/), each with the model it was made on, the
    pack version, whether it needs a re-fit (legacy strand deltas), and its scorecard's headline and verdict."""
    out = []
    for c in pack.compiled():
        path = Path(c["path"])
        try:
            cfg = json.loads((path / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            cfg = {}
        card = c.get("scorecard") if isinstance(c.get("scorecard"), dict) else None
        stale = card is not None and not scorecard_matches(cfg, card)
        if stale:
            card = None
        out.append({"fingerprint": c["fingerprint"], "compiler": c["compiler"], "path": c["path"],
                    "model": cfg.get("model"), "pack_version": cfg.get("pack_version"), "created": cfg.get("created"),
                    "legacy": bool(cfg.get("legacy")),
                    "needs_refit": bool(cfg.get("needs_refit")) or (path / "NEEDS_REFIT").exists(),
                    "verdict": (card or {}).get("verdict"), "scorecard": brief_card(card) if card else None,
                    "scorecard_stale": stale})
    return out


def scorecard_matches(cfg: dict, card: dict) -> bool:
    """Whether `card` (a compiled/<fp>/lora/scorecard.json) scored the compile `cfg` (that folder's config.json)
    describes. A recompile into the same model rewrites config.json, and when it isn't scored the old scorecard
    would otherwise still be read as this compile's. compile_pack records the scorecard's id in config.json
    (`scorecard_id`); for compiles made before it did, the scorecard must be for the same pack version and no older
    than the compile."""
    if not isinstance(cfg, dict) or not isinstance(card, dict):
        return False
    if cfg.get("scorecard_id"):
        return card.get("id") == cfg["scorecard_id"]
    return (card.get("pack_version") == cfg.get("pack_version")
            and str(card.get("at") or "") >= str(cfg.get("created") or ""))


def brief_card(card: dict) -> dict:
    """A scorecard without its items: what lists and summaries need."""
    return {k: v for k, v in card.items() if k not in ("items", "reference_answers")}


def find_scorecard(pack: Pack, ref: str) -> dict:
    """A pack's scorecard by id, by "latest" / "previous", or by the path of a scorecard JSON file."""
    cards = pack.scorecards()
    if ref in ("latest", "previous"):
        i = 0 if ref == "latest" else 1
        if len(cards) <= i:
            raise NotFound(f"{pack.slug} has {len(cards)} scorecard(s), so there is no {ref!r} one")
        return cards[i]
    for c in cards:
        if c.get("id") == ref:
            return c
    p = Path(ref).expanduser()
    if p.suffix == ".json" and p.is_file():
        card = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(card, dict):
            return card
    raise NotFound(f"No scorecard {ref!r} in {pack.slug} (it has: {', '.join(c.get('id', '?') for c in cards) or 'none'})")


# ====================================================================================================== packs


class TolerantPackStore(PackStore):
    """A PackStore that skips a folder whose pack.json can't be used (not JSON, not an object, no id) instead of
    failing on it, so one broken folder (a hand-made pack, a half-written one) doesn't stop every command and
    route. What was skipped, and why, is in `skipped` after `list()` (and logged as a warning)."""

    def __init__(self, roots=None):
        super().__init__(roots)
        self.skipped: list[dict] = []

    def list(self) -> list[Pack]:
        out, seen, skipped = [], set(), []
        for root in self.roots:
            if not root.is_dir():
                continue
            for d in sorted(root.iterdir()):
                if not (d / "pack.json").exists():
                    continue
                try:
                    p = Pack(d)
                    pid = p.meta.get("id")
                except Exception as e:  # noqa: BLE001 — any unreadable pack.json is skipped and reported
                    skipped.append({"path": str(d), "why": f"{e.__class__.__name__}: {e}"})
                    continue
                if not isinstance(pid, str) or not pid.strip():
                    skipped.append({"path": str(d), "why": "its pack.json has no id"})
                    continue
                if pid not in seen:
                    seen.add(pid)
                    out.append(p)
        for s in skipped:
            log.warning("skipped %s: %s", s["path"], s["why"])
        self.skipped = skipped
        return out


def pack_store(roots=None) -> TolerantPackStore:
    """The packs under `roots` (default $KNOWLEDGE_PACKS, else ~/KnowledgePacks), skipping broken folders: what the
    command line and the engine's routes use."""
    return TolerantPackStore(roots)


def import_pack_file(store: PackStore, path: str | Path) -> Pack:
    """Add the pack in a `.kpack` file to `store` (PackStore.import_file), after checking it is one: a zip holding a
    pack.json that is a JSON object, with a knowledge-pack format and an id. FileNotFoundError if there is no such
    file; ValueError saying what is wrong if it isn't a pack file. A failed import leaves no folder behind."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"No such file: {p}")
    bad = f"{p.name} isn't a knowledge pack file (.kpack)"
    try:
        with zipfile.ZipFile(p) as z:
            raw = z.read("pack.json")
    except KeyError:
        raise ValueError(f"{bad}: there is no pack.json in it") from None
    except (zipfile.BadZipFile, OSError, ValueError, EOFError) as e:
        raise ValueError(f"{bad}: {e}") from None
    try:
        meta = json.loads(raw)
    except ValueError as e:
        raise ValueError(f"{bad}: its pack.json isn't JSON ({e})") from None
    if not isinstance(meta, dict):
        raise ValueError(f"{bad}: its pack.json isn't a JSON object")
    if not str(meta.get("format", "")).startswith("knowledge-pack/"):
        raise ValueError(f"{bad}: its pack.json says format {meta.get('format')!r}, not knowledge-pack/1")
    if not isinstance(meta.get("id"), str) or not meta["id"].strip():
        raise ValueError(f"{bad}: its pack.json has no id")
    before = set(store.home.iterdir()) if store.home.is_dir() else set()
    try:
        return store.import_file(p)
    except Exception:
        for d in (set(store.home.iterdir()) - before) if store.home.is_dir() else ():
            meta_file = d / "pack.json"
            if d.is_dir() and (not meta_file.exists() or meta_file.read_bytes() == raw):
                shutil.rmtree(d, ignore_errors=True)    # the folder this import made; nothing else
        raise


def _statement_key(statement) -> str:
    return " ".join(str(statement or "").lower().split())


def _partial_triple(f: dict) -> bool:
    parts = [str(f.get(k) or "").strip() for k in ("subject", "relation", "object")]
    return any(parts) and not all(parts)


def add_facts(pack: Pack, facts: list[dict], by: str = "user") -> dict:
    """Add facts the way the command line and the routes do; returns {"facts": the stored record for each fact
    given, in order, "added": how many are new, "version"}.

    A fact is already there (its stored record is returned instead) when its statement, ignoring case and spacing,
    is, or when its full subject, relation and object are (Pack.add_facts' rule). A fact that gives only some of
    subject/relation/object is matched on its statement alone: matched on a partial key, every fact about the same
    subject would count as one fact, and a second fact about CharacterBody2D would never be added."""
    if not isinstance(facts, list) or not all(isinstance(f, dict) for f in facts):
        raise ValueError("Facts must be JSON objects (a list of them, or one)")
    before = {f.get("id") for f in pack.all_facts()}
    stmts = {_statement_key(f.get("statement")): f for f in pack.all_facts() if _statement_key(f.get("statement"))}
    out: list[dict | None] = [None] * len(facts)
    first: dict[str, int] = {}          # statement -> the index of its first fact in this batch
    normal, partial, same_as = [], [], {}
    for i, f in enumerate(facts):
        k = _statement_key(f.get("statement"))
        if k and k in stmts:
            out[i] = stmts[k]
        elif k and k in first:
            same_as[i] = first[k]
        else:
            if k:
                first[k] = i
            (partial if _partial_triple(f) else normal).append(i)
    if normal:
        for i, rec in zip(normal, pack.add_facts([facts[i] for i in normal], by=by)):
            out[i] = rec
    if partial:
        for i, rec in zip(partial, pack.add_facts([facts[i] for i in partial], by=by, dedupe=False)):
            out[i] = rec
    for i, j in same_as.items():
        out[i] = out[j]
    added = len({f["id"] for f in out if f is not None and f.get("id") not in before})
    return {"facts": out, "added": added, "version": pack.version}


# ====================================================================================================== operations


def episodes_from_jsonl(text: str) -> list[dict]:
    """The `periscope.trace/1` episodes in capture text (one JSON object per line), read by strands.read_capture
    so the rule for what counts as an episode lives in one place."""
    from .. import strands
    fd, tmp = tempfile.mkstemp(prefix="capture-", suffix=".jsonl")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text or "")
        return strands.read_capture(tmp)
    finally:
        os.unlink(tmp)


def read_capture_file(path: str | Path) -> list[dict]:
    """The episodes in a capture file (FileNotFoundError if there is no such file)."""
    from .. import strands
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"No such capture file: {p}")
    return strands.read_capture(p)


def import_capture(pack: Pack, episodes: list[dict], teacher: Teacher | None = None, behaviours: bool = True,
                   log=None) -> dict:
    """Behaviours from Vision capture episodes (every accepted answer, and every corrected→accepted pair), added
    confirmed (you accepted them in Vision). With a `teacher`, the corrections are also sorted into facts the model
    got wrong (proposed, for you to confirm) and behaviour you wanted; see extract.facts_from_episodes. Behaviours
    already in the pack are not added twice. `behaviours=False` does only the teacher's part."""
    from . import extract
    if not episodes:
        raise ValueError("That isn't a Periscope capture: no periscope.trace/1 episodes in it.")
    if teacher is not None:
        ensure_reachable(teacher.base_url, "teacher")
    rep: dict = {}
    found = extract.behaviours_from_episodes(episodes, report=rep) if behaviours else []
    added = pack.add_behaviours(found, by="vision") if found else []
    if found:
        _say(log, f"{len(added)} behaviour(s) added from {len(episodes)} episode(s)"
                  + (f", {len(found) - len(added)} already in the pack" if len(found) > len(added) else ""))
    out = {"pack": pack.slug, "episodes": len(episodes), "behaviours_added": len(added),
           "behaviours_already_there": len(found) - len(added), "facts_proposed": 0, "facts_already_there": 0}
    if teacher is not None:
        _say(log, f"asking {describe_teacher(teacher)} which corrections were about facts")
        facts = extract.facts_from_episodes(episodes, teacher, report=rep)
        new, dup = _new_facts(pack, facts, "teacher")
        out.update(facts_proposed=len(new), facts_already_there=dup, corrections=rep.get("corrections", []))
        _say(log, f"{len(new)} fact(s) proposed from corrections")
    out["version"] = pack.version
    out["report"] = report_summary(rep)
    return out


def import_pdfs(pack: Pack, paths: list[str | Path], teacher: Teacher | None, use_vision: bool = True,
                max_facts: int = 40, verify: bool = True, propose: bool = True, max_pages: int = 200,
                log=None) -> dict:
    """Read each PDF page by page (each page shown to the teacher as an image when `use_vision` and a teacher is
    given, else its text layer; see extract.pages_from_pdf), keep the pages as a source of the pack, and, with a
    teacher and `propose`, have the teacher propose facts from them, each backed by a quote checked against its
    page. Facts are added as proposed: confirm the ones you want."""
    from . import extract
    paths = [Path(p).expanduser() for p in paths if str(p).strip()]
    if not paths:
        raise ValueError("Pick one or more PDFs.")
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError(f"No such PDF: {p}")
    if teacher is not None and (use_vision or propose):
        ensure_reachable(teacher.base_url, "teacher")
    rep: dict = {}
    files, total_new, total_dup = [], 0, 0
    for p in paths:
        _say(log, f"reading {p.name}" + (f" with {describe_teacher(teacher)}" if teacher is not None and use_vision
                                         else " (text layer)"))
        pages = extract.pages_from_pdf(p, teacher if use_vision else None, use_vision=use_vision, report=rep,
                                       max_pages=max_pages)
        read = dict(Counter(pg.get("read") for pg in pages))
        doc = pack.add_source(p.name, pages, by="periscope")
        entry = {"path": str(p), "doc": doc, "pages": len(pages), "read": read,
                 "pages_with_text": sum(1 for pg in pages if (pg.get("text") or "").strip())}
        if not entry["pages_with_text"]:
            rep.setdefault("notes", []).append(f"{p.name}: no text came out of it (a scan needs a teacher that can "
                                               f"read images)")
        if propose and teacher is not None and entry["pages_with_text"]:
            _say(log, f"{p.name}: {len(pages)} page(s) read; asking for facts")
            facts = extract.facts_from_pages(pages, teacher, p.name, max_facts=max_facts, verify=verify, report=rep)
            new, dup = _new_facts(pack, facts, "teacher")
            entry.update(facts_proposed=len(new), facts_already_there=dup)
            total_new += len(new)
            total_dup += dup
        files.append(entry)
    _say(log, f"{total_new} fact(s) proposed from {len(paths)} PDF(s)")
    return {"pack": pack.slug, "files": files, "facts_proposed": total_new, "facts_already_there": total_dup,
            "version": pack.version, "report": report_summary(rep)}


def import_text(pack: Pack, text: str, name: str, teacher: Teacher | None, max_facts: int = 40, verify: bool = True,
                log=None) -> dict:
    """Keep `text` (notes, a doc page, a chat you pasted) as a source named `name`, and with a `teacher` have it
    propose facts from it, each backed by a verbatim quote (checked here) and a yes/no check by the teacher
    (`verify`). Facts are added as proposed."""
    from . import extract
    if not (text or "").strip():
        raise ValueError("The text is empty.")
    name = (name or "").strip() or "note"
    if teacher is not None:
        ensure_reachable(teacher.base_url, "teacher")
    rep: dict = {}
    doc = pack.add_source(name, [{"part": 1, "text": text}], by="periscope")
    out = {"pack": pack.slug, "doc": doc, "chars": len(text), "facts_proposed": 0, "facts_already_there": 0}
    if teacher is None:
        rep.setdefault("notes", []).append("no teacher: the text was kept as a source, and no facts were proposed")
    else:
        _say(log, f"asking {describe_teacher(teacher)} for facts in {name} ({len(text)} characters)")
        facts = extract.facts_from_text(text, teacher, source=name, max_facts=max_facts, verify=verify, report=rep)
        new, dup = _new_facts(pack, facts, "teacher")
        out.update(facts_proposed=len(new), facts_already_there=dup)
        _say(log, f"{len(new)} fact(s) proposed from {name}")
    out["version"] = pack.version
    out["report"] = report_summary(rep)
    return out


class _BufferedPack(Pack):
    """A Pack whose writes are held in memory until `commit(pack)` replays them on the real one, so a job can look
    at what it would write before anything on disk changes. Every Pack write of a record file goes through
    `_write_jsonl`, and every pack.json write through `touch` (pack.py), so holding those two holds them all; reads
    see the held writes."""

    def __init__(self, path: Path):
        super().__init__(path)
        self._meta0 = json.loads(json.dumps(self.meta))
        self.pending: dict[str, list[dict]] = {}
        self.changes: list[tuple[str, str]] = []

    def _read_jsonl(self, rel: str) -> list[dict]:
        if rel in self.pending:
            return [dict(r) for r in self.pending[rel]]
        return super()._read_jsonl(rel)

    def _write_jsonl(self, rel: str, records: list[dict]):
        self.file(rel)                       # the same "inside the pack" check a real write makes
        self.pending[rel] = [dict(r) for r in records]

    def touch(self, by: str, what: str):
        self.meta["version"] = self.version + 1
        self.changes.append((by, what))

    def commit(self, pack: Pack):
        """Write what was held into `pack`: the record files, the pack.json fields that changed, and one history
        line (and version) per change, as if it had been done on `pack` directly."""
        for rel, records in self.pending.items():
            pack._write_jsonl(rel, records)
        fixed = ("version", "updated", "history")
        for k, v in self.meta.items():
            if k not in fixed and self._meta0.get(k) != v:
                pack.meta[k] = v
        for k in self._meta0:
            if k not in fixed and k not in self.meta:
                pack.meta.pop(k, None)
        for by, what in self.changes:
            pack.touch(by, what)


def _teacher_errors(rep: dict) -> list:
    return list((rep or {}).get("errors") or [])


def _errors_text(errors: list, shown: int = 3) -> str:
    parts = []
    for e in errors[:shown]:
        parts.append(f"{e.get('stage', '')}: {e.get('error', '')}".strip(": ") if isinstance(e, dict) else str(e))
    more = f" (and {len(errors) - shown} more)" if len(errors) > shown else ""
    return "; ".join(parts) + more


def _families(items: list[dict]) -> dict:
    return dict(Counter(it.get("family") for it in items))


def build_tests(pack: Pack, teacher: Teacher | None, seed: int = 1, control_frac: float = 0.1, log=None,
                force: bool = False) -> dict:
    """Write the pack's held-out test questions (tests/probes.jsonl) from its confirmed facts, and its regression
    set; see tests_build.build_tests. With no teacher, only the questions that can be made locally (cloze) are
    written.

    The new tests are built in memory first. If the teacher's replies had errors and the new tests are fewer than
    the pack's, or lose a kind of question it had (direct, paraphrase...), nothing is written and `NotWritten`
    says why: scorecards are only comparable on the same tests. `force=True` writes them anyway. Kinds of question
    lost without any error (building again with no teacher) are written, and a note names them."""
    from . import tests_build
    if teacher is not None:
        ensure_reachable(teacher.base_url, "teacher")
    rep: dict = {}
    _say(log, f"writing tests for {len(pack.facts())} confirmed fact(s)"
              + (f" with {describe_teacher(teacher)}" if teacher is not None else " without a teacher"))
    staged = _BufferedPack(pack.path)
    probes, regression = tests_build.build_tests(staged, teacher, seed=seed, control_frac=control_frac, report=rep)
    fams = _families(probes)
    old = pack.probes()
    old_fams = _families(old)
    lost = sorted(str(f) for f in old_fams if f not in fams)
    errors = _teacher_errors(rep)
    if errors and old and (len(probes) < len(old) or lost) and not force:
        raise NotWritten(
            f"The teacher's replies had {len(errors)} error(s) ({_errors_text(errors)}), and the new tests "
            f"({len(probes)} question(s)" + (f", without any {', '.join(lost)}" if lost else "") + f") would replace "
            f"the {len(old)} there now, so the old tests were kept. Check the teacher (python -m periscope.packs "
            f"teacher --check) and build them again, or write them anyway with --force (\"force\": true).",
            report_summary(rep))
    if lost:
        rep.setdefault("notes", []).append(f"tests: these kinds of question are gone now: {', '.join(lost)}"
                                           + (" (built without a teacher)" if teacher is None else ""))
    staged.commit(pack)
    _say(log, f"{len(probes)} probe(s) written: " + ", ".join(f"{n} {f}" for f, n in sorted(fams.items())))
    return {"pack": pack.slug, "probes": len(probes), "by_family": fams, "regression": len(regression),
            "controls": sorted(rep.get("controls") or []), "max_ngram_overlap": rep.get("max_ngram_overlap"),
            "version": pack.version, "report": report_summary(rep)}


def augment(pack: Pack, teacher: Teacher | None, n_per_fact: int = 24, seed: int = 0, recipe: str = "v1",
            facts_per_call: int = 4, log=None, force: bool = False) -> dict:
    """Write the pack's training text (usage/train.jsonl) from its confirmed facts, replacing what was there; see
    augment.usage_corpus. Control facts are held out (they are how a scorecard tells learned from generalised), and
    no item may repeat a test question. With no teacher, only the local casing variants are written.

    If the pack has no tests yet, the controls are worked out the way build_tests will pick them with its default
    seed, so building tests later holds out the same facts (a note says so).

    If the teacher's replies had errors and the new text has fewer items than the pack's, nothing is written and
    `NotWritten` says why (one overloaded reply mustn't throw away a good corpus); `force=True` writes it anyway."""
    from . import augment as aug
    from . import tests_build
    facts = pack.facts()
    if not facts:
        raise ValueError(f"The pack {pack.name!r} has no confirmed facts to write training text for: confirm some "
                         f"first.")
    rep: dict = {"notes": []}
    controls = tests_build.pack_controls(pack)
    if not controls and not pack.probes() and not pack.meta.get("controls"):
        controls = tests_build.pick_controls(facts)
        rep["notes"].append(f"the pack has no tests yet: held out {len(controls)} control fact(s) the way "
                            f"build-tests will pick them (seed 1, 10%)")
    train = tests_build.without_controls(facts, controls)
    if not train:
        raise ValueError("Every confirmed fact is a control (held out of training): add more facts.")
    if teacher is not None:
        ensure_reachable(teacher.base_url, "teacher")
    exclude = {p.get("question") for p in pack.probes() if p.get("question")}
    _say(log, f"writing training text for {len(train)} fact(s) ({len(facts) - len(train)} control(s) held out)"
              + (f" with {describe_teacher(teacher)}" if teacher is not None else " without a teacher"))
    items = aug.usage_corpus(train, teacher, recipe=recipe, seed=seed, n_per_fact=n_per_fact, exclude_texts=exclude,
                             facts_per_call=facts_per_call, report=rep)
    errors = _teacher_errors(rep)
    stored = len(pack.usage())
    if errors and len(items) < stored and not force:
        raise NotWritten(
            f"The teacher's replies had {len(errors)} error(s) ({_errors_text(errors)}), and the new training text "
            f"({len(items)} item(s)) is smaller than the {stored} there now, so the old text was kept. Check the "
            f"teacher (python -m periscope.packs teacher --check) and run it again, or write it anyway with --force "
            f"(\"force\": true).", report_summary(rep))
    pack.write_usage(items, by="periscope")
    fams = dict(Counter(it.get("family") for it in items))
    _say(log, f"{len(items)} training item(s) written")
    return {"pack": pack.slug, "items": len(items), "by_family": fams, "facts": len(train),
            "controls_held_out": len(facts) - len(train), "version": pack.version, "report": report_summary(rep)}


def model_fingerprint_id(model: str, cache_dir: str | Path | None = None) -> str:
    """A fingerprint id for `model`: the id itself if it already is one ("arch:12 hex"), else the fingerprint of
    the GGUF file at that path."""
    from . import fingerprint as fpm
    p = Path(model).expanduser()
    if p.is_file() or p.suffix == ".gguf":
        return fpm.fingerprint(p, cache_dir=cache_dir)["id"]
    return model


THINKING_WORDS = {"off": (False,), "on": (True,), "both": (False, True)}


def thinking_modes(value) -> tuple[bool, ...]:
    """What a request's "thinking" asks for, as the modes to score in: false / "off" -> (False,), true / "on" ->
    (True,), "both" -> (False, True), a list of those -> each once (also "true"/"false"). ValueError on anything
    else, so "off" can never turn thinking on."""
    if value is None:
        return (False,)
    if isinstance(value, bool):
        return (value,)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in THINKING_WORDS:
            return THINKING_WORDS[v]
        if v in ("true", "false"):
            return (v == "true",)
    elif isinstance(value, (list, tuple)) and value:
        modes = []
        for x in value:
            for m in thinking_modes(x):
                if m not in modes:
                    modes.append(m)
        return tuple(modes)
    raise ValueError(f'"thinking" must be false, true, "off", "on" or "both" (got {value!r})')


def condition_list(value, default=("closed", "retrieval")) -> tuple[str, ...]:
    """A request's "conditions" as a tuple: a list (["closed", "retrieval"]) or a comma-separated string
    ("closed" or "closed,retrieval"); None or empty gives `default`. ValueError on a condition evaluate.score
    doesn't know."""
    from .evaluate import CONDITIONS
    if value is None or value == "" or value == []:
        return tuple(default)
    if isinstance(value, str):
        parts = value.split(",")
    elif isinstance(value, (list, tuple)) and all(isinstance(c, str) for c in value):
        parts = list(value)
    else:
        raise ValueError(f'"conditions" must be a list like ["closed", "retrieval"] or a string like "closed" '
                         f'(got {value!r})')
    out = tuple(dict.fromkeys(c.strip() for c in parts if c.strip()))
    bad = [c for c in out if c not in CONDITIONS]
    if bad or not out:
        raise ValueError(f"conditions must be some of {', '.join(CONDITIONS)} (got {', '.join(bad) or value!r})")
    return out


def score(pack: Pack, target, conditions=("closed", "retrieval"), thinking=(False,), judge: Teacher | None = None,
          limit: int | None = None, parallel: int = 4, fingerprint: str | None = None, base_card: str | dict | None = None,
          cache_dir: str | Path | None = None, log=None) -> dict:
    """Test `target` (an evaluate.Target, or a dict of its fields) against the pack, closed-book and with retrieval,
    and save the scorecard into the pack; see evaluate.score. `fingerprint` is a fingerprint id or a GGUF path (it
    is fingerprinted); `base_card` a scorecard (or its id) of the base model, whose closed-book answers are the
    reference for locality questions. Returns the full scorecard."""
    from . import evaluate
    t = evaluate.Target.from_dict(target) if isinstance(target, dict) else target
    if not t.base_url:
        raise ValueError("The model to test needs a URL (target base_url), e.g. http://127.0.0.1:8080/v1")
    ensure_reachable(t.base_url, "target")
    if judge is not None:
        ensure_reachable(judge.base_url, "judge")
    if isinstance(base_card, str):
        base_card = find_scorecard(pack, base_card)
    fp = model_fingerprint_id(fingerprint, cache_dir) if fingerprint else None
    _say(log, f"scoring {t.model or 'the model'} at {evaluate.public_url(t.base_url)} against {pack.slug} "
              f"v{pack.version}")
    return evaluate.score(pack, t, conditions=conditions, thinking=thinking, judge=judge, parallel=parallel,
                          limit=limit, save=True, fingerprint=fp, base_card=base_card,
                          log=(lambda s: _say(log, s)))


# ====================================================================================================== compile and promote


def load_engine(model_path: str | Path, data: str | Path | None = None, log=None, timeout: float = 3600.0):
    """A Periscope engine with the model at `model_path` (a .gguf file) loaded, for compiling from a script or the
    command line. `data` is the engine's data folder (default $PERISCOPE_DATA or ~/.periscope): strands compiled
    here are kept there, so the Periscope app sees them and a later `promote` finds them."""
    from ..engine import Engine
    p = Path(model_path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"No such model file: {p}")
    E = Engine(str(Path(data).expanduser() if data else data_dir()))
    E.load(p.stem, str(p))
    t0, last = time.time(), None
    while E.status.get("state") == "loading":
        if E.status.get("msg") != last:
            last = E.status.get("msg")
            _say(log, f"loading {p.name}: {last}")
        if time.time() - t0 > timeout:
            raise TimeoutError(f"{p.name} was still loading after {timeout:.0f}s")
        time.sleep(0.05)
    if E.status.get("state") != "ready":
        raise RuntimeError(f"Couldn't load {p.name}: {E.status.get('msg')}")
    _say(log, E.status.get("msg") or f"{p.name} loaded")
    return E


def compile_pack(E, pack: Pack, cfg: dict | None = None, score: bool = True, judge: Teacher | None = None,
                 limit: int | None = None, job=None, log=None) -> dict:
    """Train the pack into the model loaded in engine `E` as a strand (compile_lora.compile_pack: a small LoRA
    delta on the projections the pack's accepted answers pull on, base weights frozen), then, when the pack has
    tests and `score` is on, score the base model and the compiled one against the pack (closed-book and retrieval
    for each) and say whether the compile is worth keeping (`verdict`). Nothing is merged into the weights here:
    that is `promote`. `cfg`: rank, alpha, steps, lr, beta, layers, max_len (see compile_lora.compile_pack)."""
    from . import compile_lora as cl
    if getattr(E, "model", None) is None:
        raise RuntimeError("No model is loaded: open one in Periscope first (or use the command line's "
                           "`compile PACK --model FILE.gguf`, which loads it).")
    if judge is not None:
        ensure_reachable(judge.base_url, "judge")
    notes = []
    with model_lock(E):         # training and scoring both use the one loaded model (and its live strand)
        res = cl.compile_pack(E, pack, cfg, job=job, log=lambda s: _say(log, s))
        out = {"pack": pack.slug, "model": E.model_name, "compiled": res, "scorecard": None, "verdict": None,
               "notes": notes}
        folder = Path(res["path"])
        if score and pack.probes():
            _say(log, "scoring the base model and the compiled one against the pack")
            with cl.local_server(E, job=job) as url:
                card = cl.score_compiled(pack, url, E.model_name, fingerprint=res.get("fingerprint"), judge=judge,
                                         limit=limit, log=lambda s: _say(log, s))
            _bind_scorecard(folder, card)
            res["scorecard_id"] = card.get("id")
            out["scorecard"] = brief_card(card)
            out["verdict"] = card.get("verdict")
            return out
        if score:
            notes.append("the pack has no tests, so the compile wasn't scored: run build-tests, then compile again "
                         "(a compile is only worth keeping if a scorecard says it helped)")
        else:
            notes.append("scoring was turned off, so nothing says whether this compile helped: compile again with "
                         "scoring before promoting it")
        if (folder / "scorecard.json").exists():
            (folder / "scorecard.json").unlink()
            notes.append(f"removed the scorecard an earlier compile into {E.model_name} left in {folder.name}/: it "
                         f"doesn't describe this compile")
    return out


def _bind_scorecard(folder: Path, card: dict):
    """Record in a compile's config.json which scorecard scored it (`scorecard_id`), and make sure the scorecard
    next to it is that one (compile_lora writes it there only while the pack version still matches)."""
    cfg_path = folder / "config.json"
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        cfg = {}
    cfg["scorecard_id"] = card.get("id")
    _write_text(cfg_path, json.dumps(cfg, indent=1, ensure_ascii=False, default=str))
    card_path = folder / "scorecard.json"
    try:
        there = json.loads(card_path.read_text(encoding="utf-8")).get("id")
    except (OSError, ValueError, AttributeError):
        there = None
    if there != card.get("id"):
        _write_text(card_path, json.dumps(card, indent=1, ensure_ascii=False, default=str))


def _write_text(path: Path, text: str):
    """Replace a file atomically (a crash leaves the old one or the new one, never half of either)."""
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def latest_compile(pack: Pack) -> dict | None:
    """The config.json of the pack's newest compile (compiled/*/lora/, legacy strand deltas left out): it records
    the model it was compiled into (`model`, `model_path`), the pack version, the strand and the training config."""
    best = None
    for c in pack.compiled():
        if c.get("compiler") != "lora":
            continue
        try:
            cfg = json.loads((Path(c["path"]) / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not cfg.get("legacy") and (best is None or str(cfg.get("created", "")) > str(best.get("created", ""))):
            best = cfg
    return best


def compiled_verdict(pack: Pack, model_name: str, path: str | None = None) -> dict | None:
    """The verdict of the pack's newest compile on the model named `model_name` (the one its strand now holds for
    that model), from that compile's compiled/<fingerprint>/lora/scorecard.json; None if that compile wasn't
    scored. A scorecard an earlier compile left behind doesn't count (see `scorecard_matches`): a recompile with
    scoring off is unscored, whatever the compile before it scored. `path`: the model's file, to tell it from another that
    has the same name."""
    best = None
    for c in pack.compiled():
        if c.get("compiler") != "lora":
            continue
        try:
            cfg = json.loads((Path(c["path"]) / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if not isinstance(cfg, dict) or cfg.get("model") != model_name or cfg.get("legacy"):
            continue
        its = cfg.get("model_path")
        if path and its and os.path.exists(its) and os.path.realpath(its) != os.path.realpath(path):
            continue
        if best is None or str(cfg.get("created", "")) > str(best[0].get("created", "")):
            best = (cfg, c.get("scorecard"))
    if best is None or not scorecard_matches(best[0], best[1]):
        return None
    return best[1].get("verdict") or None


def promote(E, pack: Pack, out_name: str, register: bool = True, force: bool = False, log=None, form: str | None = None) -> dict:
    """Make a compiled pack a permanent part of the model loaded in `E`: merge its strand into the weights and
    write a new GGUF (registered with Ollama as `out_name` unless `register=False`). For a model that is read from its
    file (all but the three families held in memory) an adapter is written instead, for llama-server --lora, and Ollama
    isn't used. `form`: "adapter" or "full", to have the other of the two. The original file is
    never changed. See compile_lora.promote.

    If the last scorecard of the pack's compile on this model said it isn't worth keeping, this refuses unless
    `force` (the scorecard, not the training loss, decides). A compile that was never scored is promoted, and the
    result notes it."""
    from ..gguf_io import ollama_program
    from . import compile_lora as cl
    out_name = (out_name or "").strip()
    if out_name.startswith("ollama:"):
        out_name = out_name[len("ollama:"):]
    if not out_name:
        raise ValueError("Name the new model (e.g. qwen3.5-godot).")
    if form not in (None, "adapter", "full"):
        raise ValueError(f'"form" must be "adapter" or "full" (got {form!r}).')
    form = form or ("adapter" if getattr(getattr(E, "model", None), "big", False) else "full")
    register = register and form == "full"                                             # an adapter isn't Ollama's
    if register and ollama_program() is None:
        raise RuntimeError("Ollama isn't installed (or not on PATH), so the new model can't be registered with it. "
                           "Install Ollama, or write just the GGUF (--no-register / \"register\": false).")
    if getattr(E, "model", None) is None:
        raise RuntimeError("No model is loaded: open the model the pack was compiled on first.")
    with model_lock(E):         # no compile may swap the strand between the verdict check and the merge
        verdict = compiled_verdict(pack, E.model_name, (getattr(E, "model_info", None) or {}).get("path"))
        if verdict is not None and not verdict.get("promote") and not force:
            raise RuntimeError(f"The last scorecard of {pack.slug} compiled on {E.model_name} says it isn't worth "
                               f"keeping (" + "; ".join(verdict.get("reasons") or []) + "). Promote it anyway with "
                               "--force (\"force\": true).")
        notes = [] if verdict is not None else [f"this compile on {E.model_name} was never scored against the pack"]
        _say(log, f"writing {pack.slug}'s strand for {E.model_name} as the adapter {out_name}" if
             form == "adapter" else f"merging {pack.slug}'s strand into {E.model_name} and writing {out_name}")
        res = cl.promote(E, pack, out_name, register=register, form=form)
    _say(log, f"wrote {res.get('path')}" + (f" and registered it with Ollama as {out_name}" if register else ""))
    return {"pack": pack.slug, "model": E.model_name, "name": out_name, "verdict": verdict, "notes": notes, **res}


# ====================================================================================================== inspection


def fingerprint_report(path: str | Path, against: str | Path | None = None, cache_dir: str | Path | None = None,
                       full: bool = False, refresh: bool = False) -> dict:
    """The fingerprint of the GGUF at `path` (see packs/fingerprint.py) and, with `against`, how the two models
    relate: {"fingerprint": {...}, "against": {...}, "lineage": {"lineage", "reason", "checks"}}. The bulky decoded
    weight sample is left out of what is returned (it is kept in the fingerprint cache)."""
    from . import fingerprint as fpm
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"No such model file: {p}")
    fp = fpm.fingerprint(p, cache_dir=cache_dir, full=full, refresh=refresh)
    out = {"fingerprint": _slim_fp(fp)}
    if against:
        q = Path(against).expanduser()
        if not q.is_file():
            raise FileNotFoundError(f"No such model file: {q}")
        other = fpm.fingerprint(q, cache_dir=cache_dir, full=full, refresh=refresh)
        out["against"] = _slim_fp(other)
        out["lineage"] = fpm.explain_lineage(fp, other)
    return out


def _slim_fp(fp: dict) -> dict:
    out = {k: v for k, v in fp.items() if k not in ("weights_sample", "sampled")}
    ws = fp.get("weights_sample")
    out["weights_sample"] = ({"tensors": [t.get("name") for t in ws.get("tensors") or []],
                              "values_per_tensor": ws.get("values_per_tensor")} if isinstance(ws, dict) else None)
    return out


_TOKENIZERS: dict[tuple, object] = {}
_TOK_LOCK = threading.Lock()


def _tokenizer_for(path: Path):
    """Periscope's tokenizer rebuilt from a GGUF's vocabulary (cached per file and modification time)."""
    from ..gguf_io import GGUFFile
    from ..tokenizer import make_tokenizer
    st = path.stat()
    key = (str(path.resolve()), st.st_mtime_ns, st.st_size)
    with _TOK_LOCK:
        tok = _TOKENIZERS.get(key)
    if tok is not None:
        return tok
    gf = GGUFFile.open(str(path))
    if "tokenizer.ggml.tokens" not in gf.reader.fields:
        raise ValueError(f"{path.name} has no tokenizer in it. Give the model's first GGUF file (the one with the "
                         f"vocabulary) as the tokenizer, or give token ids instead of text.")
    tok = make_tokenizer(gf)
    with _TOK_LOCK:
        if len(_TOKENIZERS) >= 4:      # a few models at most; a vocabulary can be large
            _TOKENIZERS.clear()
        _TOKENIZERS[key] = tok
    return tok


def engram_rows(model: str | Path, text: str | None = None, tokens: list[int] | None = None,
                tokenizer: str | Path | None = None, variants: bool = False) -> dict:
    """Which rows of a Qwen4 (qwen4exp) model's n-gram hash table ("engram") each token of `text` reads, computed
    exactly as llama.cpp does from the GGUF, without loading the model (packs/engram_addr.py).

    The text is tokenized with Periscope's tokenizer rebuilt from the GGUF (`tokenizer`: another GGUF to take the
    vocabulary from, e.g. the first shard of a split model; by default the model's first file), or pass `tokens`
    (ids) instead. No BOS is added (Qwen tokenizers add none). With `variants`, the text is also tried in its other
    casings (augment.casing_variants) and each is compared with the original: rows are addressed by exact token ids,
    so a fact written for "CharacterBody2D" is invisible to "characterbody2d" unless the rows overlap.

    Returns {"spec": the table's addressing summary, "text", "tokens": [{"pos", "id", "piece", "rows"}],
    "distinct_rows", "variants": [{"text", "tokens", "distinct_rows", "shared_rows", "overlap"}]}."""
    from . import engram_addr as ea
    if text is None and not tokens:
        raise ValueError("Give some text (or token ids) to address.")
    p = Path(model).expanduser()
    files, missing = ea.split_paths(p)
    files = [f for f in files if Path(f).is_file()]
    if not files:
        raise FileNotFoundError(f"No such model file: {p}")
    spec = ea.EngramSpec.from_gguf(str(p))
    tok = None
    if tokens is None or variants:
        tok = _tokenizer_for(Path(tokenizer).expanduser() if tokenizer else Path(files[0]))
    ids = [int(t) for t in tokens] if tokens else tok.encode(text)
    if not ids:
        raise ValueError("The text tokenized to nothing.")
    rows = ea.row_ids(spec, ids)
    out_tokens = [{"pos": i, "id": t, "piece": tok.decode([t]) if tok is not None else None,
                   "rows": rows[i].tolist()} for i, t in enumerate(ids)]
    base = {int(r) for r in rows.ravel()}
    out = {"spec": spec.summary(), "text": text, "tokens": out_tokens, "distinct_rows": len(base),
           "warnings": list(spec.warnings), "missing_files": list(missing)}
    if variants and text:
        from .augment import casing_variants
        vs = []
        for v in casing_variants(text)[1:]:
            vids = tok.encode(v)
            vrows = {int(r) for r in ea.row_ids(spec, vids).ravel()} if vids else set()
            shared = len(vrows & base)
            vs.append({"text": v, "tokens": vids, "distinct_rows": len(vrows), "shared_rows": shared,
                       "overlap": round(shared / max(1, len(vrows | base)), 4)})
        out["variants"] = vs
    return out


# ====================================================================================================== books


def _teacher_from(value, what: str) -> Teacher | None:
    """A Teacher from a request's {"base_url", "model", "api_key_env"} (None when absent or empty). ValueError,
    naming the field, when it isn't that shape: an API key is never taken from a request body, only the name of the
    environment variable that holds it."""
    if value in (None, "", {}):
        return None
    if isinstance(value, Teacher):
        return value
    if not isinstance(value, dict):
        raise ValueError(f'"{what}" must be an object such as {{"base_url": "http://127.0.0.1:11434/v1", "model": '
                         f'"qwen2.5vl:7b"}} (got {type(value).__name__})')
    bad = [k for k in ("base_url", "model", "api_key_env") if value.get(k) is not None and not isinstance(value[k], str)]
    if bad:
        raise ValueError(f'"{what}": {", ".join(bad)} must be text')
    url = str(value.get("base_url") or "").strip()
    if not url:
        raise ValueError(f'"{what}" needs a base_url, e.g. "http://127.0.0.1:11434/v1"')
    url = check_base_url(url, f'"{what}": the base_url')        # never quoted back: it may be a pasted key
    return Teacher(base_url=url, model=str(value.get("model") or "").strip(),
                   api_key_env=str(value.get("api_key_env") or "").strip())


def _book_reader_candidates(pack: Pack, settings: dict, use_teacher: bool) -> tuple[list, list[str]]:
    """The models that may read a book's pages when you name none, in the order they are tried: [(label, Teacher)]
    for the pack's "reader", Periscope's reader (settings.json "reader", only when someone saved one: an engine where
    nobody did offers exactly what it always has), the pack's "teacher" (resolved as every command resolves it: over
    Periscope's setting) and Periscope's Teacher setting (Vision's local API server when none is saved), each
    server-and-model once. With `use_teacher` False only the two readers. Also returns notes on entries that can't
    be used at all (a reader with no base_url)."""
    out, notes = [], []
    r = pack.meta.get("reader")
    if isinstance(r, dict):
        t = Teacher.from_dict(r)
        if t is None:
            notes.append("pack.json names a \"reader\" with no base_url, so it was skipped.")
        else:
            out.append(("the pack's reader", t))
    saved = stored_reader(settings)
    if saved:
        out.append(("Periscope's reader", Teacher(base_url=saved["base_url"], model=saved["model"],
                                                  api_key=saved["api_key"], api_key_env=saved["api_key_env"])))
    if use_teacher:
        if isinstance(pack.meta.get("teacher"), dict):
            out.append(("the pack's teacher", resolve_teacher(pack, None, settings)))
        out.append(("Periscope's teacher", resolve_teacher(None, None, settings)))
    seen, unique = set(), []
    for label, t in out:              # the pack's teacher is often the very same endpoint as the setting
        key = (str(t.base_url).rstrip("/"), t.model or "")
        if key not in seen:
            seen.add(key)
            unique.append((label, t))
    return unique, notes


_READER_LABELS = ("the pack's reader", "Periscope's reader")


def default_book_reader(pack: Pack, settings: dict | None = None, allow_hosted: bool = False,
                        use_teacher: bool = True) -> tuple[Teacher | None, str | None]:
    """The model that reads a book's pages when you name none: (reader, why), where `why` says which candidates were
    skipped and why (None when nothing was skipped).

    The candidates, in order: the pack's pack.json "reader", Periscope's reader (settings.json "reader": the one the
    Workshop and the Strands screen save, used only when someone saved one), the pack's "teacher", and Periscope's
    Teacher setting (settings.json; Vision's local API server when none is saved). The first one book pages may go
    to is used: an endpoint on this computer or your local network, and for a route of Vision's local API server only
    one Vision reports as private (books' privacy rule, which asks Vision). With `allow_hosted`, the first one at all
    (books then warns about a hosted one). With `use_teacher` False (--no-teacher), only the pack's own reader and
    Periscope's reader are candidates: Periscope's teacher is never handed pages the person asked not to send to a
    teacher.

    Who proposes the facts (import_books): a teacher chosen here also proposes them; when a reader is chosen (the
    pack's or Periscope's), `default_book_teacher` picks the teacher, and the reader proposes them only when no
    teacher may have the book's text.

    When none can be used: (None, why). The book's sections and code samples are still stored, with no facts proposed
    until you name a local reader."""
    _label, t, why = _pick_book_reader(pack, settings, allow_hosted, use_teacher)
    return t, why


def _pick_book_reader(pack: Pack, settings: dict | None, allow_hosted: bool,
                      use_teacher: bool) -> tuple[str | None, Teacher | None, str | None]:
    """default_book_reader's choice with its label: (label, reader, why), label being "the pack's reader",
    "Periscope's reader", "the pack's teacher" or "Periscope's teacher" (None with no reader)."""
    from . import books
    settings = engine_settings() if settings is None else settings
    candidates, skipped = _book_reader_candidates(pack, settings, use_teacher)
    chosen = None
    for label, t in candidates:
        if allow_hosted:
            chosen = (label, t)
            break
        pv = books._privacy(t)
        if pv["local"]:
            chosen = (label, t)
            break
        skipped.append(f"{label[0].upper()}{label[1:]} ({describe_teacher(t)}) wasn't given the book's pages: "
                       f"{pv.get('warning') or 'it is not on your machines.'}")
    if chosen is not None:
        label, t = chosen
        if not skipped:
            return label, t, None
        return label, t, " ".join(skipped) + f" Using {label} ({describe_teacher(t)}) instead."
    if not candidates and not skipped:
        return None, None, None      # --no-teacher and the pack names no reader: nothing to read pages with
    tail = (" Name a reader on your own machines (--reader-url / \"reader\", or Periscope's reader setting), or allow a "
            "hosted one (--allow-hosted / \"allow_hosted\": true).")
    if not use_teacher:
        tail = (" With --no-teacher (\"use_teacher\": false) Periscope's teacher isn't used; name a reader on your own "
                "machines with --reader-url / \"reader\".")
    return None, None, " ".join(skipped) + tail


def default_book_teacher(pack: Pack, settings: dict | None = None) -> tuple[Teacher | None, str | None]:
    """The model that proposes a book's facts when the import names no teacher and a reader (the pack's own, or
    Periscope's saved reader) reads its pages: (teacher, why). A reader is a vision model picked for reading pages;
    the facts are the teacher's job. The candidates, in order: the pack's "teacher" (resolved over Periscope's
    setting, as every command resolves it) and Periscope's Teacher setting; the first one the book's text may go to,
    by the rule book pages follow (on this computer or your local network; a route of Vision's local API server only
    when Vision reports it as private). `allow_hosted` doesn't widen this: it lets the reader the person was shown be
    hosted, never a second hosted model (name a teacher, --teacher-url / "teacher", for that).

    When none may have it: (None, why), and the reader proposes the facts, as it always did. `why` names the teachers
    skipped and the reason (None when nothing was skipped)."""
    from . import books
    settings = engine_settings() if settings is None else settings
    out = []
    if isinstance(pack.meta.get("teacher"), dict):
        out.append(("the pack's teacher", resolve_teacher(pack, None, settings)))
    out.append(("Periscope's teacher", resolve_teacher(None, None, settings)))
    skipped, seen = [], set()
    for label, t in out:
        key = (str(t.base_url).rstrip("/"), t.model or "")
        if key in seen:
            continue
        seen.add(key)
        pv = books._privacy(t)
        if pv["local"]:
            return t, (" ".join(skipped) + f" {label[0].upper()}{label[1:]} ({describe_teacher(t)}) proposes the "
                                           f"facts.") if skipped else None
        skipped.append(f"{label[0].upper()}{label[1:]} ({describe_teacher(t)}) wasn't given the book's text: "
                       f"{_reworded(pv.get('warning'), 'the book') or 'it is not on your machines.'}")
    return None, " ".join(skipped)


def import_books(pack: Pack, paths, reader=None, teacher=None, allow_hosted: bool = False,
                 max_sections: int | None = None, use_vision: bool = True, max_facts: int = 20, verify: bool = True,
                 settings: dict | None = None, log=None, use_teacher: bool = True) -> dict:
    """Read books you own into `pack` (books.import_book): every book is read first (a DRM-protected one, or one in a
    format that can't be read, stops the import before anything is written), then stored (its sections as a source,
    its code blocks in samples.jsonl, the pack marked as holding a personal copy), then the teacher proposes facts
    from each section, each with its book, chapter and page, for you to confirm.

    `paths`: a book (EPUB, PDF, a folder of page photos) or a list of them. `reader`, `teacher`: Teachers or
    {"base_url", "model"} dicts; with neither, `default_book_reader` chooses who reads the pages, and when that is a
    reader (the pack's own, or Periscope's saved reader) `default_book_teacher` chooses who proposes the facts (the
    reader only when no teacher may have the book's text). A reader named alone also proposes the facts. Book pages
    only go to a model on this computer or your local network unless `allow_hosted` (books' rule: the import is
    refused, naming the host). If the teacher stops answering, the books stay stored and the summary's
    `teacher_error` says so.

    `use_teacher` False (--no-teacher, "use_teacher": false): no facts are proposed (as max_sections=0), `teacher` is
    ignored, and only `reader`, the pack's own reader or Periscope's saved reader reads pages: Periscope's teacher
    setting is never used, so photos of pages with no reader are refused.

    Returns books.import_book's summary plus "pack", "version", "reader", "teacher" (who read the pages and who
    proposed facts, or null when no one did: "teacher" is null when no proposal ran) and "report"
    (report_summary)."""
    from . import books
    items = [paths] if isinstance(paths, (str, Path)) else list(paths or [])
    if not all(isinstance(p, (str, Path)) for p in items):
        raise ValueError("Book paths must be text: a file or folder path each")
    items = [str(p).strip() for p in items if str(p).strip()]
    if not items:
        raise ValueError("Pick one or more books: an EPUB, a PDF, or photos of pages (a folder, or .jpg/.png files).")
    for p in items:
        if not Path(p).expanduser().exists():
            raise FileNotFoundError(f"No such book file or folder: {p}")
    if not use_teacher:
        teacher, max_sections = None, 0
    reader = books._as_reader(reader)
    teacher = books._as_reader(teacher)
    skipped = None
    if reader is None and teacher is None:
        settings = engine_settings() if settings is None else settings
        label, reader, skipped = _pick_book_reader(pack, settings, allow_hosted, use_teacher)
        if reader is not None and use_teacher and label in _READER_LABELS:
            teacher, why = default_book_teacher(pack, settings)
            if teacher is None:
                teacher = reader
                why += f" {label[0].upper()}{label[1:]} ({describe_teacher(reader)}) proposes the facts too."
            if why:
                skipped = f"{skipped} {why.strip()}" if skipped else why.strip()
        if skipped:
            _say(log, skipped)
    if not use_teacher and reader is None and any(books._kind(i, "auto") == "scans" for i in books._book_inputs(items)):
        raise books.BookError("Photos or scans of pages need a vision reader to read them, and with no teacher "
                              "(--no-teacher, \"use_teacher\": false) Periscope's teacher isn't used for that. Name a "
                              "reader on your own machines: --reader-url URL --reader-model NAME (\"reader\": "
                              "{\"base_url\", \"model\"}). Nothing was read or written.")
    rep: dict = {}
    who = reader or teacher
    _say(log, f"reading {len(items)} book file(s) into {pack.slug}"
              + (f" with {describe_teacher(who)}" if who is not None else " (no reader: EPUBs and PDF text layers only)"))
    summary = books.import_book(pack, items, reader=reader, teacher=teacher, allow_hosted=allow_hosted,
                                max_sections=max_sections, report=rep, use_vision=use_vision, max_facts=max_facts,
                                verify=verify)
    if skipped:
        summary.setdefault("warnings", []).insert(0, skipped)
    if not use_teacher:     # books' "no teacher (and no local reader)" reads as a fault; here it was asked for
        said = ("No teacher was used (--no-teacher, \"use_teacher\": false), so no facts were proposed. The books' "
                "sections and code samples are stored; run the import again with a teacher to propose facts (what "
                "is done is kept).")
        for where in (summary.get("warnings") or [], rep.get("notes") or []):
            where[:] = [said if str(w).startswith("No teacher (and no local reader)") else w for w in where]
    _say(log, f"{summary['sections']} section(s) and {summary['samples_added']} new code sample(s) stored; "
              f"{summary['facts_added']} fact(s) proposed")
    from .evaluate import public_url
    proposed = max_sections != 0 and bool(summary.get("sections_done") or summary.get("sections_failed")
                                          or summary.get("teacher_error"))

    def who(role):          # books records each endpoint that was given pages (under "privacy"), and only those
        pv = (summary.get("privacy") or {}).get(role)
        return f"{pv.get('model') or 'the default model'} at {public_url(pv['url'])}" if pv and pv.get("url") else None
    return {"pack": pack.slug, **summary, "version": pack.version, "reader": who("reader"),
            "teacher": who("teacher") if proposed else None, "report": report_summary(rep)}


# ====================================================================================================== the official Godot docs


def docs_classes(value):
    """What `--classes` / "classes" asks seed_godot_docs for: None (or "", "curated") → the curated gameplay set;
    "all" → every class; a list, or one string of names separated by commas or spaces, as given. ValueError for
    anything else."""
    if value is None:
        return None
    if isinstance(value, str):
        v = value.strip()
        if v.lower() in ("", "curated", "default", "gameplay"):
            return None
        return "all" if v.lower() == "all" else v
    if isinstance(value, (list, tuple)) and all(isinstance(c, str) for c in value):
        names = [c.strip() for c in value if c.strip()]
        return names or None
    raise ValueError(f'"classes" must be "curated", "all", or class names (a list, or "A,B") (got {value!r})')


def seed_godot_docs(store: PackStore, version: str | None = None, classes=None, name: str | None = None,
                    refresh: bool = False, into_existing: bool = False, cache_dir: str | Path | None = None,
                    fetcher=None, log=None) -> dict:
    """Make, or bring up to date, the official-docs pack for a Godot version (godot_docs.seed_pack): facts from the
    class reference, the Godot 3 → 4 upgrade guides and the project upgrade tool, all confirmed (it is the official
    documentation) and quoting their source, plus rule-made test questions. No teacher, no model.

    `classes`: see `docs_classes`. `name`: default "Godot <major.minor> (official docs)". A same-named pack this
    module didn't make is only seeded into with `into_existing`. `refresh` downloads everything again instead of
    reading the cache (`cache_dir`, default ~/.cache/periscope/godot-docs). `fetcher(url)` replaces the download
    (tests serve fixture files with it).

    Returns {"slug", "name", "pack" (its summary), "version" (the pack's), "godot_version", the report's counters
    (facts_added, facts_already_there, facts_refreshed, facts_withdrawn, facts_edited_kept, probes...), "conflicts",
    "fetch" (what was found, missing and failed) and "report" (report_summary)}."""
    from . import godot_docs as GD
    version = str(version or GD.VERSION).strip()
    GD.minor(version)                               # ValueError for something that isn't a Godot version
    name = (name or "").strip() or f"Godot {GD.minor(version)} (official docs)"
    rep: dict = {}
    what = docs_classes(classes)
    which = "every class" if what == "all" else "the gameplay classes" if what is None else what
    _say(log, f"fetching the Godot {version} class reference ({which}), manual and upgrade tables")
    pack = GD.seed_pack(store, version=version, name=name, classes=what, fetcher=fetcher, report=rep,
                        cache_dir=cache_dir, refresh=refresh, into_existing=into_existing)
    out = {"slug": pack.slug, "name": pack.name, "pack": pack_summary(pack), "version": pack.version,
           "godot_version": version}
    for k in ("facts_added", "facts_already_there", "facts_refreshed", "facts_withdrawn", "facts_edited_kept",
              "facts_read_twice", "probes"):
        if k in rep:
            out[k] = rep[k]
    conflicts = rep.get("conflicts") or []
    out["conflicts"] = conflicts if isinstance(conflicts, list) else [conflicts]
    out["withdrawn_facts"] = list(rep.get("withdrawn_facts") or [])
    out["fetch"] = rep.get("fetch") or {}
    out["report"] = report_summary(rep)
    _say(log, f"{pack.name}: {out.get('facts_added', 0)} fact(s) added, {len(pack.facts())} confirmed in all")
    return out


# ====================================================================================================== Godot as the judge


def godot_status(version: str | None = None, godot: str | None = None) -> dict:
    """godot.godot_info (binary, version, available, error?) plus what installing would do: "wanted" (the release
    asked for), "min_version", "home" (where install_godot puts it) and "install_url" (or "install_error" when Godot
    has no official build for this computer)."""
    from . import godot as G
    version = version or G.DEFAULT_VERSION
    out = G.godot_info(godot, version)
    out.update(wanted=version, min_version=G.MIN_VERSION, home=str(G.godot_home(version)))
    try:
        out["install_url"] = G.release_url(version)
    except G.GodotError as e:
        out["install_url"], out["install_error"] = None, str(e)
    return out


def install_godot(version: str | None = None, force: bool = False, log=None, downloader=None) -> dict:
    """Download the official Godot release for this computer into ~/.periscope/godot/<version>/ (godot.install_godot;
    a working copy already there is kept unless `force`) and return godot_status for it."""
    from . import godot as G
    version = version or G.DEFAULT_VERSION
    _say(log, f"getting Godot {version} for this computer")
    binary = G.install_godot(version, force=force, downloader=downloader)
    _say(log, f"Godot {version} is at {binary}")
    return godot_status(version, binary)




def godot_extends_hint(value) -> str | None:
    """The `extends` hint for godot_check (--extends, a request's "extends"): None when absent or empty, else "auto",
    a class name or a quoted res:// path without a ".." part, stripped (godot.valid_extends_hint's rule, so the CLI,
    the route and the checker agree). ValueError for anything else. The hint is pasted into the script as `extends
    <hint>`, so a newline in it would add lines of code, and code that runs as the script loads (a `static var`
    initialiser) runs even when Godot only checks the script; a path that leaves the project names a file Godot would
    load unread. The risky-call screen only sees "code"."""
    from . import godot as G
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f'"extends" must be text (got {type(value).__name__})')
    try:
        return G.valid_extends_hint(value)
    except ValueError as e:
        raise ValueError('"extends"' + str(e)[len("extends_hint"):]) from None


def godot_check(code: str, godot: str | None = None, extends_hint: str | None = None, fragment=False,
                lenient: bool = False, timeout: float | None = None, allow_risky: bool = False) -> dict:
    """Does Godot accept this script (godot.check_script)? A thin layer so the CLI and the route check alike.
    `extends_hint` must be "auto", a class name or a quoted res:// path (see `godot_extends_hint`), else ValueError
    before Godot runs."""
    from . import godot as G
    if not isinstance(code, str):
        raise ValueError(f'"code" must be text (got {type(code).__name__})')
    if not code.strip():
        raise ValueError("Give the GDScript to check.")
    hint = godot_extends_hint(extends_hint)
    return G.check_script(code, godot=godot, extends_hint=hint, timeout=timeout or G.DEFAULT_TIMEOUT,
                          fragment=fragment, lenient=lenient, allow_risky=allow_risky)


def godot_task(task_id: str) -> dict:
    """A behaviour test's spec (godot.load_task); NotFound naming the tasks there are when there is no such task."""
    from . import godot as G
    try:
        return G.load_task(str(task_id or ""))
    except KeyError as e:
        raise NotFound(e.args[0] if e.args else f"No Godot task {task_id!r}") from None


def godot_run(task_id: str, code: str, godot: str | None = None, timeout: float | None = None,
              allow_risky: bool = False) -> dict:
    """Run a behaviour test on a script (godot.run_task), with the failed checks in words under "feedback"."""
    from . import godot as G
    task = godot_task(task_id)
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Give the script to run.")
    res = G.run_task(task["id"], code, godot=godot, timeout=timeout or G.DEFAULT_TIMEOUT, allow_risky=allow_risky)
    res["feedback"] = G.feedback_text(task, res)
    return res


def verify_code(pack: Pack, godot: str | None = None, timeout: float | None = None, log=None) -> dict:
    """Check every piece of GDScript in the pack with Godot (godot.verify_pack_code): fenced code in facts and
    behaviours, and the code samples books left in samples.jsonl. The verdicts are written into the records;
    nothing is demoted. Returns {"pack", "version", "godot_version", "counts", "items" (every part Godot rejected,
    with its errors), "stale", "report"}."""
    from . import godot as G
    rep: dict = {}
    _say(log, f"checking the GDScript in {pack.slug} with Godot")
    G.verify_pack_code(pack, godot=godot, report=rep, timeout=timeout or G.DEFAULT_TIMEOUT)
    c = rep.get("counts") or {}
    _say(log, f"{c.get('blocks', 0)} block(s): {c.get('blocks_ok', 0)} ok, {c.get('blocks_with_errors', 0)} with "
              f"errors" + (f", {c['blocks_refused']} not run (risky calls)" if c.get("blocks_refused") else ""))
    return {"pack": pack.slug, "version": pack.version, "godot_version": rep.get("version"), "counts": dict(c),
            "items": list(rep.get("items") or []), "stale": rep.get("stale", 0), "report": report_summary(rep)}


def godot_generator(spec=None, pack: Pack | None = None, override: dict | None = None, settings: dict | None = None):
    """Who writes the candidate scripts for teach_godot: the model server `spec` names ({"base_url", "model",
    "api_key_env"}: your own model, through godot.TargetGenerator, with thinking off), else the teacher
    (resolve_teacher with `override`). Returns (generator, its base URL)."""
    from . import evaluate
    from . import godot as G
    t = _teacher_from(spec, "generator")
    if t is not None:
        target = evaluate.Target(base_url=t.base_url, model=t.model, api_key_env=t.api_key_env)
        return G.TargetGenerator(target), t.base_url
    teacher = resolve_teacher(pack, override, settings)
    return teacher, teacher.base_url


def teach_godot(pack: Pack, task_id: str, generator, n: int = 4, temperature: float = 0.7, seed: int | None = 0,
                reference_fallback: bool = False, godot: str | None = None, timeout: float | None = None,
                system: str | None = None, log=None) -> dict:
    """Godot as the judge of what to teach (godot.verified_behaviours): ask `generator` (a Teacher, or your own model
    through godot.TargetGenerator) for `n` scripts for a behaviour test (camera-relative WASD, 2D up is -Y, forward
    is -Z...), let Godot run each, and add every passing script to the pack as a confirmed behaviour, paired with a
    failing one as the rejected answer. Nothing is added when nothing passes (unless `reference_fallback`).

    The generator is checked to be answering first. Returns verified_behaviours' report (passed, failed, refused,
    no_code, generator_errors, duplicates, most_failed, added, pairs, candidates...) with "pack" and "version", the
    dropped items summarised by report_summary under "report"."""
    from . import godot as G
    task = godot_task(task_id)
    url = getattr(generator, "base_url", None) or getattr(getattr(generator, "target", None), "base_url", None)
    if url:
        ensure_reachable(url, "generator")
    rep: dict = {}
    _say(log, f"asking {getattr(generator, 'model', '') or 'the generator'} for {n} script(s) for {task['id']} "
              f"({task.get('title', '')}); Godot judges each")
    G.verified_behaviours(pack, task["id"], generator, n=n, temperature=temperature, godot=godot, report=rep,
                          seed=seed, system=system, reference_fallback=reference_fallback,
                          timeout=timeout or G.DEFAULT_TIMEOUT)
    out = {k: v for k, v in rep.items() if k not in ("counts", "dropped", "dropped_by_reason", "errors", "notes")}
    out.update(pack=pack.slug, version=pack.version, report=report_summary(rep))
    _say(log, f"{out.get('passed', 0)} passed, {out.get('failed', 0)} failed; {len(out.get('added') or [])} "
              f"behaviour(s) added")
    return out


# ====================================================================================================== variants and packs


def variants_listing(store: PackStore | None = None) -> list[dict]:
    """variant.list_variants, each entry with what the app's Workshop screen reads added: "model" ({name, path} of
    the base file), "model_path", "verdict" (the newest build's), "kept" (for a local-lora variant: whether that build
    kept its adapter; for an external-lora one, see variant.list_variants) and "outputs" (the newest build's files: gguf,
    adapter, ollama, modelfile, llama_server, note; empty when it made none)."""
    from . import variant as V
    out = []
    for v in V.list_variants(store):
        base = v.get("base") or {}
        last = v.get("last") if isinstance(v.get("last"), dict) else {}
        out.append({**v, "model": {"name": base.get("name"), "path": base.get("path")}, "model_path": base.get("path"),
                    "verdict": last.get("verdict"),
                    "kept": bool(last.get("promoted")) if last.get("method") == V.LOCAL else v.get("kept"),
                    "outputs": {k: last[k] for k in ("gguf", "adapter", "ollama", "modelfile", "llama_server", "note")
                                if last.get(k)}})
    return out


def explain_variant(plan: dict, teacher: Teacher | None = None, allow_hosted: bool = False,
                    check: bool = True) -> dict:
    """A variant plan (variant.plan) as step-by-step instructions written by `teacher` (variant.explain), for the CLI's
    `variant explain` and POST /variants/explain alike: {"text", "source": "teacher" | "summary", "error", "warning",
    "refused", "missing_commands"}. Without a teacher, or when it fails, the text is the plan's own summary.

    - `check`: a teacher that isn't answering is found in a second (why_unreachable) and the summary is returned, with
      "error" saying so, instead of waiting out retries.
    - A private plan (built from personal copies of books: it names the books and your files) is sent only to a
      teacher on your machines, judged as books judges a reader of book pages (books._privacy): a non-local URL, a
      local gateway serving a hosted model name, and a route of Vision's local API server that Vision doesn't report
      as private are all outside your machines. Such a plan is not sent unless `allow_hosted`: the summary is
      returned with "refused": true and "error" saying why. (variant.explain on its own judges by the URL and model
      name alone, which takes any Vision route with an ordinary name as local.)
    - A plan that isn't private is sent wherever the teacher is, with a "warning" when that is off your machines."""
    from . import books
    from . import variant as V
    rep: dict = {}
    if teacher is not None and check:
        why = why_unreachable(teacher.base_url)
        if why:
            text = V.explain(plan, None, rep)
            rep.update(error=unreachable_message(teacher.base_url, why), source="summary")
            return {"text": text, **rep}
    pv = books._privacy(teacher) if teacher is not None else None
    if pv is not None and not pv["local"] and plan.get("private") and not allow_hosted:
        text = V.explain(plan, None, rep)
        rep.update(source="summary", refused=True,
                   error=(f"Not sent: this plan is private (built from personal copies of books; it names them and "
                          f"your files), and the teacher ({describe_teacher(teacher)}) is outside your machines: "
                          f"{pv.get('warning') or 'it is not on this computer or your local network.'} Use a teacher "
                          f"on your own machines, or allow a hosted one (--allow-hosted / \"allow_hosted\": true) to "
                          f"send it anyway."))
        return {"text": text, **rep}
    text = V.explain(plan, teacher, rep, allow_hosted=allow_hosted)
    if pv is not None and not pv["local"] and not rep.get("warning") and rep.get("source") == "teacher":
        rep["warning"] = ("The plan (file paths, pack names" + (", book titles" if plan.get("private") else "")
                          + f") went to a teacher outside your machines: {pv.get('warning') or describe_teacher(teacher)}")
    elif pv is not None and pv["local"] and (pv.get("vision_route") or {}).get("private") and rep.get("warning") \
            and "Vision's local API server" in rep["warning"]:
        rep["warning"] = None        # Vision vouched for the route: variant.explain's "check where it goes" is moot
    return {"text": text, **rep}


DELETE_WINDOW_SECONDS = 600     # a pack made this recently (and still empty) counts as just made, even if changed


def _created_ago(pack: Pack) -> float | None:
    """Seconds since pack.json's "created" (None when it is missing or can't be read)."""
    try:
        made = _dt.datetime.fromisoformat(str(pack.meta.get("created") or "").replace("Z", "+00:00"))
    except ValueError:
        return None
    if made.tzinfo is None:
        made = made.replace(tzinfo=_dt.timezone.utc)
    return (_dt.datetime.now(_dt.timezone.utc) - made).total_seconds()


def delete_pack_if_empty(store: PackStore, pack: Pack) -> dict:
    """Remove a pack that holds nothing yet and was only just made: a pack made for a book that was then refused
    (DRM, a hosted reader), so the refusal leaves your packs as they were. Refused with PermissionError:

    - anything in it besides pack.json (a fact, behaviour, source, code sample, test, scorecard, training text,
      compiled artefact, or any other non-empty file);
    - a pack that isn't just made: changed since it was created (version above 1, or history beyond "created") and
      created more than DELETE_WINDOW_SECONDS ago. A pack you set up (description, teacher, reader, tags) but haven't
      filled yet keeps its settings.

    Such packs are deleted by hand, never over HTTP."""
    held = []
    for p in sorted(pack.path.rglob("*")):
        if p.is_file() and p.name != "pack.json" and p.stat().st_size > 0:
            held.append(str(p.relative_to(pack.path)))
    if held:
        shown = ", ".join(held[:5]) + (f" and {len(held) - 5} more" if len(held) > 5 else "")
        raise PermissionError(f"{pack.name!r} isn't empty ({shown}), so it wasn't deleted. Only a pack that holds "
                              f"nothing yet is deleted here; remove {pack.path} yourself if you mean it.")
    hist = [h for h in (pack.meta.get("history") or []) if isinstance(h, dict)]
    untouched = pack.version <= 1 and all(h.get("what") == "created" for h in hist)
    ago = _created_ago(pack)
    if not untouched and (ago is None or ago > DELETE_WINDOW_SECONDS):
        raise PermissionError(f"{pack.name!r} holds nothing yet, but it was set up (version {pack.version}, changed "
                              f"since it was made on {pack.meta.get('created') or 'an unknown date'}), so it wasn't "
                              f"deleted. Only a pack just made is deleted here; remove {pack.path} yourself if you mean "
                              f"it.")
    store.delete(pack.slug)
    return {"deleted": True, "slug": pack.slug, "path": str(pack.path)}


# ====================================================================================================== the Godot tiers
# The manual's best practices, the official demo projects, the game-feel catalog, the suite's own reference answers,
# strict typing and lint: each a thin layer over its module (godot_manual, godot_demos, game_feel, suite_seed,
# godot_strict, godot_lint) returning a plain JSON-ready summary, so the CLI and the routes say the same thing.


def name_list(value, what: str) -> list[str] | None:
    """A request's list of names ("packs", "tasks", "pages", "demos"): a list of text, or one string of names
    separated by commas. None, "" or [] gives None (the module's default). ValueError naming the field for anything
    else, or for a list holding something that isn't text."""
    if value is None:
        return None
    if isinstance(value, str):
        names = [v.strip() for v in value.split(",") if v.strip()]
    elif isinstance(value, (list, tuple)) and all(isinstance(v, str) for v in value):
        names = list(dict.fromkeys(v.strip() for v in value if v.strip()))
    else:
        raise ValueError(f'"{what}" must be a list of names like ["a", "b"] or one string like "a,b" (got {value!r})')
    return names or None


def _picked(rep: dict, keys) -> dict:
    """The keys of a module's report worth returning as they are (top-level first, else its counters)."""
    out = {}
    counts = rep.get("counts") or {}
    for k in keys:
        if k in rep:
            out[k] = rep[k]
        elif k in counts:
            out[k] = counts[k]
    return out


def seed_godot_manual(store: PackStore, version: str | None = None, pages=None, *, name: str | None = None,
                      discover: bool = False, refresh: bool = False, into_existing: bool = False, seed: int = 1,
                      control_frac: float = 0.1, max_rules: int | None = None, store_sources: bool = True,
                      check: bool = True, fetcher=None, cache_dir: str | Path | None = None, log=None) -> dict:
    """Read the Godot manual's best-practice pages into the official-docs pack (godot_manual.seed_manual): facts
    from its notes, naming tables and rule sentences, rule-made probes, and its code samples, checked by Godot when
    one is found (`check=False`, or no Godot here: stored "unchecked", and a note says so). No teacher, no model.

    `pages`: manual paths (default godot_manual.DEFAULT_PAGES); `discover` also reads every best-practices page the
    manual lists. A same-named pack Godot's docs didn't make is only seeded into with `into_existing`. `name`:
    default "Godot <major.minor> (official docs)", the pack seed_godot_docs makes.

    Returns {"slug", "name", "pack" (its summary), "version" (the pack's), "godot_version", "summary_line", the
    report's counters (facts_added, facts_already_there, facts_refreshed, facts_restored, facts_withdrawn,
    facts_edited_kept, samples_added, samples_checked, samples_flagged_godot3, sources_stored, probes),
    "withdrawn_facts", "pages" (per page: facts, samples, rules over the cap), "fetch", "checked" (whether Godot
    checked the samples) and "report" (report_summary)}."""
    from . import godot_docs as GD
    from . import godot_manual as GM
    version = str(version or GM.VERSION).strip()
    GD.minor(version)                               # ValueError for something that isn't a Godot version
    name = (name or "").strip() or f"Godot {GD.minor(version)} (official docs)"
    rep: dict = {}
    checker = None                                  # seed_manual's default: the real Godot, when one is found
    if not check:
        checker = False
    elif GM.godot_checker() is None:
        checker = False
        rep.setdefault("notes", []).append("no Godot was found here, so the manual's code samples were stored "
                                           "unchecked (install one with `godot install`, then seed again to check "
                                           "them)")
    _say(log, f"reading the Godot {version} manual's best practices into {name!r}"
              + ("" if checker is None else " (code samples not checked by Godot)"))
    pack = GM.seed_manual(store, version=version, pages=pages, fetcher=fetcher, report=rep, checker=checker, name=name,
                          cache_dir=cache_dir, seed=seed, control_frac=control_frac,
                          max_rules=GM.MAX_RULES_PER_PAGE if max_rules is None else max_rules,
                          store_sources=store_sources, discover=discover, refresh=refresh,
                          into_existing=into_existing)
    out = {"slug": pack.slug, "name": pack.name, "pack": pack_summary(pack), "version": pack.version,
           "godot_version": version, "summary_line": GM.summary_line(pack)}
    out.update(_picked(rep, ("facts_added", "facts_already_there", "facts_refreshed", "facts_restored",
                             "facts_withdrawn", "facts_edited_kept", "facts_read_twice", "samples_added",
                             "samples_checked", "samples_flagged_godot3", "sources_stored", "probes")))
    out["withdrawn_facts"] = list(rep.get("withdrawn_facts") or [])
    out["pages"] = rep.get("pages") or {}
    out["fetch"] = rep.get("fetch") or {}
    out["checked"] = checker is None
    out["report"] = report_summary(rep)
    _say(log, out["summary_line"])
    return out


def import_godot_demos(store: PackStore, pack: Pack | None = None, version: str | None = None, demos=None, *,
                       ref: str | None = None, name: str | None = None, verify: bool = True, reverify: bool = False,
                       refresh: bool = False, jobs: int | None = None, max_behaviour_lines: int | None = None,
                       fetcher=None, cloner=None, dest=None, log=None) -> dict:
    """Import Godot's official demo projects (godot_demos.import_demos) into `pack`, or into the pack called `name`
    in `store` (default "Godot <major.minor> (official demos)", made if it isn't there): every script and shader as
    a sample, checked by Godot in its own project when `verify` (GodotNotFound before anything is fetched when there
    is no Godot), plus facts and behaviours. `demos`: None (the curated set), "all", or demo names/paths. A `ref` of
    another Godot major version, and a request where no demo is a Godot 4 project, raise godot_demos.DemoError with
    the reason.

    Returns import_demos' summary (ref, commit, demos, refused [{demo, why}], scripts_ok / _error / _unchecked /
    _unfinished, samples_added, facts_added, behaviours_added, behaviours_rejected_by_godot, behaviours_restored,
    behaviours_requests_rewritten, behaviours_duplicates_set_aside, failing, godot3_flags...) with "slug", "name",
    "version" (the pack's, after the import) and "report" (report_summary) added."""
    from . import godot_demos as GDm
    version = str(version or GDm.VERSION).strip()
    GDm.minor(version)
    rep: dict = {}
    which = "the curated demos" if demos is None else "every demo" if demos == "all" else ", ".join(
        demos if isinstance(demos, list) else [str(demos)])
    _say(log, f"fetching Godot's demo projects for {version} ({which})"
              + ("; Godot checks every script in its own project" if verify else "; not checked by Godot"))
    kw = {k: v for k, v in (("ref", ref), ("dest", dest), ("cloner", cloner), ("jobs", jobs)) if v is not None}
    if max_behaviour_lines is not None:
        kw["max_behaviour_lines"] = max_behaviour_lines
    res = GDm.import_demos(pack if pack is not None else store, version=version, demos=demos, verify=verify,
                           report=rep, fetcher=fetcher, store=store, name=name, reverify=reverify, refresh=refresh,
                           **kw)
    out = {k: v for k, v in res.items() if k not in ("counts", "dropped", "dropped_by_reason", "errors", "notes")}
    target = pack if pack is not None else next(
        (p for p in store.list() if p.name == ((name or "").strip() or GDm.pack_name(version))), None)
    if target is not None:
        _reload(target)
        out.update(slug=target.slug, name=target.name, version=target.version)
    out["report"] = report_summary(rep)
    _say(log, f"{len(out.get('demos') or [])} demo(s) imported: {out.get('samples_added', 0)} new sample(s), "
              f"{out.get('behaviours_added', 0)} behaviour(s) added, {len(out.get('refused') or [])} refused")
    return out


def seed_game_feel(store: PackStore, name: str | None = None, confirm: bool = False, with_references: bool = True,
                   seed: int = 1, control_frac: float = 0.1, timeout: float | None = None, log=None) -> dict:
    """Make, or bring up to date, the "Game feel & 3Cs" pack (game_feel.seed_pack): one fact per catalog entry
    (proposed unless `confirm`, or Godot just judged its task's references as the suite says), probes, and with
    `with_references` the Godot suite's reference answers for the feel tasks as behaviours (judged by Godot when one
    is found; proposed otherwise, with the reason).

    Returns {"slug", "name", "pack", "version", "summary_line", "facts_added", "facts_updated", "facts_unchanged",
    "confirmed", "proposed" ([{id, reason}]), "reopened", "kept_your_edits", "left_rejected", "already_in_pack",
    "tasks", "tasks_missing", "references" (suite_seed's report, or None), "probes", "controls", "report"}."""
    from . import game_feel as GF
    name = (name or "").strip() or GF.PACK_NAME
    rep: dict = {}
    _say(log, f"seeding {name!r} from the game-feel catalog" + (" with the Godot suite's reference answers"
                                                                if with_references else ""))
    pack = GF.seed_pack(store, name=name, confirm=confirm, report=rep, with_references=with_references, seed=seed,
                        control_frac=control_frac, timeout=timeout)
    out = {"slug": pack.slug, "name": pack.name, "pack": pack_summary(pack), "version": pack.version,
           "summary_line": GF.summary_line(pack)}
    out.update(_picked(rep, ("facts_added", "facts_updated", "facts_unchanged", "added", "updated", "confirmed",
                             "proposed", "reopened", "kept_your_edits", "left_rejected", "already_in_pack", "tasks",
                             "tasks_missing", "references", "probes", "controls")))
    out["report"] = report_summary(rep)
    _say(log, out["summary_line"])
    return out


def game_feel_checklist(topic: str | None = None) -> dict:
    """The game-feel review checklist (game_feel.checklist) as {"text", "topic", "topics": [{id, title}]};
    ValueError naming the topics for one that doesn't exist."""
    from . import game_feel as GF
    topic = (topic or "").strip() or None
    return {"text": GF.checklist(topic), "topic": topic,
            "topics": [{"id": t[0], "title": t[1]} for t in GF.TOPICS]}


def seed_godot_references(pack: Pack, tasks=None, verify: bool = True, timeout: float | None = None,
                          godot: str | None = None, log=None) -> dict:
    """The Godot suite's own reference answers as behaviours in `pack` (suite_seed.seed_reference_behaviours): for
    each task, the good script (and every alternate) as the accepted answer, the usual mistake as the rejected one,
    confirmed only when Godot passed the one and failed the other (`verify`; with no Godot everything new is proposed,
    and the report says why). `tasks`: task ids (default: the whole suite).

    Returns suite_seed's report (godot_version, verified, why_not_verified, added, updated, unchanged, confirmed,
    proposed [{id, reason}], kept_verified, kept_confirmed, kept_feedback, left_rejected, already_in_pack, skipped,
    suite_problems, tasks) with "pack", "version" and "report" (report_summary)."""
    from . import godot as G
    from . import suite_seed
    rep: dict = {}
    _say(log, f"adding the Godot suite's reference answers to {pack.slug}"
              + (f" for {', '.join(tasks)}" if tasks else "") + ("; Godot judges each" if verify else
                                                                 "; not run through Godot"))
    suite_seed.seed_reference_behaviours(pack, task_ids=tasks, godot=godot, verify=verify, report=rep,
                                         timeout=timeout or G.DEFAULT_TIMEOUT)
    out = {k: v for k, v in rep.items() if k not in ("counts", "dropped", "dropped_by_reason", "errors", "notes")}
    out.update(pack=pack.slug, version=pack.version, report=report_summary(rep))
    _say(log, f"{len(out.get('added') or [])} added, {len(out.get('updated') or [])} updated; "
              f"{len(out.get('confirmed') or [])} confirmed, {len(out.get('proposed') or [])} proposed")
    return out


def godot_check_strict(code: str, level: str = "typed", warn: dict | None = None, godot: str | None = None,
                       extends_hint: str | None = None, fragment=False, timeout: float | None = None,
                       allow_risky: bool = False) -> dict:
    """Does Godot accept this script with typing (level "typed"), most warnings ("all") or Godot's defaults ("off")
    enforced (godot_strict.check_strict)? `warn` sets single warnings on top ({name: 0 ignore | 1 list | 2 fail}).
    The level, the warning names and the extends hint are checked before Godot runs (ValueError). Returns
    check_strict's result ("ok", "errors" with hints, "warnings", "strict") plus "summary" (godot_strict.summary)."""
    from . import godot as G
    from . import godot_strict as GS
    if not isinstance(code, str):
        raise ValueError(f'"code" must be text (got {type(code).__name__})')
    if not code.strip():
        raise ValueError("Give the GDScript to check.")
    if level not in GS.LEVELS_ORDER:
        raise ValueError(f'"strict" must be one of {", ".join(GS.LEVELS_ORDER)} (got {level!r})')
    if warn is not None and not isinstance(warn, dict):
        raise ValueError(f'"warn" must be an object such as {{"unused_variable": 2}} (got {warn!r})')
    GS.strict_settings(level, warn)                 # unknown warning names and levels fail here, before Godot runs
    hint = godot_extends_hint(extends_hint)
    res = GS.check_strict(code, godot=godot, extends_hint=hint, timeout=timeout or G.DEFAULT_TIMEOUT, level=level,
                          settings=warn, fragment=fragment, allow_risky=allow_risky)
    res["summary"] = GS.summary(res)
    return res


_CLASS_NAME = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")


def godot_lint(code: str, base: str | None = None, rules=None) -> dict:
    """Static Godot 4 mistakes in a script, without Godot (godot_lint.lint): {"findings": [{line, rule, severity,
    message, hint}], "counts": {error, warning, info}, "has_errors", "text" (each finding and its fix, as a model's
    feedback)}. `base`: the class a snippet without `extends` extends (a class name). `rules`: only these rules."""
    from . import godot_lint as GL
    if not isinstance(code, str):
        raise ValueError(f'"code" must be text (got {type(code).__name__})')
    if base is not None and (not isinstance(base, str) or not _CLASS_NAME.fullmatch(base.strip())):
        raise ValueError(f'"base" must be a class name such as CharacterBody2D (got {base!r})')
    findings = GL.lint(code, base=base.strip() if base else None, rules=rules)
    return {"findings": findings, "counts": GL.counts(findings), "has_errors": GL.has_errors(findings),
            "text": GL.format_findings(findings)}


def lint_base(extends_hint: str | None) -> str | None:
    """The class an `extends` hint names, for godot_lint's `base` (None for "auto" or a res:// path)."""
    h = (extends_hint or "").strip()
    return h if h and h != "auto" and _CLASS_NAME.fullmatch(h) else None


def lint_pack(pack: Pack, write: bool = True, log=None) -> dict:
    """Lint every piece of GDScript in the pack's samples and behaviours (godot_lint.lint_pack) and, with `write`,
    record the findings in them (nothing is dropped or demoted). Returns {"pack", "version", "written", "counts",
    "by_rule", "items" (every record with findings), "accepted_with_errors", "rejected_flagged", "lint_version",
    "report"}."""
    from . import godot_lint as GL
    rep: dict = {}
    _say(log, f"linting the GDScript in {pack.slug}" + ("" if write else " (nothing written)"))
    GL.lint_pack(pack, write=write, report=rep)
    out = {"pack": pack.slug, "version": pack.version, "written": bool(write), "counts": dict(rep.get("counts") or {}),
           "by_rule": rep.get("by_rule") or {}, "items": rep.get("items") or [],
           "accepted_with_errors": rep.get("accepted_with_errors") or [],
           "rejected_flagged": rep.get("rejected_flagged") or [], "lint_version": rep.get("version"),
           "report": report_summary(rep)}
    c = out["counts"]
    _say(log, f"{c.get('blocks', 0)} code block(s): {c.get('findings_error', 0)} error(s), "
              f"{c.get('findings_warning', 0)} warning(s), {c.get('findings_info', 0)} note(s)")
    return out


def propose_godot_manual(pack: Pack, teacher: Teacher, pages=None, max_facts_per_section: int = 8,
                         redo: bool = False, verify: bool = True, log=None) -> dict:
    """Ask a teacher for the rules the rule-based reading of the manual missed (godot_manual.propose_more): each
    stored manual section is read once, and every fact must quote its section; they are added as proposed facts.
    The teacher is checked to be answering first. Returns propose_more's counts plus "sections_failed", "pack",
    "version" and "report"."""
    from . import godot_manual as GM
    ensure_reachable(teacher.base_url, "teacher")
    rep: dict = {}
    _say(log, f"asking {describe_teacher(teacher)} for the manual's rules the rule-based reading missed")
    res = GM.propose_more(pack, teacher, pages=pages, max_facts_per_section=max_facts_per_section, report=rep,
                          verify=verify, redo=redo)
    out = {**res, "sections_failed": list(rep.get("sections_failed") or []), "pack": pack.slug,
           "version": pack.version, "report": report_summary(rep)}
    _say(log, f"{res.get('facts_added', 0)} fact(s) proposed from {res.get('asked', 0)} section(s)")
    return out


# ====================================================================================================== book text and hosted models


def personal_copy_packs(packs) -> list[str]:
    """The slugs of `packs` (Pack objects) built from personal copies of books (licence "personal-copy")."""
    from .pack import holds_personal_copies
    return [p.slug for p in packs or [] if holds_personal_copies(p.meta)]


def require_private_targets(packs, targets, allow_hosted: bool = False, check_vision: bool = True,
                            what: str = "their facts and test questions") -> list[str]:
    """Text from books you own stays on your machines: when any of `packs` holds personal copies of books, every
    model in `targets` ({"base_url", "model"} dicts, or (role, dict) pairs) must be on this computer or your local
    network, judged as books judges a reader of book pages (books._privacy with `check_vision`, which asks Vision
    whether its route is private; books.reader_privacy, the URL and model name alone, without it). Raises
    PermissionError naming the packs and the host unless `allow_hosted`. Returns warnings: a hosted model you allowed,
    a Vision route nobody vouched for (only without `check_vision`)."""
    from . import books
    personal = personal_copy_packs(packs)
    if not personal:
        return []
    warnings = []
    for t in targets or []:
        role, who = t if isinstance(t, tuple) else ("model", t)
        if not who or not (who.get("base_url") if isinstance(who, dict) else getattr(who, "base_url", None)):
            continue
        pv = books._privacy(who) if check_vision else books.reader_privacy(who)
        said = _reworded(pv.get("warning"), what)
        if pv["local"]:
            if said:
                warnings.append(said)
            continue
        if not allow_hosted:
            raise PermissionError(
                f"{', '.join(personal)} hold(s) text from books you own, and the {role} at {pv['host']} is outside "
                f"your machines: {said} So nothing was sent. Use a model on your own machines, leave those packs "
                f"out, or allow a hosted model (--allow-hosted / \"allow_hosted\": true).")
        warnings.append(f"{', '.join(personal)} hold(s) text from books you own; you allowed {what} to go to the "
                        f"{role} at {pv['host']} (allow_hosted). {said}")
    return warnings


def _reworded(warning: str | None, what: str) -> str | None:
    """books' privacy warning, which speaks of "book pages", said of `what` instead."""
    if not warning:
        return warning
    return warning.replace("Book pages", what[:1].upper() + what[1:]).replace("book pages", what)


# ====================================================================================================== benchmarks


def bench_tasks(tasks=None, category: str | None = None) -> list[str] | None:
    """The task ids a benchmark runs: `tasks` as given, or every suite task in pain point `category` (any case; a
    task's task.json "category", else godot_bench.category_of's guess). ValueError naming the categories there are
    for one no task has, and for both given."""
    from . import godot as G
    from . import godot_bench as GB
    category = (category or "").strip()
    if not category:
        return tasks
    if tasks:
        raise ValueError('Give "tasks" or "category", not both')
    by_cat: dict[str, list[str]] = {}
    for t in G.list_tasks():
        by_cat.setdefault(GB.category_of(t), []).append(t["id"])
    hit = next((c for c in by_cat if c.lower() == category.lower()), None)
    if hit is None:
        raise ValueError(f"No Godot task is in the category {category!r}; the categories are: "
                         f"{', '.join(sorted(by_cat))}")
    return by_cat[hit]


def brief_bench(report: dict) -> dict:
    """A benchmark report without each try's script and reply (`samples`), for job results and lists: every count,
    rate and failed check stays. The saved report (GET /godot/bench/{id}, bench_report) has every try."""
    out = dict(report)
    tasks = {}
    for tid, conds in (report.get("tasks") or {}).items():
        tasks[tid] = {c: ({k: v for k, v in row.items() if k != "samples"} if isinstance(row, dict) else row)
                      for c, row in (conds or {}).items()}
    out["tasks"] = tasks
    out["samples_left_out"] = ("each try's script and reply are in the saved report"
                               + (f" ({Path(report['saved']).name})" if report.get("saved") else ""))
    return out


def godot_bench(target: dict, tasks=None, n: int = 3, conditions=None, packs=None, store: PackStore | None = None,
                temperature: float = 0.7, seed: int | None = 0, thinking: bool = False, parallel: int = 2,
                timeout: float | None = None, max_tokens: int = 3000, request_timeout: float = 300,
                allow_hosted: bool = False, log=None) -> dict:
    """How good is a model at Godot, and does context fix it (godot_bench.run)? `target`: {"base_url", "model",
    "kind", "api_key_env"} (the key itself is never taken or written down). Each task is asked `n` times under each
    condition (default godot_bench.DEFAULT_CONDITIONS) and Godot judges every script; the report is saved under
    <periscope data>/godot-bench/.

    Before any request: the target must answer (ensure_reachable), and when a retrieval condition would put facts
    from packs built from personal copies of books in front of the prompts, the target must be on your machines
    unless `allow_hosted` (require_private_targets, asking Vision about its routes). Raises GodotNotFound without a
    Godot 4, ValueError when nothing can run.

    Returns the report without each try's script (brief_bench) plus "id" (the saved file's name, for
    bench_report), "summary" (godot_bench.summary_text) and "privacy_warnings"."""
    from . import godot as G
    from . import godot_bench as GB
    store = store or pack_store()
    conditions = tuple(conditions or GB.DEFAULT_CONDITIONS)
    pack_objs = []
    for key in packs or []:
        try:
            pack_objs.append(store.get(key))
        except KeyError:
            raise NotFound(f"No knowledge pack {key!r}") from None
    ensure_reachable(target["base_url"], "target")
    warnings = []
    if pack_objs and any("retrieval" in c.split("+") for c in conditions):
        warnings = require_private_targets(pack_objs, [("model being benchmarked", target)], allow_hosted,
                                           what="their facts")
    rep = GB.run(target["base_url"], target.get("model") or "", tasks=tasks, n=n, conditions=conditions,
                 packs=pack_objs, store=store, temperature=temperature, seed=seed, kind=target.get("kind") or "openai",
                 api_key_env=target.get("api_key_env") or None, thinking=thinking, parallel=parallel,
                 timeout=timeout or G.DEFAULT_TIMEOUT, max_tokens=max_tokens, request_timeout=request_timeout,
                 log=(lambda s: _say(log, s)))
    out = brief_bench(rep)
    out["id"] = Path(rep["saved"]).name if rep.get("saved") else None
    out["summary"] = GB.summary_text(rep)
    out["privacy_warnings"] = warnings
    _say(log, out["summary"])
    return out


_REPORT_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.+-]*")


def bench_reports() -> list[dict]:
    """The saved benchmark reports, newest first (godot_bench.list_reports), each with "id" (its file name, for
    bench_report) and "created" (when it ran). Files that can't be read as reports come last, with "error"."""
    from . import godot_bench as GB
    out = []
    for r in GB.list_reports():
        out.append({"id": Path(r["path"]).name, "created": r.get("at"), **r})
    return out


def bench_report(report_id: str) -> dict:
    """A saved benchmark report by its id (the file name under <periscope data>/godot-bench/, with or without
    .json). Only that folder is read: NotFound for a name that isn't there, ValueError for one that isn't a plain
    file name."""
    from . import godot_bench as GB
    name = str(report_id or "").strip()
    if not _REPORT_NAME.fullmatch(name) or ".." in name:
        raise ValueError(f"A benchmark report id is a file name such as qwen4-20261221T080000Z.json (got {report_id!r})")
    if not name.endswith(".json"):
        name += ".json"
    p = GB.reports_dir() / name
    if not p.is_file():
        raise NotFound(f"No benchmark report {name!r} in {GB.reports_dir()} (GET /godot/bench lists them)")
    return GB.load_report(p)


def bench_compare(a: str, b: str) -> dict:
    """What changed from saved report `a` to saved report `b` (godot_bench.compare; ids as bench_report takes them):
    per task and condition the rates and delta, fixed_checks and new_failures (or checks_note when checks weren't
    compared), overall rates, and notes on settings that differ."""
    from . import godot_bench as GB
    return GB.compare(bench_report(a), bench_report(b))


# What a risky call can do outside Godot's test, by godot.risky_calls group, for godot_run_task's refusal.
_RISKY_REACH = {"files": "read, write and delete any file your account can, wherever it is (Godot keeps only "
                         "user:// to itself, and nothing stops a script from using another path)",
                "network": "talk to any computer your machine can reach", "programs": "run programs as you",
                "code built at run time": "run code no check has seen"}


def godot_run_task(task_id: str, code: str, timeout: float | None = None, godot: str | None = None,
                   allow_risky: bool = False) -> dict:
    """Run a behaviour test on a script (godot_run), as the engine's POST /godot/run does. Risky calls (files,
    network, programs) are run only when the task's task.json allows them ("risky_ok": a save/load task allows
    FileAccess) and `allow_risky` says yes: Godot doesn't keep a script's files to its sandboxed user:// folder, so
    a script allowed FileAccess or DirAccess can read, write and delete any file your account can. Without
    `allow_risky` such a script isn't run: PermissionError names the calls. A risky call the task doesn't allow keeps
    the script from running either way (godot.run_task's own refusal, in the result), as in the benchmark."""
    from . import godot as G
    from . import godot_bench as GB
    task = godot_task(task_id)
    if not isinstance(code, str) or not code.strip():
        raise ValueError("Give the script to run.")
    calls = G.risky_calls(code)
    allowed = G._task_allows(task)        # the groups godot.run_task itself lets through for this task
    if calls and not allow_risky and all(c["group"] in allowed for c in calls):
        names = ", ".join(dict.fromkeys(c["call"] for c in calls))
        at = list(dict.fromkeys(str(c["line"]) for c in calls))
        can = [_RISKY_REACH.get(g, f"make {g} calls") for g in dict.fromkeys(c["group"] for c in calls)]
        raise PermissionError(
            f"Not run: the script calls {names} (line{'s' if len(at) > 1 else ''} {', '.join(at)}). The task "
            f"{task['id']!r} allows that, but Godot doesn't sandbox it: such a script can {' and '.join(can)}. Read "
            f"the script, then send it again with \"allow_risky\": true to run it.")
    return godot_run(task["id"], code, godot=godot, timeout=timeout, allow_risky=bool(GB.risky_allowed(task, code)))


# ====================================================================================================== private LoRA


def inside_a_pack(store: PackStore, folder: Path) -> Pack | None:
    """The pack whose folder `folder` is in (None when it is in none)."""
    f = Path(folder).expanduser().resolve()
    for p in store.list():
        root = p.path.resolve()
        if f == root or root in f.parents:
            return p
    return None


def export_folder_problem(out: str | Path) -> str | None:
    """Why a training export shouldn't be written into the folder `out`, or None when it may be: a folder that
    doesn't exist yet, an empty one, or an earlier training export (its manifest.json is training-export/1), which
    is brought up to date. Any other folder with files in it is refused, since train.jsonl, prefs.jsonl,
    heldout.json, dropped.jsonl and manifest.json would overwrite files of yours with those names."""
    from . import train_export as TE
    p = Path(str(out)).expanduser()
    if not p.exists():
        return None
    if not p.is_dir():
        return f"{p} is a file, not a folder: pick a new or empty folder for the training export."
    try:
        if not any(p.iterdir()):
            return None
    except OSError as e:
        return f"{p} can't be read ({e.strerror or e})."
    try:
        manifest = json.loads((p / TE.MANIFEST_FILE).read_text(encoding="utf-8"))
        if isinstance(manifest, dict) and manifest.get("format") == TE.FORMAT:
            return None
    except (OSError, ValueError):
        pass
    return (f"{p} already holds files and isn't a training export (no {TE.MANIFEST_FILE} of format {TE.FORMAT}): "
            f"pick a new or empty folder, so nothing of yours is overwritten.")


def training_export(packs, out: str | Path, store: PackStore | None = None, prefs: bool = True, facts: bool = True,
                    replay=None, system: str | None = None, seed: int = 0, holdout: bool = True,
                    max_examples: int | None = None, fmt: str = "messages", log=None) -> dict:
    """Write packs as a private training set for an outside LoRA trainer into the folder `out`
    (train_export.export_training): train.jsonl, prefs.jsonl (with `prefs`), heldout.json, dropped.jsonl and
    manifest.json. Nothing is sent anywhere; a pack built from personal copies of books is exported for your own
    private training only, and the manifest says so ("private"). `out` may not be inside a pack's folder (it would
    travel with that pack's export), nor a folder of other files (export_folder_problem: ValueError, nothing
    written). Returns the manifest (with "out") plus "summary" (train_export.describe) and "report"."""
    from . import train_export as TE
    store = store or pack_store()
    out_path = Path(str(out)).expanduser()
    holder = inside_a_pack(store, out_path)
    if holder is not None:
        raise ValueError(f"{out_path} is inside the pack {holder.name!r}: a training set written there would travel "
                         f"with that pack's export. Choose a folder outside your packs.")
    problem = export_folder_problem(out_path)
    if problem:
        raise ValueError(problem)
    rep: dict = {}
    _say(log, f"exporting {', '.join(packs) if isinstance(packs, list) else packs} as a training set into {out_path}")
    manifest = TE.export_training(packs, out_path, store=store, prefs=prefs, facts=facts, replay=replay,
                                  system=system, seed=seed, holdout=holdout, max_examples=max_examples, fmt=fmt,
                                  report=rep, log=(lambda s: _say(log, s)))
    summary = TE.describe(manifest)
    _say(log, summary)
    return {**manifest, "summary": summary, "report": report_summary(rep)}


def lora_recipe(packs, out=None, store: PackStore | None = None, model: str = "auto", base_gguf=None, base_hf=None,
                route: str = "auto", cfg: dict | None = None, log=None) -> dict:
    """Write a private LoRA recipe folder (lora_recipe.make_recipe): the packs' training data, train_lora.py,
    convert_and_serve.sh, a README with your paths and recipe.json, by default under <first pack's root>/_lora/<slug>/.
    Nothing is uploaded. Returns recipe.json with "path", plus "notes" and "warnings" from the run."""
    from . import lora_recipe as LR
    rep: dict = {}
    _say(log, f"writing a LoRA recipe for {', '.join(packs) if isinstance(packs, list) else packs} (model {model}, "
              f"route {route})")
    r = LR.make_recipe(packs, out, model=model, base_gguf=base_gguf, base_hf=base_hf, route=route,
                       store=store or pack_store(), cfg=cfg, report=rep)
    _say(log, f"recipe {r.get('slug')} written to {r.get('path')} (route {r.get('route')})")
    return {**r, "notes": list(rep.get("notes") or []), "warnings": list(rep.get("warnings") or [])}


def recipe_folder(store: PackStore | None, ref: str) -> Path:
    """A LoRA recipe's folder from its slug (as GET /lora/recipes lists it) or the path of a folder holding
    recipe.json (absolute or ~/...; on Windows with backslashes or a drive letter, as the recipe routes give "path").
    A slug never has a slash, a backslash or a colon in it, so anything that has one is taken as a folder. NotFound
    otherwise."""
    from . import lora_recipe as LR
    ref = str(ref or "").strip()
    if not ref:
        raise ValueError("Name the recipe: its slug (GET /lora/recipes) or its folder")
    p = Path(ref).expanduser()
    if p.is_absolute() or ref.startswith("~") or any(ch in ref for ch in ("/", "\\", ":")):
        if p.is_absolute() and (p / "recipe.json").is_file():
            return p
        raise NotFound(f"No recipe.json in {p}" + ("" if p.is_absolute() else
                                                    " (give the recipe's folder as an absolute path)"))
    try:
        return Path(LR.get_recipe(store or pack_store(), ref)["path"])
    except KeyError as e:
        raise NotFound(e.args[0] if e.args else f"No LoRA recipe {ref!r}") from None


def lora_eval(body: dict, store: PackStore | None = None, allow_hosted: bool = False, log=None) -> dict:
    """Is an adapter worth keeping (adapter_eval.from_request)? Base against model+adapter on the packs' held-out
    tests and the Godot suite, with a KEEP / DON'T KEEP verdict, or one side saved as a base report
    (save_base_report) and compared later (against_report). `body` holds from_request's fields.

    Before any request every endpoint must answer, and when a pack holds personal copies of books every endpoint must
    be on your machines unless `allow_hosted` (its test questions and facts go to them); with against_report and no
    packs named, the saved report's packs are the ones checked. `out_dir` and `recipe_dir`, where the report is saved,
    may not be inside a pack's folder (ValueError): it holds the model's answers to the packs' questions. Returns the
    report plus "summary" (adapter_eval.summary_text) and "privacy_warnings"."""
    from . import adapter_eval as AE
    store = store or pack_store()
    for k in ("out_dir", "recipe_dir"):      # a report holds the model's answers to the packs' questions
        holder = inside_a_pack(store, Path(str(body[k]))) if body.get(k) else None
        if holder is not None:
            raise ValueError(f"{body[k]} is inside the pack {holder.name!r}: a report saved there would travel with "
                             f"that pack's export. Choose a folder outside your packs.")
    keys = list(body.get("packs") or [])
    if not keys and body.get("against_report"):          # the packs the saved base report was scored on
        saved, _p = AE.load_base_report(body["against_report"], recipe_dir=body.get("recipe_dir"),
                                        out_dir=body.get("out_dir"))
        keys = [e.get("slug") for e in (saved.get("settings") or {}).get("packs") or []
                if isinstance(e, dict) and e.get("slug")]
    pack_objs = []
    for key in keys:
        try:
            pack_objs.append(store.get(key))
        except KeyError:
            raise NotFound(f"No knowledge pack {key!r}") from None
    targets = [("base model", {"base_url": body.get("url"), "model": body.get("model")})]
    if body.get("adapter_url") or body.get("adapter_model"):
        targets.append(("adapter model", {"base_url": body.get("adapter_url") or body.get("url"),
                                          "model": body.get("adapter_model") or body.get("model")}))
    for role, t in targets:
        ensure_reachable(t["base_url"], "target")
    warnings = require_private_targets(pack_objs, targets, allow_hosted)
    _say(log, f"evaluating {body.get('adapter_model') or body.get('model') or 'the model'} at "
              f"{', '.join(sorted({t['base_url'] for _, t in targets}))}")
    res = AE.from_request(body, store=store, log=(lambda s: _say(log, s)))
    res["summary"] = AE.summary_text(res) if res.get("format") == AE.FORMAT else None
    res["privacy_warnings"] = warnings
    if res["summary"]:
        _say(log, res["summary"].splitlines()[0])
    return res


# ====================================================================================================== cloud training


def cloud_jobs(store: PackStore | None = None) -> list[dict]:
    """cloud_train.list_jobs over the pack roots (where recipes and their cloud/jobs/ records live), each with "id":
    its record's file name without .json ("<provider>-<job id>", slashes made safe), what the job routes take."""
    from . import cloud_train as CT
    return [{"id": Path(r["record"]).stem, **r} for r in CT.list_jobs(store or pack_store())]


def cloud_job(store: PackStore | None, job_id: str) -> dict:
    """The cloud_jobs row whose "id" (or job id) is `job_id`; NotFound naming the ids there are."""
    rows = cloud_jobs(store)
    hits = [r for r in rows if job_id in (r["id"], str(r.get("job_id")))]
    if not hits:
        raise NotFound(f"No cloud job {job_id!r} (GET /lora/cloud/jobs lists them: "
                       f"{', '.join(r['id'] for r in rows) or 'none yet'})")
    if len(hits) > 1:
        trusted = [r for r in hits if r.get("trusted")]
        if len(trusted) == 1:
            return trusted[0]
        raise ValueError(f"{job_id!r} matches more than one cloud job: {', '.join(r['record'] for r in hits)}; use its id")
    return hits[0]


# ====================================================================================================== jobs


class PackJob:
    """A background job, shaped like engine.Job (id, kind, progress, msg, done, error, result, as_dict) so it sits in
    the engine's job table and GET /jobs/{id} and GET /status show it, plus the pack it works on, when it started
    and finished, and its progress lines (`log`, the last LOG_LINES; older ones are counted in `log_dropped`)."""

    def __init__(self, kind: str, pack: str | None = None):
        self.id = uuid.uuid4().hex[:8]
        self.kind = kind
        self.pack = pack
        self.progress = 0.0
        self.msg = ""
        self.done = False
        self.error = None
        self.result = None
        self.started = now_iso()
        self.finished = None
        self.log: list[str] = []
        self.log_dropped = 0
        self._lock = threading.Lock()
        self.stopping = self.stopped = False
        self.expect = None          # seconds it should take, when an estimate was made (see engine.Job)
        self._t0 = time.monotonic()

    def stop(self):
        """Ask the work to end at its next `check()` (STOPPABLE kinds; RuntimeError for another: it ends by itself)."""
        if self.kind not in STOPPABLE:
            raise RuntimeError("This job can't be stopped; it ends by itself.")
        if not self.done:
            self.stopping, self.msg = True, "Stopping"

    def check(self):
        """Raise engine.Stopped if the person stopped the job. The work calls it as often as it can be interrupted."""
        if self.stopping:
            from ..engine import Stopped
            raise Stopped()

    def step(self, progress: float | None = None, msg: str | None = None):
        """Note how far the work is, unless it was stopped (as engine.Job.step)."""
        self.check()
        if progress is not None:
            self.progress = min(0.999, progress)
        if msg is not None:
            self.msg = msg

    @property
    def eta(self) -> float | None:
        """Seconds left, by the rule of the engine's own jobs."""
        if self.done or (self.expect is None and self.progress < 0.02):
            return 0.0 if self.done else None
        from ..engine import Job
        return Job.eta.fget(self)

    def line(self, text: str):
        """Record a line of progress (it also becomes `msg`, what the app shows)."""
        with self._lock:
            self.msg = str(text)
            self.log.append(f"{_dt.datetime.now().strftime('%H:%M:%S')} {text}")
            if len(self.log) > LOG_LINES:
                self.log_dropped += len(self.log) - LOG_LINES
                del self.log[:-LOG_LINES]

    def as_dict(self) -> dict:
        eta = self.eta
        with self._lock:
            return {"id": self.id, "kind": self.kind, "pack": self.pack, "progress": self.progress, "msg": self.msg,
                    "done": self.done, "error": self.error, "result": self.result, "eta": eta, "stopped": self.stopped,
                    "stoppable": self.kind in STOPPABLE, "started": self.started,
                    "finished": self.finished, "log": list(self.log), "log_dropped": self.log_dropped}


_PACK_LOCKS: dict[str, threading.Lock] = {}
_PACK_LOCKS_GUARD = threading.Lock()
MODEL_KINDS = ("pack-compile", "pack-promote")   # job kinds that use the engine's loaded model
STOPPABLE = ("pack-compile", "variant-build", "variant-rebuild")     # they train: hours on a big model, so they can be stopped
# Job kinds that are heavy in another way: a benchmark runs hundreds of Godot checks, an adapter evaluation switches a
# model server's adapter and runs the benchmark twice. They take the same one-at-a-time lock as compile and promote
# (`model_lock`), so the machine does one such thing at a time and an evaluation never shares a server with another.
HEAVY_KINDS = ("godot-bench", "lora-eval")


def _pack_lock(pack: Pack | None) -> threading.Lock:
    key = str(pack.path.resolve()) if pack is not None else ""
    with _PACK_LOCKS_GUARD:
        return _PACK_LOCKS.setdefault(key, threading.Lock()) if key else threading.Lock()


def _key_lock(key: str) -> threading.Lock:
    """The lock of jobs that work on the same thing that isn't a pack (a folder a training export or a recipe writes,
    a cloud job being fetched)."""
    with _PACK_LOCKS_GUARD:
        return _PACK_LOCKS.setdefault("key:" + str(key), threading.Lock())


def model_lock(E) -> threading.RLock:
    """The lock every pack job that uses engine `E`'s loaded model holds for its whole run (compile: training and
    scoring; promote: the verdict check and the merge), so two of them never share the model: a second compile would
    swap the first one's strand out in the middle of its scoring. Re-entrant: `start` takes it for a model job, and
    compile_pack / promote take it again inside."""
    with _PACK_LOCKS_GUARD:
        lock = getattr(E, "_pack_model_lock", None)
        if lock is None:
            lock = threading.RLock()
            E._pack_model_lock = lock
        return lock


def _expected_failure(e: Exception) -> bool:
    """Whether a job's exception is a failure with a message for the person (a server not answering, a refusal, a
    missing file, no Godot...) rather than a bug, whose traceback is printed to the engine's log."""
    if isinstance(e, (Unreachable, NotWritten, ValueError, FileNotFoundError, KeyError, PermissionError)):
        return True
    return any(c.__name__ in EXPECTED_ERRORS for c in type(e).__mro__)


# Exceptions of the modules whose message is meant for the person (a refused demo ref, a cloud refusal, an adapter
# that couldn't be switched, a benchmark where every try failed): a job reports them without a traceback.
EXPECTED_ERRORS = ("GodotError", "VariantError", "TeacherError", "DemoError", "BookError", "CloudError",
                   "ProviderUnavailable", "AdapterEvalError", "EvalError", "RecipeError")


def _acquire(lock, job: PackJob, what: str):
    if not lock.acquire(blocking=False):
        job.line(f"waiting for {what} to finish")
        while not lock.acquire(timeout=0.25):
            job.check()


def _reload(pack: Pack):
    """Read `pack`'s pack.json again (FileNotFoundError if the pack is gone)."""
    pack.meta = Pack(pack.path).meta


def start(E, kind: str, fn, pack: Pack | None = None, uses_model: bool | None = None,
          lock_key: str | None = None) -> dict:
    """Run `fn(job)` on a thread as a job in the engine's job table and return the job (as a dict) at once. `fn`
    reports progress with `job.line("...")` and returns the result (JSON-ready). An exception becomes the job's
    `error` (its message, which for an unreachable server says what to do).

    Jobs on the same pack wait for each other, and once a job has its turn, `pack` (the Pack `fn` works on) is
    re-read from disk, so it carries what the jobs before it wrote. Jobs that use the loaded model or are otherwise
    heavy (`uses_model`; by default the kinds in MODEL_KINDS and HEAVY_KINDS) also wait for each other, whatever
    their pack. `lock_key`: jobs given the same key (a folder they write, a cloud job) also wait for each other."""
    job = PackJob(kind, pack.slug if pack is not None else None)
    E.jobs[job.id] = job
    locks = []
    if (kind in MODEL_KINDS or kind in HEAVY_KINDS) if uses_model is None else uses_model:
        locks.append((model_lock(E), "another job that uses the loaded model or runs a long Godot batch"))
    if lock_key:
        locks.append((_key_lock(lock_key), "another job on the same folder or cloud job"))
    if pack is not None:
        locks.append((_pack_lock(pack), "another job on this pack"))   # always after the model lock: no deadlock

    def run():
        held = []
        try:
            for lock, what in locks:
                _acquire(lock, job, what)
                held.append(lock)
            if pack is not None:
                _reload(pack)
            job.line(f"{kind} started")
            result = fn(job)
            job.result = result
            job.progress = 1.0
            job.line(f"{kind} finished")
        except Exception as e:  # noqa: BLE001 — a job's failure is reported, never raised into the server
            if job.stopping and type(e).__name__ == "Stopped":
                job.stopped = True
                job.line(f"{kind} stopped")
                return
            if not _expected_failure(e):
                traceback.print_exc()
            plain_key = isinstance(e, KeyError) and type(e).__str__ is KeyError.__str__ and e.args
            job.error = str(e.args[0]) if plain_key else str(e) or e.__class__.__name__
            if isinstance(e, NotWritten):
                job.result = {"written": False, "report": e.report}
            job.line(f"{kind} failed: {job.error}")
        finally:
            for lock in reversed(held):
                lock.release()
            job.finished = now_iso()
            job.done = True
    threading.Thread(target=run, daemon=True, name=f"pack-job-{job.id}").start()
    return job.as_dict()


def wait(E, job_id: str, timeout: float = 600.0, poll: float = 0.05) -> PackJob:
    """Block until a job is done (for scripts and tests); returns the job. TimeoutError after `timeout` seconds."""
    t0 = time.time()
    while not E.jobs[job_id].done:
        if time.time() - t0 > timeout:
            raise TimeoutError(f"job {job_id} still running after {timeout:.0f}s")
        time.sleep(poll)
    return E.jobs[job_id]
