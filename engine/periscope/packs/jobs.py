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
"""
from __future__ import annotations

import datetime as _dt
import json
import logging
import os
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

from .pack import Pack, PackStore, now_iso
from .teacher import VISION_URL, Teacher

log = logging.getLogger("periscope.packs")

TEACHER_FIELDS = ("base_url", "model", "api_key", "api_key_env", "cache_dir", "max_tokens", "temperature", "timeout",
                  "retries")
DEFAULT_TEACHER = {"base_url": VISION_URL, "model": "", "api_key": "", "api_key_env": ""}
REACH_TIMEOUT = 3.0      # seconds to wait for a server to answer the "are you there?" check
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


def stored_teacher(settings: dict | None) -> dict:
    """The teacher saved in the engine's settings (key not masked), or {}."""
    t = (settings or {}).get("teacher")
    return dict(t) if isinstance(t, dict) else {}


def teacher_settings(E, patch: dict | None = None) -> dict:
    """The teacher Periscope uses when a pack names none (GET/POST /teacher), kept in the engine's settings.json
    like the PDF reader. `patch` changes any of base_url, model, api_key, api_key_env; an api_key equal to the masked
    one shown (the app sending back what it was given) keeps the stored key. The key is always shown masked.
    Prefer `api_key_env` (the name of an environment variable holding the key): then the key is never written.

    Pointing the teacher at another server forgets the stored api_key and api_key_env unless the same patch sends
    new ones: a key is for the server it was given for, and is never sent on to a different one."""
    s = E._settings()
    t = {**DEFAULT_TEACHER, **stored_teacher(s)}
    if patch:
        old_url = t.get("base_url") or VISION_URL
        for k in ("base_url", "model", "api_key", "api_key_env"):
            if k not in patch:
                continue
            v = str(patch[k] or "").strip()
            if k == "api_key" and v and v == mask_key(t.get("api_key")):
                continue
            if k == "base_url" and v and not v.startswith(("http://", "https://")):
                raise ValueError(f"The teacher's URL must start with http:// or https:// (got {v!r})")
            t[k] = v
        t["base_url"] = t.get("base_url") or VISION_URL
        if not _same_url(t["base_url"], old_url):
            sent_key = str(patch.get("api_key") or "").strip()
            if not sent_key or sent_key == mask_key(stored_teacher(s).get("api_key")):
                t["api_key"] = ""
            if not str(patch.get("api_key_env") or "").strip():
                t["api_key_env"] = ""
        s["teacher"] = {k: t.get(k, "") for k in DEFAULT_TEACHER}
        E._save_settings(s)
    return {"base_url": t["base_url"], "model": t.get("model", ""), "api_key": mask_key(t.get("api_key")),
            "api_key_env": t.get("api_key_env", ""), "is_vision": is_vision_url(t["base_url"]),
            "default_url": VISION_URL}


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
            with cl.local_server(E) as url:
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


def compiled_verdict(pack: Pack, model_name: str) -> dict | None:
    """The verdict of the pack's newest compile on the model named `model_name` (the one its strand now holds for
    that model), from that compile's compiled/<fingerprint>/lora/scorecard.json; None if that compile wasn't
    scored. A scorecard an earlier compile left behind doesn't count (see `scorecard_matches`): a recompile with
    scoring off is unscored, whatever the compile before it scored."""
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
        if best is None or str(cfg.get("created", "")) > str(best[0].get("created", "")):
            best = (cfg, c.get("scorecard"))
    if best is None or not scorecard_matches(best[0], best[1]):
        return None
    return best[1].get("verdict") or None


def promote(E, pack: Pack, out_name: str, register: bool = True, force: bool = False, log=None) -> dict:
    """Make a compiled pack a permanent part of the model loaded in `E`: merge its strand into the weights and
    write a new GGUF (registered with Ollama as `out_name` unless `register=False`). The original file is never
    changed. See compile_lora.promote.

    If the last scorecard of the pack's compile on this model said it isn't worth keeping, this refuses unless
    `force` (the scorecard, not the training loss, decides). A compile that was never scored is promoted, and the
    result notes it."""
    import shutil as _shutil
    from . import compile_lora as cl
    out_name = (out_name or "").strip()
    if out_name.startswith("ollama:"):
        out_name = out_name[len("ollama:"):]
    if not out_name:
        raise ValueError("Name the new model (e.g. qwen3.5-godot).")
    if register and _shutil.which("ollama") is None:
        raise RuntimeError("Ollama isn't installed (or not on PATH), so the new model can't be registered with it. "
                           "Install Ollama, or write just the GGUF (--no-register / \"register\": false).")
    if getattr(E, "model", None) is None:
        raise RuntimeError("No model is loaded: open the model the pack was compiled on first.")
    with model_lock(E):         # no compile may swap the strand between the verdict check and the merge
        verdict = compiled_verdict(pack, E.model_name)
        if verdict is not None and not verdict.get("promote") and not force:
            raise RuntimeError(f"The last scorecard of {pack.slug} compiled on {E.model_name} says it isn't worth "
                               f"keeping (" + "; ".join(verdict.get("reasons") or []) + "). Promote it anyway with "
                               "--force (\"force\": true).")
        notes = [] if verdict is not None else [f"this compile on {E.model_name} was never scored against the pack"]
        _say(log, f"merging {pack.slug}'s strand into {E.model_name} and writing {out_name}")
        res = cl.promote(E, pack, out_name, register=register)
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

    def line(self, text: str):
        """Record a line of progress (it also becomes `msg`, what the app shows)."""
        with self._lock:
            self.msg = str(text)
            self.log.append(f"{_dt.datetime.now().strftime('%H:%M:%S')} {text}")
            if len(self.log) > LOG_LINES:
                self.log_dropped += len(self.log) - LOG_LINES
                del self.log[:-LOG_LINES]

    def as_dict(self) -> dict:
        with self._lock:
            return {"id": self.id, "kind": self.kind, "pack": self.pack, "progress": self.progress, "msg": self.msg,
                    "done": self.done, "error": self.error, "result": self.result, "started": self.started,
                    "finished": self.finished, "log": list(self.log), "log_dropped": self.log_dropped}


_PACK_LOCKS: dict[str, threading.Lock] = {}
_PACK_LOCKS_GUARD = threading.Lock()
MODEL_KINDS = ("pack-compile", "pack-promote")   # job kinds that use the engine's loaded model


def _pack_lock(pack: Pack | None) -> threading.Lock:
    key = str(pack.path.resolve()) if pack is not None else ""
    with _PACK_LOCKS_GUARD:
        return _PACK_LOCKS.setdefault(key, threading.Lock()) if key else threading.Lock()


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


def _acquire(lock, job: PackJob, what: str):
    if not lock.acquire(blocking=False):
        job.line(f"waiting for {what} to finish")
        lock.acquire()


def _reload(pack: Pack):
    """Read `pack`'s pack.json again (FileNotFoundError if the pack is gone)."""
    pack.meta = Pack(pack.path).meta


def start(E, kind: str, fn, pack: Pack | None = None, uses_model: bool | None = None) -> dict:
    """Run `fn(job)` on a thread as a job in the engine's job table and return the job (as a dict) at once. `fn`
    reports progress with `job.line("...")` and returns the result (JSON-ready). An exception becomes the job's
    `error` (its message, which for an unreachable server says what to do).

    Jobs on the same pack wait for each other, and once a job has its turn, `pack` (the Pack `fn` works on) is
    re-read from disk, so it carries what the jobs before it wrote. Jobs that use the loaded model (`uses_model`;
    by default the kinds in MODEL_KINDS) also wait for each other, whatever their pack."""
    job = PackJob(kind, pack.slug if pack is not None else None)
    E.jobs[job.id] = job
    locks = []
    if (kind in MODEL_KINDS) if uses_model is None else uses_model:
        locks.append((model_lock(E), "another job that uses the loaded model"))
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
            if not isinstance(e, (Unreachable, NotWritten, ValueError, FileNotFoundError, KeyError)):
                traceback.print_exc()
            job.error = str(e.args[0]) if isinstance(e, KeyError) and e.args else str(e) or e.__class__.__name__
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
