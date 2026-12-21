"""Knowledge packs on disk (format `knowledge-pack/1`, see docs/knowledge-packs.md).

    from periscope.packs import PackStore
    store = PackStore()                               # ~/KnowledgePacks, or $KNOWLEDGE_PACKS
    pack = store.create("Godot 4", description="GDScript 4 APIs")
    pack.add_facts([{"subject": "CharacterBody2D", "relation": "replaces", "object": "KinematicBody2D",
                     "statement": "In Godot 4, CharacterBody2D replaces KinematicBody2D."}], by="me")
    for f in pack.facts():                            # confirmed, currently valid facts
        print(f["statement"])

Every write goes through `Pack._write_jsonl`, which replaces the file atomically, and bumps `pack.json`'s
`version`. Fields a record carries that this code doesn't know are kept as they are.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import shutil
import stat
import uuid
import zipfile
from pathlib import Path

FORMAT = "knowledge-pack/1"
FACT_STATUS = ("proposed", "confirmed", "rejected")
FACT_KINDS = ("new", "update", "terminology")


def now_iso() -> str:
    return _dt.datetime.now(_dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def slugify(name: str) -> str:
    s = re.sub(r"[^A-Za-z0-9]+", "-", name.strip().lower()).strip("-")
    return s[:60] or "pack"


def new_id(prefix: str) -> str:
    return f"{prefix}-{uuid.uuid4().hex[:10]}"


def default_roots() -> list[Path]:
    env = os.environ.get("KNOWLEDGE_PACKS")
    if env:
        return [Path(p).expanduser() for p in env.split(os.pathsep) if p]
    return [Path.home() / "KnowledgePacks"]


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    out = []
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(rec, dict):
            out.append(rec)
    return out


_TMP_FLAGS = os.O_RDWR | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)  # mkstemp's


def _atomic_write(path: Path, text: str):
    """Write `text` to `path` through a temporary file next to it and os.replace, so a reader never sees half a file.
    The file keeps its permission bits when it exists; a new one gets what open() would give it (0o666 less the
    umask), like the files PackStore.create touches, rather than tempfile.mkstemp's owner-only 0o600."""
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        keep = stat.S_IMODE(os.stat(path).st_mode)
    except OSError:
        keep = None
    for _ in range(100):
        tmp = str(path.parent / f".{path.name}.{uuid.uuid4().hex[:12]}")
        try:
            fd = os.open(tmp, _TMP_FLAGS, 0o666)        # the kernel applies the umask, as for any new file
            break
        except FileExistsError:
            continue
    else:
        raise FileExistsError(f"couldn't make a temporary file next to {path}")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        if keep is not None:
            os.chmod(tmp, keep)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def fact_key(f: dict) -> str:
    """What makes two facts the same fact: subject, relation and object, normalised, when all three are there;
    otherwise the normalised statement (a partial triple would merge different facts about one subject). "" when a
    fact has neither."""
    parts = [_norm(f.get(k, "")) for k in ("subject", "relation", "object")]
    if all(parts):
        return "|".join(parts)
    st = _norm(f.get("statement", ""))
    return f"s:{st}" if st else ""


def _stamp_status(rec: dict, status, by: str, at: str | None = None) -> None:
    """Record who moved `rec` to `status` and when, as the record's other metadata does (added_by, created):
    "confirmed_by"/"confirmed_at" for "confirmed", "rejected_by"/"rejected_at" for "rejected". Each pair holds the
    latest such change; a fact confirmed after it was rejected keeps both, and its status says which is current."""
    if status in ("confirmed", "rejected"):
        rec[f"{status}_by"] = by
        rec[f"{status}_at"] = at or now_iso()


def _active(f: dict, at: str | None) -> bool:
    if at is None:
        at = now_iso()[:10]
    vf, vt = f.get("valid_from"), f.get("valid_to")
    if vf and str(vf)[:10] > at[:10]:
        return False
    if vt and str(vt)[:10] < at[:10]:
        return False
    return True


class Pack:
    """One pack folder."""

    def __init__(self, path: Path):
        self.path = Path(path)
        meta = self.path / "pack.json"
        if not meta.exists():
            raise FileNotFoundError(f"Not a knowledge pack (no pack.json): {self.path}")
        self.meta = json.loads(meta.read_text(encoding="utf-8"))
        if not str(self.meta.get("format", "")).startswith("knowledge-pack/"):
            raise ValueError(f"{meta} is not a knowledge pack (format {self.meta.get('format')!r})")

    # ------------------------------------------------------------------ identity
    @property
    def id(self) -> str:
        return str(self.meta.get("id") or self.path.name)

    @property
    def name(self) -> str:
        return self.meta.get("name") or self.path.name

    @property
    def slug(self) -> str:
        return self.meta.get("slug") or self.path.name

    @property
    def version(self) -> int:
        return int(self.meta.get("version", 1))

    def __repr__(self):
        return f"<Pack {self.slug!r} v{self.version} at {self.path}>"

    # ------------------------------------------------------------------ files
    def file(self, rel: str) -> Path:
        p = (self.path / rel).resolve()
        if not str(p).startswith(str(self.path.resolve())):
            raise ValueError(f"Path outside the pack: {rel}")
        return p

    def _read_jsonl(self, rel: str) -> list[dict]:
        return read_jsonl(self.file(rel))

    def _write_jsonl(self, rel: str, records: list[dict]):
        _atomic_write(self.file(rel), "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records))

    def touch(self, by: str, what: str):
        """Record a change: version + 1, updated, a history line (the last 200 kept)."""
        self.meta["version"] = self.version + 1
        self.meta["updated"] = now_iso()
        hist = self.meta.setdefault("history", [])
        hist.append({"at": self.meta["updated"], "by": by, "what": what})
        del hist[:-200]
        _atomic_write(self.path / "pack.json", json.dumps(self.meta, indent=1, ensure_ascii=False) + "\n")

    def set_meta(self, by: str = "user", **fields):
        for k, v in fields.items():
            if k in ("format", "id", "version", "history", "created"):
                raise ValueError(f"{k} can't be set")
            self.meta[k] = v
        self.touch(by, "changed " + ", ".join(sorted(fields)))

    # ------------------------------------------------------------------ facts
    def all_facts(self) -> list[dict]:
        return self._read_jsonl("facts.jsonl")

    def facts(self, status: str | None = "confirmed", active_at: str | None = None) -> list[dict]:
        """Facts with this status (None = any) that are valid at `active_at` (default today) and not superseded."""
        allf = self.all_facts()
        superseded = {s for f in allf if f.get("status") == "confirmed" for s in (f.get("supersedes") or [])}
        return [f for f in allf
                if (status is None or f.get("status") == status) and _active(f, active_at) and f["id"] not in superseded]

    def fact(self, fid: str) -> dict | None:
        return next((f for f in self.all_facts() if f.get("id") == fid), None)

    @staticmethod
    def normalize_fact(f: dict, by: str) -> dict:
        f = dict(f)
        if not (f.get("statement") or "").strip():
            parts = [f.get("subject"), f.get("relation"), f.get("object")]
            if not all(parts):
                raise ValueError("A fact needs a statement, or a subject, relation and object")
            f["statement"] = f"{f['subject']} {f['relation']} {f['object']}."
        for k in ("subject", "relation", "object"):
            f.setdefault(k, "")
        f.setdefault("id", new_id("f"))
        f.setdefault("aliases", [])
        f.setdefault("kind", "new")
        if f["kind"] not in FACT_KINDS:
            raise ValueError(f"kind must be one of {FACT_KINDS}")
        f.setdefault("source", {"kind": "note"})
        f.setdefault("valid_from", None)
        f.setdefault("valid_to", None)
        f.setdefault("supersedes", [])
        f.setdefault("confidence", 1.0 if by in ("user", "me") else 0.8)
        f.setdefault("status", "confirmed" if by in ("user", "me") else "proposed")
        if f["status"] not in FACT_STATUS:
            raise ValueError(f"status must be one of {FACT_STATUS}")
        f.setdefault("added_by", by)
        f.setdefault("created", now_iso())
        f.setdefault("tags", [])
        return f

    def add_facts(self, facts: list[dict], by: str = "user", dedupe: bool = True) -> list[dict]:
        """Add facts. A fact with the same subject/relation/object as one already there is skipped (its id is
        returned instead), unless `dedupe=False`. Returns the stored records, in order."""
        existing = self.all_facts()
        keys = {fact_key(f): f for f in existing if fact_key(f)}
        out, added = [], 0
        for f in facts:
            rec = self.normalize_fact(f, by)
            k = fact_key(rec)
            if dedupe and k and k in keys:
                out.append(keys[k])
                continue
            existing.append(rec)
            keys[k] = rec
            out.append(rec)
            added += 1
        if added:
            self._write_jsonl("facts.jsonl", existing)
            self.touch(by, f"added {added} fact{'s' if added != 1 else ''}")
        return out

    def update_fact(self, fid: str, by: str = "user", **changes) -> dict:
        allf = self.all_facts()
        for i, f in enumerate(allf):
            if f.get("id") == fid:
                if "status" in changes and changes["status"] not in FACT_STATUS:
                    raise ValueError(f"status must be one of {FACT_STATUS}")
                allf[i] = {**f, **changes, "id": fid}
                st = changes.get("status")
                if st is not None and st != f.get("status") and f"{st}_by" not in changes:
                    _stamp_status(allf[i], st, by)     # unless the caller says who
                self._write_jsonl("facts.jsonl", allf)
                self.touch(by, f"changed fact {fid}: {', '.join(sorted(changes))}")
                return allf[i]
        raise KeyError(f"No fact {fid}")

    def confirm(self, fids: list[str], by: str = "user") -> int:
        """Confirm these facts; each one changed records "confirmed_by" (`by`) and "confirmed_at". Returns how many
        changed (one already confirmed is left as it is)."""
        allf = self.all_facts()
        n = 0
        at = now_iso()
        for f in allf:
            if f.get("id") in fids and f.get("status") != "confirmed":
                f["status"] = "confirmed"
                _stamp_status(f, "confirmed", by, at)
                n += 1
        if n:
            self._write_jsonl("facts.jsonl", allf)
            self.touch(by, f"confirmed {n} fact{'s' if n != 1 else ''}")
        return n

    def reject(self, fids: list[str], by: str = "user") -> int:
        """Reject these facts; each one changed records "rejected_by" (`by`) and "rejected_at". Returns how many
        changed."""
        allf = self.all_facts()
        n = 0
        at = now_iso()
        for f in allf:
            if f.get("id") in fids and f.get("status") != "rejected":
                f["status"] = "rejected"
                _stamp_status(f, "rejected", by, at)
                n += 1
        if n:
            self._write_jsonl("facts.jsonl", allf)
            self.touch(by, f"rejected {n} fact{'s' if n != 1 else ''}")
        return n

    # ------------------------------------------------------------------ behaviours
    def all_behaviours(self) -> list[dict]:
        return self._read_jsonl("behaviours.jsonl")

    def behaviours(self, status: str | None = "confirmed") -> list[dict]:
        """Every behaviour with this status (None = any), superseded or not: code that rewrites behaviours reads
        them all. To train on or show what is current, use active_behaviours()."""
        return [b for b in self.all_behaviours() if status is None or b.get("status") == status]

    def active_behaviours(self, status: str | None = "confirmed") -> list[dict]:
        """The behaviours with this status (None = any) that are current: not replaced by a newer one (no
        "superseded_by", as a re-imported demo script's older behaviour has) and not rejected. What a compile
        trains on, so an old answer isn't trained alongside the one that replaced it."""
        return [b for b in self.behaviours(status) if not b.get("superseded_by") and b.get("status") != "rejected"]

    @staticmethod
    def normalize_behaviour(b: dict, by: str) -> dict:
        b = dict(b)
        if not (b.get("accepted") or "").strip():
            raise ValueError("A behaviour needs an accepted answer")
        turns = b.get("turns") or []
        if not turns:
            raise ValueError("A behaviour needs the conversation before the answer (turns)")
        b["turns"] = [[str(r), str(t)] for r, t in turns]
        b.setdefault("id", new_id("b"))
        b.setdefault("system", None)
        b.setdefault("rejected", None)
        b.setdefault("feedback", None)
        b.setdefault("weight", 1.0)
        b.setdefault("source", {"kind": "note"})
        b.setdefault("status", "confirmed" if by in ("user", "me", "vision") else "proposed")
        b.setdefault("added_by", by)
        b.setdefault("created", now_iso())
        b.setdefault("tags", [])
        return b

    def add_behaviours(self, items: list[dict], by: str = "user") -> list[dict]:
        existing = self.all_behaviours()
        seen = {(json.dumps(b.get("turns"), ensure_ascii=False), _norm(b.get("accepted", ""))) for b in existing}
        out, added = [], 0
        for b in items:
            rec = self.normalize_behaviour(b, by)
            key = (json.dumps(rec["turns"], ensure_ascii=False), _norm(rec["accepted"]))
            if key in seen:
                continue
            seen.add(key)
            existing.append(rec)
            out.append(rec)
            added += 1
        if added:
            self._write_jsonl("behaviours.jsonl", existing)
            self.touch(by, f"added {added} behaviour{'s' if added != 1 else ''}")
        return out

    def update_behaviour(self, bid: str, by: str = "user", **changes) -> dict:
        allb = self.all_behaviours()
        for i, b in enumerate(allb):
            if b.get("id") == bid:
                allb[i] = {**b, **changes, "id": bid}
                st = changes.get("status")
                if st is not None and st != b.get("status") and f"{st}_by" not in changes:
                    _stamp_status(allb[i], st, by)     # unless the caller says who
                self._write_jsonl("behaviours.jsonl", allb)
                self.touch(by, f"changed behaviour {bid}")
                return allb[i]
        raise KeyError(f"No behaviour {bid}")

    # ------------------------------------------------------------------ sources, usage, tests
    def add_source(self, name: str, records: list[dict], by: str = "user") -> str:
        """Store a source document's pages/chunks ({page, text, ...}); returns its doc id."""
        did = slugify(Path(name).stem)[:40] + "-" + hashlib.sha1(name.encode()).hexdigest()[:6]
        self._write_jsonl(f"sources/{did}.jsonl", [{"doc": did, "name": name, **r} for r in records])
        self.touch(by, f"added source {name} ({len(records)} parts)")
        return did

    def sources(self) -> dict[str, list[dict]]:
        d = self.path / "sources"
        return {p.stem: read_jsonl(p) for p in sorted(d.glob("*.jsonl"))} if d.is_dir() else {}

    def usage(self) -> list[dict]:
        return self._read_jsonl("usage/train.jsonl")

    def write_usage(self, items: list[dict], by: str = "periscope"):
        self._write_jsonl("usage/train.jsonl", items)
        self.touch(by, f"wrote {len(items)} training items")

    def probes(self) -> list[dict]:
        return self._read_jsonl("tests/probes.jsonl")

    def regression(self) -> list[dict]:
        return self._read_jsonl("tests/regression.jsonl")

    def write_tests(self, probes: list[dict], regression: list[dict] | None = None, by: str = "periscope"):
        self._write_jsonl("tests/probes.jsonl", probes)
        if regression is not None:
            self._write_jsonl("tests/regression.jsonl", regression)
        self.touch(by, f"wrote {len(probes)} probes" + (f" and {len(regression)} regression items" if regression is not None else ""))

    # ------------------------------------------------------------------ scorecards and compiled artefacts
    def save_scorecard(self, card: dict) -> str:
        card = {**card, "pack_version": card.get("pack_version", self.version)}
        card.setdefault("id", new_id("sc"))
        card.setdefault("at", now_iso())
        _atomic_write(self.file(f"scorecards/{card['id']}.json"), json.dumps(card, indent=1, ensure_ascii=False))
        return card["id"]

    def scorecards(self) -> list[dict]:
        d = self.path / "scorecards"
        if not d.is_dir():
            return []
        cards = []
        for p in d.glob("*.json"):
            try:
                cards.append(json.loads(p.read_text(encoding="utf-8")))
            except Exception:
                continue
        return sorted(cards, key=lambda c: c.get("at", ""), reverse=True)

    def compiled_dir(self, fingerprint: str, compiler: str) -> Path:
        safe = re.sub(r"[^A-Za-z0-9._:-]+", "_", fingerprint)[:120]
        d = self.file(f"compiled/{safe}/{slugify(compiler)}")
        d.mkdir(parents=True, exist_ok=True)
        return d

    def compiled(self) -> list[dict]:
        out = []
        root = self.path / "compiled"
        if not root.is_dir():
            return out
        for fp in sorted(root.iterdir()):
            for comp in sorted(p for p in fp.iterdir() if p.is_dir()) if fp.is_dir() else []:
                sc = comp / "scorecard.json"
                out.append({"fingerprint": fp.name, "compiler": comp.name, "path": str(comp),
                            "scorecard": json.loads(sc.read_text()) if sc.exists() else None})
        return out

    # ------------------------------------------------------------------ summary
    def summary(self) -> dict:
        allf = self.all_facts()
        allb = self.all_behaviours()
        cards = self.scorecards()
        count = lambda rs, st: sum(1 for r in rs if r.get("status") == st)  # noqa: E731
        return {"id": self.id, "slug": self.slug, "name": self.name, "path": str(self.path),
                "description": self.meta.get("description", ""), "version": self.version,
                "updated": self.meta.get("updated"), "teacher": self.meta.get("teacher"),
                "facts": {s: count(allf, s) for s in FACT_STATUS},
                "behaviours": {s: count(allb, s) for s in FACT_STATUS},
                "sources": len(self.sources()), "probes": len(self.probes()), "usage": len(self.usage()),
                "scorecards": len(cards), "last_scorecard": cards[0] if cards else None,
                "compiled": [{k: c[k] for k in ("fingerprint", "compiler")} for c in self.compiled()]}


def holds_personal_copies(meta: dict | None) -> bool:
    """Whether a pack's pack.json (`meta`) marks it as holding material from personal copies of books: its
    `license` or its `licence` (each checked on its own, since a pack can carry both spellings) is "personal-copy",
    or `contains_personal_copies` is set. The one rule PackStore.export and periscope.packs.books share."""
    meta = meta if isinstance(meta, dict) else {}
    return any(str(meta.get(k) or "").strip().lower() == "personal-copy" for k in ("license", "licence")) \
        or bool(meta.get("contains_personal_copies"))


class PackStore:
    """Every pack under the pack roots."""

    def __init__(self, roots: list[str | Path] | None = None):
        self.roots = [Path(r).expanduser() for r in roots] if roots else default_roots()
        self.roots[0].mkdir(parents=True, exist_ok=True)

    @property
    def home(self) -> Path:
        return self.roots[0]

    def list(self) -> list[Pack]:
        out, seen = [], set()
        for root in self.roots:
            if not root.is_dir():
                continue
            for d in sorted(root.iterdir()):
                if (d / "pack.json").exists():
                    try:
                        p = Pack(d)
                    except Exception:
                        continue
                    if p.id not in seen:
                        seen.add(p.id)
                        out.append(p)
        return out

    def get(self, key: str) -> Pack:
        """A pack by id, slug or folder name."""
        for p in self.list():
            if key in (p.id, p.slug, p.path.name):
                return p
        raise KeyError(f"No knowledge pack {key!r} under {', '.join(map(str, self.roots))}")

    def create(self, name: str, description: str = "", by: str = "user", **meta) -> Pack:
        slug = slugify(name)
        d = self.home / slug
        n = 2
        while d.exists():
            d = self.home / f"{slug}-{n}"
            n += 1
        d.mkdir(parents=True)
        info = {"format": FORMAT, "id": uuid.uuid4().hex[:10], "slug": d.name, "name": name,
                "description": description, "created": now_iso(), "updated": now_iso(), "version": 1,
                "languages": ["en"], "license": "private", "history": [{"at": now_iso(), "by": by, "what": "created"}],
                **meta}
        _atomic_write(d / "pack.json", json.dumps(info, indent=1, ensure_ascii=False) + "\n")
        for rel in ("facts.jsonl", "behaviours.jsonl"):
            (d / rel).touch()
        return Pack(d)

    def delete(self, key: str):
        p = self.get(key)
        shutil.rmtree(p.path)

    def export(self, key: str, out_dir: str | Path, force: bool = False) -> str:
        """One `.kpack` file (a zip of the folder, compiled artefacts left out: they are per-model caches).

        A pack built from personal copies of books (`holds_personal_copies`: pack.json `license` or `licence`
        "personal-copy", or `contains_personal_copies: true`; see periscope.packs.books) is for your own use, so
        exporting it raises PermissionError unless `force=True` (to back it up, or move it to another machine of
        yours)."""
        p = self.get(key)
        if not force and holds_personal_copies(p.meta):
            raise PermissionError(f"{p.name!r} holds material from personal copies of books (licence "
                                  f"'personal-copy'), which is for your own use, so it isn't exported. To back it up "
                                  f"or move it to another machine of yours, export with force=True.")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{p.slug}-v{p.version}.kpack"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for f in p.path.rglob("*"):
                rel = f.relative_to(p.path)
                if f.is_file() and rel.parts[0] != "compiled":
                    z.write(f, rel)
        return str(path)

    def import_file(self, path: str | Path) -> Pack:
        with zipfile.ZipFile(path) as z:
            try:
                meta = json.loads(z.read("pack.json"))
            except KeyError:
                raise ValueError(f"{Path(path).name} is not a knowledge pack (no pack.json inside)") from None
            if not isinstance(meta, dict) or not str(meta.get("format", "")).startswith("knowledge-pack/"):
                raise ValueError(f"{Path(path).name} is not a knowledge pack")
            slug = slugify(meta.get("name") or Path(path).stem)
            d = self.home / slug
            n = 2
            while d.exists():
                d = self.home / f"{slug}-{n}"
                n += 1
            d.mkdir(parents=True)
            root = d.resolve()
            for info in z.infolist():
                target = (d / info.filename).resolve()
                if not str(target).startswith(str(root) + os.sep):
                    continue   # zip-slip: nothing outside the pack's folder
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(info))
        pack = Pack(d)
        if any(p.id == pack.id for p in self.list() if p.path != pack.path):
            pack.meta["id"] = uuid.uuid4().hex[:10]
        pack.meta["slug"] = d.name
        pack.touch("import", f"imported from {Path(path).name}")
        return pack
