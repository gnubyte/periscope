"""Turn strands (Periscope's first way of keeping what you taught a model, see periscope/strands.py) into knowledge
packs, so everything you kept lives in one place, in the format both Vision and Periscope read.

    from periscope.strands import StrandStore, SourceStore
    from periscope.packs import PackStore
    from periscope.packs.migrate import migrate_strands

    data = Path.home() / ".periscope"
    report = {}
    packs = migrate_strands(StrandStore(data / "strands"), SourceStore(data / "sources"), PackStore(), report=report)
    for row in report["strands"]:
        print(row["name"], "->", row["pack"], row["behaviours_added"], "behaviours")

Or from a terminal: `python -m periscope.packs migrate-strands`.

What goes where, one pack per strand:

- **Chat examples** (accepted answers from Vision captures) become `behaviours.jsonl` records: the conversation
  before the answer and the answer, confirmed (you accepted them in Vision). An example with a preference pair also
  gives a second behaviour asked the way the corrected turn was, with the answer you corrected as `rejected`, as
  extract.behaviours_from_episodes does. An example strands weighted 0.3 (strands' weight for an answer you never
  rated) is added as proposed and tagged "unrated", for you to look at.
- **Document pages** (from PDFs) become the pack's sources (`sources/<doc>.jsonl`, one record per page), taken
  from the strand's document sets when Periscope still has them (so each page keeps how it was read). When one of
  them has been deleted, its pages come from the strand's own examples (a note says so; a page Periscope still
  has wins over the strand's copy of it).
- **Questions and answers** written from those pages become proposed facts ("Q: … A: …", tagged "from-qa" and
  "needs-rewording": reword them, or let a teacher propose proper facts), with the answer as the quote when it
  appears word for word on its page. Pass a `teacher` to also have it propose facts from each document's pages,
  each backed by a checked quote (extract.facts_from_pages). Each document is read by a teacher once: a later run
  with a teacher reads only documents no teacher has read yet without errors, even if the strand hasn't changed.
- **Each fitted delta** is copied under `compiled/legacy-<model>/lora/` (delta.npz, steer.npy if any, config.json
  with the signature it was fitted on) with a `NEEDS_REFIT` marker and `"needs_refit": true`: it was trained on
  the strand's examples, not compiled from the pack, and has no scorecard, so recompile the pack on that model to
  get an artefact that is tested and can be kept.

Running it again doesn't duplicate anything: a pack remembers the strand it came from (pack.json
`migrated_from`), a strand that hasn't changed since is skipped (unless a teacher is asked for and hasn't read all
its documents yet), and a changed one only adds what's new. Every behaviour and question-and-answer fact made from
a strand example carries a key for that example (`source.origin`), and the keys already imported are kept in
`migrated_from.imported`, so an item you reworded, edited or deleted in the pack never comes back as a new one. A
source already there with the same text isn't written again, and a delta already copied isn't copied again. A
migration that stopped part-way (a teacher that failed or answered with something unusable) isn't marked done, so
the next run tries again. Strands that were themselves compiled from a pack (compile_lora) are skipped: their pack
already holds everything.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
from pathlib import Path

from .pack import Pack, PackStore, now_iso

UNRATED_WEIGHT = 0.3        # strands.examples_from_episodes gives answers nobody rated this weight
LEGACY_PREFIX = "legacy-"   # compiled/legacy-<fit key>/lora/
REFIT_WHY = ("Made by a strand before knowledge packs: it was trained on the strand's examples, not compiled from "
             "this pack, and it has no scorecard. Recompile the pack on this model (python -m periscope.packs compile, "
             "or Periscope's Packs screen) to get an artefact that is tested and can be kept.")
_LABEL = re.compile(r"^(?P<name>.*?)\s+p\.\s*(?P<page>\d+)\s*$")


def _parse_label(label: str) -> tuple[str, int | None]:
    """'manual.pdf p.3' -> ('manual.pdf', 3); anything else -> (label, None)."""
    m = _LABEL.match(str(label or "").strip())
    if m:
        return m.group("name").strip(), int(m.group("page"))
    return str(label or "").strip() or "document", None


def _source_kind(name: str) -> str:
    return "pdf" if name.lower().endswith(".pdf") else "note"


def _sha(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _copy_if_changed(src: Path, dst: Path) -> bool:
    """Copy `src` to `dst` unless `dst` already holds the same bytes; returns whether it copied."""
    if dst.exists() and dst.stat().st_size == src.stat().st_size and _sha(dst) == _sha(src):
        return False
    shutil.copyfile(src, dst)
    return True


def _write_if_changed(path: Path, text: str) -> bool:
    if path.exists() and path.read_text(encoding="utf-8") == text:
        return False
    path.write_text(text, encoding="utf-8")
    return True


# ====================================================================================================== pieces


def _chat_source(ex: dict, sid: str) -> dict:
    chat, _, turn = str(ex.get("source") or "").rpartition("#")
    if not chat and not turn:
        return {"kind": "chat", "ref": None, "turn": None, "strand": sid}
    return {"kind": "chat", "ref": chat or None, "turn": int(turn) if turn.isdigit() else (turn or None), "strand": sid}


def origin_key(sid: str, ex: dict, part: str = "") -> str:
    """A key for one strand example (and which item made from it: "" or "pair"), the same on every run: what a
    migrated item remembers it came from (`source.origin`), so it is imported once, however it is edited later."""
    fields = {k: ex.get(k) for k in ("kind", "origin", "system", "turns", "target", "text", "source", "pair")}
    raw = json.dumps([sid, part, fields], ensure_ascii=False, sort_keys=True, default=str)
    return "o-" + hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def behaviours_from_examples(examples: list[dict], sid: str, drops: list | None = None) -> list[dict]:
    """behaviours.jsonl records from a strand's chat examples (not its question-and-answer ones, which are facts).
    Each record's source carries `origin`, the key of the example it was made from (see `origin_key`)."""
    out = []
    for i, ex in enumerate(examples):
        if ex.get("kind") != "chat" or ex.get("origin") in ("qa", "fact"):
            continue
        turns = [[str(r), str(t)] for r, t in (ex.get("turns") or []) if str(t).strip()]
        accepted = str(ex.get("target") or "").strip()
        if not turns or not accepted:
            if drops is not None:
                drops.append({"example": i, "reason": "no conversation or no answer"})
            continue
        try:
            weight = float(ex.get("weight", 1.0))
        except (TypeError, ValueError):
            weight = 1.0
        unrated = abs(weight - UNRATED_WEIGHT) < 1e-9
        base = {"system": ex.get("system"), "accepted": str(ex.get("target")), "weight": weight,
                "source": _chat_source(ex, sid), "status": "proposed" if unrated else "confirmed",
                "tags": ["migrated"] + (["unrated"] if unrated else [])}
        out.append({**base, "turns": turns, "rejected": None, "feedback": ex.get("feedback") or None,
                    "source": {**base["source"], "origin": origin_key(sid, ex)}})
        pair = ex.get("pair") if isinstance(ex.get("pair"), dict) else None
        if pair and str(pair.get("rejected") or "").strip():
            pturns = [[str(r), str(t)] for r, t in (pair.get("turns") or []) if str(t).strip()]
            if pturns:
                out.append({**base, "system": pair.get("system", ex.get("system")), "turns": pturns,
                            "rejected": str(pair["rejected"]), "feedback": None,
                            "source": {**base["source"], "pair": True, "origin": origin_key(sid, ex, "pair")}})
    return out


def _doc_pages(strand: dict, examples: list[dict], source_store, notes: list) -> dict[str, list[dict]]:
    """{document name: [{"page", "text", "read"}]} from the strand's document sets (when Periscope still has them)
    and, when any set couldn't be loaded (deleted, or no source store), from the strand's own doc examples too. A
    page a loaded set has wins over the strand's copy of the same page (it records how the page was read)."""
    docs: dict[str, dict] = {}

    def add(label: str, text: str, read: str | None) -> bool:
        name, page = _parse_label(label)
        if not (text or "").strip():
            return False
        pages = docs.setdefault(name, {})
        if page is None:
            if any(p["text"] == text for p in pages.values()):
                return False
            page = max(pages, default=0) + 1
        if page in pages:
            return False
        pages[page] = {"page": page, "text": text, "read": read or "unknown"}
        return True

    set_ids = list((strand.get("sources") or {}).get("documents") or [])
    missing = []
    for set_id in set_ids:
        if source_store is None:
            missing.append((set_id, "Periscope's document sets aren't there"))
            continue
        try:
            items = source_store.items(set_id)
        except Exception as e:  # noqa: BLE001 — a deleted document set: its pages come from the examples
            missing.append((set_id, str(e)))
            continue
        for it in items:
            if it.get("kind") == "doc":
                add(it.get("source", ""), it.get("text", ""), it.get("read"))
    if missing or not set_ids:
        from_examples = set()
        for ex in examples:
            if ex.get("kind") == "doc" and add(ex.get("source", ""), ex.get("text", ""), None):
                from_examples.add(_parse_label(ex.get("source", ""))[0])
        for set_id, why in missing:
            notes.append(f"document set {set_id} isn't in Periscope any more ({why})")
        if missing:
            notes.append(f"took the pages of {', '.join(sorted(from_examples))} from the strand's own copy"
                         if from_examples else "the strand's own examples hold no pages the loaded document sets "
                                               "lack, so the missing set's pages couldn't be recovered")
    return {name: [pages[k] for k in sorted(pages)] for name, pages in docs.items()}


def facts_from_qa(examples: list[dict], pages: dict[str, list[dict]], sid: str) -> list[dict]:
    """Proposed facts from a strand's question-and-answer examples (written from document pages). Each fact's source
    carries `origin`, the key of the example it was made from (see `origin_key`)."""
    from .extract import span_problem
    out = []
    for ex in examples:
        if ex.get("kind") != "chat" or ex.get("origin") != "qa":
            continue
        turns = ex.get("turns") or []
        q = str(turns[0][1]).strip() if turns else ""
        a = str(ex.get("target") or "").strip()
        if not q or not a:
            continue
        name, page = _parse_label(ex.get("source", ""))
        src = {"kind": _source_kind(name), "ref": name, "from": "strand question", "strand": sid,
               "origin": origin_key(sid, ex)}
        if page is not None:
            src["page"] = page
        page_text = next((p["text"] for p in pages.get(name, []) if p["page"] == page), "")
        if page_text and span_problem(a, page_text) is None:
            src["span"] = a
        out.append({"subject": q, "relation": "answer", "object": a, "statement": f"Q: {q} A: {a}", "aliases": [],
                    "kind": "new", "source": src, "status": "proposed", "confidence": 0.5,
                    "tags": ["migrated", "from-qa", "needs-rewording"]})
    return out


def _has_source(pack: Pack, name: str, records: list[dict]) -> bool:
    texts = [r.get("text") for r in records]
    for recs in pack.sources().values():
        if recs and recs[0].get("name") == name and [r.get("text") for r in recs] == texts:
            return True
    return False


def _legacy_deltas(pack: Pack, strand_store, strand: dict, notes: list) -> list[str]:
    """Copy each fit's delta under compiled/legacy-<key>/lora/ with a needs-refit marker; returns the keys copied
    or refreshed (a delta already there, unchanged, isn't listed)."""
    sid = strand["id"]
    changed = []
    for key, fit in sorted((strand.get("fits") or {}).items()):
        src = strand_store.dir(sid) / "deltas" / f"{key}.npz"
        if not src.exists():
            notes.append(f"the fit on {key} has no delta file ({src.name}); nothing copied")
            continue
        out = pack.compiled_dir(f"{LEGACY_PREFIX}{key}", "lora")
        wrote = _copy_if_changed(src, out / "delta.npz")
        steer = strand_store.dir(sid) / "steer" / f"{key}.npy"
        if steer.exists():
            wrote |= _copy_if_changed(steer, out / "steer.npy")
        sig = fit.get("signature") if isinstance(fit.get("signature"), dict) else {}
        config = {"compiler": "lora", "legacy": True, "needs_refit": True, "why": REFIT_WHY, "strand_id": sid,
                  "strand_name": strand.get("name"), "fit_key": key, "fingerprint": sig.get("fingerprint"),
                  "model": sig.get("name"), "signature": sig, "targets": fit.get("targets") or [],
                  "rank": fit.get("rank"), "alpha": fit.get("alpha"), "how": fit.get("how"),
                  "fitted": fit.get("created"), "pack_id": pack.id}
        wrote |= _write_if_changed(out / "config.json", json.dumps(config, indent=1, ensure_ascii=False, default=str))
        wrote |= _write_if_changed(out / "NEEDS_REFIT", REFIT_WHY + "\n")
        if wrote:
            changed.append(key)
    return changed


def _migrated_from(pack: Pack) -> dict:
    m = pack.meta.get("migrated_from")
    return m if isinstance(m, dict) else {}


def _pages_hash(records: list[dict]) -> str:
    """What a document's pages say, as a short hash: a document a teacher has read is read again only if it changed."""
    raw = json.dumps([[r.get("page"), r.get("text")] for r in records], ensure_ascii=False)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _origins_in(pack: Pack) -> set[str]:
    """The origin keys the pack's facts and behaviours carry (see origin_key)."""
    out = set()
    for rec in pack.all_facts() + pack.all_behaviours():
        src = rec.get("source")
        if isinstance(src, dict) and src.get("origin"):
            out.add(str(src["origin"]))
    return out


def _teacher_pending(m: dict) -> bool:
    """Whether a teacher still has documents of this strand to read (as of the last run)."""
    return not m.get("teacher_done")


# ====================================================================================================== the migration


def migrate_strand(strand_store, source_store, pack_store: PackStore, sid: str, teacher=None,
                   existing: Pack | None = None) -> tuple[Pack | None, dict]:
    """Migrate one strand (see the module docstring). Returns (its pack, or None if skipped; a row for the report).

    pack.json `migrated_from` records: the strand (`strand_id`, `strand_name`), the strand's `updated` time once a
    run finished without errors (`strand_updated`; a run that stopped part-way leaves the earlier value, so the next
    run does it again), the origin keys of every item imported (`imported`), the documents a teacher has read
    without errors (`teacher_docs`: name -> hash of their pages) and whether that was all of them
    (`teacher_done`)."""
    strand = strand_store.get(sid)
    name = str(strand.get("name") or sid)
    row = {"strand": sid, "name": name, "pack": None, "created": False, "skipped": None, "behaviours_added": 0,
           "facts_added": 0, "sources_added": [], "deltas": [], "dropped": [], "notes": [], "errors": []}
    from_pack = (strand.get("sources") or {}).get("pack")
    if from_pack:
        row["skipped"] = f"compiled from the knowledge pack {from_pack}: the pack already holds its examples"
        return None, row
    before_m = _migrated_from(existing) if existing is not None else {}
    unchanged = existing is not None and before_m.get("strand_updated") == strand.get("updated")
    if unchanged and (teacher is None or not _teacher_pending(before_m)):
        row.update(pack=existing.slug, skipped="unchanged since it was migrated"
                   + (" (and a teacher has read its documents)" if teacher is not None else ""))
        return existing, row
    try:
        examples = strand_store.examples(sid)
    except (ValueError, OSError) as e:
        examples = []
        row["errors"].append(f"couldn't read the strand's examples: {e}")
    if not examples:
        row["notes"].append("the strand keeps no examples; only its deltas were migrated")

    origin = {"kind": "strand", "strand_id": sid, "strand_name": name, "strand_updated": strand.get("updated"),
              "at": now_iso()}
    pack = existing
    if pack is None:
        # strand_updated is recorded only once everything below has worked, so a migration that stops part-way
        # (a teacher that fails, a full disk) is redone on the next run instead of being skipped as "unchanged".
        pack = pack_store.create(name, description=f"Migrated from the strand “{name}” ({sid}).", by="migrate",
                                 migrated_from={**origin, "strand_updated": None})
        row["created"] = True
    row["pack"] = pack.slug
    present = _origins_in(pack)
    remembered = {str(k) for k in before_m.get("imported") or []}
    imported = remembered | present
    origin_of = lambda rec: (rec.get("source") or {}).get("origin")  # noqa: E731

    behaviours = behaviours_from_examples(examples, sid, row["dropped"])
    fresh = [b for b in behaviours if origin_of(b) not in imported]
    if fresh:
        row["behaviours_added"] = len(pack.add_behaviours(fresh, by="migrate"))

    pages = _doc_pages(strand, examples, source_store, row["notes"])
    for doc_name, records in pages.items():
        if _has_source(pack, doc_name, records):
            continue
        pack.add_source(doc_name, [{**r, "strand": sid} for r in records], by="migrate")
        row["sources_added"].append(doc_name)

    qa = facts_from_qa(examples, pages, sid)
    facts = [f for f in qa if origin_of(f) not in imported]
    removed = {origin_of(r) for r in behaviours + qa} & (remembered - present)
    if removed:
        row["notes"].append(f"{len(removed)} item(s) imported by an earlier run and since removed from the pack "
                            f"weren't added again")
    complete = not row["errors"]
    teacher_docs = dict(before_m.get("teacher_docs") or {})
    teacher_done = all(teacher_docs.get(n) == _pages_hash(r) for n, r in pages.items())
    if teacher is not None:
        from . import extract
        from .teacher import TeacherError
        rep: dict = {}
        teacher_done = True
        for doc_name, records in pages.items():
            h = _pages_hash(records)
            if teacher_docs.get(doc_name) == h:
                continue                    # a teacher read these very pages before
            errors_before = len(rep.get("errors") or [])
            try:
                facts += extract.facts_from_pages(records, teacher, doc_name, report=rep)
            except TeacherError as e:
                teacher_done = False
                row["errors"].append(f"the teacher couldn't read {doc_name} ({e}); run the migration again to retry")
                continue
            if len(rep.get("errors") or []) > errors_before:
                teacher_done = False        # it answered, but not with anything usable: try again next run
                row["errors"].append(f"the teacher's replies about {doc_name} weren't usable ("
                                     + "; ".join(str(e.get("error", e)) if isinstance(e, dict) else str(e)
                                                 for e in (rep.get("errors") or [])[errors_before:][:3])
                                     + "); run the migration again to retry")
                continue
            teacher_docs[doc_name] = h
        row["teacher_report"] = {k: rep.get(k) for k in ("counts", "dropped_by_reason", "notes", "errors")}
        complete = complete and teacher_done
    if facts:
        before = {f.get("id") for f in pack.all_facts()}
        stored = pack.add_facts(facts, by="migrate")
        row["facts_added"] = sum(1 for f in stored if f.get("id") not in before)

    row["deltas"] = _legacy_deltas(pack, strand_store, strand, row["notes"])
    imported |= {origin_of(r) for r in behaviours + qa if origin_of(r)}
    record = {**origin, "imported": sorted(imported), "teacher_docs": teacher_docs, "teacher_done": teacher_done}
    if not complete:
        record["strand_updated"] = before_m.get("strand_updated") if existing is not None else None
    row["complete"] = complete
    if record != {**_migrated_from(pack), "at": record["at"]}:
        pack.set_meta(by="migrate", migrated_from=record)
    return pack, row


def migrate_strands(strand_store, source_store, pack_store: PackStore, teacher=None,
                    report: dict | None = None) -> list[Pack]:
    """Every strand in `strand_store` as a knowledge pack in `pack_store` (see the module docstring). `source_store`
    (a strands.SourceStore, or None) supplies the documents strands were built from. Returns the packs, one per
    strand migrated now or before (strands compiled from a pack are skipped). `report`, if given, is filled with
    {"strands": [one row per strand: strand, name, pack, created, skipped, behaviours_added, facts_added,
    sources_added, deltas, dropped, notes, errors, and for strands migrated now `complete` (False: something
    failed, so the next run does it again) and, with a teacher, `teacher_report`]}."""
    rep = report if report is not None else {}
    rows = rep.setdefault("strands", [])
    by_strand = {}
    for p in pack_store.list():
        m = _migrated_from(p)
        if m.get("kind") == "strand" and m.get("strand_id"):
            by_strand.setdefault(m["strand_id"], p)
    summaries = sorted(strand_store.list(), key=lambda s: (s.get("created") or 0, s.get("id") or ""))
    packs: list[Pack] = []
    for s in summaries:
        sid = s.get("id")
        if not sid:
            continue
        try:
            pack, row = migrate_strand(strand_store, source_store, pack_store, sid, teacher=teacher,
                                       existing=by_strand.get(sid))
        except Exception as e:  # noqa: BLE001 — one broken strand doesn't stop the others; it is reported
            rows.append({"strand": sid, "name": s.get("name"), "pack": None, "created": False,
                         "skipped": f"failed: {e.__class__.__name__}: {e}", "behaviours_added": 0, "facts_added": 0,
                         "sources_added": [], "deltas": [], "dropped": [], "notes": [], "errors": [str(e)]})
            continue
        rows.append(row)
        if pack is not None:
            packs.append(pack)
    return packs
