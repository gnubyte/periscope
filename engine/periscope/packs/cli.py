"""`python -m periscope.packs <command>`: knowledge packs from a terminal.

Every command is a thin layer over plain Python you can call yourself (periscope.packs.jobs, and the modules it
calls: pack, extract, augment, tests_build, evaluate, fingerprint, engram_addr, migrate). Run
`python -m periscope.packs --help` for the commands, and `python -m periscope.packs <command> --help` for one.
In code, `cli.main(["list", "--json"])` runs a command and returns its exit code.
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import logging
import os
import sys
import traceback
from pathlib import Path

from .pack import FACT_KINDS, FACT_STATUS, Pack, PackStore
from .teacher import VISION_URL, TeacherError

EXIT_OK = 0
EXIT_ERROR = 1          # the command ran and failed (bad input, a teacher that returned nothing usable...)
EXIT_USAGE = 2          # the command line itself is wrong (argparse's own code)
EXIT_NOT_FOUND = 3      # no such pack, fact, file or scorecard
EXIT_UNREACHABLE = 4    # the teacher, judge or model being tested isn't answering

PROG = "python -m periscope.packs"

DESCRIPTION = f"""\
Knowledge packs from a terminal: what your private models should know (facts) and how they should answer
(behaviours), kept as plain files in ~/KnowledgePacks (or $KNOWLEDGE_PACKS, or --packs), tested against any model,
and compiled into models where that pays. The format is in docs/knowledge-packs.md.

A typical session (each step prints what it did, and what it dropped and why):
  {PROG} create "Godot 4"
  {PROG} import-pdf godot-4 godot-docs.pdf             the teacher proposes facts, each with a checked quote
  {PROG} import-capture godot-4 chat.jsonl --teacher   answers you accepted in Vision become behaviours
  {PROG} facts godot-4 --status proposed
  {PROG} confirm godot-4 f-3b9e1c0a2d f-71c0aa45e1      only confirmed facts are tested, served or compiled
  {PROG} build-tests godot-4                            held-out questions (tests/probes.jsonl)
  {PROG} score godot-4 --target-url http://spark.local:8080/v1 --model qwen4-35b-a3b
  {PROG} compile godot-4 --model ~/models/qwen3.5-4b.gguf          train it in, then score base vs compiled
  {PROG} promote godot-4 --model ~/models/qwen3.5-4b.gguf --to qwen3.5-godot   only if the scorecard says so

The teacher is a big model that reads documents, writes tests and judges answers: any OpenAI-compatible server.
By default it is Vision's local API server ({VISION_URL}; turn it on in Vision > Settings > General >
Local API server), which reaches every model route you set up in Vision by name. Which teacher a command uses,
first match wins: --teacher-url / --teacher-model / --teacher-key-env, the pack's pack.json "teacher",
Periscope's Teacher setting ($PERISCOPE_DATA/settings.json), then Vision with its main model.
"""

EPILOG = """\
exit codes: 0 done, 1 failed, 2 bad command line, 3 not found (pack, fact, file, scorecard),
4 a server isn't answering (teacher, judge, or the model being tested).

Add --json to any command for machine-readable output, -v to see every dropped item as it is dropped."""


class CliError(Exception):
    """A failure with a message for the person and an exit code."""

    def __init__(self, message: str, code: int = EXIT_ERROR):
        super().__init__(message)
        self.code = code


class _Formatter(argparse.RawDescriptionHelpFormatter):
    def __init__(self, prog):
        super().__init__(prog, max_help_position=34, width=118)


# ====================================================================================================== helpers


def _store(args) -> PackStore:
    """The packs (--packs, else $KNOWLEDGE_PACKS, else ~/KnowledgePacks); a broken pack folder is skipped, not fatal."""
    from . import jobs
    roots = []
    for r in getattr(args, "packs", None) or []:
        roots += [p for p in str(r).split(os.pathsep) if p]
    return jobs.pack_store(roots or None)


def _positive_int(text: str) -> int:
    """argparse type: a whole number of at least 1."""
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, not {text!r}") from None
    if n < 1:
        raise argparse.ArgumentTypeError(f"must be 1 or more (got {n})")
    return n


def _count_or_all(text: str) -> int:
    """argparse type: a whole number of at least 0 (0 means no limit)."""
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, not {text!r}") from None
    if n < 0:
        raise argparse.ArgumentTypeError(f"must be 0 (no limit) or more (got {n})")
    return n


def _pack(args) -> Pack:
    store = _store(args)
    try:
        return store.get(args.pack)
    except KeyError:
        names = ", ".join(p.slug for p in store.list()) or "none yet"
        raise CliError(f"No knowledge pack {args.pack!r} under {', '.join(map(str, store.roots))} (packs: {names}). "
                       f"See `{PROG} list`, or make it with `{PROG} create`.", EXIT_NOT_FOUND) from None


def _progress(args):
    """Where progress lines go: stderr (so stdout stays clean for --json), unless --quiet."""
    if getattr(args, "quiet", False):
        return None
    return lambda s: print(f"  {s}", file=sys.stderr, flush=True)


def _out(args, data, text: str):
    """Print the command's result: JSON with --json, else the text. Only this writes to stdout (main() sends
    anything else printed while a command runs, such as training progress from the libraries, to stderr), so
    `--json` output can always be parsed."""
    out = getattr(args, "_stdout", None) or sys.stdout
    if getattr(args, "json", False):
        print(json.dumps(data, indent=1, ensure_ascii=False, default=str), file=out)
    else:
        print(text, file=out)


def _teacher_override(args) -> dict:
    return {k: v for k, v in (("base_url", getattr(args, "teacher_url", None)),
                              ("model", getattr(args, "teacher_model", None)),
                              ("api_key_env", getattr(args, "teacher_key_env", None)),
                              ("cache_dir", getattr(args, "teacher_cache", None))) if v}


def _teacher(args, pack: Pack | None, wanted: bool = True):
    """The teacher for this command (None with --no-teacher, or when `wanted` is False)."""
    from . import jobs
    if not wanted or getattr(args, "no_teacher", False):
        return None
    return jobs.resolve_teacher(pack, _teacher_override(args))


def _asked_for_teacher(args) -> bool:
    return bool(getattr(args, "teacher", False) or _teacher_override(args))


def _report_lines(rep: dict | None) -> list[str]:
    """What a report says, as a few indented lines: drops by reason, notes, errors."""
    rep = rep or {}
    lines = []
    by = rep.get("dropped_by_reason") or {}
    if by:
        lines.append(f"  dropped {sum(by.values())}: " + ", ".join(f"{why} {n}" for why, n in
                                                                 sorted(by.items(), key=lambda kv: -kv[1])))
    for n in rep.get("notes") or []:
        lines.append(f"  note: {n}")
    for e in rep.get("errors") or []:
        lines.append(f"  error: {e.get('stage', '')}: {e.get('error', '')}" if isinstance(e, dict) else f"  error: {e}")
    return lines


def _fact_line(f: dict, width: int = 100) -> str:
    from .retrieval import source_label
    stmt = " ".join(str(f.get("statement") or "").split())
    if len(stmt) > width:
        stmt = stmt[:width - 1] + "…"
    label = source_label(f)
    return f"  {f.get('id', '?'):<14} {f.get('status', '?'):<9} {stmt}" + (f"  {label}" if label else "")


def _pct(v) -> str:
    return "-" if not isinstance(v, (int, float)) else f"{v * 100:.0f}%"


def _card_headline(card: dict) -> str:
    conds = card.get("conditions") or {}
    acc = "  ".join(f"{k} {_pct((c or {}).get('accuracy'))}" for k, c in conds.items())
    t = card.get("target") or {}
    return f"{card.get('id', '?')}  {card.get('at', '')}  {t.get('model') or '?'}  v{card.get('pack_version', '?')}  {acc}"


def _confirm_hint(pack: Pack, n: int) -> str:
    return (f"Review them: {PROG} facts {pack.slug} --status proposed   then: {PROG} confirm {pack.slug} ID..."
            if n else "")


# ====================================================================================================== commands: packs


def cmd_list(args):
    store = _store(args)
    packs = store.list()
    skipped = list(getattr(store, "skipped", []) or [])
    data = {"roots": [str(r) for r in store.roots], "packs": [p.summary() for p in packs], "skipped": skipped}
    for s in data["packs"]:
        s.pop("last_scorecard", None)
    for s in skipped:
        print(f"warning: skipped {s['path']}: {s['why']}", file=sys.stderr)
    if not packs:
        _out(args, data, f"No knowledge packs yet in {store.home}.\nMake one: {PROG} create \"Godot 4\"")
        return
    w = max(len(p.slug) for p in packs) + 2
    lines = [f"Knowledge packs in {', '.join(map(str, store.roots))}"]
    for s in data["packs"]:
        f, b = s["facts"], s["behaviours"]
        lines.append(f"  {s['slug']:<{w}} v{s['version']:<4} facts {f['confirmed']} confirmed, {f['proposed']} proposed"
                     f"   behaviours {b['confirmed'] + b['proposed']}   probes {s['probes']}   scorecards "
                     f"{s['scorecards']}   {s['name']}")
    _out(args, data, "\n".join(lines))


def cmd_create(args):
    if not (args.name or "").strip():
        raise CliError("A pack needs a name, e.g. \"Godot 4\".", EXIT_USAGE)
    store = _store(args)
    meta = {}
    teacher = _teacher_override(args)
    teacher.pop("cache_dir", None)
    if teacher:
        meta["teacher"] = {"base_url": teacher.get("base_url") or VISION_URL, "model": teacher.get("model", ""),
                           **({"api_key_env": teacher["api_key_env"]} if teacher.get("api_key_env") else {})}
    pack = store.create(args.name, description=args.description or "", by="user", **meta)
    _out(args, pack.summary(), f"Created {pack.name!r} as {pack.slug} at {pack.path}"
         + (f"\n  teacher: {meta['teacher'].get('model') or 'default model'} at {meta['teacher']['base_url']}"
            if teacher else ""))


def cmd_show(args):
    from . import jobs
    pack = _pack(args)
    s = jobs.pack_summary(pack)
    data = {**s, "history": (pack.meta.get("history") or [])[-10:], "teacher_resolved": None}
    t = jobs.resolve_teacher(pack, _teacher_override(args))
    data["teacher_resolved"] = {"base_url": t.base_url, "model": t.model,
                                "from": "pack.json" if pack.meta.get("teacher") else "settings or default"}
    f, b = s["facts"], s["behaviours"]
    lines = [f"{s['name']} ({s['slug']}) v{s['version']}  {s['path']}"]
    if s.get("description"):
        lines.append(f"  {s['description']}")
    lines += [f"  facts: {f['confirmed']} confirmed, {f['proposed']} proposed, {f['rejected']} rejected",
              f"  behaviours: {b['confirmed']} confirmed, {b['proposed']} proposed",
              f"  sources: {s['sources']}   probes: {s['probes']} ({s['controls']} control facts)   training items: "
              f"{s['usage']}   scorecards: {s['scorecards']}",
              f"  teacher: {jobs.describe_teacher(t)}"
              + (" (from pack.json)" if pack.meta.get("teacher") else "")]
    if s.get("last_scorecard"):
        lines.append(f"  last scorecard: {_card_headline(s['last_scorecard'])}")
    data["compiled_detail"] = jobs.compiled_summary(pack)
    for c in data["compiled_detail"]:
        v = c.get("verdict")
        lines.append(f"  compiled: {c['fingerprint']}/{c['compiler']}" + (f" on {c['model']}" if c.get("model") else "")
                     + ("  (needs re-fit)" if c["needs_refit"] else "")
                     + ("" if v is None else "  (worth keeping)" if v.get("promote") else "  (not worth keeping)"))
    for h in data["history"][-5:]:
        lines.append(f"  {h.get('at', '')}  {h.get('by', '')}: {h.get('what', '')}")
    _out(args, data, "\n".join(lines))


def cmd_add_fact(args):
    from . import jobs
    pack = _pack(args)
    statement = (args.statement or "").strip()
    if not statement and not (args.subject and args.relation and args.object):
        raise CliError("Give the fact as a sentence, or all of --subject, --relation and --object.", EXIT_USAGE)
    fact = {"statement": statement, "subject": args.subject or "", "relation": args.relation or "",
            "object": args.object or "", "aliases": list(args.alias or []), "kind": args.kind,
            "tags": list(args.tag or [])}
    if args.source_ref:
        fact["source"] = {"kind": "note", "ref": args.source_ref}
    if args.proposed:
        fact["status"] = "proposed"
    # The same statement, or the same full subject/relation/object, is the same fact (jobs.add_facts).
    res = jobs.add_facts(pack, [fact], by="user")
    rec, added = res["facts"][0], res["added"] == 1
    _out(args, {"fact": rec, "added": added},
         (f"Added {rec['id']} ({rec['status']}) to {pack.slug}: {rec['statement']}" if added else
          f"Already in {pack.slug} as {rec['id']} ({rec.get('status')}): {rec.get('statement')}"))


def cmd_facts(args):
    pack = _pack(args)
    facts = pack.all_facts()
    if args.status != "all":
        facts = [f for f in facts if f.get("status") == args.status]
    shown = facts if not args.limit else facts[:args.limit]
    data = {"pack": pack.slug, "status": args.status, "total": len(facts), "facts": shown}
    if not facts:
        _out(args, data, f"No {'' if args.status == 'all' else args.status + ' '}facts in {pack.slug}.")
        return
    lines = [f"{len(facts)} {'' if args.status == 'all' else args.status + ' '}fact(s) in {pack.slug}:"]
    lines += [_fact_line(f) for f in shown]
    if len(shown) < len(facts):
        lines.append(f"  ... and {len(facts) - len(shown)} more (--limit {args.limit})")
    _out(args, data, "\n".join(lines))


def cmd_behaviours(args):
    pack = _pack(args)
    items = pack.all_behaviours()
    if args.status != "all":
        items = [b for b in items if b.get("status") == args.status]
    data = {"pack": pack.slug, "status": args.status, "total": len(items), "behaviours": items}
    lines = [f"{len(items)} behaviour(s) in {pack.slug}:"]
    for b in items:
        ask = " ".join(str((b.get("turns") or [["", ""]])[-1][1]).split())[:60]
        ans = " ".join(str(b.get("accepted") or "").split())[:60]
        lines.append(f"  {b.get('id', '?'):<14} {b.get('status', '?'):<9} {ask!r} -> {ans!r}"
                     + ("  (corrected pair)" if b.get("rejected") else ""))
    _out(args, data, "\n".join(lines))


def _set_status(args, verb: str):
    pack = _pack(args)
    known = {f.get("id"): f for f in pack.all_facts()}
    ids = list(args.ids or [])
    if verb == "confirm" and args.all_proposed:
        proposed = [fid for fid, f in known.items() if f.get("status") == "proposed"]
        if not proposed and not ids:
            _out(args, {"pack": pack.slug, "confirmed": 0, "unknown": [], "version": pack.version},
                 f"No proposed facts in {pack.slug} to confirm.")
            return
        ids += proposed
    if not ids:
        raise CliError(f"Name the facts to {verb} (ids from `{PROG} facts {pack.slug}`)"
                       + (", or use --all-proposed." if verb == "confirm" else "."), EXIT_USAGE)
    unknown = [i for i in ids if i not in known]
    found = [i for i in dict.fromkeys(ids) if i in known]
    if not found:
        raise CliError(f"No fact {', '.join(unknown)} in {pack.slug}. See `{PROG} facts {pack.slug}`.", EXIT_NOT_FOUND)
    n = pack.confirm(found) if verb == "confirm" else pack.reject(found)
    past = "confirmed" if verb == "confirm" else "rejected"
    lines = [f"{past.capitalize()} {n} fact(s) in {pack.slug} (now v{pack.version})."]
    if len(found) > n:
        lines.append(f"  {len(found) - n} were {past} already.")
    if unknown:
        lines.append(f"  not found: {', '.join(unknown)}")
    _out(args, {"pack": pack.slug, past: n, "unknown": unknown, "version": pack.version}, "\n".join(lines))
    if unknown:
        print(f"warning: no fact {', '.join(unknown)} in {pack.slug}", file=sys.stderr)


def cmd_confirm(args):
    _set_status(args, "confirm")


def cmd_reject(args):
    _set_status(args, "reject")


# ====================================================================================================== commands: imports


def cmd_import_capture(args):
    from . import jobs
    pack = _pack(args)
    episodes = jobs.read_capture_file(args.file)
    teacher = _teacher(args, pack, wanted=_asked_for_teacher(args))
    res = jobs.import_capture(pack, episodes, teacher, log=_progress(args))
    lines = [f"Imported {Path(args.file).name} into {pack.slug} (v{res['version']}): {res['episodes']} episode(s), "
             f"{res['behaviours_added']} behaviour(s) added"
             + (f", {res['behaviours_already_there']} already there" if res["behaviours_already_there"] else "") + "."]
    if teacher is not None:
        kinds = {}
        for c in res.get("corrections") or []:
            kinds[c["type"]] = kinds.get(c["type"], 0) + 1
        about = {"FACT": "about facts", "BEHAVIOUR": "about how to answer", "unclear": "unclear"}
        lines.append(f"  {res['facts_proposed']} fact(s) proposed from corrections"
                     + (f", {res['facts_already_there']} already there" if res.get("facts_already_there") else "")
                     + (f" (corrections: {', '.join(f'{n} {about.get(k, k)}' for k, n in kinds.items())})"
                        if kinds else ""))
    else:
        lines.append(f"  (add --teacher to also have the teacher pull facts out of your corrections)")
    lines += _report_lines(res["report"])
    hint = _confirm_hint(pack, res["facts_proposed"])
    _out(args, res, "\n".join(lines + ([hint] if hint else [])))


def cmd_import_pdf(args):
    from . import jobs
    pack = _pack(args)
    teacher = _teacher(args, pack)
    res = jobs.import_pdfs(pack, args.files, teacher, use_vision=not args.no_vision, max_facts=args.max_facts,
                           verify=not args.no_verify, propose=not args.pages_only, max_pages=args.max_pages,
                           log=_progress(args))
    lines = [f"Imported {len(res['files'])} PDF(s) into {pack.slug} (v{res['version']}):"]
    for f in res["files"]:
        how = ", ".join(f"{n} by {k}" for k, n in f["read"].items())
        facts = "no facts asked for"
        if "facts_proposed" in f:
            facts = f"{f['facts_proposed']} fact(s) proposed" + (
                f", {f['facts_already_there']} already there" if f.get("facts_already_there") else "")
        lines.append(f"  {Path(f['path']).name}: {f['pages']} page(s) ({how}); {facts}")
    lines += _report_lines(res["report"])
    hint = _confirm_hint(pack, res["facts_proposed"])
    _out(args, res, "\n".join(lines + ([hint] if hint else [])))


def cmd_import_text(args):
    from . import jobs
    pack = _pack(args)
    if args.file == "-":
        text, name = sys.stdin.read(), args.name or "stdin"
    else:
        p = Path(args.file).expanduser()
        if not p.is_file():
            raise CliError(f"No such file: {p}", EXIT_NOT_FOUND)
        text, name = p.read_text(encoding="utf-8", errors="replace"), args.name or p.name
    teacher = _teacher(args, pack)
    res = jobs.import_text(pack, text, name, teacher, max_facts=args.max_facts, verify=not args.no_verify,
                           log=_progress(args))
    lines = [f"Imported {name} ({res['chars']} characters) into {pack.slug} (v{res['version']}): "
             f"{res['facts_proposed']} fact(s) proposed"
             + (f", {res['facts_already_there']} already there" if res["facts_already_there"] else "") + "."]
    lines += _report_lines(res["report"])
    hint = _confirm_hint(pack, res["facts_proposed"])
    _out(args, res, "\n".join(lines + ([hint] if hint else [])))


# ====================================================================================================== commands: tests, training text, scores


def cmd_build_tests(args):
    from . import jobs
    pack = _pack(args)
    res = jobs.build_tests(pack, _teacher(args, pack), seed=args.seed, control_frac=args.control_frac,
                           log=_progress(args), force=args.force)
    fams = ", ".join(f"{n} {f}" for f, n in sorted(res["by_family"].items()))
    lines = [f"Wrote {res['probes']} test question(s) for {pack.slug} (v{res['version']}): {fams or 'none'}",
             f"  {len(res['controls'])} control fact(s) held out of training; {res['regression']} regression question(s)"]
    if res.get("max_ngram_overlap") is not None:
        lines.append(f"  closest any question comes to the training text: {_pct(res['max_ngram_overlap'])} of its "
                     f"word 4-grams")
    lines += _report_lines(res["report"])
    _out(args, res, "\n".join(lines))


def cmd_augment(args):
    from . import jobs
    pack = _pack(args)
    res = jobs.augment(pack, _teacher(args, pack), n_per_fact=args.n_per_fact, seed=args.seed, recipe=args.recipe,
                       facts_per_call=args.facts_per_call, log=_progress(args), force=args.force)
    fams = ", ".join(f"{n} {f}" for f, n in sorted(res["by_family"].items()))
    lines = [f"Wrote {res['items']} training item(s) for {res['facts']} fact(s) of {pack.slug} (v{res['version']}): "
             f"{fams or 'none'}", f"  {res['controls_held_out']} control fact(s) held out"]
    lines += _report_lines(res["report"])
    _out(args, res, "\n".join(lines))


def cmd_score(args):
    from . import evaluate, jobs
    pack = _pack(args)
    target = evaluate.Target(base_url=args.target_url, model=args.model or "", api_key_env=args.target_key_env or "",
                             kind=args.kind, logprobs=args.logprobs)
    thinking = jobs.thinking_modes(args.thinking)
    try:
        conditions = jobs.condition_list(args.conditions)
    except ValueError as e:
        raise CliError(f"--conditions: {e}", EXIT_USAGE) from None
    judge = _teacher(args, pack) if args.judge else None
    card = jobs.score(pack, target, conditions=conditions, thinking=thinking, judge=judge, limit=args.limit,
                      parallel=args.parallel, fingerprint=args.fingerprint, base_card=args.base,
                      cache_dir=None if args.no_cache else jobs.data_dir(), log=_progress(args))
    data = card if args.full else jobs.brief_card(card)
    _out(args, data, evaluate.summarize(card) + f"\n  saved: {pack.path / 'scorecards' / (card['id'] + '.json')}")


def cmd_scorecards(args):
    from . import jobs
    pack = _pack(args)
    cards = [jobs.brief_card(c) for c in pack.scorecards()]
    lines = [f"{len(cards)} scorecard(s) in {pack.slug}, newest first:"] + [f"  {_card_headline(c)}" for c in cards]
    _out(args, {"pack": pack.slug, "scorecards": cards}, "\n".join(lines))


def cmd_compare(args):
    from . import evaluate, jobs
    pack = _pack(args)
    try:
        a, b = jobs.find_scorecard(pack, args.a), jobs.find_scorecard(pack, args.b)
    except KeyError as e:
        raise CliError(e.args[0], EXIT_NOT_FOUND) from None
    res = evaluate.compare(a, b)
    lines = [f"{res['a']} -> {res['b']}  ({(a.get('target') or {}).get('model')} -> {(b.get('target') or {}).get('model')})",
             f"  {'condition':<22}{'before':>8}{'after':>8}{'change':>9}"]
    for k, c in res["conditions"].items():
        d = c["delta"]
        lines.append(f"  {k:<22}{_pct(c['a']):>8}{_pct(c['b']):>8}"
                     f"{('-' if d is None else f'{d * 100:+.0f} pts'):>9}")
    lines.append(f"  right before, wrong now ({len(res['negative_flips'])}): {', '.join(res['negative_flips']) or '-'}")
    lines.append(f"  wrong before, right now ({len(res['positive_flips'])}): {', '.join(res['positive_flips']) or '-'}")
    lines += [f"  note: {n}" for n in res["notes"]]
    _out(args, res, "\n".join(lines))


def _num(v) -> str:
    return "-" if not isinstance(v, (int, float)) else f"{v:.3g}"


def cmd_compile(args):
    from . import evaluate, jobs
    pack = _pack(args)
    cfg = {k: v for k, v in (("steps", args.steps), ("rank", args.rank), ("alpha", args.alpha), ("lr", args.lr))
           if v is not None}
    judge = _teacher(args, pack) if args.judge else None
    E = jobs.load_engine(args.model, args.data, log=_progress(args))
    res = jobs.compile_pack(E, pack, cfg, score=not args.no_score, judge=judge, limit=args.limit, log=_progress(args))
    c = res["compiled"]
    lines = [f"Compiled {pack.slug} v{c['pack_version']} into {res['model']}: {c['examples']} examples, "
             f"{len(c['targets'])} projections, loss {_num(c['loss']['first'])} -> {_num(c['loss']['last'])}",
             f"  kept in {c['path']} (strand {c['strand_id']} in Periscope's Strands screen)"]
    if res.get("scorecard"):
        lines += ["  " + ln for ln in evaluate.summarize(res["scorecard"]).splitlines()]
    v = res.get("verdict")
    if v is not None:
        lines.append(f"  verdict: {'worth keeping' if v.get('promote') else 'not worth keeping'}")
        lines += [f"    - {r}" for r in v.get("reasons") or []]
        if v.get("promote"):
            lines.append(f"  make it permanent: {PROG} promote {pack.slug} --model {args.model} --to NAME")
    lines += [f"  note: {n}" for n in res.get("notes") or []]
    _out(args, res, "\n".join(lines))


def cmd_promote(args):
    from . import jobs
    pack = _pack(args)
    model = args.model
    if not model:
        last = jobs.latest_compile(pack) or {}
        model = last.get("model_path")
        if not model:
            raise CliError(f"{pack.slug} hasn't been compiled yet: run `{PROG} compile {pack.slug} --model FILE.gguf` "
                           f"first (or name the model with --model).", EXIT_NOT_FOUND)
        print(f"  promoting into {model}, the model {pack.slug} was last compiled into", file=sys.stderr)
    args.model = model
    E = jobs.load_engine(model, args.data, log=_progress(args))
    res = jobs.promote(E, pack, args.to, register=not args.no_register, force=args.force, log=_progress(args))
    lines = [f"{pack.slug} is now part of {res['name']}: {len(res.get('merged') or [])} projection(s) merged, written "
             f"to {res['path']}" + (f", registered with Ollama as {res['name']}" if res.get("ollama") else ""),
             f"  the original {Path(args.model).name} is unchanged"]
    lines += [f"  note: {n}" for n in res.get("notes") or []]
    _out(args, res, "\n".join(lines))


# ====================================================================================================== commands: models


def cmd_fingerprint(args):
    from . import jobs
    res = jobs.fingerprint_report(args.model, against=args.against, full=args.full, refresh=args.refresh,
                                  cache_dir=None if args.no_cache else jobs.data_dir())
    fp = res["fingerprint"]
    lines = [f"{fp['id']}  {fp.get('name') or Path(fp['path']).name}",
             f"  arch {fp['arch']}, {fp.get('quantization') or 'unknown quantization'}, {fp['n_tensors']} tensors, "
             f"{fp['n_params']:,} parameters",
             f"  tokenizer {str(fp.get('tokenizer_sha'))[:16]}  weights hint {str(fp.get('weights_hint'))[:16]}"]
    if fp.get("content_sha"):
        lines.append(f"  content sha256 {fp['content_sha']}")
    if fp.get("engram"):
        lines.append("  has an n-gram hash table (engram)")
    lines += [f"  note: {n}" for n in fp.get("notes") or []]
    if "lineage" in res:
        lin = res["lineage"]
        lines.append(f"against {res['against']['id']}: {lin['lineage']} ({lin['reason']})")
        from .fingerprint import APPLY_AS_IS
        lines.append("  a delta compiled on one applies to the other as it is" if lin["lineage"] in APPLY_AS_IS else
                     "  compiled artefacts do NOT carry across: recompile (the pack itself carries over)")
    _out(args, res, "\n".join(lines))


def cmd_engram_rows(args):
    from . import jobs
    tokens = None
    if args.tokens:
        try:
            tokens = [int(x) for x in args.tokens.replace(" ", "").split(",") if x]
        except ValueError:
            raise CliError(f"--tokens takes comma-separated token ids, not {args.tokens!r}", EXIT_USAGE) from None
    if args.text is None and not tokens:
        raise CliError("Give some text to address (or --tokens).", EXIT_USAGE)
    res = jobs.engram_rows(args.model, text=args.text, tokens=tokens, tokenizer=args.tokenizer,
                           variants=args.variants)
    spec = res["spec"]
    lines = [f"engram of {Path(args.model).name}: layer {spec['layer']}, {spec['n_heads']} heads "
             f"(orders 2..{spec['ngram_size']}), table {spec.get('table') or 'not in these files'}"]
    for t in res["tokens"]:
        piece = "" if t["piece"] is None else repr(t["piece"])
        lines.append(f"  {t['pos']:>4}  {t['id']:>7}  {piece:<18} rows {' '.join(str(r) for r in t['rows'])}")
    lines.append(f"  {res['distinct_rows']} distinct rows; rows are addressed by exact token ids, so other casings read "
                 f"other rows")
    for v in res.get("variants") or []:
        lines.append(f"  variant {v['text']!r}: {len(v['tokens'])} tokens, {v['distinct_rows']} rows, "
                     f"{v['shared_rows']} shared with the original ({_pct(v['overlap'])} overlap)")
    lines += [f"  warning: {w}" for w in res.get("warnings") or []]
    _out(args, res, "\n".join(lines))


# ====================================================================================================== commands: files


def cmd_export(args):
    store = _store(args)
    pack = _pack(args)
    path = store.export(pack.slug, Path(args.out or ".").expanduser())
    _out(args, {"pack": pack.slug, "path": path},
         f"Exported {pack.slug} v{pack.version} to {path} (compiled artefacts left out: they are per-model caches)")


def cmd_import(args):
    from . import jobs
    p = Path(args.file).expanduser()
    if not p.is_file():
        raise CliError(f"No such file: {p}", EXIT_NOT_FOUND)
    pack = jobs.import_pack_file(_store(args), p)      # checks it is a pack first; a failed import leaves nothing
    _out(args, pack.summary(), f"Imported {p.name} as {pack.slug} ({pack.name}) at {pack.path}")


def cmd_migrate_strands(args):
    from . import jobs, migrate
    data = Path(args.data).expanduser() if args.data else jobs.data_dir()
    if not (data / "strands").is_dir():
        _out(args, {"data": str(data), "strands": [], "packs": []}, f"No strands under {data / 'strands'}: nothing to migrate.")
        return
    from .. import strands as st
    teacher = _teacher(args, None, wanted=_asked_for_teacher(args))
    if teacher is not None:
        jobs.ensure_reachable(teacher.base_url, "teacher")
    sources = st.SourceStore(data / "sources") if (data / "sources").is_dir() else None
    report: dict = {}
    packs = migrate.migrate_strands(st.StrandStore(data / "strands"), sources, _store(args), teacher=teacher,
                                    report=report)
    rows = report.get("strands", [])
    lines = [f"{len(rows)} strand(s) under {data / 'strands'}:"]
    for r in rows:
        if r.get("skipped") and not r.get("created"):
            lines.append(f"  {r['name']}: skipped ({r['skipped']})" + (f" -> {r['pack']}" if r.get("pack") else ""))
            continue
        lines.append(f"  {r['name']} -> {r['pack']}{' (new pack)' if r['created'] else ''}: "
                     f"{r['behaviours_added']} behaviour(s), {r['facts_added']} proposed fact(s), "
                     f"{len(r['sources_added'])} source(s), {len(r['deltas'])} delta(s) kept as legacy (need re-fit)")
        lines += [f"    note: {n}" for n in r.get("notes") or []]
        lines += [f"    error: {e}" for e in r.get("errors") or []]
        if r.get("teacher_report"):
            lines += ["  " + ln for ln in _report_lines(r["teacher_report"])]
        if r.get("dropped"):
            lines.append(f"    dropped {len(r['dropped'])} example(s) with no conversation or no answer")
        if r.get("complete") is False:
            lines.append("    not finished: run migrate-strands again to retry what failed")
    _out(args, {"data": str(data), "strands": rows, "packs": [p.slug for p in packs]}, "\n".join(lines))


def cmd_teacher(args):
    from . import jobs
    pack = _pack(args) if args.pack else None
    t = jobs.resolve_teacher(pack, _teacher_override(args))
    data = {"base_url": t.base_url, "model": t.model, "api_key_env": t.api_key_env, "has_key": bool(t._key()),
            "reachable": None, "models": None}
    lines = [f"teacher: {jobs.describe_teacher(t)}" + (f" (key from ${t.api_key_env})" if t.api_key_env else "")]
    if args.check:
        why = jobs.why_unreachable(t.base_url)
        data["reachable"] = why is None
        if why:
            raise jobs.Unreachable(jobs.unreachable_message(t.base_url, why, "teacher"))
        try:
            data["models"] = t.models()
            lines.append(f"  answering; models: {', '.join(data['models']) or 'none listed'}")
        except Exception as e:  # noqa: BLE001 — some servers don't list models; the server still answers
            lines.append(f"  answering (it didn't list its models: {e})")
    _out(args, data, "\n".join(lines))


# ====================================================================================================== the parser


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    g = common.add_argument_group("output and location")
    g.add_argument("--packs", action="append", default=argparse.SUPPRESS, metavar="DIR",
                   help="the folder packs live in (repeat, or join with ':', for several); default $KNOWLEDGE_PACKS "
                        "or ~/KnowledgePacks")
    g.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="print the result as JSON")
    g.add_argument("-v", "--verbose", action="store_true", default=argparse.SUPPRESS,
                   help="log every dropped item and teacher call problem to stderr")
    g.add_argument("-q", "--quiet", action="store_true", default=argparse.SUPPRESS, help="no progress lines")

    teach = argparse.ArgumentParser(add_help=False)
    t = teach.add_argument_group("teacher (default: pack.json's, else Periscope's setting, else Vision's local API "
                                 "server)")
    t.add_argument("--teacher-url", metavar="URL", help=f"an OpenAI-compatible base URL (Vision: {VISION_URL})")
    t.add_argument("--teacher-model", metavar="NAME", help="the model or Vision route name to ask")
    t.add_argument("--teacher-key-env", metavar="VAR", help="environment variable holding the teacher's API key")
    t.add_argument("--teacher-cache", metavar="DIR",
                   help="keep the teacher's answers here, so a rerun is free and gives the same result")

    no_teacher = argparse.ArgumentParser(add_help=False)
    no_teacher.add_argument("--no-teacher", action="store_true",
                            help="don't use a teacher (only what can be done locally)")

    ap = argparse.ArgumentParser(prog=PROG, description=DESCRIPTION, epilog=EPILOG, formatter_class=_Formatter)
    ap.add_argument("--packs", action="append", metavar="DIR", help=argparse.SUPPRESS)
    ap.add_argument("--json", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("-v", "--verbose", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("-q", "--quiet", action="store_true", help=argparse.SUPPRESS)
    sub = ap.add_subparsers(title="commands", metavar="<command>")

    def add(name, func, help_, description=None, parents=(), **kw):
        p = sub.add_parser(name, help=help_, description=description or help_, parents=[common, *parents],
                           formatter_class=_Formatter, **kw)
        p.set_defaults(func=func)
        return p

    # --- packs
    add("list", cmd_list, "list your knowledge packs")
    p = add("create", cmd_create, "make a new, empty pack",
            f"Make a new, empty pack. Its folder name (slug) comes from the name: \"Godot 4\" -> godot-4.\n\n"
            f"  {PROG} create \"Godot 4\" --description \"GDScript 4 APIs and our conventions\"\n"
            f"  {PROG} create \"Torque specs\" --teacher-model claude-opus-5-5   # remembered in pack.json",
            parents=[teach])
    p.add_argument("name", help="the pack's name")
    p.add_argument("--description", default="", help="what the pack is for")
    p = add("show", cmd_show, "show one pack: counts, teacher, last scorecard, compiled artefacts, history")
    p.add_argument("pack", help="the pack's slug, id or folder name")

    p = add("add-fact", cmd_add_fact, "add a fact you know is true (confirmed)",
            f"Add a fact, confirmed (you said it). A fact is one positive claim.\n\n"
            f"  {PROG} add-fact godot-4 \"In Godot 4, CharacterBody2D replaces KinematicBody2D.\" \\\n"
            f"      --subject CharacterBody2D --relation replaces --object KinematicBody2D --kind update \\\n"
            f"      --alias \"character body\"\n\n"
            f"Subject, relation and object are optional but help: tests are written from them, and two facts with\n"
            f"the same three are the same fact (not added twice).")
    p.add_argument("pack")
    p.add_argument("statement", nargs="?", default="", help="the fact as one sentence")
    p.add_argument("--subject")
    p.add_argument("--relation")
    p.add_argument("--object")
    p.add_argument("--alias", action="append", help="another name for the subject (repeat for more)")
    p.add_argument("--kind", choices=FACT_KINDS, default="new",
                   help="new: the model can't know it; update: it may know an older answer; terminology: a name")
    p.add_argument("--tag", action="append", help="a tag of your own (repeat for more)")
    p.add_argument("--source-ref", metavar="REF", help="where it comes from (shown next to it in chats)")
    p.add_argument("--proposed", action="store_true", help="add it as proposed instead of confirmed")

    p = add("facts", cmd_facts, "list a pack's facts")
    p.add_argument("pack")
    p.add_argument("--status", choices=("all",) + FACT_STATUS, default="all")
    p.add_argument("--limit", type=_count_or_all, default=0, help="show at most this many (0, the default: all)")
    p = add("behaviours", cmd_behaviours, "list a pack's behaviours (accepted answers, corrected pairs)")
    p.add_argument("pack")
    p.add_argument("--status", choices=("all",) + FACT_STATUS, default="all")

    p = add("confirm", cmd_confirm, "confirm proposed facts (only confirmed facts are tested, served or compiled)")
    p.add_argument("pack")
    p.add_argument("ids", nargs="*", metavar="ID", help="fact ids (from the facts command)")
    p.add_argument("--all-proposed", action="store_true", help="confirm every proposed fact (read them first)")
    p = add("reject", cmd_reject, "reject facts (kept, marked rejected, never used)")
    p.add_argument("pack")
    p.add_argument("ids", nargs="+", metavar="ID")

    # --- imports
    p = add("import-capture", cmd_import_capture, "add behaviours (and, with --teacher, facts) from a Vision capture",
            f"Add what you accepted in Vision: every accepted answer and every corrected->accepted pair in a\n"
            f"Periscope capture (periscope.trace/1 JSONL, from Vision's \"Record open-model chats\") becomes a\n"
            f"confirmed behaviour. With --teacher (or any --teacher-* option) the teacher also reads your corrections\n"
            f"and proposes the facts the model got wrong.\n\n"
            f"  {PROG} import-capture godot-4 ~/Library/Application\\ Support/Vision/periscope-captures/chat-1F3A.jsonl",
            parents=[teach])
    p.add_argument("pack")
    p.add_argument("file", help="a capture .jsonl file")
    p.add_argument("--teacher", action="store_true", help="also propose facts from corrections")

    p = add("import-pdf", cmd_import_pdf, "read PDFs into a pack; the teacher proposes facts from them",
            f"Read PDFs page by page (each page shown to the teacher as an image, so scans, tables and figures are\n"
            f"read; or the text layer with --no-vision or --no-teacher), keep the pages as sources, and have the\n"
            f"teacher propose facts, each with a quote checked against its page. Facts come in proposed.\n\n"
            f"  {PROG} import-pdf godot-4 godot-docs.pdf release-notes.pdf --teacher-model claude-opus-5-5",
            parents=[teach, no_teacher])
    p.add_argument("pack")
    p.add_argument("files", nargs="+", metavar="FILE.pdf")
    p.add_argument("--no-vision", action="store_true", help="use each page's text layer instead of the teacher's eyes")
    p.add_argument("--pages-only", action="store_true", help="keep the pages but don't ask for facts")
    p.add_argument("--max-facts", type=_positive_int, default=40, help="most facts asked for per page (default 40)")
    p.add_argument("--max-pages", type=_positive_int, default=200, help="most pages read per PDF (default 200)")
    p.add_argument("--no-verify", action="store_true", help="skip the teacher's yes/no check of each quote")

    p = add("import-text", cmd_import_text, "read a text file (or stdin) into a pack; the teacher proposes facts",
            f"Keep a text (notes, a pasted doc or chat) as a source and have the teacher propose facts from it.\n\n"
            f"  {PROG} import-text godot-4 notes.md\n"
            f"  pbpaste | {PROG} import-text godot-4 - --name \"forum answer\"",
            parents=[teach, no_teacher])
    p.add_argument("pack")
    p.add_argument("file", help="a text file, or - for stdin")
    p.add_argument("--name", help="the source's name (default: the file name, or 'stdin')")
    p.add_argument("--max-facts", type=_positive_int, default=40, help="most facts asked for per piece of text (default 40)")
    p.add_argument("--no-verify", action="store_true", help="skip the teacher's yes/no check of each quote")

    # --- tests, training text, scores
    p = add("build-tests", cmd_build_tests, "write held-out test questions from the confirmed facts",
            f"Write tests/probes.jsonl: each confirmed fact asked several ways (direct, paraphrase, reverse, cloze,\n"
            f"chat), questions needing two facts, questions that must not change (locality) and about made-up\n"
            f"things (abstain), plus tests/regression.jsonl. About 10% of facts are held out of training as controls.\n"
            f"If the teacher's replies had errors and the new tests would be fewer than the old ones (or lose a kind\n"
            f"of question), the old tests are kept and the command fails (--force writes them anyway).\n\n"
            f"  {PROG} build-tests godot-4",
            parents=[teach, no_teacher])
    p.add_argument("pack")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--control-frac", type=float, default=0.1, help="share of facts held out as controls (default 0.1)")
    p.add_argument("--force", action="store_true",
                   help="write the new tests even if the teacher had errors and they are fewer than the old ones")

    p = add("augment", cmd_augment, "write training text (usage/train.jsonl) from the confirmed facts",
            f"Write many ways of saying and asking each confirmed fact (statements in other casings, questions,\n"
            f"cloze, paraphrases, chat turns, reverse questions), replacing usage/train.jsonl. Control facts and test\n"
            f"questions are kept out. If the teacher's replies had errors and the new text is smaller than the old,\n"
            f"the old text is kept and the command fails (--force writes it anyway).\n\n"
            f"  {PROG} augment godot-4 --n-per-fact 24",
            parents=[teach, no_teacher])
    p.add_argument("pack")
    p.add_argument("--n-per-fact", type=_positive_int, default=24, help="items per fact (default 24)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--recipe", default="v1", help="which prompt to use (default v1)")
    p.add_argument("--facts-per-call", type=_positive_int, default=4, help="facts per teacher call (default 4)")
    p.add_argument("--force", action="store_true",
                   help="write the new text even if the teacher had errors and it is smaller than the old text")

    p = add("score", cmd_score, "test a model against a pack, closed-book and with retrieval; saves a scorecard",
            f"Ask every test question twice, closed-book (what the model knows by itself) and with the pack's\n"
            f"facts in front of it (retrieval: the cheap baseline that needs no training), and save a scorecard.\n"
            f"The gap is what the model doesn't know yet. The model is any OpenAI-compatible server.\n\n"
            f"  {PROG} score godot-4 --target-url http://spark.local:8080/v1 --model qwen4-35b-a3b --kind llama-server\n"
            f"  {PROG} score godot-4 --target-url {VISION_URL} --model my-route --thinking both --judge",
            parents=[teach])
    p.add_argument("pack")
    p.add_argument("--target-url", required=True, metavar="URL", help="the model's OpenAI-compatible base URL")
    p.add_argument("--model", default="", help="the model name the server expects")
    p.add_argument("--kind", choices=("openai", "llama-server", "tensorfold"), default="openai",
                   help="what serves it (recorded in the scorecard)")
    p.add_argument("--target-key-env", metavar="VAR", help="environment variable holding the model server's API key")
    p.add_argument("--thinking", nargs="?", choices=("off", "on", "both"), const="on", default="off",
                   help="run with thinking on (bare --thinking), off (default) or both")
    p.add_argument("--judge", action="store_true", help="have the teacher settle answers string matching can't")
    p.add_argument("--limit", type=_positive_int, help="score at most this many questions (spread across kinds)")
    p.add_argument("--conditions", default="closed,retrieval", help="closed, retrieval or both (default both)")
    p.add_argument("--parallel", type=_positive_int, default=4, help="requests in flight at once (default 4)")
    p.add_argument("--fingerprint", metavar="GGUF|ID", help="the model's GGUF file (fingerprinted) or fingerprint id, "
                                                          "recorded so the card can be matched to the model later")
    p.add_argument("--base", metavar="SCORECARD", help="a scorecard of the base model: its answers are the reference "
                                                      "for questions that must not change")
    p.add_argument("--logprobs", action="store_true", help="record each answer's mean token log-probability")
    p.add_argument("--full", action="store_true", help="with --json, include every answer")
    p.add_argument("--no-cache", action="store_true", help="don't keep the fingerprint in Periscope's cache")

    p = add("scorecards", cmd_scorecards, "list a pack's scorecards, newest first")
    p.add_argument("pack")
    p = add("compare", cmd_compare, "what changed between two scorecards (deltas, questions that flipped)",
            f"  {PROG} compare godot-4 sc-1a2b3c4d5e sc-6f7a8b9c0d\n  {PROG} compare godot-4 previous latest")
    p.add_argument("pack")
    p.add_argument("a", metavar="SC1", help="scorecard id, latest, previous, or a scorecard .json path")
    p.add_argument("b", metavar="SC2")

    # --- making it permanent
    p = add("compile", cmd_compile, "train the pack into a model (a strand), then score base vs compiled",
            f"Train the pack's confirmed behaviours and facts into a model Periscope can open (Qwen 3.5, Gemma 3,\n"
            f"Granite...) as a strand: a small LoRA delta on the parts the accepted answers pull on, base weights\n"
            f"frozen. Then score the base model and the compiled one against the pack, closed-book and with\n"
            f"retrieval, and say whether it is worth keeping. Nothing is merged yet: that is `promote`.\n\n"
            f"  {PROG} compile godot-4 --model ~/models/qwen3.5-4b.gguf",
            parents=[teach])
    p.add_argument("pack")
    p.add_argument("--model", required=True, metavar="FILE.gguf", help="the model to compile into")
    p.add_argument("--steps", type=_positive_int, help="training steps (default: 2 per example, 60 to 600)")
    p.add_argument("--rank", type=_positive_int, help="LoRA rank (default 8)")
    p.add_argument("--alpha", type=float, help="LoRA alpha (default 16)")
    p.add_argument("--lr", type=float, help="learning rate (default 3e-4)")
    p.add_argument("--no-score", action="store_true", help="don't score it afterwards")
    p.add_argument("--judge", action="store_true", help="have the teacher settle answers string matching can't")
    p.add_argument("--limit", type=_positive_int, help="score at most this many questions")
    p.add_argument("--data", metavar="DIR", help="Periscope's data folder (default $PERISCOPE_DATA or ~/.periscope)")
    p = add("promote", cmd_promote, "merge a compiled pack into the weights and write a new GGUF (and Ollama model)",
            f"Make the compile permanent: its delta is merged into the weights and a new GGUF is written (and\n"
            f"registered with Ollama, unless --no-register). Your original model file is never changed. Refused if\n"
            f"the compile's scorecard said it isn't worth keeping, unless --force.\n\n"
            f"  {PROG} promote godot-4 --to ollama:qwen3.5-godot          # into the model it was last compiled into\n"
            f"  {PROG} promote godot-4 --model ~/models/qwen3.5-4b.gguf --to qwen3.5-godot --no-register")
    p.add_argument("pack")
    p.add_argument("--model", metavar="FILE.gguf",
                   help="the model the pack was compiled into (default: the one it was last compiled into)")
    p.add_argument("--to", required=True, metavar="NAME", help="the new model's name (ollama:NAME works too)")
    p.add_argument("--no-register", action="store_true", help="only write the GGUF; don't register it with Ollama")
    p.add_argument("--force", action="store_true", help="promote even if the scorecard said it didn't help")
    p.add_argument("--data", metavar="DIR", help="Periscope's data folder (default $PERISCOPE_DATA or ~/.periscope)")

    # --- models
    p = add("fingerprint", cmd_fingerprint, "which checkpoint a GGUF is (and how it relates to another)",
            f"Fingerprint a model file without loading it: compiled artefacts apply as they are only to the same\n"
            f"checkpoint or another quantization of it; any other model needs a recompile from the pack.\n\n"
            f"  {PROG} fingerprint ~/models/qwen4-35b-a3b-Q4_K_M.gguf --against ~/models/qwen4-35b-a3b-Q8_0.gguf")
    p.add_argument("model", metavar="MODEL.gguf")
    p.add_argument("--against", metavar="OTHER.gguf", help="compare with another model file")
    p.add_argument("--full", action="store_true", help="also hash every byte (slow on a big model)")
    p.add_argument("--refresh", action="store_true", help="ignore the cache and read the file again")
    p.add_argument("--no-cache", action="store_true", help="don't keep it in Periscope's fingerprint cache")

    p = add("engram-rows", cmd_engram_rows, "which n-gram table rows each token of a text reads (Qwen4 engram)",
            f"Qwen4 looks up rows of a huge table by a hash of the last few token ids. This prints, for each token\n"
            f"of the text, the rows it reads, exactly as llama.cpp computes them, from the GGUF without loading the\n"
            f"model. Rows are addressed by exact token ids: --variants shows how little \"characterbody2d\" shares\n"
            f"with \"CharacterBody2D\".\n\n"
            f"  {PROG} engram-rows ~/models/Qwen4-35B-A3B-00001-of-00003.gguf \"CharacterBody2D\" --variants")
    p.add_argument("model", metavar="MODEL.gguf", help="the model file (any shard of a split model)")
    p.add_argument("text", nargs="?", help="the text to address")
    p.add_argument("--tokenizer", metavar="GGUF", help="take the vocabulary from this GGUF (default: the model's first file)")
    p.add_argument("--tokens", metavar="IDS", help="comma-separated token ids instead of text")
    p.add_argument("--variants", action="store_true", help="also try the text in its other casings")

    # --- files
    p = add("export", cmd_export, "write a pack to one .kpack file (to keep, share or move)")
    p.add_argument("pack")
    p.add_argument("--out", metavar="DIR", help="folder to write it to (default: here)")
    p = add("import", cmd_import, "add a pack from a .kpack file")
    p.add_argument("file", metavar="FILE.kpack")
    p = add("migrate-strands", cmd_migrate_strands, "turn Periscope strands into knowledge packs (safe to rerun)",
            f"One pack per strand: its accepted chat answers become behaviours, its document pages sources, its\n"
            f"questions proposed facts, and its fitted deltas are kept under compiled/legacy-<model>/lora/ marked\n"
            f"as needing a re-fit. Running it again adds only what's new.\n\n  {PROG} migrate-strands",
            parents=[teach])
    p.add_argument("--data", metavar="DIR", help="Periscope's data folder (default $PERISCOPE_DATA or ~/.periscope)")
    p.add_argument("--teacher", action="store_true", help="also have the teacher propose checked facts from documents")
    p = add("teacher", cmd_teacher, "show which teacher a command would use (and --check that it answers)",
            parents=[teach])
    p.add_argument("pack", nargs="?", help="use this pack's teacher, if it names one")
    p.add_argument("--check", action="store_true", help="check the teacher answers and list its models")
    return ap


# ====================================================================================================== main


def _setup_logging(verbose: bool):
    lg = logging.getLogger("periscope.packs")
    if verbose and not any(getattr(h, "_periscope_cli", False) for h in lg.handlers):
        h = logging.StreamHandler(sys.stderr)
        h.setFormatter(logging.Formatter("  [%(levelname)s] %(message)s"))
        h._periscope_cli = True
        lg.addHandler(h)
        lg.setLevel(logging.DEBUG)


def main(argv: list[str] | None = None) -> int:
    """Run one command (`argv` without the program name; default sys.argv[1:]) and return its exit code."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as e:          # --help (0) or a bad command line (2); argparse already printed why
        return int(e.code) if isinstance(e.code, int) else EXIT_USAGE
    if not getattr(args, "func", None):
        parser.print_help()
        return EXIT_USAGE
    _setup_logging(bool(getattr(args, "verbose", False)))
    from .evaluate import EvalError
    from .jobs import NotFound, Unreachable
    verbose = bool(getattr(args, "verbose", False))

    def fail(msg: str, code: int) -> int:
        print(f"error: {msg}", file=sys.stderr)
        return code

    try:
        args._stdout = sys.stdout
        with contextlib.redirect_stdout(sys.stderr):
            args.func(args)
        return EXIT_OK
    except CliError as e:
        return fail(str(e), e.code)
    except Unreachable as e:
        return fail(str(e), EXIT_UNREACHABLE)
    except TeacherError as e:
        return fail(str(e), EXIT_UNREACHABLE if str(e).startswith("Couldn't reach") else EXIT_ERROR)
    except EvalError as e:
        return fail(str(e), EXIT_ERROR)
    except FileNotFoundError as e:
        return fail(str(e), EXIT_NOT_FOUND)
    except NotFound as e:                       # a scorecard (or pack) the command line named
        return fail(str(e), EXIT_NOT_FOUND)
    except KeyError as e:                       # anything else is a broken file or a bug, not "not found"
        if verbose:
            traceback.print_exc()
        key = e.args[0] if e.args else "?"
        return fail(f"a record is missing the field {key!r}" + _missing_field_hint(args, key)
                    + ("" if verbose else " (run with -v to see where it failed)"), EXIT_ERROR)
    except (ValueError, RuntimeError, OSError) as e:
        if verbose:
            traceback.print_exc()
        return fail(str(e) or e.__class__.__name__, EXIT_ERROR)
    except KeyboardInterrupt:
        return fail("interrupted", 130)
    except Exception as e:  # noqa: BLE001 — main() returns an exit code, whatever went wrong
        if verbose:
            traceback.print_exc()
        return fail(f"unexpected {e.__class__.__name__}: {e}" + ("" if verbose else " (run with -v for details)"),
                    EXIT_ERROR)


def _missing_field_hint(args, key) -> str:
    """Where records lacking `key` are, when it's a field every fact and behaviour must have (their id): e.g.
    ': facts.jsonl line 3 has none (a hand-edited file?)'. '' if it can't tell."""
    if key != "id" or not getattr(args, "pack", None):
        return ""
    try:
        pack = _store(args).get(args.pack)
    except Exception:  # noqa: BLE001 — only a hint
        return ""
    where = []
    for rel in ("facts.jsonl", "behaviours.jsonl"):
        path = pack.path / rel
        if not path.is_file():
            continue
        for n, line in enumerate(path.read_text(encoding="utf-8", errors="replace").splitlines(), 1):
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if isinstance(rec, dict) and not rec.get(key):
                where.append(f"{rel} line {n}")
    if not where:
        return ""
    shown = ", ".join(where[:5]) + (f" and {len(where) - 5} more" if len(where) > 5 else "")
    return f": {shown} in {pack.path} {'has' if len(where) == 1 else 'have'} none (a hand-edited file?). " \
           f"Give each record an id, e.g. \"id\": \"f-1\""


def run(argv: list[str]) -> tuple[int, str, str]:
    """Run a command in-process and capture what it prints: (exit code, stdout, stderr). Handy in notebooks."""
    out, err = io.StringIO(), io.StringIO()
    old = sys.stdout, sys.stderr
    sys.stdout, sys.stderr = out, err
    try:
        code = main(argv)
    finally:
        sys.stdout, sys.stderr = old
    return code, out.getvalue(), err.getvalue()
