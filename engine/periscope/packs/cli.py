"""`python -m periscope.packs <command>`: knowledge packs from a terminal.

Every command is a thin layer over plain Python you can call yourself (periscope.packs.jobs, and the modules it
calls: pack, extract, augment, tests_build, evaluate, fingerprint, engram_addr, migrate, books, godot, godot_docs,
variant; the Godot tiers: godot_manual, godot_demos, game_feel, suite_seed, godot_strict, godot_lint, godot_bench;
the private LoRA path: train_export, lora_recipe, lora_fuse, lora_merge, adapter_eval, cloud_train). Run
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
import re
import shlex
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

The Godot path (models that write Godot 3 code, get WASD/camera/direction wrong, and need your books):
  {PROG} seed-godot-docs                               a confirmed pack from Godot 4.8's own docs, no teacher
  {PROG} import-book my-books ~/Books/godot.epub       books you own, read privately (DRM is never removed)
  {PROG} godot install                                 a real Godot 4.8, used headless as the judge
  {PROG} verify-code my-books                          which code samples Godot 4 accepts
  {PROG} teach-godot my-books move3d_camera_relative   Godot keeps the scripts that move the way the camera says
  {PROG} variant plan ~/models/qwen3.5-4b.gguf --packs godot-4-8-official-docs,my-books
  {PROG} variant build qwen3.5-godot --model ~/models/qwen3.5-4b.gguf --packs godot-4-8-official-docs,my-books
  {PROG} seed-godot-manual                             the manual's best practices, added to the docs pack
  {PROG} import-godot-demos                            Godot's demo projects, every script checked by Godot
  {PROG} seed-game-feel                                game feel and the 3Cs, each with a Godot 4 way to do it
  {PROG} godot bench --target-url URL --model NAME     how good is my model at Godot, and does context fix it?

Nearly any model that writes text can be taught on this computer. Those that aren't held in memory whole run from their
GGUF piece by piece, split files included, whether or not they fit in memory: `variant inspect FILE.gguf` says how
long it takes, `variant build` trains a small adapter, tests it and keeps it only if it helped, and llama-server loads
it next to the file you have (--full-copy writes the whole model with it built in as well). Retrieval works in every chat
meanwhile (the packs' facts put in front of the model). To train on another machine instead, for two models: a private
LoRA on your Spark (Qwen4 35B-A3B) or on rented GPUs (GLM-5.3-Flash): export-training, lora recipe / fuse / merge /
exl3-command / eval / list and lora cloud; see docs/private-lora.md and docs/cloud-training.md. All of this is tested on
tiny models of about 150 architectures and stand-in services: nothing has run on the real Qwen4 or GLM files, a MacBook
Pro, a Spark or a real cloud service yet.

The teacher is a big model that reads documents, writes tests and judges answers: any OpenAI-compatible server.
By default it is Vision's local API server ({VISION_URL}; turn it on in Vision > Settings > General >
Local API server), which reaches every model route you set up in Vision by name. Which teacher a command uses,
first match wins: --teacher-url / --teacher-model / --teacher-key-env, the pack's pack.json "teacher",
Periscope's Teacher setting ($PERISCOPE_DATA/settings.json), then Vision with its main model.
"""

EPILOG = """\
exit codes: 0 done, 1 failed (also: Godot rejected the script, lint found errors, a book was refused, an upload
wasn't agreed to, or an adapter failed verification), 2 bad command line, 3 not found (pack, fact, file or folder,
scorecard, variant, Godot task, recipe, saved base report, cloud provider or job, or no Godot program), 4 a server
isn't answering (teacher, judge, generator, or the model being tested).

Options are always spelled in full: --i-u is not --i-understand-this-uploads-my-data (abbreviations are refused, so
no consent is given by a fragment). Add --json to any command for machine-readable output, -v to see every dropped
item as it is dropped. API keys named by --api-key-env, --teacher-key-env and the like are replaced by *** in
anything the command prints."""


class CliError(Exception):
    """A failure with a message for the person and an exit code."""

    def __init__(self, message: str, code: int = EXIT_ERROR):
        super().__init__(message)
        self.code = code


class _Formatter(argparse.RawDescriptionHelpFormatter):
    def __init__(self, prog):
        super().__init__(prog, max_help_position=34, width=118)


class _Parser(argparse.ArgumentParser):
    """argparse with abbreviations off: an option is only ever its full name. Otherwise `--i-u` would count as
    --i-understand-this-uploads-my-data and `--a` as --allow-private-data, so a two-letter fragment could give both
    consents an upload of book text needs. Every subcommand parser is one of these too (add_subparsers makes its
    parsers of the parent's class)."""

    def __init__(self, *args, **kwargs):
        kwargs.setdefault("allow_abbrev", False)
        super().__init__(*args, **kwargs)


def _wrap(text: str, width: int = 116) -> str:
    """A description for the raw formatter: lines longer than `width` are wrapped; lines that start with spaces (the
    examples) are left as written."""
    import textwrap
    out = []
    for line in str(text).split("\n"):
        out.append(line if len(line) <= width or line.startswith(" ") else
                   textwrap.fill(line, width, break_on_hyphens=False, break_long_words=False))
    return "\n".join(out)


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


def _section_count(text: str) -> int:
    """argparse type for --max-sections: a whole number of at least 0 (0: store the books, propose no facts now)."""
    try:
        n = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a whole number, not {text!r}") from None
    if n < 0:
        raise argparse.ArgumentTypeError(f"must be 0 or more (0 stores the books and proposes no facts now; leave it "
                                         f"out for every section) (got {n})")
    return n


GODOT_TIMEOUT_MAX = 3600.0      # seconds; the HTTP routes take 1 to 600 (a check) or 3600 (a pack's code)


def _godot_timeout(text: str) -> float:
    """argparse type for --timeout: seconds one Godot run may take, from 1 to GODOT_TIMEOUT_MAX. A typo such as -1 or
    0 is refused here, not turned into a false "Godot didn't finish in time" or quietly into the default."""
    try:
        n = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number of seconds, not {text!r}") from None
    if not 1 <= n <= GODOT_TIMEOUT_MAX:
        raise argparse.ArgumentTypeError(f"must be between 1 and {GODOT_TIMEOUT_MAX:.0f} seconds (got {text})")
    return n


REQUEST_TIMEOUT_MAX = 86400.0  # seconds; one model request may take up to a day (a slow thinking model, a long reply)


def _request_timeout(text: str) -> float:
    """argparse type for --request-timeout: seconds one model request may take, from 1 to REQUEST_TIMEOUT_MAX. A typo
    such as 0 or -5 is refused here, not turned into every request failing and a false "the model didn't answer"."""
    try:
        n = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number of seconds, not {text!r}") from None
    if not 1 <= n <= REQUEST_TIMEOUT_MAX:
        raise argparse.ArgumentTypeError(f"must be between 1 and {REQUEST_TIMEOUT_MAX:.0f} seconds (got {text})")
    return n


def _extends_hint(text: str) -> str:
    """argparse type for `godot check --extends`: "auto", a class name or a quoted res:// path (jobs.godot_extends_hint);
    anything else, a newline included, is a bad command line."""
    from . import jobs
    try:
        return jobs.godot_extends_hint(text) or ""
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e).replace('"extends" must be', "must be", 1)) from None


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


def _personal_copy(pack: Pack) -> bool:
    from .pack import holds_personal_copies
    return holds_personal_copies(pack.meta)


def _csv(value) -> list[str]:
    """'a,b' (or several such strings, from a repeated option) -> ['a', 'b']; blanks and repeats dropped."""
    out: list[str] = []
    for chunk in ([value] if isinstance(value, str) else value or []):
        out += [x.strip() for x in str(chunk).split(",") if x.strip()]
    return list(dict.fromkeys(out))


def _key_values(items, flag: str, example: str) -> dict[str, str]:
    """Repeated NAME=VALUE options (--ssh-option, --option) -> {NAME: VALUE}; anything else is a bad command line."""
    out: dict[str, str] = {}
    for item in items or []:
        k, eq, v = str(item).partition("=")
        if not eq or not k.strip():
            raise CliError(f"{flag} {item!r}: expected NAME=VALUE, e.g. {flag} {example}", EXIT_USAGE)
        out[k.strip()] = v.strip()
    return out


def _warn_setting(text: str) -> tuple[str, int]:
    """argparse type for `godot check --warn NAME=LEVEL`: a GDScript warning (unused_variable, or
    debug/gdscript/warnings/unused_variable) and 0 (ignore), 1 (list it) or 2 (fail on it)."""
    from . import godot_strict
    name, eq, level = str(text).partition("=")
    if not eq or level.strip() not in ("0", "1", "2"):
        raise argparse.ArgumentTypeError(f"expected NAME=0, NAME=1 or NAME=2 (ignore, list, fail), e.g. "
                                         f"unused_variable=2, not {text!r}")
    try:
        godot_strict.strict_settings("off", {name.strip(): int(level)})
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None
    return name.strip(), int(level)


def _fraction(text: str) -> float:
    """argparse type for --control-frac: a share from 0 up to (not including) 1."""
    try:
        v = float(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected a number from 0 to 1, e.g. 0.1, not {text!r}") from None
    if not 0 <= v < 1:
        raise argparse.ArgumentTypeError(f"must be from 0 up to (not including) 1 (got {text})")
    return v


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
    data["personal_copy"] = _personal_copy(pack)
    if data["personal_copy"]:
        books = [c.get("title") for c in pack.meta.get("personal_copies") or [] if isinstance(c, dict)]
        lines.append(f"  licence: personal-copy (built from your own copies of {len(books) or 'some'} book(s); it isn't "
                     f"exported or shared unless you force it)")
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
        lines.append("  (add --teacher to also have the teacher pull facts out of your corrections)")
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
    # A pack built from personal copies of books: its test questions (and, with retrieval, its facts) go only to a
    # model and a judge on your machines (Vision's routes count when Vision says they are private), as over HTTP.
    who = [("model being scored", target)] + ([("judge", judge)] if judge is not None else [])
    try:
        warnings = jobs.require_private_targets([pack], who, args.allow_hosted, what="its test questions")
    except PermissionError as e:
        raise CliError(_cli_advice(str(e))) from None
    for w in warnings:
        print(f"warning: {_cli_advice(w)}", file=sys.stderr)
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
            lines.append(f"  make it permanent: {PROG} promote {pack.slug} --model {shlex.quote(args.model)} --to NAME")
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
    res = jobs.promote(E, pack, args.to, register=not args.no_register, force=args.force, log=_progress(args),
                       form=args.form)
    if res.get("form") == "adapter":
        lines = [f"{pack.slug} is now the adapter {res['name']}: {res['path']}", f"  serve it: {res.get('command')}"]
    else:
        lines = [f"{pack.slug} is now part of {res['name']}: {len(res.get('merged') or [])} projection(s) merged, written "
                 f"to {res['path']}" + (f", registered with Ollama as {res['name']}" if res.get("ollama") else "")]
    lines.append(f"  the original {Path(args.model).name} is unchanged")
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
    private = _personal_copy(pack)
    if private and not args.force:      # decided here, so an ordinary OS error below is never taken for this
        raise CliError(f"{pack.name!r} holds material from personal copies of books (licence 'personal-copy'). What you "
                       f"read from books you own is for your own use, so the pack isn't exported or shared. To back it "
                       f"up, or move it to another machine of yours, run: {PROG} export {pack.slug} --force")
    out = Path(args.out or ".").expanduser()
    try:
        path = store.export(pack.slug, out, force=args.force)
    except OSError as e:
        raise CliError(f"Couldn't write the export to {out}: {e.strerror or e}") from None
    _out(args, {"pack": pack.slug, "path": path, "personal_copy": private},
         f"Exported {pack.slug} v{pack.version} to {path} (compiled artefacts left out: they are per-model caches)"
         + ("\n  it holds your personal copies of books: keep the file to yourself" if private else ""))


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


_READER_WHERE = {"this computer": "on this computer", "your network": "on your own network",
                 "vision": "a Vision route: book pages go there only if Vision says the route is private"}


def _where_words(pv: dict | None) -> str:
    """Where a helper runs, in words, from jobs.helper_privacy."""
    if not pv:
        return "no address"
    if pv["where"] == "hosted":
        return "hosted, through Vision" if pv.get("via") == "vision" else (
            "hosted, through the server at " + str(pv.get("host")) if pv.get("via") else f"hosted at {pv.get('host')}")
    return _READER_WHERE.get(pv["where"], pv["where"])


def cmd_reader(args):
    """Periscope's reader (the vision model that reads book pages, saved in the Workshop or the Strands screen) and,
    for a pack, who a book's pages would be offered to, in order (jobs.default_book_reader's order). No network."""
    from . import jobs
    from .evaluate import public_url
    pack = _pack(args) if args.pack else None
    view = jobs.helpers_overview(jobs.engine_settings(), pack)
    rd = view["reader"]
    data = {"reader": rd, "book_readers": view["pack"]["book_readers"] if pack is not None else None}
    if rd["saved"]:
        lines = [f"reader: {rd['model'] or 'the default model'} at {public_url(rd['base_url'])}, "
                 f"{_where_words(rd['privacy'])}" + (f" (key from ${rd['api_key_env']})" if rd["api_key_env"] else "")]
    else:
        lines = ["reader: none saved, so books read pages with the teacher (pick one in the Workshop's Helpers panel)"]
    if pack is not None:
        lines.append(f"a book's pages for {pack.slug} are offered, in this order, to the first one on your machines:")
        for i, b in enumerate(data["book_readers"], 1):
            lines.append(f"  {i}. {b['label']}: {b['model'] or 'the default model'} at {public_url(b['base_url'])}, "
                         f"{_where_words(b['privacy'])}")
        if not data["book_readers"]:
            lines.append("  nobody: name one with import-book --reader-url")
        lines.append("  (import-book --reader-url names another; --allow-hosted lets the first one have them wherever "
                     "it is)")
    _out(args, data, "\n".join(lines))


# ====================================================================================================== commands: books and the official docs


def _explicit_teacher(args) -> dict:
    """The --teacher-* flags that name a teacher (URL, model or key), without --teacher-cache."""
    over = _teacher_override(args)
    return over if any(over.get(k) for k in ("base_url", "model", "api_key_env")) else {}


# books.py and jobs.py write their advice for Python callers and the HTTP routes; at a terminal it reads as flags.
_CLI_ADVICE = [
    (re.compile(r"reader=Teacher\(base_url='([^']+)', model='([^']+)'\)"), r"--reader-url \1 --reader-model \2"),
    (re.compile(r"Pass allow_hosted=True to send them anyway"), "Add --allow-hosted to send them anyway"),
    (re.compile(r"\(allow_hosted=True\)"), "(--allow-hosted)"),
    (re.compile(r"allow_hosted=True"), "--allow-hosted"),
    (re.compile(r"reader=… \(a model on your machine\)"), "--reader-url URL (a model on your machine)"),
    (re.compile(r"\b([Rr])un propose_book_facts\(pack, doc, teacher\)"),
     r"\1un import-book again on the same book (what is done is kept)"),
    (re.compile(r"\bwith propose_book_facts\(pack, doc, teacher\)"),
     "by running import-book again on the same book with a teacher (--teacher-url / --teacher-model)"),
    (re.compile(r' / "reader"'), ""),
    (re.compile(r' / "allow_hosted": true'), ""),
    (re.compile(r' \("use_teacher": false\)'), ""),
    (re.compile(r', "use_teacher": false'), ""),
    (re.compile(r' \("reader": \{"base_url", "model"\}\)'), ""),
]


def _cli_advice(text: str) -> str:
    """`text` with advice for Python callers and HTTP (allow_hosted=True, reader=Teacher(...), propose_book_facts)
    put as the command line's flags."""
    for rx, repl in _CLI_ADVICE:
        text = rx.sub(repl, text)
    return text


def cmd_import_book(args):
    from . import books, jobs
    from .teacher import Teacher
    pack = _pack(args)
    reader = None
    if args.reader_url:
        reader = Teacher(base_url=args.reader_url, model=args.reader_model or "", api_key_env=args.reader_key_env or "")
    elif args.reader_model or args.reader_key_env:
        raise CliError("--reader-model and --reader-key-env go with --reader-url (the reader's server).", EXIT_USAGE)
    use_teacher = not args.no_teacher
    teacher = jobs.resolve_teacher(pack, _teacher_override(args)) if use_teacher and _explicit_teacher(args) else None
    try:
        res = jobs.import_books(pack, args.paths, reader=reader, teacher=teacher, allow_hosted=args.allow_hosted,
                                max_sections=args.max_sections if use_teacher else 0, use_vision=not args.no_vision,
                                max_facts=args.max_facts, verify=not args.no_verify, log=_progress(args),
                                use_teacher=use_teacher)
    except books.BookError as e:            # DRM, a hosted reader, photos with no reader...: refused, nothing written
        raise CliError(_cli_advice(str(e))) from None
    lines = [f"Read {len(res['books'])} book(s) into {pack.slug} (v{res['version']}):"]
    for b in res["books"]:
        g = b.get("godot") or {}
        lines.append(f"  {b['title']} ({b['kind']}): {b['sections']} section(s), {b['chapters']} chapter(s), "
                     f"{b['code_samples']} code block(s) ({b['samples_added']} new; Godot 4: {g.get('4', 0)}, "
                     f"Godot 3: {g.get('3', 0)}), {b['facts_added']} fact(s) proposed"
                     + (f", {b['sections_pending']} section(s) still to read for facts" if b.get("sections_pending") else ""))
    if res["teacher"]:
        by = res["teacher"]
    elif not use_teacher:
        by = "no one (--no-teacher)"
    elif args.max_sections == 0:
        by = "no one (--max-sections 0)"
    elif res["privacy"].get("teacher") or res["privacy"].get("reader"):
        by = "no one (nothing was left to propose facts for)"
    else:
        by = "no one (no local teacher)"
    lines.append(f"  read by: {res['reader'] or 'no model (the text in the file)'}; facts by: {by}")
    if res.get("contains_personal_copies"):
        lines.append(f"  licence: {res.get('license') or 'personal-copy'}: this pack now holds your own copies of books, "
                     f"so it isn't exported or shared unless you force it")
    warnings = list(res.get("warnings") or [])
    lines += [f"  warning: {_cli_advice(w)}" for w in warnings]
    rep = dict(res["report"] or {})
    rep["notes"] = [n for n in rep.get("notes") or [] if n not in warnings]    # books notes each warning too
    lines += [_cli_advice(ln) for ln in _report_lines(rep)]
    hint = _confirm_hint(pack, res["facts_added"])
    if hint:
        lines.append(hint)
    if res.get("samples_added"):
        lines.append(f"Check the code samples with Godot: {PROG} verify-code {pack.slug}")
    _out(args, res, "\n".join(lines))


def cmd_seed_godot_docs(args):
    from . import jobs
    store = _store(args)
    res = jobs.seed_godot_docs(store, version=args.version, classes=args.classes, name=args.name,
                               refresh=args.refresh, into_existing=args.into_existing, cache_dir=args.cache_dir,
                               log=_progress(args))
    p, f = res["pack"], res["pack"]["facts"]
    lines = [f"{res['name']} ({res['slug']}) v{res['version']}: {res.get('facts_added', 0)} fact(s) added"
             + (f", {res['facts_already_there']} already there" if res.get("facts_already_there") else "")
             + f"; {f['confirmed']} confirmed in all, {p['probes']} test question(s)"]
    for k, what in (("facts_refreshed", "brought up to date"), ("facts_withdrawn", "withdrawn (known wrong now)"),
                    ("facts_edited_kept", "edited by you, left as you have them")):
        if res.get(k):
            lines.append(f"  {res[k]} fact(s) {what}")
    if res.get("conflicts"):
        lines.append(f"  {len(res['conflicts'])} conflict(s) between the upgrade guide and the upgrade tool (the guide's "
                     f"fact was kept; --json lists them)")
    fx = res.get("fetch") or {}
    for k, what in (("missing_classes", "class pages not there for this version"),
                    ("failed_classes", "class pages that couldn't be downloaded"),
                    ("manual_missing", "manual pages not there for this version"),
                    ("manual_failed", "manual pages that couldn't be downloaded"),
                    ("tools_missing", "upgrade-tool files not there"), ("tools_failed", "upgrade-tool files that failed")):
        if fx.get(k):
            lines.append(f"  {what} ({len(fx[k])}): {', '.join(map(str, fx[k]))}")
    lines += _report_lines(res["report"])
    lines.append(f"Test a model against it: {PROG} score {res['slug']} --target-url URL --model NAME")
    _out(args, res, "\n".join(lines))


# ====================================================================================================== commands: Godot


def _read_code(path: str) -> tuple[str, str]:
    """(code, name) from a .gd file, or stdin for '-'."""
    if path == "-":
        return sys.stdin.read(), "stdin"
    p = Path(path).expanduser()
    if not p.is_file():
        raise CliError(f"No such file: {p}", EXIT_NOT_FOUND)
    return p.read_text(encoding="utf-8", errors="replace"), p.name


def _error_lines(errors: list[dict], indent: str = "  ") -> list[str]:
    out = []
    for e in errors:
        where = f"line {e['line']}: " if e.get("line") else ""
        out.append(f"{indent}{where}{e.get('message') or e}" + (f"  ({e['kind']})" if e.get("kind") not in (None, "parse",
                                                                                                         "error") else ""))
        if e.get("hint"):
            out.append(f"{indent}  hint: {e['hint']}")
    return out


def _godot_flags(args) -> tuple[str | None, float | None]:
    """(--godot, --timeout): None when not given (the parsers leave them unset, see build_parser)."""
    return getattr(args, "godot", None), getattr(args, "timeout", None)


def _godot_tasks(category: str | None = None) -> list[dict]:
    """godot.list_tasks() with each task's "category" (its task.json's, else godot_bench.category_of's guess), only
    those of `category` when given (case-insensitive; the start of a category's name is enough)."""
    from . import godot as G
    from .godot_bench import category_of
    tasks = [{**t, "category": t.get("category") or category_of(t)} for t in G.list_tasks()]
    if category:
        want = category.strip().lower()
        cats = list(dict.fromkeys(t["category"] for t in tasks))
        hits = [c for c in cats if c.lower() == want] or [c for c in cats if c.lower().startswith(want)]
        if len(hits) != 1:
            raise CliError(f"--category {category!r} " + (f"matches {len(hits)} categories ({'; '.join(hits)})"
                                                          if hits else "matches no category")
                           + f"; the categories are: {'; '.join(cats)}", EXIT_USAGE)
        tasks = [t for t in tasks if t["category"] == hits[0]]
    return tasks


def _strict_lines(errors: list[dict], indent: str = "  ") -> list[str]:
    """A strict check's errors (or listed warnings): line, Godot's message, the warning's name, and the fix."""
    out = []
    for e in errors:
        where = (f"line {e['line']}: " if e.get("line") else "in code Periscope added: " if e.get("in_added_code")
                 else "")
        tag = (f"  ({e['code']})" if e.get("code") else
               f"  ({e['kind']})" if e.get("kind") not in (None, "parse", "error", "warning") else "")
        out.append(f"{indent}{where}{e.get('message') or e}{tag}")
        if e.get("hint"):
            out.append(f"{indent}  hint: {e['hint']}")
    return out


def _lint_base(extends: str | None) -> str | None:
    """The class `godot check --extends` names, for godot_lint (None for "auto" or a res:// path)."""
    return extends if extends and re.match(r"^[A-Za-z_]\w*$", extends) and extends != "auto" else None


def _godot_check(args, godot, timeout):
    from . import godot as G
    from . import jobs
    code, name = _read_code(args.file)
    warn = dict(args.warn or [])
    level = args.strict if args.strict is not None else ("off" if warn else None)
    if level is not None and args.lenient:
        raise CliError("--lenient doesn't go with --strict or --warn: a strict check needs every name the script uses "
                       "to be defined (check it without --strict to list the names it couldn't resolve).", EXIT_USAGE)
    if level is None:
        res = jobs.godot_check(code, godot=godot, extends_hint=args.extends, fragment=args.fragment,
                               lenient=args.lenient, timeout=timeout, allow_risky=args.allow_risky)
    else:
        from . import godot_strict
        if not code.strip():
            raise ValueError("Give the GDScript to check.")
        res = godot_strict.check_strict(code, godot=godot, extends_hint=args.extends or None,
                                        timeout=timeout or G.DEFAULT_TIMEOUT, level=level, settings=warn or None,
                                        fragment=args.fragment, allow_risky=args.allow_risky)
    refused = any(e.get("kind") == "refused" for e in res["errors"])
    if refused:
        head = f"{name}: not checked: it calls something risky in code that runs as the script loads (--allow-risky)"
    elif level is not None:
        from . import godot_strict
        head = f"{name}: Godot {'accepts' if res['ok'] else 'rejects'} it ({godot_strict.summary(res)})"
    elif res["ok"]:
        unresolved = ", ".join(str(u.get("name") or u.get("message")) for u in res.get("unresolved") or [])
        head = f"{name}: Godot accepts it" + (f" (names it couldn't resolve: {unresolved})" if unresolved else "")
    else:
        head = f"{name}: Godot rejects it ({len(res['errors'])} error(s))"
    lines = [head] + (_strict_lines(res["errors"]) if level is not None else _error_lines(res["errors"]))
    if level is not None:
        listed = [w for w in res.get("warnings") or [] if w.get("level") == "warning"]
        if listed:
            lines.append(f"  listed, not failed at level {level}:")
            lines += _strict_lines(listed, "    ")
    for g in res.get("godot3") or []:
        lines.append(f"  Godot 3 habit, line {g.get('line')}: {g.get('found')} -> {g.get('hint')}")
    if args.lint:
        from . import godot_lint
        findings = godot_lint.lint(code, base=_lint_base(args.extends))
        c = godot_lint.counts(findings)
        res = {**res, "lint": {"findings": findings, "counts": c, "version": godot_lint.LINT_VERSION}}
        lines.append(f"  lint: {c['error']} error(s), {c['warning']} warning(s), {c['info']} note(s) (listed only: "
                     f"`godot lint` is the command that fails on lint errors)")
        lines += ["    " + ln for ln in godot_lint.format_findings(findings).splitlines()]
    _out(args, res, "\n".join(lines))
    if not res["ok"]:
        raise CliError(f"{name} didn't pass Godot's " + (f"{level} " if level not in (None, "off") else "") + "check",
                       EXIT_ERROR)


def _godot_lint(args):
    from . import godot_lint
    code, name = _read_code(args.file)
    rules = _csv(args.rules) or None
    unknown = [r for r in rules or [] if r not in godot_lint.RULES]
    if unknown:
        raise CliError(f"--rules: no rule {', '.join(unknown)}; the rules are: {', '.join(godot_lint.RULES)}",
                       EXIT_USAGE)
    findings = godot_lint.lint(code, base=args.base, rules=rules)
    c = godot_lint.counts(findings)
    res = {"file": name, "findings": findings, "counts": c, "dimension": godot_lint.dimension(code, args.base),
           "rules": rules or list(godot_lint.RULES), "version": godot_lint.LINT_VERSION}
    lines = [f"{name}: " + ("no findings" if not findings else
                            f"{c['error']} error(s), {c['warning']} warning(s), {c['info']} note(s)")]
    lines += ["  " + ln for ln in godot_lint.format_findings(findings).splitlines()]
    if args.why:
        for rule in dict.fromkeys(f["rule"] for f in findings):
            lines.append(f"  why {rule}: {godot_lint.RULES[rule].get('why', '')}")
    _out(args, res, "\n".join(lines))
    if godot_lint.has_errors(findings):
        raise CliError(f"{name}: lint found {c['error']} error-level finding(s) (wrong in Godot 4, or moves the wrong "
                       f"way)", EXIT_ERROR)


def _named_packs(store: PackStore, names: list[str]) -> list[Pack]:
    """Packs by slug, id, folder name or (any case) name; NOT_FOUND naming the packs there are otherwise."""
    out = []
    for key in names:
        try:
            out.append(store.get(key))
            continue
        except KeyError:
            pass
        named = [p for p in store.list() if p.name.strip().lower() == key.strip().lower()]
        if not named:
            have = ", ".join(p.slug for p in store.list()) or "none yet"
            raise CliError(f"No knowledge pack {key!r} under {', '.join(map(str, store.roots))} (packs: {have}). "
                           f"See `{PROG} list`.", EXIT_NOT_FOUND)
        out.append(named[0])
    return list({p.slug: p for p in out}.values())


def _book_text_guard(packs, endpoints, allow_hosted: bool, what: str) -> list[str]:
    """Refuse (CliError) to send text from packs built from personal copies of books to an endpoint that isn't on
    this computer or your network (books.reader_privacy: also a local gateway serving a hosted model's name), unless
    `allow_hosted`. `endpoints`: [(role, url, model)]. Returns the warnings to show."""
    from .books import reader_privacy
    private = [p for p in packs if _personal_copy(p)]
    if not private:
        return []
    names = ", ".join(p.slug for p in private)
    warnings = []
    for role, url, model in endpoints:
        pv = reader_privacy({"base_url": url, "model": model or ""})
        why = str(pv.get("warning") or "").replace("Book pages would be sent to", "It would go to").replace(
            "book pages", "book text")
        if not pv["local"]:
            if not allow_hosted:
                raise CliError(f"Refusing to send {what} from {names} (built from personal copies of books) to the "
                               f"{role} at {pv['host']}: {why} Add --allow-hosted to send it anyway.")
            warnings.append(f"{what} from {names} (personal copies of books) goes to the {role} at {pv['host']}, "
                            f"which may be hosted; you allowed it (--allow-hosted). {why}")
        elif why:
            warnings.append(why)
    return warnings


def _godot_bench(args, godot, timeout):
    from . import godot as G
    from . import godot_bench as B
    from . import jobs
    conds = _csv(args.conditions) or list(B.DEFAULT_CONDITIONS)
    bad = [c for c in conds if c not in B.CONDITIONS]
    if bad:
        raise CliError(f"--conditions: {', '.join(bad)} isn't a condition; use some of {', '.join(B.CONDITIONS)}",
                       EXIT_USAGE)
    if args.tasks and args.category:
        raise CliError("Give --tasks or --category, not both.", EXIT_USAGE)
    tasks = [t["id"] for t in _godot_tasks(args.category)] if args.category else (_csv(args.tasks) or None)
    rules = None
    if args.rules_file:
        p = Path(args.rules_file).expanduser()
        if not p.is_file():
            raise CliError(f"No such file: {p}", EXIT_NOT_FOUND)
        rules = p.read_text(encoding="utf-8", errors="replace")
        if not rules.strip():
            raise CliError(f"{p} is empty: give the rules text, or leave --rules-file out to use Periscope's "
                           f"GODOT_RULES.", EXIT_USAGE)
    store = _store(args)
    packs = _named_packs(store, _csv(args.pack_names))
    if any("retrieval" in c for c in conds):
        for w in _book_text_guard(packs, [("model being tested", args.target_url, args.model)], args.allow_hosted,
                                  "facts"):
            print(f"warning: {w}", file=sys.stderr)
    jobs.ensure_reachable(args.target_url, "target")
    say = _progress(args) or (lambda s: None)
    rep = B.run(args.target_url, model=args.model or "", tasks=tasks, n=args.n, conditions=conds, packs=packs,
                store=store, rules=rules, temperature=args.temperature, seed=None if args.no_seed else args.seed,
                godot=godot, kind=args.kind, api_key_env=args.api_key_env or None, thinking=args.thinking,
                parallel=args.parallel, timeout=timeout or G.DEFAULT_TIMEOUT, out_dir=args.out,
                max_tokens=args.max_tokens, save=not args.no_save, request_timeout=args.request_timeout, log=say)
    lines = [B.summary_text(rep)]
    problems = []
    for tid, row in (rep.get("tasks") or {}).items():
        for c, r in row.items():
            if not isinstance(r, dict):
                continue
            bits = [f"{r.get(k, 0)} {w}" for k, w in (("empty", "empty"), ("cut_off", "cut off"),
                                                      ("request_errors", "request errors"),
                                                      ("godot_errors", "Godot errors"),
                                                      ("environment_errors", "task test broken on this Godot"))
                    if r.get(k)]
            if bits:
                problems.append(f"  {tid} / {c}: {r.get('ran', 0)} of {r.get('n', 0)} ran; " + ", ".join(bits))
    if problems:
        lines += ["", "Rows with problems (every other row: no empty or cut-off replies, no errors):"] + problems
    lines += [f"note: {n}" for n in rep.get("notes") or []]
    lines.append(f"saved: {rep['saved']}" if rep.get("saved") else "not saved (--no-save)")
    if rep.get("saved"):
        lines.append(f"compare with a later run: {PROG} godot bench-compare {rep['saved']} LATER.json")
    _out(args, rep, "\n".join(lines))


def _godot_bench_compare(args):
    from . import godot_bench as B
    a, b = B.load_report(args.a), B.load_report(args.b)
    res = B.compare(a, b)
    ra, rb = res["a"], res["b"]
    lines = [f"{ra.get('model')} ({ra.get('at')}) -> {rb.get('model')} ({rb.get('at')})"]
    if res["overall"]:
        lines.append("  overall: " + "; ".join(
            f"{c} {_pct(o['a'])} -> {_pct(o['b'])}" + ("" if o["delta"] is None else f" ({o['delta'] * 100:+.0f} pts)")
            for c, o in res["overall"].items()))
    else:
        lines.append("  no condition in common: nothing to compare")
    for tid, conds in res["tasks"].items():
        for c, row in conds.items():
            d = row["delta"]
            line = (f"  {tid:<26} {c:<16} {row['a_passed']:>5} -> {row['b_passed']:<5}"
                    f" {'-' if d is None else f'{d * 100:+.0f} pts':>8}")
            if row.get("checks_compared") is False:
                line += f"  checks not compared: {row.get('checks_note')}"
            else:
                if row["fixed_checks"]:
                    line += f"  fixed: {', '.join(row['fixed_checks'])}"
                if row["new_failures"]:
                    line += f"  new failures: {', '.join(row['new_failures'])}"
            lines.append(line)
    for side in ("a", "b"):
        only = res[f"only_in_{side}"]
        if only["tasks"] or only["conditions"]:
            lines.append(f"  only in {side.upper()}: " + "; ".join(
                x for x in (f"tasks {', '.join(only['tasks'])}" if only["tasks"] else "",
                            f"conditions {', '.join(only['conditions'])}" if only["conditions"] else "") if x))
    lines += [f"  note: {n}" for n in res["notes"]]
    _out(args, res, "\n".join(lines))


def _godot_bench_list(args):
    from . import godot_bench as B
    folder = Path(args.dir).expanduser() if args.dir else B.reports_dir()
    reps = B.list_reports(folder)
    if not reps:
        _out(args, {"dir": str(folder), "reports": []},
             f"No benchmark reports in {folder}. Run one: {PROG} godot bench --target-url URL --model NAME")
        return
    lines = [f"{len(reps)} benchmark report(s) in {folder}, newest first:"]
    for r in reps:
        if r.get("error"):
            lines.append(f"  {Path(r['path']).name}: can't be read ({r['error']})")
            continue
        overall = "  ".join(f"{c} {_pct((r.get('overall') or {}).get(c))}" for c in r.get("conditions") or [])
        lines.append(f"  {r.get('at', '')[:19]:<19}  {r.get('model') or '?':<24} {r.get('tasks', 0):>2} task(s)  "
                     f"{overall}  {Path(r['path']).name}")
    _out(args, {"dir": str(folder), "reports": reps}, "\n".join(lines))


def cmd_godot(args):
    from . import godot as G
    from . import jobs
    what = args.godot_cmd or "info"
    godot, timeout = _godot_flags(args)
    if what == "info":
        info = jobs.godot_status(args.godot_version, godot)
        if info["available"]:
            _out(args, info, f"Godot {info['version']} at {info['binary']} (checks need {G.MIN_VERSION} or later)")
            return
        _out(args, info, f"No usable Godot: {info.get('error')}\n  get Godot {info['wanted']}: {PROG} godot install"
                         + (f"   (downloads {info['install_url']} into {info['home']})" if info.get("install_url") else ""))
        raise CliError(f"no usable Godot program ({PROG} godot install gets one)", EXIT_NOT_FOUND)
    if what == "install":
        info = jobs.install_godot(args.godot_version, force=args.force, log=_progress(args))
        _out(args, info, f"Godot {info['version']} is ready at {info['binary']}")
        return
    if what == "tasks":
        tasks = _godot_tasks(getattr(args, "category", None))
        lines = [f"{len(tasks)} behaviour test(s) Godot runs (teach one with: {PROG} teach-godot PACK TASK):"]
        for cat in dict.fromkeys(t["category"] for t in tasks):
            lines.append(f"{cat}:")
            for t in (t for t in tasks if t["category"] == cat):
                lines.append(f"  {t['id']:<26} {t['title']}")
                if t.get("pain_point"):
                    lines.append(f"  {'':<26} {t['pain_point']}")
        _out(args, {"tasks": tasks}, "\n".join(lines))
        return
    if what == "check":
        _godot_check(args, godot, timeout)
        return
    if what == "lint":
        _godot_lint(args)
        return
    if what == "bench":
        _godot_bench(args, godot, timeout)
        return
    if what == "bench-compare":
        _godot_bench_compare(args)
        return
    if what in ("bench-list", "bench-reports"):
        _godot_bench_list(args)
        return
    if what == "run":
        code, name = _read_code(args.file)
        res = jobs.godot_run(args.task, code, godot=godot, timeout=timeout, allow_risky=args.allow_risky)
        lines = [res["summary"]]
        for c in res["checks"]:
            lines.append(f"  {'ok  ' if c['ok'] else 'FAIL'} {c['name']}: {c.get('detail', '')}")
        lines += _error_lines(res["errors"])
        if not res["ok"] and res.get("feedback"):
            lines += ["", res["feedback"]]
        _out(args, res, "\n".join(lines))
        if not res["ok"]:
            failed = f": {', '.join(res['failed'])}" if res.get("failed") else ""
            raise CliError(f"{name} didn't pass {args.task}{failed}", EXIT_ERROR)
        return
    raise CliError(f"Unknown godot command {what!r}", EXIT_USAGE)


def cmd_verify_code(args):
    from . import jobs
    pack = _pack(args)
    godot, timeout = _godot_flags(args)
    res = jobs.verify_code(pack, godot=godot, timeout=timeout, log=_progress(args))
    c = res["counts"]
    lines = [f"Godot {res.get('godot_version') or '?'} checked {c.get('blocks', 0)} code block(s) in {pack.slug} "
             f"(v{res['version']}): {c.get('blocks_ok', 0)} ok, {c.get('blocks_with_errors', 0)} with errors"
             + (f", {c['blocks_refused']} not run (risky calls)" if c.get("blocks_refused") else "")]
    shown = res["items"] if args.all else res["items"][:20]
    for it in shown:
        first = (it.get("errors") or [{}])[0]
        where = f"line {first.get('line')}: " if first.get("line") else ""
        lines.append(f"  {it['kind']} {it['id']} ({it['part']}): {where}" + str(first.get("message") or "")
                     + (f"  (+{len(it['errors']) - 1} more)" if len(it.get("errors") or []) > 1 else ""))
    if len(shown) < len(res["items"]):
        lines.append(f"  ... and {len(res['items']) - len(shown)} more (--all, or --json for every one)")
    if res.get("stale"):
        lines.append(f"  {res['stale']} record(s) changed while Godot ran: run verify-code again for them")
    lines += _report_lines(res["report"])
    _out(args, res, "\n".join(lines))


def cmd_teach_godot(args):
    from . import jobs
    pack = _pack(args)
    jobs.godot_task(args.task)                    # NotFound (exit 3) before anything is asked
    spec = None
    if args.generator_url:
        spec = {"base_url": args.generator_url, "model": args.generator_model or "",
                "api_key_env": args.generator_key_env or ""}
    elif args.generator_model or args.generator_key_env:
        raise CliError("--generator-model and --generator-key-env go with --generator-url (your model's server). "
                       "Without them the teacher writes the candidates (--teacher-model picks its model).", EXIT_USAGE)
    gen, _ = jobs.godot_generator(spec, pack, _teacher_override(args))
    godot, timeout = _godot_flags(args)
    res = jobs.teach_godot(pack, args.task, gen, n=args.n, temperature=args.temperature, seed=args.seed,
                           reference_fallback=args.reference_fallback, godot=godot, timeout=timeout,
                           log=_progress(args))
    lines = [f"Godot {res.get('godot_version', '?')} judged {res.get('asked', args.n)} candidate(s) for {args.task} "
             f"written by {getattr(gen, 'model', '') or 'the generator'}: {res.get('passed', 0)} passed, "
             f"{res.get('failed', 0)} failed"
             + "".join(f", {res[k]} {w}" for k, w in (("refused", "not run (risky calls)"), ("no_code", "with no code"),
                                                      ("generator_errors", "generator errors"),
                                                      ("duplicates", "duplicates")) if res.get(k))]
    for name, cnt, what in res.get("most_failed") or []:
        lines.append(f"  failed {cnt}x  {name}: {what}")
    added = res.get("added") or []
    lines.append(f"  {len(added)} behaviour(s) added to {pack.slug} (v{res['version']})"
                 + (f", {res.get('pairs', 0)} paired with a failing script as the wrong answer" if added else "")
                 + (f"; {res['already_in_pack']} were there already" if res.get("already_in_pack") else ""))
    lines += _report_lines(res["report"])
    _out(args, res, "\n".join(lines))


# ====================================================================================================== commands: more Godot packs


def _seed_checker(args):
    """The Godot checker for seed-godot-manual: False with --no-check; a checker for --godot (GodotNotFound, exit 3,
    when it isn't a Godot 4.3+) or --timeout; else None (seed_manual finds Godot itself, or stores "unchecked")."""
    from . import godot as G
    from . import godot_manual as M
    godot, timeout = _godot_flags(args)
    if args.no_check:
        return False
    if godot or timeout:
        return M.godot_checker(G._godot(godot) if godot else None, timeout or G.DEFAULT_TIMEOUT)
    return None


def cmd_seed_godot_manual(args):
    from . import godot_docs as GD
    from . import godot_manual as M
    store = _store(args)
    version = str(args.version or M.VERSION).strip()
    GD.minor(version)                               # ValueError for something that isn't a Godot version
    name = (args.name or "").strip() or f"Godot {GD.minor(version)} (official docs)"
    rep: dict = {}
    try:
        pack = M.seed_manual(store, version=version, pages=_csv(args.pages) or None, report=rep,
                             checker=_seed_checker(args), name=name, cache_dir=args.cache_dir, seed=args.seed,
                             control_frac=args.control_frac, max_rules=args.max_rules,
                             store_sources=not args.no_sources, discover=args.discover, refresh=args.refresh,
                             into_existing=args.into_existing)
    except ValueError as e:
        raise CliError(str(e).replace("pass into_existing=True", "add --into-existing")) from None
    lines = [M.summary_line(pack),
             f"  this run: {rep.get('facts_added', 0)} fact(s) added, {rep.get('facts_already_there', 0)} already there"
             + "".join(f", {rep[k]} {w}" for k, w in (("facts_refreshed", "brought up to date"),
                                                      ("facts_restored", "restored"),
                                                      ("facts_withdrawn", "withdrawn (no longer on the page)"),
                                                      ("facts_edited_kept", "edited by you, left as you have them"))
                       if rep.get(k))
             + f"; {rep.get('samples_added', 0)} code sample(s) added, {rep.get('samples_checked', 0)} checked by Godot"
             + (f", {rep['samples_flagged_godot3']} flagged as Godot 3" if rep.get("samples_flagged_godot3") else "")
             + f"; {rep.get('probes', 0)} probe(s)"]
    if rep.get("withdrawn_facts"):
        ids = [w.get("id") if isinstance(w, dict) else str(w) for w in rep["withdrawn_facts"]]
        lines.append(f"  withdrawn: {', '.join(map(str, ids))}")
    fx = rep.get("fetch") or {}
    for k, what in (("missing", "pages not there for this version"), ("failed", "pages that couldn't be downloaded"),
                    ("discovered", "pages found by --discover")):
        if fx.get(k):
            lines.append(f"  {what} ({len(fx[k])}): {', '.join(map(str, fx[k]))}")
    lines += _report_lines(rep)
    lines.append(f"Ask a teacher for what the rules missed: {PROG} propose-godot-manual {pack.slug}")
    _out(args, {"slug": pack.slug, "name": pack.name, "pack": pack.summary(), "summary": M.summary_line(pack), **rep},
         "\n".join(lines))


def cmd_propose_godot_manual(args):
    from . import godot_manual as M
    from . import jobs
    pack = _pack(args)
    teacher = _teacher(args, pack)
    jobs.ensure_reachable(teacher.base_url, "teacher")      # a teacher that is off fails now, not section by section
    rep: dict = {}
    res = M.propose_more(pack, teacher, pages=_csv(args.pages) or None,
                         max_facts_per_section=args.max_facts_per_section, report=rep, verify=not args.no_verify,
                         redo=args.redo, version=args.version or M.VERSION)
    lines = [f"The teacher read {res['asked']} of {res['sections']} manual section(s) in {pack.slug} "
             f"({res['already_read']} read before; --redo asks again): {res['facts_proposed']} fact(s) proposed, "
             f"{res['facts_added']} new"]
    for s in rep.get("sections_failed") or []:
        lines.append(f"  not read: {s.get('section') or s.get('key') or s}: {s.get('why') or s.get('error') or ''}"
                     if isinstance(s, dict) else f"  not read: {s}")
    if res.get("failed"):
        lines.append(f"  {res['failed']} section(s) failed and will be asked again next time")
    lines += _report_lines(rep)
    hint = _confirm_hint(pack, res["facts_added"])
    _out(args, {**res, "report": rep}, "\n".join(lines + ([hint] if hint else [])))


def cmd_import_godot_demos(args):
    from . import godot as G
    from . import godot_demos as D
    given = [x for x in (args.pack, args.pack_opt, args.name) if x]
    if len(set(given)) > 1:
        raise CliError(f"Name the pack once (PACK, --pack and --name all mean the pack to import into): got "
                       f"{', '.join(map(repr, given))}.", EXIT_USAGE)
    store = _store(args)
    target, name = store, (given[0] if given else None)
    if name:
        try:
            target, name = store.get(name), None        # an existing pack by slug, id or folder name
        except KeyError:
            pass                                        # else a pack of that name, found or created
    demos = None if args.demos in (None, "", "curated") else ("all" if args.demos == "all" else _csv(args.demos))
    try:
        res = D.import_demos(target, version=args.version, demos=demos, verify=not args.no_verify, name=name,
                             ref=args.ref, dest=args.dest, godot=getattr(args, "godot", None), jobs=args.jobs,
                             max_behaviour_lines=args.max_behaviour_lines, reverify=args.reverify,
                             refresh=args.refresh)
    except D.DemoError as e:
        raise CliError(str(e)) from None
    except G.GodotNotFound as e:
        raise CliError(f"{e} Get one with `{PROG} godot install`, or add --no-verify to import without checking "
                       f"(then no behaviours are made).", EXIT_NOT_FOUND) from None
    pk = res.get("pack")
    shown = f"{pk.get('name')} ({pk.get('slug')})" if isinstance(pk, dict) else str(pk)
    lines = [f"{shown}: {len(res.get('demos') or [])} demo(s) from godot-demo-projects at {res.get('ref')} "
             f"({str(res.get('commit') or '')[:12]}" + (f"; {res['ref_reason']}" if res.get("ref_reason") else "") + ")",
             f"  scripts: {res.get('scripts', 0)} ({res.get('scripts_ok', 0)} pass "
             + (f"Godot {res['godot']}" if res.get("godot") else "Godot") + f", {res.get('scripts_error', 0)} with "
             f"errors, {res.get('scripts_unchecked', 0)} unchecked, {res.get('scripts_ignored', 0)} in folders Godot "
             f"ignores, {res.get('scripts_asset_only', 0)} failing only on assets not downloaded); "
             f"{res.get('shaders', 0)} shader(s)",
             f"  added: {res.get('samples_added', 0)} sample(s), {res.get('facts_added', 0)} fact(s) "
             f"({res.get('facts_already_there', 0)} already there), {res.get('behaviours_added', 0)} behaviour(s)"
             + (f"; {res['samples_rechecked']} sample(s) checked again" if res.get("samples_rechecked") else "")
             + (f"; {res['samples_superseded']} superseded by newer upstream code" if res.get("samples_superseded")
                else "")]
    if not res.get("godot") and args.no_verify:
        lines.append("  not checked by Godot (--no-verify): no behaviours were made")
    for r in res.get("refused") or []:
        lines.append(f"  refused {r.get('demo')}: {r.get('why')}")
    for k, what in (("scripts_unfinished", "script check(s) didn't finish (checked again next run)"),
                    ("behaviours_rejected_by_godot", "behaviour(s) rejected by a later Godot check"),
                    ("behaviours_restored", "behaviour(s) confirmed again"),
                    ("behaviours_requests_rewritten", "behaviour request(s) rewritten in place"),
                    ("behaviours_duplicates_set_aside", "duplicate behaviour(s) set aside")):
        if res.get(k):
            lines.append(f"  {res[k]} {what}")
    if res.get("missing"):
        lines.append(f"  not at this ref: {', '.join(res['missing'])}")
    for why, n in (res.get("behaviours_skipped") or {}).items():
        lines.append(f"  no behaviour: {n} ({why})")
    lines += _report_lines(res)
    _out(args, res, "\n".join(lines))


def cmd_seed_game_feel(args):
    from . import game_feel as F
    from . import godot as G
    store = _store(args)
    godot, timeout = _godot_flags(args)
    if godot and not args.no_references:
        G._godot(godot)                             # a --godot that isn't a Godot 4.3+: exit 3 before writing
    rep: dict = {}
    pack = F.seed_pack(store, name=(args.name or "").strip() or F.PACK_NAME, confirm=args.confirm, report=rep,
                       with_references=not args.no_references, godot=godot, seed=args.seed,
                       control_frac=args.control_frac, timeout=timeout)
    lines = [F.summary_line(pack),
             f"  this run: {rep.get('facts_added', 0)} fact(s) added, {rep.get('facts_updated', 0)} updated, "
             f"{rep.get('facts_unchanged', 0)} unchanged; {len(rep.get('confirmed') or [])} confirmed"
             + (" (by you: --confirm)" if args.confirm else " by Godot running the suite's references")
             + f", {len(rep.get('proposed') or [])} proposed; {rep.get('probes', 0)} probe(s)"]
    if rep.get("reopened"):
        lines.append(f"  reopened (the note's text changed since it was confirmed; confirm it again): "
                     f"{', '.join(rep['reopened'])}")
    if rep.get("kept_your_edits"):
        lines.append(f"  edited by you, left as you have them: {', '.join(map(str, rep['kept_your_edits']))}")
    for m in rep.get("tasks_missing") or []:
        lines.append(f"  task {m.get('task')} not run: {m.get('why')}")
    refs = rep.get("references")
    if refs:
        by = f"Godot {refs['godot_version']}" if refs.get("godot_version") else "no one (Godot didn't run)"
        lines.append(f"  reference answers: {len(refs.get('added') or [])} added, {len(refs.get('confirmed') or [])} "
                     f"confirmed by {by}")
    elif args.no_references:
        lines.append("  reference answers: not run (--no-references); notes Godot would confirm stay proposed")
    rep_view = {k: v for k, v in rep.items() if k != "notes"}
    lines += _report_lines({"notes": [n for n in rep.get("notes") or [] if not str(n).startswith("game feel: task ")],
                            **{k: v for k, v in rep_view.items() if k in ("dropped_by_reason", "errors")}})
    if rep.get("proposed"):
        lines.append(f"Review the proposed notes: {PROG} facts {pack.slug} --status proposed")
    _out(args, {"slug": pack.slug, "name": pack.name, "pack": pack.summary(), "summary": F.summary_line(pack), **rep},
         "\n".join(lines))


def cmd_game_feel(args):
    from . import game_feel as F
    what = args.feel_cmd
    if what == "checklist":
        try:
            text = F.checklist(args.topic)
        except ValueError as e:
            raise CliError(str(e), EXIT_USAGE) from None
        _out(args, {"topic": args.topic, "text": text}, text.rstrip("\n"))
    elif what == "verify":
        godot, timeout = _godot_flags(args)
        rep = F.verify_catalog(godot=godot, timeout=timeout or 120.0)
        bad = {k: [x for x in rep.get(k) or [] if not x.get("ok")] for k in ("snippets", "inline", "names")}
        lines = [f"Godot {rep.get('godot_version')}: the game-feel catalog " + ("passes" if rep.get("ok") else "has problems")
                 + f": {len(rep.get('snippets') or [])} snippet(s), {len(rep.get('inline') or [])} inline code piece(s), "
                 f"{len(rep.get('names') or [])} Godot name(s) checked"]
        for k in ("snippets", "inline"):
            for x in bad[k]:
                lines.append(f"  {x['id']}: {x['code']!r} fails: " + "; ".join(
                    str(e.get("message") or e.get("hint")) for e in (x.get("errors") or []) + (x.get("godot3") or [])))
        for x in bad["names"]:
            lines.append(f"  {x['id']}: {x['name']} ({x['kind']}): {x.get('why')}")
        found = [x for x in rep.get("names") or [] if x.get("found_on")]
        if found:
            lines.append("  found on another class than the note names: " + ", ".join(
                f"{x['name']} ({x['found_on']})" for x in found))
        for x in rep.get("godot3_text") or []:
            lines.append(f"  {x['id']}: Godot 3 name in the {x['field']} sentence: {x['found']} -> {x['hint']}")
        _out(args, rep, "\n".join(lines))
        if not rep.get("ok"):
            raise CliError("the game-feel catalog didn't pass Godot's checks", EXIT_ERROR)
    elif what == "reference":
        path = F.write_reference(Path(args.path).expanduser())
        _out(args, {"path": str(path), "notes": len(F.CATALOG)},
             f"Wrote the game-feel reference ({len(F.CATALOG)} notes) to {path}")
    else:
        raise CliError(f"Unknown game-feel command {what!r}", EXIT_USAGE)


def cmd_seed_godot_references(args):
    from . import godot as G
    from . import suite_seed
    pack = _pack(args)
    godot, timeout = _godot_flags(args)
    tasks = _csv(args.tasks) or None
    if tasks:
        known = {t["id"] for t in G.list_tasks()}
        unknown = [t for t in tasks if t not in known]
        if unknown:
            raise CliError(f"No Godot task {', '.join(unknown)}; the tasks are: {', '.join(sorted(known))} (see "
                           f"`{PROG} godot tasks`).", EXIT_NOT_FOUND)
    rep = suite_seed.seed_reference_behaviours(pack, tasks, godot=godot, verify=not args.no_verify,
                                               timeout=timeout or G.DEFAULT_TIMEOUT)
    pack = _pack(args)
    lines = [f"Suite references in {pack.slug} (v{pack.version}): {len(rep.get('added') or [])} behaviour(s) added, "
             f"{len(rep.get('updated') or [])} updated, {len(rep.get('unchanged') or [])} unchanged; "
             f"{len(rep.get('confirmed') or [])} confirmed"
             + (f" (judged by Godot {rep['godot_version']})" if rep.get("godot_version") else
                " (by earlier checks: Godot didn't run this time)")]
    if not rep.get("verified"):
        why = str(rep.get("why_not_verified") or "").replace("verify=False", "--no-verify")
        lines.append(f"  not checked: {why}" + ("" if args.no_verify else f" (get Godot: {PROG} godot install)"))
    for p in rep.get("proposed") or []:
        lines.append(f"  proposed {p.get('id')}: {p.get('reason')}")
    for k, what in (("kept_confirmed", "kept confirmed (your review; nothing this run speaks against it)"),
                    ("kept_verified", "kept confirmed (an earlier Godot check; this run couldn't check it)"),
                    ("kept_feedback", "kept your edited feedback"), ("left_rejected", "left rejected")):
        if rep.get(k):
            lines.append(f"  {what}: {', '.join(map(str, rep[k]))}")
    for a in rep.get("already_in_pack") or []:
        lines.append(f"  {a.get('id')} is already in the pack as {a.get('same_as')}")
    for s in rep.get("skipped") or []:
        lines.append(f"  skipped {s.get('task')}: {s.get('why')}")
    for s in rep.get("suite_problems") or []:
        lines.append(f"  suite problem: {s.get('task')} {s.get('file')}: {s.get('problem')}")
    lines += _report_lines({k: v for k, v in rep.items() if k in ("dropped_by_reason", "errors")}
                           | {"notes": [n for n in rep.get("notes") or [] if n != rep.get("why_not_verified")]})
    _out(args, {k: v for k, v in rep.items() if k != "tasks"} | {"tasks": rep.get("tasks") if args.full else None},
         "\n".join(lines))


def cmd_lint_pack(args):
    from . import godot_lint
    pack = _pack(args)
    rep = godot_lint.lint_pack(pack, write=not args.dry_run)
    c = rep.get("counts") or {}
    lines = [f"Lint checked {c.get('blocks', 0)} code block(s) in {pack.slug}: {c.get('findings_error', 0)} error(s), "
             f"{c.get('findings_warning', 0)} warning(s), {c.get('findings_info', 0)} note(s)"
             + (" (--dry-run: nothing recorded)" if args.dry_run else f" (recorded in samples.jsonl and behaviours, "
                                                                     f"lint version {rep.get('version')})")]
    if rep.get("by_rule"):
        lines.append("  by rule: " + ", ".join(f"{r} {n}" for r, n in rep["by_rule"].items()))
    if rep.get("accepted_with_errors"):
        lines.append(f"  accepted answers with lint errors (look at them; nothing was changed): "
                     f"{', '.join(map(str, rep['accepted_with_errors']))}")
    if rep.get("rejected_flagged"):
        lines.append(f"  rejected answers lint also catches: {len(rep['rejected_flagged'])}")
    lines += _report_lines({"notes": [n for n in rep.get("notes") or [] if "accepted answer with lint errors" not in n],
                            "errors": rep.get("errors")})
    _out(args, rep, "\n".join(lines))


# ====================================================================================================== commands: variants


def _pack_names(args) -> list[str]:
    names = [x for x in getattr(args, "pack_args", None) or []]
    for chunk in getattr(args, "pack_names", None) or []:
        names += [x.strip() for x in str(chunk).split(",") if x.strip()]
    names = list(dict.fromkeys(names))
    if not names:
        raise CliError("Name the packs, e.g. --packs godot-4-8-official-docs,my-godot-books "
                       f"(see `{PROG} list`).", EXIT_USAGE)
    return names


def _cfg_args(args) -> dict | None:
    cfg = {k: getattr(args, k) for k in ("steps", "rank", "alpha", "lr") if getattr(args, k, None) is not None}
    return cfg or None


def _plan_text(p: dict) -> str:
    text = p["summary"] + "\n\nSteps:\n" + "\n".join(
        f"  {'ready' if s['can_run_now'] else 'later'}  {s['id']}: {s['what']}"
        + (f"\n         {s['command']}" if s.get("command") else "")
        + (f"\n         then: {s['then']}" if s.get("then") else "")
        + (f"\n         blocked: {'; '.join(s['blocked_by'])}" if s.get("blocked_by") else "")
        + (f"\n         warning: {s['warning']}" if s.get("warning") else "")
        for s in p["steps"])
    if p.get("warnings"):
        text += "\n\nWarnings:\n" + "\n".join(f"  {w}" for w in p["warnings"])
    return text


def _variant_plan(args, teacher=None, check: bool = True) -> dict:
    from . import variant as V
    return V.plan(args.model, _pack_names(args), _store(args), name=getattr(args, "name", None),
                  cfg=_cfg_args(args), teacher=teacher, target_url=args.target_url, target_model=args.target_model,
                  register=False if args.no_register else None, data=args.data, check=check,
                  method=args.method, base_hf=args.base_hf, lora_route=args.lora_route, judge=V._cli_judge(args),
                  full_copy=args.full_copy)


def cmd_variant(args):
    from . import jobs
    from . import variant as V
    what = args.variant_cmd
    if what == "inspect":
        info = V.inspect_model(args.model)
        _out(args, info, V.inspect_text(info))
    elif what == "plan":
        teacher = jobs.resolve_teacher(None, _teacher_override(args)) if _explicit_teacher(args) else None
        p = _variant_plan(args, teacher=teacher, check=not args.no_check)
        _out(args, p, _plan_text(p))
    elif what == "explain":
        p = _variant_plan(args, check=not args.no_check)
        teacher = None
        if not args.no_teacher:
            teacher = jobs.resolve_teacher(None, _teacher_override(args))
            why = jobs.why_unreachable(teacher.base_url)
            if why:
                print(f"warning: {jobs.unreachable_message(teacher.base_url, why)} Showing the plan's own summary.",
                      file=sys.stderr)
                teacher = None
        # A private plan goes only to a teacher on your machines (a Vision route only if Vision says it's private).
        res = jobs.explain_variant(p, teacher, allow_hosted=args.allow_hosted, check=False)
        for k in ("error", "warning"):
            if res.get(k):
                print(f"{k}: {_cli_advice(res[k])}", file=sys.stderr)
        _out(args, {**res, "plan": p if args.full else None}, res["text"])
    elif what == "build":
        p = _variant_plan(args, check=False)
        res = V.build(None, p, args.name, register=p["register"], force=args.force, log=_progress(args),
                      store=_store(args), data=args.data, recompile=args.recompile, replace=args.replace)
        _out(args, res, V._result_text(res))
    elif what == "rebuild":
        res = V.rebuild(None, args.slug, args.model, register=False if args.no_register else None, force=args.force,
                        log=_progress(args), store=_store(args), cfg=_cfg_args(args), data=args.data,
                        recompile=args.recompile, target_url=args.target_url, target_model=args.target_model,
                        method=args.method, base_hf=args.base_hf, lora_route=args.lora_route, judge=V._cli_judge(args),
                        full_copy=args.full_copy)
        _out(args, res, V._result_text(res))
    elif what == "record-eval":
        out = V.record_eval(args.slug, args.report, _store(args))
        v = out.get("verdict") or {}
        verdict = "KEEP" if v.get("keep") else "DON'T KEEP"
        lines = [f"Recorded in {args.slug}: {verdict} the adapter" + ("" if out.get("verified", True)
                                                                      else " (not verified, see the note)")]
        lines += [f"  {r}" for r in v.get("reasons") or []]
        lines += [f"  note: {n}" for n in out.get("notes") or []]
        if out.get("next"):
            lines.append(f"Next: {out['next']}")
        _out(args, out, "\n".join(lines))
    elif what == "list":
        vs = jobs.variants_listing(_store(args))
        lines = [f"{len(vs)} variant(s) under {V.variants_root(_store(args))}:"] if vs else [
            f"No variants yet. Plan one: {PROG} variant plan MODEL.gguf --packs PACK[,PACK...]"]
        for v in vs:
            if v.get("error"):
                lines.append(f"  {v['slug']}: can't be read ({v['error']})")
                continue
            packs = ", ".join(f"{p.get('key')} v{p.get('version')}" for p in v.get("packs") or [])
            vd = v.get("verdict")
            base = (v.get("base") or {}).get("name") or "?"
            lines.append(f"  {v['slug']:<28} {v.get('method') or '?':<13} {base} + {packs}  ({v.get('builds', 0)} build(s)"
                         + ("" if vd is None else ", kept" if vd.get("promote") else ", not kept")
                         + (", private" if v.get("private") else "") + ")")
        _out(args, {"variants": vs}, "\n".join(lines))
    elif what == "show":
        r = V.get_variant(_store(args), args.slug)
        base = r.get("base") or {}
        last = (r.get("outputs") or [None])[-1] or {}
        builds = len(r.get("outputs") or [])
        lines = [f"{r.get('name')} ({r.get('slug')}): {r.get('method')}, {builds} build(s)  {r['path']}",
                 f"  base: {base.get('name')} ({base.get('arch')}, {base.get('fingerprint')})  {base.get('path')}",
                 "  packs: " + ", ".join(f"{p.get('key')} v{p.get('version')}" for p in r.get("packs") or [])]
        if last:
            lines.append(f"  last build {last.get('at')}: " + ", ".join(
                f"{k} {last[k]}" for k in ("gguf", "adapter", "ollama", "note") if last.get(k)) + (f"  error: {last['error']}"
                                                                                      if last.get("error") else ""))
        if r.get("private"):
            lines.append("  private: built from personal copies of books")
        lines.append(f"  rebuild on a newer model file: {PROG} variant rebuild {r.get('slug')} --model NEW.gguf")
        _out(args, r, "\n".join(lines))
    else:
        raise CliError(f"Unknown variant command {what!r}", EXIT_USAGE)


# ====================================================================================================== commands: the private LoRA path


def _need_file(path: str, what: str) -> Path:
    p = Path(path).expanduser()
    if not p.is_file():
        raise CliError(f"No such {what}: {p}", EXIT_NOT_FOUND)
    return p


def _need_dir(path: str, what: str) -> Path:
    p = Path(path).expanduser()
    if not p.is_dir():
        raise CliError(f"No such {what}: {p}" + (" (that is a file; give its folder)" if p.is_file() else ""),
                       EXIT_NOT_FOUND)
    return p


def _recipe_path(args, ref: str) -> Path:
    """A LoRA recipe folder from its path (or its recipe.json's) or its slug (see `lora list`)."""
    p = Path(str(ref)).expanduser()
    if p.is_file() and p.name == "recipe.json":
        p = p.parent
    if p.is_dir():
        if not (p / "recipe.json").is_file():
            raise CliError(f"{p} isn't a LoRA recipe folder (it has no recipe.json); make one with `{PROG} lora recipe`.",
                           EXIT_NOT_FOUND)
        return p
    from . import lora_recipe
    try:
        return Path(lora_recipe.get_recipe(_store(args), str(ref))["path"])
    except KeyError:
        raise CliError(f"No LoRA recipe {ref!r}: give its folder, or a slug from `{PROG} lora list`.",
                       EXIT_NOT_FOUND) from None


def cmd_export_training(args):
    from . import train_export as TE
    store = _store(args)
    names = _csv(args.pack_list)
    packs = _named_packs(store, names)
    if args.replay:
        _need_file(args.replay, "replay file")
    m = TE.export_training(packs, args.out, store=store, prefs=args.prefs, facts=not args.no_facts,
                           replay=args.replay, replay_ratio=args.replay_ratio, system=args.system, seed=args.seed,
                           holdout=not args.no_holdout, max_examples=args.max_examples, fmt=args.format,
                           tokenizer=args.tokenizer, log=_progress(args))
    out = m.get("out") or str(Path(args.out).expanduser())
    lines = [f"Exported {', '.join(p.slug for p in packs)} to {out}:", "  " + TE.describe(m).replace("\n", "\n  "),
             "  files: " + ", ".join(sorted(m.get("files") or {}) + ["manifest.json"]),
             f"  nothing was uploaded; for a recipe folder with the training script as well: {PROG} lora recipe "
             f"--packs {','.join(p.slug for p in packs)}"]
    _out(args, m, "\n".join(lines))


def _lora_recipe(args):
    from . import lora_recipe as LR
    store = _store(args)
    packs = _named_packs(store, _csv(args.pack_names))
    if not packs:
        raise CliError("Name the packs to train on, e.g. --packs godot-4-8-official-docs,my-godot-books "
                       f"(see `{PROG} list`).", EXIT_USAGE)
    cfg = {k: v for k, v in (("r", args.rank), ("alpha", args.alpha), ("lr", args.lr), ("epochs", args.epochs),
                             ("max_seq", args.max_seq), ("targets", args.targets), ("replay", args.replay),
                             ("system", args.system), ("slug", args.slug), ("llama_cpp_dir", args.llama_cpp_dir),
                             ("glm_repo", args.glm_repo), ("exllamav3_dir", args.exllamav3_dir),
                             ("served_model", args.served_model), ("server_url", args.server_url)) if v is not None}
    if args.prefs is not None:
        cfg["prefs"] = {"auto": "auto", "on": True, "off": False}[args.prefs]
    if args.no_facts:
        cfg["facts"] = False
    for k, v in _key_values(args.set, "--set", "quant_type=Q5_K_M").items():
        try:
            cfg[k] = json.loads(v)
        except ValueError:
            cfg[k] = v
    if args.replay:
        _need_file(args.replay, "replay file")
    rep: dict = {}
    try:
        r = LR.make_recipe(packs, args.out, model=args.model, base_gguf=args.base_gguf, base_hf=args.base_hf,
                           route=args.route, store=store, cfg=cfg or None, report=rep)
    except LR.RecipeError as e:
        raise CliError(str(e)) from None
    route = r.get("route")
    lines = [f"LoRA recipe {r.get('slug')} at {r['path']}: {r.get('model')} by the {route} route"
             + (f" (fallback: {r['fallback_route']})" if r.get("fallback_route") else ""),
             "  packs: " + ", ".join(f"{p.get('slug')} v{p.get('version')}" for p in r.get("packs") or [])]
    if r.get("personal_copies"):
        titles = list(dict.fromkeys(str(b.get("title")) for b in r.get("books") or []
                                    if isinstance(b, dict) and b.get("title")))
        n = r.get("book_count") or len(titles)
        lines.append(f"  private: built from personal copies of books in {', '.join(map(str, r['personal_copies']))}"
                     + (f" ({n} book{'s' if n != 1 else ''}: {'; '.join(titles)})" if n else "")
                     + "; for your own training only")
    lines += [f"  warning: {w}" for w in rep.get("warnings") or []]
    lines += [f"  note: {n}" for n in rep.get("notes") or []]
    cloud_plan = f"{PROG} lora cloud plan {r.get('slug')} --provider PROVIDER"
    if route == "cloud":
        where = f"train it on rented GPUs: {cloud_plan}"
    elif route == "gguf":
        where = ("copy the folder to the Spark and run train_lora.py there (the README says when to stop the served "
                 "model)")
    else:                   # lora16, merge: the 16-bit LoRA doesn't fit one Spark (lora_recipe.QWEN4_SIZE)
        where = (f"train it on {LR.QWEN4_RENTED}: copy the folder there and run train_lora.py, or rent one with "
                 f"{cloud_plan}; then bring the adapter to the Spark for the README's last steps")
    lines.append(f"Next: read {Path(r['path']) / 'README.md'} (every command, with your paths); {where}")
    _out(args, r, "\n".join(lines))


def _lora_list(args):
    from . import lora_recipe as LR
    rs = LR.list_recipes(_store(args))
    if not rs:
        _out(args, {"recipes": []}, f"No LoRA recipes yet. Make one: {PROG} lora recipe --model qwen4 --packs PACK "
                                    f"--base-gguf SERVED.gguf --base-hf HF_DIR")
        return
    lines = [f"{len(rs)} LoRA recipe(s), newest first:"]
    for r in rs:
        ad = r.get("adapter") or {}
        trained = ("adapter trained" + (f", loss {_num(ad.get('loss_first'))} -> {_num(ad.get('loss_last'))}"
                                        if ad.get("loss_last") is not None else "")) if ad.get("trained") else \
            "no adapter yet"
        lines.append(f"  {r['slug']:<28} {r.get('model') or '?'}/{r.get('route') or '?':<7} "
                     f"{', '.join(r.get('packs') or [])}  ({trained}"
                     + (", private: personal copies of books" if r.get("personal_copies") else "") + ")")
        lines.append(f"  {'':<28} {r['path']}")
    _out(args, {"recipes": rs}, "\n".join(lines))


def _fuse_kind(name: str) -> str:
    m = re.match(r"^blk\.\d+\.(.+)\.weight$", str(name))
    return m.group(1) if m else str(name)


def _lora_fuse(args):
    from . import lora_fuse as LF
    _need_file(args.adapter, "adapter file")
    _need_file(args.base, "base model file")
    try:
        alphas = LF._parse_alphas(args.alpha)
    except LF.FuseError as e:
        raise CliError(str(e), EXIT_USAGE) from None
    try:
        if args.inspect:
            b, a = LF.inspect_base(args.base, args.order), LF.inspect_adapter(args.adapter)
            data = {"base": {k: b.get(k) for k in ("arch", "layers", "fused", "metadata", "notes")}
                    | {"tensor_count": len(b.get("tensors") or [])},
                    "adapter": {k: a.get(k) for k in ("arch", "general_type", "adapter_type", "alpha", "rank", "ranks",
                                                      "pairs", "unpaired", "other")}}
            kinds = {}
            for f in b.get("fused") or []:
                kinds.setdefault(_fuse_kind(f["fused_name"]), f.get("parts") or [])
            lines = [f"base {Path(args.base).name}: arch {b.get('arch')}, {len(b.get('tensors') or [])} tensors, "
                     f"{len(b.get('fused') or [])} fused tensor(s)"
                     + "".join(f"\n  {k} = " + " + ".join(_fuse_kind(x) for x in parts) for k, parts in kinds.items()),
                     f"adapter {Path(args.adapter).name}: arch {a.get('arch')}, type {a.get('general_type')}/"
                     f"{a.get('adapter_type')}, alpha {a.get('alpha')}, rank {a.get('rank')}, "
                     f"{len(a.get('pairs') or {})} LoRA pair(s)"
                     + (f", unpaired: {', '.join(a['unpaired'][:6])}" if a.get("unpaired") else "")]
            lines += [f"note: {n}" for n in b.get("notes") or []]
            _out(args, data, "\n".join(lines))
            return
        if args.verify:
            _need_file(args.verify, "fused adapter file")
            det = LF.verify_details(args.adapter, args.verify, base_gguf=args.base, order=args.order, alphas=alphas)
            lines = [f"{Path(args.verify).name} " + ("matches" if det["ok"] else "does NOT match")
                     + f" {Path(args.adapter).name}: largest difference {det.get('max_abs_error')} "
                       f"(relative {det.get('max_rel_error')}); loads on {Path(args.base).name}: "
                     + ("yes" if not det.get("load_problems") else "no")]
            lines += [f"  problem: {p}" for p in det.get("problems") or []]
            _out(args, det, "\n".join(lines))
            if not det["ok"]:
                raise CliError(f"{Path(args.verify).name} failed verification", EXIT_ERROR)
            return
        if not args.dry_run and not args.out:
            raise CliError("--out FUSED.gguf is required (or --dry-run, --inspect, --verify FUSED.gguf)", EXIT_USAGE)
        rep = LF.fuse(args.adapter, args.base, args.out, order=args.order, report=args.report, alphas=alphas,
                      strict=not args.no_strict, dry_run=args.dry_run)
    except LF.FuseError as e:
        raise CliError(f"lora fuse: {e}") from None
    groups: dict[str, int] = {}
    for g in rep.get("fused") or []:
        k = _fuse_kind(g["fused_name"]) + " = " + " + ".join(_fuse_kind(b["name"]) for b in g.get("blocks") or [])
        groups[k] = groups.get(k, 0) + 1
    head = ("Dry run (nothing written): would fuse" if args.dry_run else f"Wrote {rep.get('out')}: fused")
    lines = [f"{head} {len(rep.get('fused') or [])} set(s) of part adapters into the base's fused tensors"
             + (": " + "; ".join(f"{k} x{n}" for k, n in groups.items()) if groups else "")]
    if rep.get("note"):
        lines.append(f"  {rep['note']}")
    if rep.get("already_fused"):
        lines.append(f"  already fused, kept: {len(rep['already_fused'])}")
    lines += [f"  problem: {p}" for p in rep.get("problems") or []]
    if not args.dry_run:
        lines.append(f"  verified: {'yes' if rep.get('verified') else 'NO'} (largest difference "
                     f"{rep.get('max_abs_error')}); loads on {Path(args.base).name}: "
                     f"{'yes' if rep.get('loads_on_base') else 'no'}")
        lines += [f"  verify problem: {p}" for p in rep.get("verify_problems") or [] if p not in rep.get("problems", [])]
        if rep.get("next_step"):
            lines.append(f"  next, {rep['next_step']}")
    for r in rep.get("would_refuse") or []:
        lines.append(f"  the real run would refuse: {r}")
    _out(args, rep, "\n".join(lines))
    if rep.get("would_refuse"):
        raise CliError("lora fuse: the real run would refuse (see above); nothing was written", EXIT_ERROR)
    if not args.dry_run and not rep.get("verified", True):
        raise CliError(f"lora fuse: {rep.get('out')} was written but failed verification", EXIT_ERROR)


def _lora_merge(args):
    from . import lora_merge as LM
    _need_dir(args.base_hf, "base checkpoint folder")
    if not Path(args.adapter).expanduser().exists():           # a folder, or its adapter_model.safetensors
        raise CliError(f"No such adapter folder: {Path(args.adapter).expanduser()}", EXIT_NOT_FOUND)
    km = []
    for x in args.key_map or []:
        if "=" not in x:
            raise CliError(f"--key-map {x!r}: expected REGEX=REPLACEMENT", EXIT_USAGE)
        km.append(tuple(x.split("=", 1)))
    say = _progress(args) or (lambda s: None)
    try:
        rep = LM.merge(args.base_hf, args.adapter, args.out, args.dtype, report=say, dry_run=args.dry_run,
                       allow_unmatched=args.allow_unmatched, key_map=km)
    except LM.MergeError as e:
        raise CliError(f"lora merge: {e}") from None
    s = rep.get("summary") or {}
    if args.dry_run:
        pl = rep.get("plan") or {}
        lines = [f"Dry run (nothing written): {'the merge can go ahead' if rep.get('ok') else 'the merge would refuse'}"
                 f": {pl.get('merged', 0)} of {pl.get('tensors', 0)} tensor(s) merged from {args.adapter} into "
                 f"{args.base_hf} -> {args.out}, {len(pl.get('shards') or [])} shard(s), writing "
                 f"{_human_bytes(pl.get('bytes_to_write'))} (free there: {_human_bytes(pl.get('disk_free_bytes'))}), "
                 f"peak memory about {_human_bytes(pl.get('peak_memory_bytes'))}"]
    else:
        lines = [f"Merged {s.get('merged', len(rep.get('merged') or []))} tensor(s) from {args.adapter} into "
                 f"{args.base_hf} -> {args.out}: {s.get('shards_written', 0)} shard(s) written, "
                 f"{s.get('shards_skipped', 0)} already done" + (f", in {rep['seconds']:.0f}s" if rep.get("seconds")
                                                                 else "")]
    for k, what in (("replaced", "replaced outright (modules_to_save)"), ("biases", "bias(es) added"),
                    ("remapped", "adapter name(s) matched to another checkpoint name"),
                    ("unmatched", "adapter tensor(s) matching no base tensor"), ("dropped", "tensor(s) dropped")):
        if rep.get(k):
            lines.append(f"  {len(rep[k])} {what} (listed in the report)")
    lines += [f"  warning: {w}" for w in rep.get("warnings") or []]
    lines += [f"  error: {e}" for e in rep.get("errors") or []]
    if not args.dry_run:
        lines.append(f"  report: {Path(args.out).expanduser() / LM.REPORT_NAME}")
        lines.append(f"  next: Qwen4: llama.cpp's convert_hf_to_gguf.py {args.out}, then llama-quantize; GLM: {PROG} "
                     f"lora exl3-command --merged {args.out} --out {str(args.out).rstrip('/')}-exl3")
    _out(args, rep, "\n".join(lines))
    if not rep.get("ok", True):
        raise CliError("lora merge: the plan has errors; the real run would refuse (see above)", EXIT_ERROR)


def _lora_exl3(args):
    from . import lora_merge as LM
    try:
        ex = LM.exl3_explained(args.merged, args.out, args.bits, args.head_bits, args.work, args.codebook, hq=args.hq,
                               recipe=args.recipe, mtp_bits=args.mtp_bits, vision_bits=args.vision_bits,
                               exllamav3_dir=args.exllamav3, python=args.python)
    except ValueError as e:
        raise CliError(str(e), EXIT_USAGE) from None
    lines = [ex["shell"]] + [f"# {ln}" for ln in ex["explanation"]]
    lines += [f"# to check on the Spark: {ln}" for ln in ex["check_on_spark"]]
    _out(args, ex, "\n".join(lines))


def _eval_dests() -> set[str]:
    """The option names adapter_eval.build_parser() defines (what from_request reads), minus help and --json."""
    from . import adapter_eval as ae
    return {a.dest for a in ae.build_parser()._actions} - {"help", "json", "packs"}     # packs: see _lora_eval


@contextlib.contextmanager
def _no_base_report_is_not_found(ae):
    """--against-report naming a base report that isn't there (adapter_eval.load_base_report: "no base report ..." or
    "no saved base report ...") exits 3, like any other missing file; other AdapterEvalErrors stay failures (1)."""
    try:
        yield
    except ae.AdapterEvalError as e:
        if str(e).startswith(("no base report", "no saved base report")):
            raise CliError(str(e), EXIT_NOT_FOUND) from None
        raise


def _lora_eval(args):
    from . import adapter_eval as ae
    from . import jobs
    save, against = bool(args.save_base_report), args.against_report
    two = bool(args.adapter_url or args.adapter_model)
    if save and against:
        raise CliError("Give --save-base-report (score the stock model now and save it) or --against-report (score "
                       "your model against a saved one), not both.", EXIT_USAGE)
    if (save or against) and (args.toggle_lora or two):
        raise CliError(("--save-base-report scores --url alone" if save else
                        "with --against-report, --url is the one endpoint serving your model now")
                       + ": --adapter-url, --adapter-model and --toggle-lora don't apply.", EXIT_USAGE)
    if args.toggle_lora and two:
        raise CliError("Give --toggle-lora (one llama-server with the adapter loaded) or --adapter-url/--adapter-model "
                       "(a second endpoint), not both.", EXIT_USAGE)
    if not (save or against or args.toggle_lora or two):
        raise CliError("Say where the adapter is: --adapter-url URL --adapter-model NAME (the merged model, or a "
                       "second server), --toggle-lora (one llama-server started with --lora), or one endpoint at a "
                       "time: --save-base-report now, --against-report later.", EXIT_USAGE)
    store = _store(args)
    packs = _named_packs(store, _csv(args.pack_names))
    if not packs and args.godot is False and not against:
        raise CliError("Nothing to evaluate: name the packs whose held-out tests to use (--packs A,B), or leave "
                       "--no-godot out.", EXIT_USAGE)
    recipe = _recipe_path(args, args.recipe_dir) if args.recipe_dir else None
    sent = packs
    if against:                                     # a missing report is found out before any server is asked
        with _no_base_report_is_not_found(ae):
            saved, _ = ae.load_base_report(against, recipe_dir=recipe, out_dir=args.out_dir)
        if not packs:                               # the report's packs are the ones asked about
            slugs = [e.get("slug") for e in (saved.get("settings") or {}).get("packs") or [] if isinstance(e, dict)]
            sent = [p for p in store.list() if p.slug in slugs]
    ends = [("model" if (save or against) else "base model", args.url, args.model)]
    if two:
        ends.append(("adapter model", args.adapter_url or args.url, args.adapter_model or args.model))
    for w in _book_text_guard(sent, ends, args.allow_hosted, "test questions and facts"):
        print(f"warning: {w}", file=sys.stderr)
    for url in dict.fromkeys(u for _, u, _ in ends):
        jobs.ensure_reachable(url, "target")
    # args.packs is the packs' folder here (--pack-root); the packs to score are --packs A,B (pack_names)
    d = {k: getattr(args, k) for k in _eval_dests() if getattr(args, k, None) is not None}
    if packs:                                       # left out, --against-report takes the report's packs
        d["packs"] = packs
    if recipe is not None:
        d["recipe_dir"] = str(recipe)
    try:
        with _no_base_report_is_not_found(ae):
            res = ae.from_request(d, store=store, log=_progress(args) or (lambda s: None))
    except ValueError as e:
        raise CliError(str(e), EXIT_USAGE) from None
    lines = [ae.summary_text(res)]
    if res.get("saved"):
        lines.append(f"saved: {res['saved']}")
    if res.get("format") == ae.BASE_FORMAT and res.get("id"):
        lines.append(f"Later, while your model is served: {PROG} lora eval --url URL --model NAME --against-report "
                     f"{res['id']}")
    _out(args, res, "\n".join(lines))


def cmd_lora(args):
    what = args.lora_cmd
    fn = {"recipe": _lora_recipe, "list": _lora_list, "fuse": _lora_fuse, "merge": _lora_merge,
          "exl3-command": _lora_exl3, "eval": _lora_eval, "cloud": cmd_lora_cloud}.get(what)
    if fn is None:
        raise CliError(f"Unknown lora command {what!r}", EXIT_USAGE)
    fn(args)


# ---------------------------------------------------------------------------------------------- lora cloud

# A setting's name that says it holds a credential. Matched against whole parts of the snake-cased name (see
# _secretish_name), so hf_token, hftoken, apiKey, x-api-key and AWS_SECRET_ACCESS_KEY are refused while settings the
# providers document, such as Fireworks' price_per_million_tokens, max_tokens or ssh's PubkeyAuthentication, get
# through. A tokenizer's special-token settings (eos_token, pad_token_id...) are names of tokens, not keys.
_SECRETISH_NAME = re.compile(r"(?:^|_)[a-z0-9]*(?:token|secret|passw(?:or)?d|passphrase|api_?key|access_?key|"
                             r"private_?key|secret_?key|credentials?)(?:$|_)|(?:^|_)(?:auth|authorization|bearer|"
                             r"cookie)(?:$|_)")
_SPECIAL_TOKEN_NAME = re.compile(r"(?:eos|bos|pad|unk|sep|cls|mask)_token(?:_ids?)?")
_SECRETISH_VALUE = re.compile(r"\b(?:hf_[A-Za-z0-9]{16,}|sk-[A-Za-z0-9_-]{16,}|tgp_[A-Za-z0-9_-]{8,}|"
                              r"fw_[A-Za-z0-9]{16,}|gh[pousr]_[A-Za-z0-9]{20,})")


def _secretish_name(name: str) -> bool:
    """Does a --option or --ssh-option name look like a credential? The name is snake-cased first (apiKey ->
    api_key, HFToken -> hf_token, x-api-key -> x_api_key) and only whole parts count: hf_token, hftoken and auth
    match; tokens, max_tokens and authentication don't."""
    snake = re.sub(r"(?<=[a-z0-9])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])", "_", str(name).strip())
    snake = re.sub(r"[^A-Za-z0-9]+", "_", snake).strip("_").lower()
    if _SPECIAL_TOKEN_NAME.fullmatch(snake):
        return False
    return bool(_SECRETISH_NAME.search(snake))


def _option_value(text: str):
    """--option VALUE: JSON when it parses (8, 2.5, true, ["a"]), else the text."""
    try:
        return json.loads(text)
    except ValueError:
        return text


def _no_secrets_on_the_command_line(pairs: dict, flag: str, allowed_names=()):
    """Refuse (exit 2) a KEY=VALUE whose name or value looks like a credential. `allowed_names` (compared without
    case) skip the name check only: ssh options the ssh provider passes and checks itself."""
    allowed = {str(n).lower() for n in allowed_names}
    for k, v in pairs.items():
        if (str(k).strip().lower() not in allowed and _secretish_name(k)) or _SECRETISH_VALUE.search(str(v)):
            raise CliError(f"{flag} {k}=...: that looks like a credential. Keys are never taken on the command line "
                           f"(shell history and job records keep it): save them with `{PROG} lora cloud login "
                           f"PROVIDER`, or set the provider's environment variable.", EXIT_USAGE)


def _ssh_allowed_options() -> tuple[str, ...]:
    """The ssh -o names the ssh provider passes (its ALLOWED_SSH_OPTIONS, e.g. PubkeyAuthentication); () when it
    can't be loaded."""
    try:
        from .cloud_providers import ssh
    except Exception:  # noqa: BLE001 — then every name gets the plain check
        return ()
    return tuple(getattr(ssh, "ALLOWED_SSH_OPTIONS", ()) or ())


def _connection(args) -> dict:
    """--host/--user/--port/--identity-file/--ssh-option: where an SSH provider logs in."""
    out = {k: v for k, v in (("host", getattr(args, "host", None)), ("user", getattr(args, "user", None)),
                             ("port", getattr(args, "port", None)),
                             ("identity_file", getattr(args, "identity_file", None))) if v is not None}
    ssh = _key_values(getattr(args, "ssh_option", None), "--ssh-option", "ProxyJump=bastion")
    _no_secrets_on_the_command_line(ssh, "--ssh-option", _ssh_allowed_options() if ssh else ())
    if ssh:
        out["ssh_options"] = ssh
    return out


def _cloud_options(args) -> dict:
    """The job settings bound to a plan's consent: the connection, --flavor, --gpus, --base-model-id,
    --remote-dir and every --option."""
    opts = _connection(args)
    for k, v in (("flavor", args.flavor), ("gpus", args.gpus), ("base_model_id", args.base_model_id),
                 ("remote_dir", args.remote_dir)):
        if v is not None:
            opts[k] = v
    extra = _key_values(args.option, "--option", "max_price_usd=25")
    _no_secrets_on_the_command_line(extra, "--option")
    opts.update({k: _option_value(v) for k, v in extra.items()})
    return opts


def _provider_cfg(args) -> dict:
    return {"base_url": args.base_url} if getattr(args, "base_url", None) else {}


def _provider_names() -> list[str]:
    from . import cloud_train as ct
    return [p["name"] for p in ct.providers()]


# The estimate's fields that say what the job costs and how long it may run: shown first, the rest in the plan's order.
_ESTIMATE_FIRST = ("usd", "max_usd", "timeout_hours", "setup_hours", "usd_includes")


def _estimate_lines(est: dict) -> list[str]:
    """A plan's estimate as text: every number and short text on the 'estimate:' line (cost and time limits first),
    each longer text on a line of its own, and the names of the nested parts (assumptions, per-GPU tables...) that
    only --json shows. Nothing is dropped without saying so."""
    if not isinstance(est, dict) or not est:
        return []
    keys = [k for k in _ESTIMATE_FIRST if k in est] + [k for k in est if k not in _ESTIMATE_FIRST]
    short, long_, nested = [], [], []
    for k in keys:
        v = est[k]
        if v is None:
            short.append(f"{k} unknown")
        elif v == "" or v == [] or v == {}:
            continue                                # nothing in it to show
        elif isinstance(v, bool):
            short.append(f"{k} {'yes' if v else 'no'}")
        elif isinstance(v, (int, float)):
            short.append(f"{k} {v}")
        elif isinstance(v, str) and len(v) <= 60:
            short.append(f"{k} {v}")
        elif isinstance(v, str):
            long_.append(f"  estimate, {k}: {v}")
        else:
            nested.append(k)
    out = ["  estimate: " + ", ".join(short)] if short else []
    out += long_
    if nested:
        out.append(f"  estimate details only in --json: {', '.join(nested)}")
    return out


def _consent_lines(plan: dict) -> list[str]:
    c = plan.get("consent") or {}
    lines = [f"{c.get('provider_title') or plan.get('provider')}: "
             + ("can train this recipe" if plan.get("supported") else f"can't train this recipe: {plan.get('why')}")]
    for k, what in (("base_model_id", "base model"), ("hardware", "hardware"), ("keeps_data_until", "keeps your data")):
        if plan.get(k):
            lines.append(f"  {what}: {plan[k]}")
    lines += _estimate_lines(plan.get("estimate") or {})
    for u in c.get("uploads") or []:
        size = u.get("bytes")
        lines.append(f"  upload: {u.get('path')} ({_human_bytes(size)}) -> {u.get('to')}"
                     + (f"  [{u.get('what')}]" if u.get("what") else ""))
    if c.get("kept_home"):
        lines.append(f"  kept on this machine: {', '.join(c['kept_home'])}")
    lines += [f"  note: {n}" for n in plan.get("notes") or []]
    lines += [f"  warning: {w}" for w in c.get("warnings") or []]
    lines += ["", "What leaves this machine if you submit:", f"  {c.get('text')}"]
    if c.get("private_data"):
        lines.append("  The training data holds text from books you own: submitting needs --allow-private-data as "
                     "well.")
    return lines


def _human_bytes(n) -> str:
    from . import cloud_train as ct
    return ct.human_bytes(n) if isinstance(n, (int, float)) else "size unknown"


def _cloud_flags_text(args) -> str:
    """The plan's options again, as flags, for the submit hint."""
    parts = []
    for flag, v in (("--flavor", args.flavor), ("--gpus", args.gpus), ("--base-model-id", args.base_model_id),
                    ("--remote-dir", args.remote_dir), ("--host", args.host), ("--user", args.user),
                    ("--port", args.port), ("--identity-file", args.identity_file), ("--base-url", args.base_url)):
        if v is not None:
            parts.append(f"{flag} {shlex.quote(str(v))}")
    parts += [f"--ssh-option {shlex.quote(x)}" for x in args.ssh_option or []]
    parts += [f"--option {shlex.quote(x)}" for x in args.option or []]
    return " ".join(parts)


def cmd_lora_cloud(args):
    from . import cloud_train as ct
    from .cloud_providers import ProviderUnavailable, UnknownProvider
    what = args.cloud_cmd
    try:
        _lora_cloud(args, what)
    except UnknownProvider as e:
        raise CliError(str(e), EXIT_NOT_FOUND) from None
    except ProviderUnavailable as e:
        raise CliError(f"{e.name} can't be used here: {e.reason}", EXIT_ERROR) from None
    except ct.ForeignJobError as e:
        raise CliError(f"{e} If you trust where it points: {PROG} lora cloud adopt RECORD.json", EXIT_ERROR) from None
    except ct.ConsentError as e:
        raise CliError(str(e), EXIT_ERROR) from None
    except ct.CloudError as e:
        msg = str(e)
        raise CliError(msg, EXIT_NOT_FOUND if msg.startswith("no cloud job called") else EXIT_ERROR) from None


def _lora_cloud(args, what: str):
    from . import cloud_train as ct
    if what == "providers":
        ps = ct.providers()
        lines = [f"{len(ps)} cloud provider(s):"]
        for p in ps:
            src = p.get("sources") or {}
            keys = ", ".join(f"{k} ({src.get(k) or 'not set'})" for k in p.get("key_env") or []) or "no key needed"
            state = "ready" if p.get("configured") and p.get("available") else (
                "unavailable: " + str(p.get("reason")) if not p.get("available") else "needs a key")
            lines.append(f"  {p['name']:<10} {p.get('title'):<28} {state}; {keys}")
        lines.append(f"Save a key (asked for, never echoed): {PROG} lora cloud login PROVIDER")
        _out(args, {"providers": ps}, "\n".join(lines))
    elif what == "login":
        _cloud_login(args)
    elif what == "check":
        res = ct.check_provider(args.provider, **_provider_cfg(args), **_connection(args))
        lines = [f"{args.provider}: " + ("OK" if res.get("ok") else "not ready")
                 + (f" (account {res['account']})" if res.get("account") else "")]
        lines += [f"  problem: {p}" for p in res.get("problems") or []]
        _out(args, res, "\n".join(lines))
        if not res.get("ok"):
            raise CliError(f"{args.provider} isn't ready (see above)", EXIT_ERROR)
    elif what == "models":
        ms = ct.provider_models(args.provider, **_provider_cfg(args), **_connection(args))
        lines = [f"{len(ms)} base model(s) {args.provider} can tune:" if ms else
                 f"{args.provider} lists no models it can tune here (its plan says what it would use)."]
        for m in ms:
            lo = m.get("lora") or {}
            lines.append(f"  {m.get('id')}" + (f"  {m['name']}" if m.get("name") and m.get("name") != m.get("id") else "")
                         + (f"  max rank {lo['max_rank']}" if lo.get("max_rank") else "")
                         + (f"  context {m['context']}" if m.get("context") else ""))
        _out(args, {"provider": args.provider, "models": ms}, "\n".join(lines))
    elif what in ("plan", "submit"):
        rdir = _recipe_path(args, args.recipe)
        opts, cfg = _cloud_options(args), _provider_cfg(args)
        plan = ct.plan_job(rdir, args.provider, opts, provider_cfg=cfg)
        lines = _consent_lines(plan)
        if what == "plan":
            if plan.get("supported"):
                lines += ["", f"To submit: {PROG} lora cloud submit {shlex.quote(str(args.recipe))} --provider "
                              f"{args.provider} {_cloud_flags_text(args)} --i-understand-this-uploads-my-data"
                              + (" --allow-private-data" if (plan.get("consent") or {}).get("private_data") else "")]
            _out(args, plan, "\n".join(lines))
            if not plan.get("supported"):
                raise CliError(f"{args.provider} can't train this recipe as planned (see above)", EXIT_ERROR)
            return
        if not plan.get("supported"):
            _out(args, plan, "\n".join(lines))
            raise CliError(f"{args.provider} can't train this recipe as planned; nothing was sent", EXIT_ERROR)
        private = bool((plan.get("consent") or {}).get("private_data"))
        if not args.i_understand_this_uploads_my_data or (private and not args.allow_private_data):
            need = ("--i-understand-this-uploads-my-data" + (" and --allow-private-data" if private else "")
                    if not args.i_understand_this_uploads_my_data else "--allow-private-data (the data holds text "
                                                                        "from books you own)")
            _out(args, {"submitted": False, "plan": plan}, "\n".join(lines))
            raise CliError(f"Nothing was sent: read what would leave this machine (above), then add {need} to agree.",
                           EXIT_ERROR)
        consent = ct.consent_for(plan, uploads_ok=True, private_data_ok=bool(args.allow_private_data))
        print(f"  you agreed to: {consent.get('text')}", file=sys.stderr)
        rec = ct.submit_job(rdir, args.provider, opts, consent, provider_cfg=cfg)
        jid = f"{rec.get('provider')}-{rec.get('job_id')}"
        _out(args, rec, f"Submitted {rec.get('provider_title') or rec.get('provider')} job {rec.get('job_id')} for "
                        f"{rec.get('recipe')}\n  record: {rec.get('record_path')}\n  follow it: {PROG} lora cloud "
                        f"status {jid}   then: {PROG} lora cloud fetch {jid}\n  afterwards, delete the remote copies: "
                        f"{PROG} lora cloud forget {jid}")
    elif what == "status":
        st = ct.job_status(args.job, provider_cfg=_provider_cfg(args) or None)
        prog = st.get("progress")
        _out(args, st, f"{args.job}: {st.get('state')}" + (f" ({prog * 100:.0f}%)" if isinstance(prog, (int, float))
                                                          else "") + (f": {st['message']}" if st.get("message") else ""))
    elif what == "logs":
        text = ct.job_logs(args.job, tail=args.tail, provider_cfg=_provider_cfg(args) or None)
        _out(args, {"job": args.job, "tail": args.tail, "logs": text}, text.rstrip("\n"))
    elif what == "fetch":
        got = ct.fetch_job(args.job, dest=args.dest, provider_cfg=_provider_cfg(args) or None)
        parts = got.get("parts") or {}
        lines = [f"Fetched {args.job} into {got.get('dest')}",
                 f"  adapter: {got.get('adapter_dir') or 'none downloaded'}"
                 + (f"; merged model: {got['merged_dir']}" if got.get("merged_dir") else ""),
                 f"  target modules: {', '.join(got.get('target_modules') or []) or 'unknown'}"
                 + ("; it touches routed experts (llama.cpp can't load that: merge route)"
                    if parts.get("touches_experts") else "")]
        if got.get("note"):
            lines.append(f"  note: {got['note']}")
        steps = got.get("next_steps") or []
        if steps:
            lines.append("Next steps:")
            for s in steps:
                lines.append(f"  {s.get('what')}")
                if s.get("command"):
                    lines.append(f"    {s['command']}")
        _out(args, got, "\n".join(lines))
    elif what == "cancel":
        res = ct.cancel_job(args.job, provider_cfg=_provider_cfg(args) or None)
        _out(args, res, f"{args.job}: cancel requested" + (f"; state {res['state']}" if res.get("state") else "")
             + (f": {res['message']}" if res.get("message") else ""))
    elif what == "forget":
        cfg = _provider_cfg(args)
        record, _ = ct.load_job(args.job)
        name = record.get("provider")
        for flag, key, owner in (("--delete-adapter", "delete_adapter", "hf-jobs"),
                                 ("--forget-model", "forget_model", "fireworks"),
                                 ("--forget-job", "forget_job", "fireworks")):
            if getattr(args, key, False):
                if name != owner:
                    print(f"warning: {flag} is a {owner} setting; this {name} job ignores it", file=sys.stderr)
                else:
                    cfg[key] = True
        res = ct.forget_job(args.job, provider_cfg=cfg or None)
        lines = [f"{args.job}: deleted {len(res.get('deleted') or [])} remote item(s), kept {len(res.get('kept') or [])}"]
        lines += [f"  deleted: {d}" for d in res.get("deleted") or []]
        lines += [f"  kept: {k}" for k in res.get("kept") or []]
        if res.get("note"):
            lines.append(f"  note: {res['note']}")
        _out(args, res, "\n".join(lines))
    elif what == "list":
        js = ct.list_jobs(_store(args))
        if not js:
            _out(args, {"jobs": []}, f"No cloud jobs yet. Plan one: {PROG} lora cloud plan RECIPE --provider PROVIDER")
            return
        lines = [f"{len(js)} cloud job(s), newest first:"]
        for j in js:
            lines.append(f"  {j.get('provider')}-{j.get('job_id')}  {j.get('state') or '?':<9} {j.get('created') or ''}"
                         + ("  fetched" if j.get("fetched") else "") + ("  forgotten" if j.get("forgotten") else "")
                         + f"  {j.get('record')}")
            if j.get("foreign"):
                lines.append(f"    FOREIGN (not acted on): {j.get('warning')}")
        _out(args, {"jobs": js}, "\n".join(lines))
    elif what == "adopt":
        res = ct.adopt_job(args.record, provider_cfg=_provider_cfg(args) or None)
        _out(args, res, f"Adopted {res.get('provider')} job {res.get('job_id')} ({res.get('record')}).\n  {res.get('note')}"
                        + (f"\n  it points at: {json.dumps(res.get('remote'), default=str)}" if res.get("remote") else ""))
    else:
        raise CliError(f"Unknown lora cloud command {what!r}", EXIT_USAGE)


def _cloud_login(args):
    """Ask for each credential the provider reads (hidden, like a password prompt; or one line each from stdin when it
    isn't a terminal) and save them to <periscope data>/credentials.json (mode 0600). Values are never printed."""
    import getpass
    from . import cloud_train as ct
    name = args.provider
    known = _provider_names()
    if name not in known:
        raise CliError(f"no cloud provider called {name!r}; known: {', '.join(known)}", EXIT_NOT_FOUND)
    keys = list(ct.key_env(name))
    path = ct.credentials_path()
    if not keys:
        _out(args, {"provider": name, "saved": [], "path": str(path)},
             f"{name} needs no key in Periscope: your SSH key (or agent) is the credential, and it never leaves "
             f"this machine. Check the box with: {PROG} lora cloud check {name} --host HOST --user USER --port PORT")
        return
    if args.remove:
        res = ct.save_credentials(name, {k: None for k in keys})
        _out(args, res, f"Removed {', '.join(res['removed']) or 'nothing (none were saved)'} for {name} from {path}")
        return
    values: dict = {}
    tty = sys.stdin is not None and sys.stdin.isatty()
    for k in keys:
        if str(os.environ.get(k) or "").strip():
            print(f"  note: {k} is set in the environment, which is used before the saved file", file=sys.stderr)
        prompt = f"{k} for {name} (hidden; Enter leaves it as it is): "
        if tty:
            v = getpass.getpass(prompt)
        else:
            print(prompt, file=sys.stderr, flush=True)
            v = sys.stdin.readline() if sys.stdin is not None else ""
        v = v.strip()
        if v:
            values[k] = v
    if not values:
        _out(args, {"provider": name, "saved": [], "path": str(path)}, f"Nothing entered: {name}'s credentials are "
                                                                      f"unchanged.")
        return
    try:
        res = ct.save_credentials(name, values)
    except ValueError as e:
        raise CliError(str(e), EXIT_USAGE) from None
    missing = [k for k in keys if k not in res["saved"] and not ct.credential_sources(name, [k]).get(k)]
    _out(args, res, f"Saved {', '.join(res['saved'])} for {name} to {res['path']} (only you can read it)"
         + (f"\n  still missing: {', '.join(missing)}" if missing else "")
         + f"\nCheck it works: {PROG} lora cloud check {name}")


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

    # Commands whose --packs names packs (A,B) take the packs' folder as --pack-root (or --packs DIR before the command).
    vcommon = argparse.ArgumentParser(add_help=False)
    vg = vcommon.add_argument_group("output and location")
    vg.add_argument("--pack-root", dest="packs", action="append", default=argparse.SUPPRESS, metavar="DIR",
                    help="the folder packs live in (or --packs DIR before the command, e.g. `variant` or `lora`); "
                         "default $KNOWLEDGE_PACKS or ~/KnowledgePacks")
    vg.add_argument("--json", action="store_true", default=argparse.SUPPRESS, help="print the result as JSON")
    vg.add_argument("-v", "--verbose", action="store_true", default=argparse.SUPPRESS,
                    help="log every dropped item and teacher call problem to stderr")
    vg.add_argument("-q", "--quiet", action="store_true", default=argparse.SUPPRESS, help="no progress lines")

    ap = _Parser(prog=PROG, description=DESCRIPTION, epilog=EPILOG, formatter_class=_Formatter)
    ap.add_argument("--packs", action="append", metavar="DIR", help=argparse.SUPPRESS)
    ap.add_argument("--json", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("-v", "--verbose", action="store_true", help=argparse.SUPPRESS)
    ap.add_argument("-q", "--quiet", action="store_true", help=argparse.SUPPRESS)
    sub = ap.add_subparsers(title="commands", metavar="<command>")

    def add(name, func, help_, description=None, parents=(), **kw):
        p = sub.add_parser(name, help=help_, description=_wrap(description or help_), parents=[common, *parents],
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
    p.add_argument("--allow-hosted", action="store_true",
                   help="allow test questions and facts from a pack built from personal copies of books to go to a "
                        "model or judge outside your machines (refused otherwise)")

    p = add("scorecards", cmd_scorecards, "list a pack's scorecards, newest first")
    p.add_argument("pack")
    p = add("compare", cmd_compare, "what changed between two scorecards (deltas, questions that flipped)",
            f"  {PROG} compare godot-4 sc-1a2b3c4d5e sc-6f7a8b9c0d\n  {PROG} compare godot-4 previous latest")
    p.add_argument("pack")
    p.add_argument("a", metavar="SC1", help="scorecard id, latest, previous, or a scorecard .json path")
    p.add_argument("b", metavar="SC2")

    # --- making it permanent
    p = add("compile", cmd_compile, "train the pack into a model (a strand), then score base vs compiled",
            f"Train the pack's confirmed behaviours and facts into a model (nearly any that writes text) as a\n"
            f"strand: a small LoRA delta on the parts the accepted answers pull on, base weights\n"
            f"frozen. Then score the base model and the compiled one against the pack, closed-book and with\n"
            f"retrieval, and say whether it is worth keeping. Nothing is merged yet: that is `promote`.\n\n"
            f"All but Qwen 3.5, Gemma 3 and Granite MoE run piece by piece from the file (any part of a split one),\n"
            f"where a step of a very big model takes minutes: `variant plan` says how long first, and --limit 24 keeps\n"
            f"the scoring short.\n\n"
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
    p = add("promote", cmd_promote, "write a compiled pack as a new GGUF (and Ollama model), or as an adapter",
            f"Make the compile permanent: its delta is merged into the weights and a new GGUF is written (and\n"
            f"registered with Ollama, unless --no-register). Your original model file is never changed. Refused if\n"
            f"the compile's scorecard said it isn't worth keeping, unless --force.\n\n"
            f"For a model that runs piece by piece from its file (all but Qwen 3.5, Gemma 3 and Granite MoE) an adapter\n"
            f"is written instead of a second copy of the model: a small file that `llama-server -m MODEL.gguf --lora\n"
            f"ADAPTER` loads next to the one you have (Ollama isn't used). --form picks the other of the two.\n\n"
            f"  {PROG} promote godot-4 --to ollama:qwen3.5-godot          # into the model it was last compiled into\n"
            f"  {PROG} promote godot-4 --model ~/models/qwen3.5-4b.gguf --to qwen3.5-godot --no-register")
    p.add_argument("pack")
    p.add_argument("--model", metavar="FILE.gguf",
                   help="the model the pack was compiled into (default: the one it was last compiled into)")
    p.add_argument("--to", required=True, metavar="NAME", help="the new model's name (ollama:NAME works too)")
    p.add_argument("--no-register", action="store_true", help="only write the GGUF; don't register it with Ollama")
    p.add_argument("--form", choices=("adapter", "full"), help="adapter: a small file for llama-server --lora; full: the "
                   "whole model with the change built in (default: full for a model held in memory, else adapter)")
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
    p = add("export", cmd_export, "write a pack to one .kpack file (to keep, share or move)",
            f"Write a pack to one .kpack file (a zip of its folder; compiled artefacts are left out, they are per-model\n"
            f"caches). A pack built from your personal copies of books (licence 'personal-copy', set by import-book)\n"
            f"is for your own use, so it is refused unless you pass --force: say so only to back it up or move it to\n"
            f"another machine of yours, never to share it.\n\n"
            f"  {PROG} export godot-4 --out ~/Backups")
    p.add_argument("pack")
    p.add_argument("--out", metavar="DIR", help="folder to write it to (default: here)")
    p.add_argument("--force", action="store_true",
                   help="export a pack built from personal copies of books anyway (a backup or a move to another "
                        "machine of yours; what you read from books you own isn't for sharing)")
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
    p = add("reader", cmd_reader, "show the reader that reads book pages, and who gets a pack's book pages, in order",
            f"Periscope's reader is the vision model that reads PDF pages and photos of pages. It is saved in the\n"
            f"app (the Workshop's Helpers panel, or the Strands screen); with none saved, books read pages with the\n"
            f"teacher. With a pack, also lists who a book's pages would be offered to, in order: the pack's reader,\n"
            f"Periscope's reader, the pack's teacher, Periscope's teacher.\n\n  {PROG} reader my-godot-books")
    p.add_argument("pack", nargs="?", help="also show who would read this pack's book pages, in order")

    # --- books you own, and the official Godot docs
    p = add("import-book", cmd_import_book, "read books you own (EPUB, PDF, photos of pages) into a pack, privately",
            f"Read books you own into a pack: DRM-free EPUBs, PDFs, or photos/scans of print pages (a folder of\n"
            f".jpg/.png, natural-sorted). Each book is kept as a source (one record per section, with its chapter and\n"
            f"page), every code block goes into samples.jsonl tagged with the Godot version its syntax shows (Godot 3\n"
            f"books are common, and Godot 3 is what your models get wrong), and a teacher proposes facts from each\n"
            f"section, each quoting the book, for you to confirm.\n\n"
            f"Private by default. Book pages only go to a model on this computer or your local network (localhost,\n"
            f"192.168.x.x, *.local, your tailnet...). A hosted endpoint is refused, naming the host that would get\n"
            f"the pages, unless you pass --allow-hosted. With no --reader-url or --teacher-*, the first local one of\n"
            f"the pack's own reader, Periscope's reader (if one was saved), the pack's own teacher and Periscope's\n"
            f"teacher setting reads the pages (the skipped ones are named, with why; `reader PACK` lists them), else\n"
            f"no model at all (the book is still stored; run import-book again with a teacher to propose facts\n"
            f"later). A reader picked so leaves the facts to the first local teacher (the pack's, then Periscope's),\n"
            f"and proposes them only when there is none.\n"
            f"Vision's local API server counts as local only for a route Vision reports as private. --no-teacher\n"
            f"proposes no facts and hands pages only to --reader-url, the pack's own reader or Periscope's reader\n"
            f"(photos of pages with none of them are refused).\n\n"
            f"Periscope never removes DRM: an encrypted EPUB, a locked PDF or a Kindle file is refused with a plain\n"
            f"message, and nothing is written. The pack is marked licence 'personal-copy', so `export` refuses it\n"
            f"unless forced: what you read from books you own stays yours.\n\n"
            f"  {PROG} import-book my-godot-books ~/Books/godot-4-recipes.epub\n"
            f"  {PROG} import-book my-godot-books ~/Scans/ch3/ --reader-url http://spark.local:8080/v1 "
            f"--reader-model qwen2.5-vl-32b\n"
            f"  {PROG} import-book my-godot-books book.pdf --teacher-url http://127.0.0.1:11434/v1 "
            f"--teacher-model qwen3:32b",
            parents=[teach, no_teacher])
    p.add_argument("pack")
    p.add_argument("paths", nargs="+", metavar="PATH", help="an EPUB, a PDF, a folder of page photos, or .jpg/.png files "
                                                           "(loose photos together are one book)")
    p.add_argument("--reader-url", metavar="URL", help="the vision model that reads PDF pages and photos (OpenAI-"
                                                       "compatible base URL); also proposes the facts unless --teacher-* "
                                                       "names another")
    p.add_argument("--reader-model", metavar="NAME", help="the reader's model name")
    p.add_argument("--reader-key-env", metavar="VAR", help="environment variable holding the reader's API key")
    p.add_argument("--allow-hosted", action="store_true",
                   help="allow book pages to go to a reader or teacher outside your machines (it is warned about)")
    p.add_argument("--max-sections", type=_section_count, help="propose facts for at most this many sections now (the "
                                                               "rest stay pending; default: all; 0: none now)")
    p.add_argument("--max-facts", type=_positive_int, default=20, help="most facts asked for per section (default 20)")
    p.add_argument("--no-vision", action="store_true", help="read PDFs from their text layer, not as page images")
    p.add_argument("--no-verify", action="store_true", help="skip the teacher's yes/no check of each quote")

    p = add("seed-godot-docs", cmd_seed_godot_docs, "make (or update) a pack from Godot's official documentation",
            f"Make the \"Godot 4.8 (official docs)\" pack from Godot's own documentation, with no teacher and no\n"
            f"model: the class reference (MIT) for each gameplay class (bodies, cameras, input, vectors, transforms,\n"
            f"animation, UI...), every Godot 3 -> 4 rename in the upgrade guides and the project upgrade tool (CC BY\n"
            f"3.0 / MIT), and test questions made from them by rule. Every fact is confirmed (it is the official\n"
            f"documentation) and quotes its source. Run it again any time: only new facts are added, and facts you\n"
            f"rejected or edited stay as you left them. Downloads are cached (~/.cache/periscope/godot-docs).\n\n"
            f"  {PROG} seed-godot-docs\n"
            f"  {PROG} seed-godot-docs --classes all            # every class (a shallow git clone)\n"
            f"  {PROG} seed-godot-docs --classes CharacterBody3D,Camera3D,Input")
    p.add_argument("--version", default="4.8-stable", help="the Godot release (default 4.8-stable)")
    p.add_argument("--classes", default="curated", metavar="all|curated|A,B",
                   help="curated (the gameplay set, default), all, or class names separated by commas")
    p.add_argument("--name", help="the pack's name (default \"Godot <version> (official docs)\")")
    p.add_argument("--refresh", action="store_true", help="download everything again instead of reading the cache")
    p.add_argument("--into-existing", action="store_true",
                   help="seed into a same-named pack this command didn't make (it may hold your own material)")
    p.add_argument("--cache-dir", metavar="DIR", help="where downloads are kept (default ~/.cache/periscope/godot-docs)")

    # --- Godot as the judge
    gd = argparse.ArgumentParser(add_help=False)
    g2 = gd.add_argument_group("Godot")
    # SUPPRESS: a subcommand's parser mustn't overwrite what was given before it (`godot --godot BIN check x.gd`).
    # Every parser built with this parent shares these Action objects, so no set_defaults() below may name godot or
    # timeout (it would rewrite their default to None everywhere); the commands read them with getattr(..., None).
    g2.add_argument("--godot", metavar="BIN", default=argparse.SUPPRESS,
                    help="the Godot 4.3+ program to use (default: $GODOT_BIN, Periscope's own copy, godot on PATH)")
    g2.add_argument("--timeout", type=_godot_timeout, metavar="SECONDS", default=argparse.SUPPRESS,
                    help=f"how long one Godot run may take, 1 to {GODOT_TIMEOUT_MAX:.0f} (default 60)")

    p = add("godot", cmd_godot, "Godot as the judge: info, install, check or lint a script, run behaviour tests, "
                                "benchmark a model",
            f"A real Godot 4 binary (4.3 or later), run headless, decides whether code works:\n\n"
            f"  {PROG} godot\n"
            f"      which Godot is used (exit 3 if none)\n"
            f"  {PROG} godot install\n"
            f"      download the official 4.8 build for this computer, once (~/.periscope/godot/4.8-stable/)\n"
            f"  {PROG} godot check player.gd\n"
            f"      does Godot 4 accept it? (exit 1 if not: Godot 3 code fails with Godot's own words, e.g.\n"
            f"      'The \"onready\" keyword was removed in Godot 4. Use the \"@onready\" annotation instead.')\n"
            f"  {PROG} godot tasks\n"
            f"      the behaviour tests: camera-relative WASD, 2D up is -Y, mouse-look pitch clamp, facing -Z,\n"
            f"      no jumping in mid-air, moving at the speed asked for\n"
            f"  {PROG} godot run move3d_camera_relative player.gd\n"
            f"      build the scene, press W/A/S/D or move the mouse, step physics frames, measure what happened\n"
            f"  {PROG} godot check player.gd --strict typed\n"
            f"      Godot itself insists on types (and, with --strict all, on most warnings)\n"
            f"  {PROG} godot lint player.gd\n"
            f"      fast static checks, no Godot: frame-rate dependent lerp, 2D up as +Y, Godot 3 connect()...\n"
            f"  {PROG} godot bench --target-url http://spark.local:8080/v1 --model qwen4-35b-a3b\n"
            f"      how good is a model at Godot, closed-book and with the rules or your packs (bench-compare,\n"
            f"      bench-list for saved reports)\n\n"
            f"Scripts run in a throwaway project with Godot's user folders pointed inside it, with a time and output\n"
            f"limit. One that calls things a gameplay script has no reason to (OS.execute, files, network, code built\n"
            f"at run time) isn't run unless you pass --allow-risky. That is a pattern check, not a sandbox.",
            parents=[gd])
    gsub = p.add_subparsers(dest="godot_cmd", metavar="<what>")
    gp = gsub.add_parser("info", help="which Godot is used (the default)", parents=[common, gd], formatter_class=_Formatter)
    gp.add_argument("--version", dest="godot_version", default=None, metavar="VERSION",
                    help="the release wanted (default 4.8-stable)")
    gp = gsub.add_parser("install", help="download the official Godot build for this computer",
                         parents=[common, gd], formatter_class=_Formatter)
    gp.add_argument("--version", dest="godot_version", default=None, metavar="VERSION",
                    help="the release to install (default 4.8-stable)")
    gp.add_argument("--force", action="store_true", help="download again even if a working copy is there")
    gp = gsub.add_parser("tasks", help="list the behaviour tests, by category", parents=[common, gd],
                         formatter_class=_Formatter)
    gp.add_argument("--category", metavar="C", help="only this category, e.g. \"game feel\" or \"physics setup\" (the "
                                                    "start of its name is enough)")
    gp = gsub.add_parser("check", help="does Godot accept this script? (exit 1 if not)", parents=[common, gd],
                         formatter_class=_Formatter)
    gp.add_argument("file", metavar="FILE.gd", help="the script (- for stdin)")
    gp.add_argument("--extends", metavar="CLASS", type=_extends_hint,
                    help="add `extends CLASS` when the script has none (auto: guess; or a quoted res:// path)")
    gp.add_argument("--fragment", action="store_true", help="it's a snippet: wrap top-level statements in a function")
    gp.add_argument("--lenient", action="store_true", help="list names it uses but doesn't define (its project's "
                                                          "classes, autoloads) instead of failing on them")
    gp.add_argument("--allow-risky", action="store_true", help="check it even if code that runs as it loads makes "
                                                              "risky calls")
    gp.add_argument("--strict", choices=("off", "typed", "all"),
                    help="typed: untyped declarations and unsafe access fail (var x := 5.0 is fine); all: also most "
                         "warnings (unused, shadowing, unreachable code...); off: a plain check that lists Godot's "
                         "warnings. Typed is stricter than correct: record it, don't reject working code on it")
    gp.add_argument("--warn", action="append", type=_warn_setting, metavar="NAME=0|1|2",
                    help="set one GDScript warning on top of the level: 0 ignore, 1 list, 2 fail (repeat; e.g. "
                         "unused_variable=2). Alone it checks at --strict off")
    gp.add_argument("--lint", action="store_true", help="also list godot_lint's findings (they don't change the exit "
                                                        "code; `godot lint` does)")
    gp = gsub.add_parser("lint", help="static Godot 4 mistakes, no Godot needed (exit 1 on error-level findings)",
                         description=_wrap(
                             f"Fast static checks for habits Godot accepts, or that only fail later, and that make games "
                             f"wrong: direction (2D up is -Y, 3D forward is -Z), delta (movement and lerp tied to the "
                             f"frame rate), Godot 3 names and connect(), node paths and lookups every frame. Each "
                             f"finding says why it matters and how to fix it. Exit 1 when any finding is an error "
                             f"(wrong in Godot 4, or moves the wrong way); warnings and notes don't fail.\n\n"
                             f"  {PROG} godot lint player.gd\n"
                             f"  {PROG} godot lint snippet.gd --base CharacterBody2D --why --json"),
                         parents=[common], formatter_class=_Formatter)
    gp.add_argument("file", metavar="FILE.gd", help="the script (- for stdin)")
    gp.add_argument("--base", metavar="CLASS", help="the class it extends when it has no extends line (a snippet): it "
                                                     "decides 2D or 3D and the CharacterBody rules")
    gp.add_argument("--rules", metavar="A,B", help="only these rules (default: all of them)")
    gp.add_argument("--why", action="store_true", help="also print why each rule that fired matters")
    gp = gsub.add_parser("bench", help="benchmark a model on the Godot suite, closed-book and with context",
                         description=_wrap(
                             f"How good is my model at Godot, and does context fix it? The model writes a script for "
                             f"every task in the Godot suite, --n times under each condition, and Godot runs each one:\n"
                             f"  closed            the task prompt alone\n"
                             f"  rules             Periscope's GODOT_RULES (or --rules-file) as a system message\n"
                             f"  retrieval         your packs' matching facts in front of it, the way Vision adds them\n"
                             f"  rules+retrieval   both\n"
                             f"A reply with no code or code that doesn't load counts as failed; a failed request, or a "
                             f"task whose own test doesn't work on this Godot, is an error and left out of the rates "
                             f"(counted). The report (format godot-bench/1, every script kept) is saved under "
                             f"<periscope data>/godot-bench/ unless --no-save. A llama-server target is asked with "
                             f"\"cache_prompt\": false, so a try never depends on what the server cached before. Sending "
                             f"facts from packs built from personal copies of books to a server outside your machines "
                             f"needs --allow-hosted.\n\n"
                             f"  {PROG} godot bench --target-url http://spark.local:8080/v1 --model qwen4-35b-a3b \\\n"
                             f"      --kind llama-server --conditions closed,rules,retrieval,rules+retrieval \\\n"
                             f"      --packs godot-4-8-official-docs,my-books --n 3\n"
                             f"  {PROG} godot bench --target-url http://spark.local:8888/v1 --model GLM-5.3-Flash "
                             f"--kind tensorfold --category \"game feel\" --thinking --max-tokens 8000"),
                         parents=[vcommon, gd], formatter_class=_Formatter)
    gp.add_argument("--target-url", required=True, metavar="URL", help="the model's OpenAI-compatible base URL (.../v1)")
    gp.add_argument("--model", default="", metavar="NAME", help="the model name the server expects")
    gp.add_argument("--kind", choices=("openai", "llama-server", "tensorfold"), default="openai",
                    help="what serves it (recorded; llama-server also gets cache_prompt false)")
    gp.add_argument("--api-key-env", metavar="VAR", help="environment variable holding the server's API key (the key "
                                                         "itself is never written down)")
    gp.add_argument("--tasks", metavar="A,B", help="only these tasks (see `godot tasks`; default: the whole suite)")
    gp.add_argument("--category", metavar="C", help="only the tasks of this category (see `godot tasks`)")
    gp.add_argument("--n", type=_positive_int, default=3, help="tries per task and condition (default 3)")
    gp.add_argument("--conditions", metavar="A,B", default="closed,rules,retrieval",
                    help="some of closed, rules, retrieval, rules+retrieval (default closed,rules,retrieval; the "
                         "retrieval ones need --packs)")
    gp.add_argument("--packs", dest="pack_names", action="append", metavar="A,B",
                    help="packs whose facts the retrieval conditions use (repeat or join with commas)")
    gp.add_argument("--rules-file", metavar="FILE", help="your own rules text for the rules conditions")
    gp.add_argument("--temperature", type=float, default=0.7, help="sampling temperature (default 0.7)")
    gp.add_argument("--seed", type=int, default=0, help="each try gets a seed derived from this one (default 0)")
    gp.add_argument("--no-seed", action="store_true", help="send no seed")
    gp.add_argument("--thinking", action="store_true", help="switch the model's thinking on (raise --max-tokens too)")
    gp.add_argument("--max-tokens", type=_positive_int, default=3000, help="cap on each reply (default 3000)")
    gp.add_argument("--parallel", type=_positive_int, default=2, help="tries in flight at once (default 2)")
    gp.add_argument("--request-timeout", type=_request_timeout, default=300, metavar="SECONDS",
                    help=f"seconds one model request may take, 1 to {REQUEST_TIMEOUT_MAX:.0f} (default 300)")
    gp.add_argument("--out", metavar="DIR", help="save the report here (default <periscope data>/godot-bench/)")
    gp.add_argument("--no-save", action="store_true", help="don't save the report")
    gp.add_argument("--allow-hosted", action="store_true",
                    help="allow facts from packs built from personal copies of books to go to a server outside your "
                         "machines")
    gp = gsub.add_parser("bench-compare", help="what changed between two benchmark reports",
                         description=_wrap(f"Per task and condition, the pass rate before and after, the checks that stopped "
                                      f"failing and the ones that started, the overall rates, and notes on settings "
                                      f"that differ (Godot version, n, rules, packs, temperature...).\n\n"
                                      f"  {PROG} godot bench-compare qwen4-35b-a3b-20261221T101500Z.json "
                                      f"qwen4-godot-20261222T090000Z.json"),
                         parents=[common], formatter_class=_Formatter)
    gp.add_argument("a", metavar="A.json", help="the earlier report (a path, or a file name in the reports folder)")
    gp.add_argument("b", metavar="B.json", help="the later report")
    gp = gsub.add_parser("bench-list", aliases=["bench-reports"], help="the saved benchmark reports, newest first",
                         parents=[common], formatter_class=_Formatter)
    gp.add_argument("--dir", metavar="DIR", help="where the reports are (default <periscope data>/godot-bench/)")
    gp = gsub.add_parser("run", help="run a behaviour test on a script (exit 1 if a check fails)",
                         parents=[common, gd], formatter_class=_Formatter)
    gp.add_argument("task", metavar="TASK", help="a task id (see `godot tasks`)")
    gp.add_argument("file", metavar="FILE.gd", help="the candidate script (- for stdin)")
    gp.add_argument("--allow-risky", action="store_true", help="run it even if it makes risky calls")
    p.set_defaults(godot_cmd=None, godot_version=None, force=False)

    p = add("verify-code", cmd_verify_code, "check every piece of GDScript in a pack with Godot",
            f"Check with Godot every GDScript block in a pack: fenced code in facts and behaviours, and the code\n"
            f"samples import-book kept (samples.jsonl). Snippets are checked leniently (a missing extends is guessed,\n"
            f"top-level statements are wrapped, names from the book's own project are listed rather than failed), but\n"
            f"Godot 3 code always fails. Each record gets the verdict (samples: status ok/error; facts and behaviours:\n"
            f"a \"godot\" field). Nothing is demoted: a confirmed behaviour Godot rejects is listed for you to look at.\n\n"
            f"  {PROG} verify-code my-godot-books",
            parents=[gd])
    p.add_argument("pack")
    p.add_argument("--all", action="store_true", help="list every rejected part (default: the first 20)")

    p = add("teach-godot", cmd_teach_godot, "teach a Godot task with Godot as the judge (passing scripts become "
                                            "behaviours)",
            f"Ask a model for N scripts for one of Godot's behaviour tests (see `godot tasks`), let Godot run each in a\n"
            f"real scene, and add every passing script to the pack as a confirmed behaviour, paired with a failing one\n"
            f"as the wrong answer (its failed checks, in words, as the feedback). Nothing is added when nothing\n"
            f"passes (unless --reference-fallback). The writer is your own model (--generator-url: then a passing\n"
            f"script is something it can already do, and a failing one is exactly what to teach it), or the teacher.\n\n"
            f"  {PROG} teach-godot godot-4 move3d_camera_relative --n 8 \\\n"
            f"      --generator-url http://spark.local:8080/v1 --generator-model qwen4-35b-a3b\n"
            f"  {PROG} teach-godot godot-4 move2d_topdown --teacher-model claude-opus-5-5",
            parents=[teach, gd])
    p.add_argument("pack")
    p.add_argument("task", metavar="TASK", help="a task id (see `godot tasks`)")
    p.add_argument("--n", type=_positive_int, default=4, help="candidate scripts to ask for (default 4)")
    p.add_argument("--generator-url", metavar="URL", help="your model's OpenAI-compatible base URL (default: the teacher)")
    p.add_argument("--generator-model", metavar="NAME", help="the model name that server expects")
    p.add_argument("--generator-key-env", metavar="VAR", help="environment variable holding that server's API key")
    p.add_argument("--temperature", type=float, default=0.7, help="sampling temperature (default 0.7)")
    p.add_argument("--seed", type=int, default=0, help="candidate i is asked with seed SEED+i (default 0)")
    p.add_argument("--reference-fallback", action="store_true",
                   help="when nothing passes, pair the task's reference script with the first failing one")

    # --- more Godot packs: the manual's best practices, the official demos, game feel, the suite's references
    p = add("seed-godot-manual", cmd_seed_godot_manual, "add the Godot manual's best practices to the official-docs pack",
            f"Read the Godot manual's best-practice pages by rule into \"Godot 4.8 (official docs)\" (the pack\n"
            f"seed-godot-docs makes; created if it isn't there): every note, tip and warning as a confirmed fact, rule\n"
            f"sentences from the best-practice and style pages, the style guide's naming table, every GDScript sample\n"
            f"(checked by Godot as a fragment when one is found; Godot 3 calls are flagged), the cleaned pages as sources\n"
            f"and a few probes. No teacher, no model. Run it again any time: facts you rejected or edited stay as you\n"
            f"left them, and its own facts whose text left the page are withdrawn (listed). Downloads are cached.\n\n"
            f"  {PROG} seed-godot-manual\n"
            f"  {PROG} seed-godot-manual --discover --refresh          # every best-practice page there is now\n"
            f"  {PROG} seed-godot-manual --pages tutorials/best_practices/scene_organization.rst --no-check",
            parents=[gd])
    p.add_argument("--version", default="4.8-stable", help="the Godot release (default 4.8-stable)")
    p.add_argument("--pages", metavar="A,B", help="manual pages to read, e.g. tutorials/best_practices/"
                                                  "scene_organization.rst (default: the 52 curated pages)")
    p.add_argument("--discover", action="store_true", help="also read every page under tutorials/best_practices/ now")
    p.add_argument("--refresh", action="store_true", help="download everything again instead of reading the cache")
    p.add_argument("--into-existing", action="store_true",
                   help="seed into a same-named pack the docs seeders didn't make (it may hold your own material)")
    p.add_argument("--name", help="the pack's name (default \"Godot <version> (official docs)\")")
    p.add_argument("--seed", type=int, default=1, help="the seed for picking control facts (default 1)")
    p.add_argument("--control-frac", type=_fraction, default=0.1, help="share of probed facts held out as controls "
                                                                       "(default 0.1)")
    p.add_argument("--max-rules", type=_positive_int, default=60, help="rule-sentence facts kept per page, strongest "
                                                                       "first (default 60; the rest are listed)")
    p.add_argument("--no-sources", action="store_true", help="don't store the cleaned pages as sources (then facts' "
                                                             "quotes can't be checked against the pack)")
    p.add_argument("--no-check", action="store_true", help="don't check the code samples with Godot")
    p.add_argument("--cache-dir", metavar="DIR", help="where downloads are kept (default ~/.cache/periscope/godot-docs)")

    p = add("propose-godot-manual", cmd_propose_godot_manual, "have the teacher propose what the manual's rules missed",
            f"Read each stored manual section with the teacher, which proposes facts, each backed by a quote checked\n"
            f"against the section (and, unless --no-verify, confirmed by the teacher). They come in proposed, for you\n"
            f"to confirm. Sections already read are remembered, so a rerun only asks about new ones.\n\n"
            f"  {PROG} propose-godot-manual godot-4-8-official-docs --teacher-model claude-opus-5-5",
            parents=[teach])
    p.add_argument("pack")
    p.add_argument("--pages", metavar="A,B", help="only these manual pages (default: every page stored)")
    p.add_argument("--max-facts-per-section", type=_positive_int, default=8, help="most facts asked for per section "
                                                                                  "(default 8)")
    p.add_argument("--redo", action="store_true", help="ask again about sections already read")
    p.add_argument("--no-verify", action="store_true", help="skip the teacher's yes/no check of each quote")
    p.add_argument("--version", default=None, help="the Godot release the pages are from (default 4.8-stable)")

    p = add("import-godot-demos", cmd_import_godot_demos, "Godot's official demo projects as samples and behaviours, "
                                                          "checked by Godot",
            f"Import the code of Godot's official demo projects (github.com/godotengine/godot-demo-projects, MIT; code\n"
            f"only, never images, sounds, fonts or models) into \"Godot 4.8 (official demos)\": every script and shader\n"
            f"as a sample, a fact per demo (its README's first sentence) and per script that opens with a comment,\n"
            f"scene outlines and READMEs as sources, and a behaviour per script Godot accepts in its own project.\n"
            f"A shallow, sparse git clone is cached under <periscope data>/godot-demos/.\n"
            f"There is no 4.8 ref upstream yet, so the newest version branch or tag at or below 4.8 is used (recorded).\n"
            f"A ref or demo for another major version (Godot 3) is refused, so Godot 3 code never passes as Godot 4.\n\n"
            f"  {PROG} import-godot-demos\n"
            f"  {PROG} import-godot-demos --demos all --jobs 4\n"
            f"  {PROG} import-godot-demos my-godot-pack --demos 2d/platformer,3d/platformer --no-verify")
    p.add_argument("--godot", metavar="BIN", help="the Godot 4.3+ program to check with (default: $GODOT_BIN, "
                                                  "Periscope's own copy, godot on PATH)")
    p.add_argument("pack", nargs="?", metavar="PACK", help="the pack to import into: an existing pack (slug, id or "
                                                           "name), or the name of a new one (default \"Godot <version> "
                                                           "(official demos)\")")
    p.add_argument("--pack", dest="pack_opt", metavar="NAME", help="the same as PACK")
    p.add_argument("--name", help="the same as PACK")
    p.add_argument("--version", default="4.8-stable", help="the Godot release (default 4.8-stable)")
    p.add_argument("--ref", metavar="REF", help="a branch or tag of the demo repository (default: the newest one at or "
                                                "below --version; master: the development branch)")
    p.add_argument("--demos", metavar="curated|all|A,B", default="curated",
                   help="curated (the gameplay set, default), all (every demo but C#), or demo paths or folder names")
    p.add_argument("--dest", metavar="DIR", help="where the clone is kept (default <periscope data>/godot-demos/<ref>)")
    p.add_argument("--no-verify", action="store_true", help="don't check the scripts with Godot (no behaviours are "
                                                            "made then)")
    p.add_argument("--reverify", action="store_true", help="check scripts again even if the same Godot checked them")
    p.add_argument("--refresh", action="store_true", help="fetch the repository again even if the cache is current")
    p.add_argument("--jobs", type=_positive_int, help="demos checked at once (default up to 4)")
    p.add_argument("--max-behaviour-lines", type=_positive_int, default=250,
                   help="scripts longer than this make no behaviour (default 250)")

    p = add("seed-game-feel", cmd_seed_game_feel, "make (or update) the \"Game feel & 3Cs\" pack",
            f"Write Periscope's game-feel notes (coyote time, jump buffering, camera smoothing, screen shake, hit-stop,\n"
            f"readability, accessibility...: general craft in Periscope's own words, each with the number that matters,\n"
            f"why, and a Godot 4 way to do it) into a pack, with probes. The notes come in proposed (you review them)\n"
            f"unless --confirm; a note whose Godot suite task's references all behave as the suite says, run by Godot,\n"
            f"is confirmed by Godot, and those references go into the pack as behaviours (--no-references skips that).\n"
            f"No teacher, no model, no download.\n\n"
            f"  {PROG} seed-game-feel\n"
            f"  {PROG} seed-game-feel --confirm --no-references",
            parents=[gd])
    p.add_argument("--name", help="the pack's name (default \"Game feel & 3Cs\")")
    p.add_argument("--confirm", action="store_true", help="confirm every note (you have read them); Godot never "
                                                          "withdraws these")
    p.add_argument("--no-references", action="store_true", help="don't run the Godot suite's reference answers")
    p.add_argument("--seed", type=int, default=1, help="the seed for picking control facts (default 1)")
    p.add_argument("--control-frac", type=_fraction, default=0.1, help="share of facts held out as controls "
                                                                       "(default 0.1)")

    p = sub.add_parser("game-feel", help="the game-feel catalog: a review checklist, a Godot check of the notes, the "
                                         "reference text",
                       description=_wrap(f"  {PROG} game-feel checklist --topic camera     a yes/no review checklist\n"
                                    f"  {PROG} game-feel verify                      every snippet, inline call and "
                                    f"Godot name in the notes, through a real Godot 4 (exit 1 if any fails)\n"
                                    f"  {PROG} game-feel reference reference.md      the whole catalog as Markdown "
                                    f"(the Vision game-feel skill's reference.md)"),
                       formatter_class=_Formatter, parents=[common])
    p.set_defaults(func=cmd_game_feel, feel_cmd=None)
    fsub = p.add_subparsers(dest="feel_cmd", metavar="<what>", required=True)
    q = fsub.add_parser("checklist", help="a plain-text review checklist", parents=[common], formatter_class=_Formatter)
    q.add_argument("--topic", help="only one topic (its id or title, e.g. camera)")
    fsub.add_parser("verify", help="check the catalog's code and Godot names with a real Godot 4", parents=[common, gd],
                    formatter_class=_Formatter)
    q = fsub.add_parser("reference", help="write the catalog as Markdown", parents=[common], formatter_class=_Formatter)
    q.add_argument("path", metavar="FILE.md")

    p = add("seed-godot-references", cmd_seed_godot_references, "add the Godot suite's reference answers to a pack, "
                                                                "confirmed by Godot",
            f"Every Godot suite task comes with a script that passes all its checks (good.gd, and often other correct\n"
            f"ways to write it) and the mistake models usually make (bad.gd). Godot runs them all first; then each\n"
            f"correct script becomes a behaviour paired with the bad one as the wrong answer and what Godot found wrong\n"
            f"with it as the feedback. A pair is confirmed only when Godot judged both scripts (the good one passed and\n"
            f"the bad one failed); otherwise it is proposed, with the reason. Safe to run again.\n\n"
            f"  {PROG} seed-godot-references godot-4\n"
            f"  {PROG} seed-godot-references godot-4 --tasks coyote_time_2d,jump_buffer_2d --timeout 120",
            parents=[gd])
    p.add_argument("pack")
    p.add_argument("--tasks", metavar="A,B", help="only these tasks (default: every task in the suite)")
    p.add_argument("--no-verify", action="store_true", help="don't run Godot: everything new or changed is proposed")
    p.add_argument("--full", action="store_true", help="with --json, include every task's runs")

    p = add("lint-pack", cmd_lint_pack, "lint every behaviour's and sample's GDScript in a pack and record it",
            f"Run godot lint over every piece of GDScript in a pack (samples.jsonl, and every behaviour's accepted and\n"
            f"rejected answers) and record the findings in a \"lint\" field. Nothing is dropped, demoted or changed\n"
            f"otherwise: accepted answers with lint errors are listed for you to look at.\n\n"
            f"  {PROG} lint-pack godot-4\n"
            f"  {PROG} lint-pack godot-4 --dry-run --json")
    p.add_argument("pack")
    p.add_argument("--dry-run", action="store_true", help="report only; record nothing")

    # --- variants: your own version of a model file, rebuilt from packs (vcommon is defined at the top)

    def vflags(q, packs_positional: bool = False, target: bool = True, data: bool = True):
        if packs_positional:
            q.add_argument("pack_args", nargs="*", metavar="PACK", help="pack names (or use --packs)")
        q.add_argument("--packs", dest="pack_names", action="append", metavar="A,B",
                       help="the packs, comma-separated (repeat for more)")
        if target:
            q.add_argument("--target-url", metavar="URL", help="where a retrieval-only model is served (default "
                                                               "llama-server's http://127.0.0.1:8080/v1)")
            q.add_argument("--target-model", metavar="NAME", help="the name that server serves it under")
        if data:
            q.add_argument("--data", metavar="DIR", help="Periscope's data folder (default $PERISCOPE_DATA or "
                                                         "~/.periscope)")
        q.add_argument("--no-register", action="store_true", help="write the GGUF only; don't register it with "
                                                                 "Ollama (default: register if Ollama is installed)")
        lora_flags(q)

    def lora_flags(q):
        q.add_argument("--method", choices=("compile", "local-lora", "retrieval", "external-lora"),
                       help="compile (a model held in memory: Qwen 3.5, Gemma 3, Granite MoE; trained here into a new "
                            "model file), local-lora (every other model: an adapter trained here), retrieval, or external-lora (Qwen4, "
                            "GLM-5.3-Flash: a LoRA trained on another machine; the plan writes its recipe and the train, "
                            "serve and `lora eval` steps). Default: what trains the packs in here, else retrieval")
        q.add_argument("--questions", type=_count_or_all, metavar="N",
                       help="local-lora: ask at most N held-out questions to decide KEEP (default 24; 0: all)")
        q.add_argument("--godot-tasks", dest="godot_tasks", type=_count_or_all, metavar="N",
                       help="local-lora: and N Godot tasks when a pack is about Godot and Godot 4 is installed (default 4)")
        q.add_argument("--full-copy", dest="full_copy", action="store_true", default=None,
                       help="local-lora: also write the whole model as a new file with the adapter built in, for programs "
                            "that can't load an adapter")
        q.add_argument("--base-hf", metavar="ID|DIR", help="external-lora: the Hugging Face id or folder of the 16-bit "
                                                           "checkpoint the LoRA is trained on (GLM default "
                                                           "zai-org/GLM-5.3-Flash)")
        q.add_argument("--lora-route", choices=("auto", "gguf", "lora16", "merge", "cloud"),
                       help="external-lora: how the LoRA is trained and served (see `lora recipe --help`): auto, "
                            "gguf, lora16 or merge for Qwen4; cloud for GLM")

    def train(q):
        q.add_argument("--steps", type=_positive_int, help="training steps (default: 2 per example, 60 to 600)")
        q.add_argument("--rank", type=_positive_int, help="LoRA rank (default 8)")
        q.add_argument("--alpha", type=float, help="LoRA alpha (default 16)")
        q.add_argument("--lr", type=float, help="learning rate (default 3e-4)")
        q.add_argument("--force", action="store_true", help="promote even if the scorecard didn't say it helped (or "
                                                            "a pack has no tests)")
        q.add_argument("--recompile", action="store_true", help="train afresh even if the last strand would fit")

    p = sub.add_parser("variant", help="your own version of a model file + packs: inspect, plan, build, rebuild...",
                       description=_wrap(
                           f"A variant is a model file on your disk plus your knowledge packs, kept as a recipe\n"
                           f"(model-variant/1) you can rebuild when a newer base model comes out.\n\n"
                           f"compile (Qwen 3.5, Gemma 3, Granite MoE, when they fit in memory): the packs are trained in\n"
                           f"together, scored against the base, and merged into a new GGUF only if the scorecard says it\n"
                           f"helped.\n"
                           f"local-lora (every other model Periscope opens, of nearly any architecture): the same, but the\n"
                           f"model runs piece by piece from its file (one or split, larger than memory or not) and the\n"
                           f"result is an adapter for llama-server, not a second copy of the model. Base and trained are\n"
                           f"tested on held-out questions and a few Godot tasks: KEEP or DON'T KEEP. It takes from minutes\n"
                           f"to days, so `inspect` and `plan` say how long and what is recommended on this computer.\n"
                           f"retrieval (any model): the packs' facts are put in front of it in every chat, and Periscope\n"
                           f"scores closed-book against retrieval so you see what that buys.\n"
                           f"external-lora (Qwen4, GLM-5.3-Flash): a private LoRA trained on another machine instead:\n"
                           f"`lora recipe` (Qwen4 on your Spark, GLM on rented GPUs), `lora cloud` and `lora eval`; see\n"
                           f"`lora --help` and docs/private-lora.md.\n\n"
                           f"  {PROG} variant inspect ~/models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf\n"
                           f"  {PROG} variant plan ~/models/qwen3.5-4b-q8_0.gguf --packs godot-4-8-official-docs,my-books\n"
                           f"  {PROG} variant explain ~/models/qwen3.5-4b-q8_0.gguf --packs godot-4-8-official-docs\n"
                           f"  {PROG} variant build qwen3.5-godot --model ~/models/qwen3.5-4b-q8_0.gguf --packs "
                           f"godot-4-8-official-docs\n"
                           f"  {PROG} variant rebuild qwen3-5-godot --model ~/models/qwen3.6-4b-q8_0.gguf"),
                       formatter_class=_Formatter, parents=[vcommon])
    p.set_defaults(func=cmd_variant, variant_cmd=None)
    vsub = p.add_subparsers(dest="variant_cmd", metavar="<what>", required=True)
    q = vsub.add_parser("inspect", help="what a model file is, how Periscope can train it here, and what that takes",
                        parents=[vcommon], formatter_class=_Formatter)
    q.add_argument("model", metavar="MODEL.gguf")
    q = vsub.add_parser("plan", help="the steps to make a variant, with each command (changes nothing)",
                        parents=[vcommon, teach], formatter_class=_Formatter)
    q.add_argument("model", metavar="MODEL.gguf")
    vflags(q, packs_positional=True)
    q.add_argument("--name", help="the variant's name (default <model>-<pack>)")
    q.add_argument("--no-check", action="store_true", help="don't contact any server (teacher, model server)")
    q = vsub.add_parser("explain", help="the plan as friendly step-by-step instructions, written by the teacher",
                        parents=[vcommon, teach, no_teacher], formatter_class=_Formatter,
                        description="The plan as numbered instructions, written by the teacher from the plan (every "
                                    "command in the plan is checked to be there verbatim). A plan built from personal "
                                    "copies of books names them, so it isn't sent to a teacher outside your machines "
                                    "(a route of Vision's local API server counts as yours only when Vision reports "
                                    "it as private) unless you pass --allow-hosted; the plan's own summary is shown "
                                    "instead.")
    q.add_argument("model", metavar="MODEL.gguf")
    vflags(q, packs_positional=True)
    q.add_argument("--name", help="the variant's name (default <model>-<pack>)")
    q.add_argument("--allow-hosted", action="store_true", help="send a private plan to a teacher outside your machines")
    q.add_argument("--no-check", action="store_true", help="don't contact the teacher or model server while planning")
    q.add_argument("--full", action="store_true", help="with --json, include the plan")
    q = vsub.add_parser("build", help="make the variant: train, score and keep it if it helped, or record a retrieval variant",
                        parents=[vcommon], formatter_class=_Formatter)
    q.add_argument("name", metavar="NAME", help="the variant's name (Ollama's name for it when registered)")
    q.add_argument("--model", required=True, metavar="MODEL.gguf", help="the base model file (never changed)")
    vflags(q)
    train(q)
    q.add_argument("--replace", action="store_true", help="take over the folder of a variant of another name")
    q = vsub.add_parser("rebuild", help="make a variant again on a newer base model file",
                        parents=[vcommon], formatter_class=_Formatter)
    q.add_argument("slug", metavar="SLUG", help="the variant (see `variant list`)")
    q.add_argument("--model", required=True, metavar="NEW.gguf", help="the new base model file")
    q.add_argument("--target-url", metavar="URL", help="where a retrieval-only model is served")
    q.add_argument("--target-model", metavar="NAME", help="the name that server serves the new model under")
    q.add_argument("--data", metavar="DIR", help="Periscope's data folder (default $PERISCOPE_DATA or ~/.periscope)")
    q.add_argument("--no-register", action="store_true", help="write the GGUF only; don't register it with Ollama")
    lora_flags(q)
    train(q)
    vsub.add_parser("list", help="every variant, newest first", parents=[vcommon], formatter_class=_Formatter)
    q = vsub.add_parser("show", help="one variant's recipe", parents=[vcommon], formatter_class=_Formatter)
    q.add_argument("slug", metavar="SLUG")
    q = vsub.add_parser("record-eval", help="record a `lora eval` verdict (keep the adapter or not) in an external-lora "
                                            "variant", parents=[vcommon], formatter_class=_Formatter,
                        description="Record what `lora eval` decided about the variant's adapter (KEEP or DON'T KEEP, "
                                    "with the reasons) in its outputs, so `variant show`, `variant list` and the "
                                    "Workshop show it. The report must be about this variant's LoRA recipe: one made "
                                    "with another --recipe-dir is refused; one made without --recipe-dir and saved "
                                    "elsewhere is recorded as not verified. Nothing is loaded, served or switched.")
    q.add_argument("slug", metavar="SLUG", help="the variant (see `variant list`)")
    q.add_argument("report", metavar="REPORT.json|latest",
                   help="the report `lora eval` saved, or latest: the newest eval-<time>.json in the variant's LoRA "
                        "recipe folder (where `lora eval --recipe-dir` saves it)")

    # --- the private LoRA path: training data, recipes, adapters, the verdict, rented GPUs
    p = add("export-training", cmd_export_training, "write packs as a private training set for an outside LoRA trainer",
            f"Write the packs' confirmed behaviours and facts as a chat training set (train.jsonl; with --prefs also\n"
            f"prefs.jsonl, preference pairs for DPO) for Unsloth, TRL, axolotl or LLaMA-Factory, plus heldout.json\n"
            f"(every test question, the control facts, and the examples left out because they repeat a test, so a later\n"
            f"score stays fair), dropped.jsonl (everything left out, with the reason) and manifest.json. The same\n"
            f"examples Periscope's own compile trains on. Written to the folder only; nothing is uploaded. A pack built\n"
            f"from personal copies of books is marked private in the manifest: for your own training only.\n\n"
            f"  {PROG} export-training godot-4,game-feel --out ~/lora/godot-data --prefs \\\n"
            f"      --replay ~/general-chats.jsonl --system \"You are a Godot 4 expert.\"")
    p.add_argument("pack_list", metavar="PACK[,PACK...]", nargs="+", help="the packs (slug, id or name)")
    p.add_argument("--out", required=True, metavar="DIR", help="the folder to write (created if missing)")
    p.add_argument("--prefs", action="store_true", help="also write prefs.jsonl from behaviours with a rejected answer")
    p.add_argument("--replay", metavar="FILE.jsonl", help="general chats ({\"messages\"} or ShareGPT) mixed in so the "
                                                         "model forgets less of everything else")
    p.add_argument("--replay-ratio", type=_fraction, default=0.2, help="share of train.jsonl that is replay (default "
                                                                      "0.2, with --replay)")
    p.add_argument("--no-facts", action="store_true", help="leave facts out (behaviours only)")
    p.add_argument("--system", metavar="TEXT", help="a system prompt for every row that has none of its own")
    p.add_argument("--seed", type=int, default=0, help="the order within each priority group and the replay sample")
    p.add_argument("--no-holdout", action="store_true", help="keep examples that repeat a test question (scores on "
                                                             "those tests are then not fair; the manifest says so)")
    p.add_argument("--max-examples", type=_count_or_all, help="the most rows taken from the packs (what is cut is "
                                                              "listed)")
    p.add_argument("--format", choices=("messages", "sharegpt", "alpaca"), default="messages",
                   help="row layout (default messages: TRL, Unsloth and axolotl chat datasets)")
    p.add_argument("--tokenizer", metavar="PATH", help="a tokenizer.json, Hugging Face tokenizer folder or GGUF, to "
                                                       "count tokens as well as characters")

    p = sub.add_parser("lora", help="a private LoRA for Qwen4 or GLM trained on another machine: recipe, fuse, merge, "
                                    "exl3-command, eval, list, cloud",
                       description=_wrap(
                           f"The private LoRA path for another machine: Qwen4 35B-A3B trained on your DGX Spark, "
                           f"GLM-5.3-Flash trained\non rented GPUs and then merged and served on one Spark. Periscope trains "
                           f"both on this computer as well\n(`variant build`, method local-lora), and every other model only there; this path is for when that "
                           f"takes too long here, or for a 16-bit LoRA.\n\n"
                           f"  {PROG} lora recipe --model qwen4 --packs godot-4,game-feel \\\n"
                           f"      --base-gguf ~/models/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf --base-hf "
                           f"~/models/Qwen4-35B-A3B\n"
                           f"      a folder to copy to the machine that trains: data, train_lora.py, convert_and_serve.sh,"
                           f" README\n"
                           f"  {PROG} lora fuse adapter.gguf --base SERVED.gguf --out adapter-fused.gguf\n"
                           f"      Qwen4: fuse the qkv + z part adapters into the GGUF's fused attn_qkv_gate, so "
                           f"llama.cpp loads it\n"
                           f"  {PROG} lora merge --base-hf ~/models/GLM-5.3-Flash --adapter adapter --out merged\n"
                           f"      the adapter merged into the 16-bit weights, shard by shard, in little memory\n"
                           f"  {PROG} lora exl3-command --merged merged --out merged-exl3\n"
                           f"      GLM: the exllamav3 convert command for your Spark repo, every flag explained\n"
                           f"  {PROG} lora eval --url http://spark.local:8080/v1 --model qwen4-35b-a3b --toggle-lora "
                           f"--packs godot-4 --godot\n"
                           f"      base against base+adapter on the packs' held-out tests (and Godot): KEEP or DON'T "
                           f"KEEP\n"
                           f"  {PROG} lora list\n"
                           f"  {PROG} lora cloud ...      train a recipe on rented GPUs or a hosted service (lora cloud "
                           f"--help)\n\n"
                           f"Everything here is tested on tiny models and stand-in servers only: nothing has run on "
                           f"Qwen4, GLM, a Spark,\nexllamav3 or a real cloud service yet. See docs/private-lora.md and "
                           f"docs/cloud-training.md."),
                       formatter_class=_Formatter, parents=[vcommon])
    p.set_defaults(func=cmd_lora, lora_cmd=None)
    lsub = p.add_subparsers(dest="lora_cmd", metavar="<what>", required=True)

    from . import lora_recipe as _lora_recipe_module          # the route sizes, so the help says what the module does
    _qsize, _qrented = _lora_recipe_module.QWEN4_SIZE, _lora_recipe_module.QWEN4_RENTED
    q = lsub.add_parser("recipe", help="write a recipe folder to train an adapter on your packs",
                        description=_wrap(
                            f"Write a private LoRA recipe folder: data/ (export-training's files), train_lora.py "
                            f"(standalone), convert_and_serve.sh (DRY_RUN=1 prints every command), recipe.env (your "
                            f"paths), requirements-spark.txt, README.md (every step with your values and where it was "
                            f"checked) and recipe.json (lora-recipe/1). Default folder: <root of the first pack>/_lora/"
                            f"<slug>/. Nothing is uploaded; a recipe from personal copies of books says it is for your "
                            f"own training only.\n\n"
                            f"--model auto reads the GGUF's architecture: qwen4exp is Qwen4, glm5-next is GLM-5.3-Flash. "
                            f"Routes (--route auto picks them this way): Qwen4 with the GGUF you serve (--base-gguf) "
                            f"trains by gguf, Unsloth on that GGUF, which fits one DGX Spark; its fallback is lora16, a "
                            f"16-bit LoRA with transformers + PEFT on the Hugging Face checkpoint, which needs "
                            f"~{_qsize['lora16_gb']} GB (more than one Spark), so it is for {_qrented}, or for a "
                            f"trainer that keeps the PLE table off the GPU (~{_qsize['lora16_ple_off_gb']} GB). "
                            f"Without a GGUF, Qwen4 gets lora16. merge (the adapter merged into the weights and requantized) only when "
                            f"asked. GLM is always cloud: a 16-bit LoRA on rented GPUs, merged and served on one Spark."
                            f"\n\n"
                            f"  {PROG} lora recipe --model qwen4 --packs godot-4,game-feel --base-gguf "
                            f"~/models/Qwen4-35B-A3B-UD-Q5_K_M-00001-of-00002.gguf --base-hf ~/models/Qwen4-35B-A3B\n"
                            f"  {PROG} lora recipe --model glm --packs godot-4,game-feel"),
                        parents=[vcommon], formatter_class=_Formatter)
    q.add_argument("--packs", dest="pack_names", action="append", metavar="A,B", help="the packs to train on")
    q.add_argument("--model", choices=("auto", "qwen4", "glm"), default="auto",
                   help="which model (default auto: from --base-gguf's header or --base-hf's config)")
    q.add_argument("--out", metavar="DIR", help="the recipe folder (new, empty, or a recipe already; default "
                                                "<root>/_lora/<slug>/)")
    q.add_argument("--base-gguf", metavar="FILE.gguf", help="the GGUF you serve (any part of a split one); a path that "
                                                            "is only on the Spark is recorded as given")
    q.add_argument("--base-hf", metavar="ID|DIR", help="the 16-bit Hugging Face checkpoint (Hub id or folder; GLM "
                                                       "default zai-org/GLM-5.3-Flash)")
    q.add_argument("--route", choices=("auto", "lora16", "gguf", "merge", "cloud"), default="auto",
                   help="how it is trained and served (default auto: Qwen4 gguf when --base-gguf is given, else "
                        "lora16; GLM cloud)")
    q.add_argument("--rank", type=_positive_int, help="LoRA rank r (default 16)")
    q.add_argument("--alpha", type=float, help="LoRA alpha (default 16)")
    q.add_argument("--lr", type=float, help="learning rate (default 2e-4)")
    q.add_argument("--epochs", type=float, help="epochs (default 2)")
    q.add_argument("--max-seq", type=_positive_int, help="longest training row in tokens (default 1024)")
    q.add_argument("--targets", metavar="WHICH", help="which projections to train: attention (default), "
                                                      "attention+shared or regex:PATTERN (train_lora.py's --targets)")
    q.add_argument("--prefs", choices=("auto", "on", "off"), help="write preference pairs for a DPO stage (default "
                                                                  "auto: when the packs hold corrected answers)")
    q.add_argument("--replay", metavar="FILE.jsonl", help="general chats mixed in so the model forgets less")
    q.add_argument("--system", metavar="TEXT", help="a system prompt for rows that have none")
    q.add_argument("--no-facts", action="store_true", help="leave facts out of the training data")
    q.add_argument("--slug", help="the recipe's folder name")
    q.add_argument("--llama-cpp-dir", metavar="DIR", help="your llama.cpp checkout (for convert_and_serve.sh)")
    q.add_argument("--glm-repo", metavar="DIR", help="your glm-5.3-flash-1210-dgx-spark checkout")
    q.add_argument("--exllamav3-dir", metavar="DIR", help="your exllamav3 checkout")
    q.add_argument("--served-model", metavar="NAME", help="the name your server serves the model under")
    q.add_argument("--server-url", metavar="URL", help="where it is served (for the eval commands in the README)")
    q.add_argument("--set", action="append", metavar="KEY=VALUE", help="any other recipe setting (repeat; values that "
                                                                       "read as JSON numbers or true/false are taken so)")

    q = lsub.add_parser("list", help="every recipe, newest first", parents=[vcommon], formatter_class=_Formatter)

    from . import lora_fuse as _lora_fuse_module
    q = lsub.add_parser("fuse", help="Qwen4: fuse split part adapters into the base GGUF's fused tensors for llama.cpp",
                        description=_wrap(
                            f"llama.cpp's converter writes a LoRA on Qwen4's in_proj_qkv and in_proj_z as two adapters "
                            f"(attn_qkv, attn_gate), but the GGUF you serve stores them as ONE fused tensor "
                            f"(attn_qkv_gate), so llama-server refuses the adapter. This writes an exact fused adapter "
                            f"(each part's scale folded in), copies everything else byte for byte, and verifies the "
                            f"result against the parts and against the base's tensor names and shapes. Exit 1 if it "
                            f"refuses or the result fails verification (also for a --dry-run the real run would "
                            f"refuse).\n\n"
                            f"  {PROG} lora fuse adapter.gguf --base SERVED.gguf --out adapter-fused.gguf\n"
                            f"  {PROG} lora fuse adapter.gguf --base SERVED.gguf --inspect\n"
                            f"  {PROG} lora fuse adapter.gguf --base SERVED.gguf --verify adapter-fused.gguf"),
                        parents=[vcommon], formatter_class=_Formatter)
    _lora_fuse_module.add_arguments(q)

    q = lsub.add_parser("merge", help="merge a PEFT adapter into a Hugging Face checkpoint, shard by shard",
                        description=_wrap(
                            f"Merge the adapter (adapter_config.json + adapter_model.safetensors) into the 16-bit "
                            f"checkpoint and write a full checkpoint: one shard at a time, a block of rows at a time, so "
                            f"it fits in a Spark's memory even for GLM-5.3-Flash (block-FP8 input is fine). Tensors the "
                            f"adapter doesn't touch are copied byte for byte; an interrupted merge picks up where it "
                            f"stopped. The report goes to OUT/periscope-merge.json. Exit 1 if it refuses (or a "
                            f"--dry-run's plan has errors).\n\n"
                            f"  {PROG} lora merge --base-hf ~/models/GLM-5.3-Flash --adapter results/adapter --out "
                            f"~/models/GLM-5.3-Flash-mine --dtype bf16\n"
                            f"  {PROG} lora merge --base-hf ~/models/Qwen4-35B-A3B --adapter adapter --out merged "
                            f"--dry-run"),
                        parents=[vcommon], formatter_class=_Formatter)
    q.add_argument("--base-hf", required=True, metavar="DIR", help="the base checkpoint folder (safetensors)")
    q.add_argument("--adapter", required=True, metavar="DIR", help="the PEFT adapter folder")
    q.add_argument("--out", required=True, metavar="DIR", help="where the merged checkpoint goes")
    q.add_argument("--dtype", choices=("bf16", "fp16", "fp32", "base"), default="bf16",
                   help="how merged tensors are written (default bf16; base: each tensor's own type)")
    q.add_argument("--dry-run", action="store_true", help="print the plan (sizes, matches, disk, memory); write nothing")
    q.add_argument("--allow-unmatched", action="store_true", help="merge even if some adapter tensors match no base "
                                                                  "tensor (they are listed)")
    q.add_argument("--key-map", action="append", metavar="REGEX=REPLACEMENT",
                   help="rewrite adapter module names to checkpoint names, tried first (repeat)")

    q = lsub.add_parser("exl3-command", help="GLM: the exllamav3 command that turns the merged model into EXL3",
                        description=_wrap(
                            f"Print the exllamav3 convert.py command that quantizes the merged bf16 model to EXL3 for "
                            f"your glm-5.3-flash-1210-dgx-spark checkout, each flag explained (checked against "
                            f"exllamav3's docs and argparse, not run: it needs a CUDA GPU), and what to check on the "
                            f"Spark. Nothing is run.\n\n"
                            f"  {PROG} lora exl3-command --merged ~/models/GLM-5.3-Flash-mine --out "
                            f"~/models/GLM-5.3-Flash-mine-exl3 --bits 2.5 --head-bits 6"),
                        parents=[vcommon], formatter_class=_Formatter)
    q.add_argument("--merged", required=True, metavar="DIR", help="the merged bf16 checkpoint")
    q.add_argument("--out", required=True, metavar="DIR", help="where the EXL3 model goes")
    q.add_argument("--bits", type=float, default=2.5, help="average bits per weight (default 2.5, like the stock "
                                                           "checkpoint)")
    q.add_argument("--head-bits", type=float, default=6, help="lm_head bits (default 6)")
    q.add_argument("--work", metavar="DIR", help="working folder (default OUT-work; room for a whole copy of the "
                                                 "output)")
    q.add_argument("--codebook", choices=("mul1", "mcg", "3inst"), default="mul1", help="trellis codebook (default mul1, "
                                                                                       "the stock checkpoint's)")
    q.add_argument("--hq", type=int, default=0, metavar="N", help="1 (or N): raise select layers above the base rate")
    q.add_argument("--recipe", metavar="FILE.yaml", help="a per-tensor recipe (e.g. one copying the served "
                                                         "checkpoint's layout)")
    q.add_argument("--mtp-bits", type=float, help="MTP layer bits")
    q.add_argument("--vision-bits", type=int, help="vision tower bits")
    q.add_argument("--exllamav3", metavar="DIR", help="the exllamav3 checkout holding convert.py (default: run it from "
                                                      "inside one)")
    q.add_argument("--python", default="python", help="the Python to run it with (default python)")

    # `lora eval` takes adapter_eval's own options (its build_parser), with --packs naming packs (A,B) and the packs'
    # folder as --pack-root, like the other lora commands.
    from . import adapter_eval as _adapter_eval_module
    ev_opts = _adapter_eval_module.build_parser()
    for a in ev_opts._actions:
        if "--packs" in a.option_strings:
            a.dest = "pack_names"
            a.metavar = "A,B"
        elif "--json" in a.option_strings:
            a.default = argparse.SUPPRESS
    q = lsub.add_parser("eval", help="is the adapter worth keeping? base vs base+adapter, with a verdict",
                        description=_wrap(
                            f"Score the base model and the model with your adapter on the packs' held-out tests "
                            f"(closed-book and with retrieval, the controls it must not break, a regression set) and on "
                            f"the Godot suite (--no-godot skips it; with no Godot 4 it is skipped with the reason); pair "
                            f"the answers item by item and write KEEP or DON'T KEEP with the reasons. The verdict is in "
                            f"the output either way (exit 0 when the evaluation ran); --json has verdict.keep.\n\n"
                            f"Where the adapter is: --toggle-lora (one llama-server started with --lora: the adapter is "
                            f"set to 0 for the base side and back afterwards; the switch is global for that server), "
                            f"--adapter-url/--adapter-model (the merged model, or a second server), or one endpoint at "
                            f"a time (GLM on one Spark): --save-base-report while the stock model is served, then "
                            f"--against-report latest while yours is. --recipe-dir (a recipe's folder or slug) makes the "
                            f"held-out set the training export's and saves the report beside recipe.json. Test "
                            f"questions from packs built from personal copies of books only go to servers outside your "
                            f"machines with --allow-hosted.\n\n"
                            f"  {PROG} lora eval --url http://spark.local:8080/v1 --model qwen4-35b-a3b --toggle-lora \\\n"
                            f"      --packs godot-4,game-feel --godot --n 3 --recipe-dir qwen4-godot --api-key-env "
                            f"LLAMA_API_KEY\n"
                            f"  {PROG} lora eval --url http://spark.local:8888/v1 --model GLM-5.3-Flash --packs godot-4 "
                            f"--kind tensorfold --save-base-report\n"
                            f"  {PROG} lora eval --url http://spark.local:8888/v1 --model GLM-5.3-Flash-mine --kind "
                            f"tensorfold --against-report latest"),
                        parents=[ev_opts], add_help=False, formatter_class=_Formatter)
    q.add_argument("--allow-hosted", action="store_true", help="allow test questions from packs built from personal "
                                                               "copies of books to go to a server outside your machines")
    eg = q.add_argument_group("output and location")      # vcommon's, but --json and -h come from adapter_eval
    eg.add_argument("--pack-root", dest="packs", action="append", default=argparse.SUPPRESS, metavar="DIR",
                    help="the folder packs live in (or --packs DIR before `lora`); default $KNOWLEDGE_PACKS or "
                         "~/KnowledgePacks")
    eg.add_argument("-v", "--verbose", action="store_true", default=argparse.SUPPRESS,
                    help="log every dropped item and teacher call problem to stderr")
    eg.add_argument("-q", "--quiet", action="store_true", default=argparse.SUPPRESS, help="no progress lines")

    # --- lora cloud
    conn = argparse.ArgumentParser(add_help=False)
    cg = conn.add_argument_group("where the provider is (SSH: the box you log in to)")
    cg.add_argument("--base-url", metavar="URL", help="the provider's API base URL, when it isn't the default")
    cg.add_argument("--host", metavar="HOST", help="ssh: the box's address (user@host works)")
    cg.add_argument("--user", metavar="USER", help="ssh: the user to log in as")
    cg.add_argument("--port", type=_positive_int, help="ssh: the port")
    cg.add_argument("--identity-file", metavar="FILE", help="ssh: the private key file (a path; the key never leaves "
                                                            "this machine)")
    cg.add_argument("--ssh-option", action="append", metavar="KEY=VALUE",
                    help="ssh: an extra -o option from the allowlist (ProxyJump, ServerAliveInterval, ...; repeat)")
    jobopt = argparse.ArgumentParser(add_help=False)
    jg = jobopt.add_argument_group("job settings (bound to your consent: submit with the same ones you planned with)")
    jg.add_argument("--flavor", metavar="F", help="the hardware to rent (hf-jobs: e.g. h200, h200x8)")
    jg.add_argument("--gpus", type=_positive_int, help="how many GPUs (hf-jobs: picks the flavor; ssh: use the first N)")
    jg.add_argument("--base-model-id", metavar="ID", help="the provider's id of the base model, when not the recipe's")
    jg.add_argument("--remote-dir", metavar="DIR", help="ssh: the job folder (inside a folder named periscope-jobs)")
    jg.add_argument("--option", action="append", metavar="KEY=VALUE",
                    help="any other provider setting (repeat; JSON values such as 25 or true are read as such), e.g. "
                         "max_price_usd=25, timeout=8h, method=dpo. Never a key: use `lora cloud login`")
    q = lsub.add_parser("cloud", help="train a recipe on rented GPUs or a hosted service, and bring the adapter home",
                        description=_wrap(
                            f"Train a recipe on Hugging Face Jobs, Together AI, Fireworks AI or any GPU machine over "
                            f"SSH, then bring the adapter home into <recipe>/cloud/results/<provider>-<job id>/. "
                            f"Nothing is uploaded without your consent naming the provider "
                            f"(--i-understand-this-uploads-my-data), and data holding text from books you own needs a "
                            f"second yes (--allow-private-data). data/manifest.json, data/heldout.json, "
                            f"data/dropped.jsonl and recipe.json never leave this machine. Keys are read with a hidden "
                            f"prompt (login) or from the environment, never from the command line, and never shown.\n\n"
                            f"  {PROG} lora cloud providers\n"
                            f"  {PROG} lora cloud login together\n"
                            f"  {PROG} lora cloud plan glm-godot --provider hf-jobs --flavor h200x8\n"
                            f"  {PROG} lora cloud submit glm-godot --provider hf-jobs --flavor h200x8 "
                            f"--i-understand-this-uploads-my-data --allow-private-data\n"
                            f"  {PROG} lora cloud status hf-jobs-JOBID ; logs ; fetch ; cancel ; forget\n"
                            f"  {PROG} lora cloud list\n\n"
                            f"The providers follow each service's documentation and were tested against local stand-ins "
                            f"only: none has run against the real service yet. See docs/cloud-training.md."),
                        parents=[vcommon], formatter_class=_Formatter)
    csub = q.add_subparsers(dest="cloud_cmd", metavar="<what>", required=True)
    csub.add_parser("providers", help="every provider, and whether its key is set", parents=[vcommon],
                    formatter_class=_Formatter)
    c = csub.add_parser("login", help="save a provider's key (asked for, hidden; never on the command line)",
                        description=_wrap(f"Ask for each credential the provider reads, with a hidden prompt (or one line "
                                     f"each from stdin when it isn't a terminal), and save them to <periscope data>/"
                                     f"credentials.json, readable by you only. An environment variable of the same "
                                     f"name is used before the file. Values are never printed.\n\n"
                                     f"  {PROG} lora cloud login together\n"
                                     f"  {PROG} lora cloud login fireworks --remove"),
                        parents=[vcommon], formatter_class=_Formatter)
    c.add_argument("provider", metavar="PROVIDER")
    c.add_argument("--remove", action="store_true", help="delete this provider's saved credentials instead")
    c = csub.add_parser("check", help="does the key (or the SSH box) work?", parents=[vcommon, conn],
                        formatter_class=_Formatter)
    c.add_argument("provider", metavar="PROVIDER")
    c = csub.add_parser("models", help="the base models a service can tune", parents=[vcommon, conn],
                        formatter_class=_Formatter)
    c.add_argument("provider", metavar="PROVIDER")
    for verb, help_ in (("plan", "what would leave this machine, where it goes, the estimate (uploads nothing)"),
                        ("submit", "upload the recipe and start training (needs your consent flags)")):
        c = csub.add_parser(verb, help=help_, parents=[vcommon, conn, jobopt], formatter_class=_Formatter)
        c.add_argument("recipe", metavar="RECIPE", help="the recipe's folder or slug (see `lora list`)")
        c.add_argument("--provider", required=True, metavar="P", help="hf-jobs, together, fireworks or ssh")
        if verb == "submit":
            c.add_argument("--i-understand-this-uploads-my-data", action="store_true",
                           help="your yes to the plan: the files it lists go to that provider")
            c.add_argument("--allow-private-data", action="store_true",
                           help="your second, separate yes when the data holds text from books you own")
    for verb, help_ in (("status", "the job's state"), ("logs", "the end of the job's log (secrets replaced by ***)"),
                        ("fetch", "download the adapter and print the next steps"), ("cancel", "stop the job"),
                        ("forget", "delete the uploaded data and results at the provider where it allows")):
        c = csub.add_parser(verb, help=help_, parents=[vcommon], formatter_class=_Formatter)
        c.add_argument("job", metavar="JOB", help="a job id, <provider>-<job id>, or the job record's path")
        c.add_argument("--base-url", metavar="URL", help="the provider's API base URL, when it isn't the default")
        if verb == "logs":
            c.add_argument("--tail", type=_positive_int, default=200, help="lines (default 200)")
        if verb == "fetch":
            c.add_argument("--dest", metavar="DIR", help="where to put it (default <recipe>/cloud/results/<provider>-"
                                                         "<job id>/)")
        if verb == "forget":
            c.add_argument("--delete-adapter", action="store_true", help="hf-jobs: also delete the adapter repository")
            c.add_argument("--forget-model", action="store_true", help="fireworks: also delete the trained model")
            c.add_argument("--forget-job", action="store_true", help="fireworks: also delete the job record")
    csub.add_parser("list", help="every cloud job this machine knows (and foreign records, flagged)",
                    parents=[vcommon], formatter_class=_Formatter)
    c = csub.add_parser("adopt", help="take in a job record this machine didn't write (only one you trust)",
                        parents=[vcommon], formatter_class=_Formatter)
    c.add_argument("record", metavar="RECORD.json", help="the record, at <recipe>/cloud/jobs/<name>.json")
    c.add_argument("--base-url", metavar="URL", help="the provider's API base URL the job used, if not the default")
    return ap


# ====================================================================================================== main


class _Scrubber:
    """Replaces every API key this run reads with *** in a piece of text (cloud_train.Redactor does the matching:
    each key as given, URL-encoded and escaped). Empty (false) when the run reads no key."""

    def __init__(self, redactors=()):
        self.redactors = [r for r in redactors if r.values]

    def __bool__(self) -> bool:
        return bool(self.redactors)

    def text(self, s) -> str:
        for r in self.redactors:
            s = r.text(s)
        return s


def _scrubber(args) -> _Scrubber:
    """The keys this run can see: the value of every environment variable an option ending in -key-env names
    (--api-key-env, --adapter-api-key-env, --teacher-key-env, --target-key-env, --generator-key-env,
    --reader-key-env), and for `lora cloud`, every provider's credentials (environment or saved file). The
    modules scrub their own reports and errors; this also covers what they log, print or raise on the way."""
    raw = []
    for name, var in sorted(vars(args).items()):
        if name.endswith("key_env") and isinstance(var, str) and var.strip():
            value = os.environ.get(var.strip())
            if value and value.strip():
                raw.append(value)
    if not raw and not getattr(args, "cloud_cmd", None):
        return _Scrubber()
    from . import cloud_train as ct
    redactors = [ct.Redactor(raw)]
    if getattr(args, "cloud_cmd", None):
        try:
            names = [p["name"] for p in ct.providers()]
        except Exception:  # noqa: BLE001 — the providers redact their own keys as well; this is a second net
            names = []
        for name in names:
            try:
                redactors.append(ct.Redactor.for_name(name))
            except Exception:  # noqa: BLE001
                continue
    return _Scrubber(redactors)


class _ScrubbedStream:
    """stdout or stderr for the length of one command, with every key replaced by *** before it is written."""

    def __init__(self, stream, scrub: _Scrubber):
        self._stream, self._scrub = stream, scrub

    def write(self, s) -> int:
        self._stream.write(self._scrub.text(s))
        return len(s)

    def writelines(self, lines) -> None:
        for line in lines:
            self.write(line)

    def __getattr__(self, name):            # flush, isatty, fileno, encoding... are the real stream's
        return getattr(self._stream, name)


class _ScrubFilter(logging.Filter):
    """A log filter that replaces every key with *** in the message, the traceback and the stack it carries."""

    def __init__(self, scrub: _Scrubber):
        super().__init__()
        self.scrub = scrub

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:  # noqa: BLE001 — a broken format string: the handler reports it as it would anyway
            return True
        clean = self.scrub.text(msg)
        if clean != msg:
            record.msg, record.args = clean, None
        if record.exc_info and not record.exc_text:
            record.exc_text = logging.Formatter().formatException(record.exc_info)
        if record.exc_text:
            record.exc_text = self.scrub.text(record.exc_text)
        if record.stack_info:
            record.stack_info = self.scrub.text(record.stack_info)
        return True


class _StderrHandler(logging.StreamHandler):
    """-v's log handler: writes to whatever sys.stderr is when a record comes in (cli.run's captured stderr, the
    key-scrubbing stream), not to the stream that was current when the handler was made."""

    def __init__(self):
        super().__init__(sys.stderr)

    @property
    def stream(self):
        return sys.stderr

    @stream.setter
    def stream(self, value):
        pass


@contextlib.contextmanager
def _cli_logging(verbose: bool, scrub: _Scrubber):
    """For the length of one command: with -v, every periscope.packs record (DEBUG and up) to stderr; without it,
    warnings reach stderr the way Python prints them when nothing is set up (logging.lastResort). Either way, when
    the run reads a key, a _ScrubFilter sits on every handler a record can reach (-v's, lastResort, the root
    logger's and periscope's own), so a server error that echoes the Authorization header shows ***. All of it is
    taken off again afterwards, so the next command in the same process starts clean."""
    lg = logging.getLogger("periscope.packs")
    old_level, handler = lg.level, None
    if verbose:
        handler = _StderrHandler()
        handler.setFormatter(logging.Formatter("  [%(levelname)s] %(message)s"))
        handler._periscope_cli = True
        lg.addHandler(handler)
        lg.setLevel(logging.DEBUG)
    filt, guarded = (_ScrubFilter(scrub) if scrub else None), []
    if filt is not None:
        for h in [*lg.handlers, *logging.getLogger("periscope").handlers, *logging.getLogger().handlers,
                  logging.lastResort]:
            if h is not None and h not in guarded:
                h.addFilter(filt)
                guarded.append(h)
    try:
        yield
    finally:
        for h in guarded:
            h.removeFilter(filt)
        if handler is not None:
            lg.removeHandler(handler)
            lg.setLevel(old_level)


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
    verbose = bool(getattr(args, "verbose", False))
    scrub = _scrubber(args)
    streams = sys.stdout, sys.stderr
    if scrub:                        # every key the run reads becomes *** in anything printed while it runs
        sys.stdout, sys.stderr = (s if s is None else _ScrubbedStream(s, scrub) for s in streams)
    try:
        with _cli_logging(verbose, scrub):
            return _run(args, verbose)
    finally:
        sys.stdout, sys.stderr = streams


def _run(args, verbose: bool) -> int:
    """Run the parsed command and turn what it raises into a message on stderr and an exit code."""
    from .evaluate import EvalError
    from .godot import GodotNotFound
    from .jobs import NotFound, Unreachable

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
    except GodotNotFound as e:                  # no usable Godot program: say how to get one
        return fail(f"{e} (get one with: {PROG} godot install)", EXIT_NOT_FOUND)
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
