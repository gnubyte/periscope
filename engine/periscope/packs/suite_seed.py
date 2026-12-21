"""The Godot suite's own reference answers as training data: one Godot-checked behaviour per task.

Every task in the Godot suite (godot.list_tasks()) comes with a script that passes all its checks (good.gd), often
other correct ways to write it (alt_good*.gd), and the mistake models usually make (bad.gd, sometimes more bad*.gd).
That is exactly a preference pair: the task's prompt, the right answer, the wrong one, and what is wrong with it.

    from periscope.packs import PackStore, suite_seed
    pack = PackStore().get("godot-4")
    rep = suite_seed.seed_reference_behaviours(pack)
    print(len(rep["added"]), "added;", len(rep["confirmed"]), "confirmed by Godot", rep["godot_version"])

For each task, when Godot is available, every reference is run first (godot.run_task): good.gd and the alternates
must pass, the bad scripts must fail. Then one behaviour per correct script goes into the pack:

- turns [["user", the task's prompt]], accepted: the script in a ```gdscript fence, rejected: the task's main bad
  script, feedback: what Godot found wrong with it (godot.feedback_text of its run);
- source {"kind": "godot", "task", "version" (the Godot that checked it), "ref": "Periscope Godot suite reference",
  "file", "rejected_file"}, weight 1.5, tags ["godot", <task>, "godot-suite"] (+ "alternate");
- status "confirmed" only when Godot judged both scripts: the accepted one passed and the bad one failed. Otherwise
  "proposed", with the reason in "status_reason" (no Godot, the reference failed on this Godot, the bad script
  passed, the task has no bad script, Periscope refused to run a script because of a risky call, or the task's own
  test doesn't work on this Godot) and the task's own description of the mistake as feedback. A script Godot never
  judged (refused, or godot.run_task's "environment_error") never confirms a pair, and its run never becomes the
  feedback.

The behaviour format has one accepted answer per record, so each alternate is its own behaviour (same prompt, same
rejected answer), id "b-suite-<task>-<file>"; the main one is "b-suite-<task>".

Running it again is safe. A behaviour already there (found by its source task and file, or its id):

- marked "rejected" is never touched;
- whose prompt, accepted and rejected scripts are unchanged is left exactly as it is by a run that couldn't check
  anything (no Godot, verify=False), whoever confirmed or edited it: an earlier Godot check, or your own review;
- stays "confirmed" while its scripts are unchanged unless Godot judged them and found the accepted script failing or
  the rejected one passing (a run that couldn't confirm it for another reason, such as a refused script, a test that
  doesn't work on this Godot or a task without a bad script, leaves it confirmed);
- keeps feedback you edited while its scripts are unchanged (each record holds a digest of the feedback this module
  wrote, godot.feedback_sha, so an edit is noticed), and keeps feedback from an earlier Godot run when this run's
  Godot couldn't judge the bad script;
- is otherwise updated in place when the reference, the prompt, the feedback or the verdict changed.

A suite behaviour whose prompt and accepted answer another behaviour in the pack already has is not added twice (the
pack's own rule; the report names the other one).

The report also lists "suite_problems": references that don't do what the suite says (a good script failing, a bad
one passing) or that Godot couldn't judge (Periscope refused to run one, or the task's test doesn't work on this
Godot), which are worth fixing in the suite whatever happens to the pack.

A task whose task.json lists calls in "risky_ok" (a save/load task needs FileAccess) has its references run with
those calls allowed and no others (godot_bench.risky_allowed); every other script runs under godot.run_task's usual
refusal of files, network and programs.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from . import godot as gd
from .extract import _count, _error, _note, _report
from .godot_bench import risky_allowed
from .pack import _norm, now_iso

REF = "Periscope Godot suite reference"
BY = "godot-suite"
COMPARED = ("system", "turns", "accepted", "rejected", "feedback", "weight", "source", "status", "status_reason", "tags")


def reference_files(task: dict) -> dict:
    """A task's reference scripts (file names in its folder): {"good", "alternates": [...], "bad" (None when there
    is none), "other_bad": [...], "mistakes": {file: what is wrong with it}}.

    The good and bad scripts are the ones task.json's "reference" names (else good.gd and bad.gd). Alternates are the
    .gd files named by reference entries whose key starts with "alt" (a name, a list, or a {name: note} dict) plus
    alt_good*.gd files; other bad scripts are those named by any other entry with "bad" in its key ("other_bad",
    "more_bad": {name: what is wrong}) plus bad*.gd files. "mistakes" holds the descriptions given ("bad_mistake"
    for the main bad script)."""
    d = Path(task["dir"])
    ref = task.get("reference") or {}
    good = ref.get("good") or ("good.gd" if (d / "good.gd").is_file() else None)
    bad = ref.get("bad") or ("bad.gd" if (d / "bad.gd").is_file() else None)
    mistakes = {bad: str(ref["bad_mistake"])} if bad and ref.get("bad_mistake") else {}

    def listed(keep) -> list[str]:
        out = []
        for k, v in ref.items():
            if k in ("good", "bad", "bad_mistake") or not keep(k):
                continue
            names = list(v) if isinstance(v, (list, dict)) else [v]
            for name in names:
                if isinstance(name, str) and name.endswith(".gd"):
                    out.append(name)
                    if isinstance(v, dict) and isinstance(v[name], str):
                        mistakes.setdefault(name, v[name])
        return out

    alts = listed(lambda k: k.startswith("alt")) + sorted(p.name for p in d.glob("alt_good*.gd"))
    bads = listed(lambda k: "bad" in k and not k.startswith("alt")) + sorted(p.name for p in d.glob("bad*.gd"))
    return {"good": good, "alternates": [a for a in dict.fromkeys(alts) if a != good],
            "bad": bad, "other_bad": [b for b in dict.fromkeys(bads) if b != bad], "mistakes": mistakes}


def _brief(res: dict | None, file: str) -> dict | None:
    """One reference's run for the report and the record: file, ok, summary, failed, "judged" (False when Periscope
    refused to run it or the task's test doesn't work on this Godot: then ok False says nothing about the script),
    and "stage" / "environment_error" when they explain why."""
    if res is None:
        return None
    out = {"file": file, "ok": bool(res["ok"]), "judged": gd._judged(res), "summary": res["summary"],
           "failed": list(res["failed"])}
    if res.get("stage") != "run":
        out["stage"] = res.get("stage")
    if res.get("environment_error"):
        out["environment_error"] = res["environment_error"]
    if res.get("allowed_calls"):
        out["allowed_calls"] = res["allowed_calls"]
    return out


def _key(b: dict) -> tuple | None:
    src = b.get("source") if isinstance(b.get("source"), dict) else {}
    if src.get("kind") == "godot" and src.get("ref") == REF and src.get("task") and src.get("file"):
        return (src["task"], src["file"])
    return None


def _content(b: dict) -> tuple:
    return (json.dumps(b.get("turns"), ensure_ascii=False), _norm(b.get("accepted") or ""), _norm(b.get("rejected") or ""))


def _sha(text) -> str:
    """A short digest of a feedback text, kept with the record to notice later edits."""
    return hashlib.sha1(str(text or "").encode("utf-8")).hexdigest()[:16]


def _unjudged(res: dict | None, file: str | None, short: str | None) -> str | None:
    """Why a run says nothing about `file` (Periscope refused to run it, or the task's own test doesn't work on this
    Godot), or None when Godot judged it (godot._judged)."""
    if res is None or gd._judged(res):
        return None
    if res.get("stage") == "refused":
        calls = sorted({str(e["call"]) for e in res.get("errors", []) if e.get("call")})
        return (f"Periscope refused to run {file} (it calls {', '.join(calls) or 'something risky'}), so Godot never "
                f"judged it")
    if res.get("environment_error"):
        return f"Godot {short} couldn't judge {file}: {res['environment_error']}"
    return f"Godot {short} didn't judge {file} ({res.get('summary') or res.get('stage')})"


def _confirmed_by_godot(b: dict) -> bool:
    """Whether a confirmed record was confirmed by a Godot check (else by a review). Older records don't say: then a
    record checked by Godot counts as confirmed by it."""
    g = b.get("godot") or {}
    return g.get("confirmed_by") == "godot" if "confirmed_by" in g else bool(g.get("verified"))


def seed_reference_behaviours(pack, task_ids=None, godot: str | None = None, verify: bool = True,
                              report: dict | None = None, by: str = BY, timeout: float = gd.DEFAULT_TIMEOUT) -> dict:
    """Add (or update) one behaviour per reference script of each Godot suite task in `pack`; see the module
    docstring for what a behaviour holds and when it is confirmed.

    - `task_ids`: the tasks to use (default: every task godot.list_tasks() finds in godot.SUITE, so staged tasks
      work inside suite_next.staged_suite). Ids that aren't in the suite are skipped and listed.
    - `godot`: the Godot program (default: godot.find_godot()). `verify=False` runs nothing: every new or changed
      behaviour is proposed. Without a Godot 4 the same happens, and the report says why.
    - `report`: a dict filled in place (the usual counts, dropped, errors, notes).

    Returns the report: "godot_version" (None when nothing ran), "verified", "why_not_verified", "tasks" ({task:
    {"good", "alternates", "bad", "other_bad" (each run's file/ok/judged/summary/failed, see _brief), "behaviours",
    "problems"}}),
    "added", "updated", "unchanged", "kept_verified" (ids an earlier Godot check confirmed, left confirmed because
    this run couldn't check or confirm them), "kept_confirmed" (ids confirmed by a review, left confirmed because
    nothing this run found speaks against them), "kept_feedback" (ids whose edited feedback was kept), "left_rejected",
    "already_in_pack" ([{"id", "same_as"}]), "confirmed" (ids), "proposed" ([{"id", "reason"}]), "skipped" ([{"task",
    "why"}]), "suite_problems" ([{"task", "file", "problem"}]). When Godot did run, a kept id is also in "updated" or
    "unchanged" (its other fields may still have changed)."""
    rep = _report(report)
    ids = [t["id"] for t in gd.list_tasks()] if task_ids is None else (
        [task_ids] if isinstance(task_ids, str) else list(dict.fromkeys(task_ids)))
    binary, version, why_not = None, None, None
    if not verify:
        why_not = "verify=False: the references weren't run through Godot"
    else:
        try:
            binary = gd._godot(godot)
            version = gd._probe(binary) or "unknown"
        except gd.GodotError as e:
            why_not = f"Godot isn't available, so the references weren't run: {e}"
    if why_not:
        _note(rep, why_not)
    short = gd._short_version(version) if version else None
    at = now_iso()

    allb = pack.all_behaviours()
    by_key = {_key(b): i for i, b in enumerate(allb) if _key(b)}
    by_id = {b.get("id"): i for i, b in enumerate(allb)}
    others = {(json.dumps(b.get("turns"), ensure_ascii=False), _norm(b.get("accepted") or "")): b.get("id")
              for b in allb if not _key(b)}
    out = {"godot_version": version, "verified": binary is not None, "why_not_verified": why_not, "tasks": {},
           "added": [], "updated": [], "unchanged": [], "kept_verified": [], "kept_confirmed": [], "kept_feedback": [],
           "left_rejected": [], "already_in_pack": [], "confirmed": [], "proposed": [], "skipped": [],
           "suite_problems": []}
    changed = False

    for tid in ids:
        try:
            task = gd.load_task(tid)
        except KeyError:
            out["skipped"].append({"task": tid, "why": f"there is no such task in {gd.SUITE}"})
            continue
        files = reference_files(task)
        d = Path(task["dir"])
        missing = [f for f in [files["good"], files["bad"], *files["alternates"], *files["other_bad"]]
                   if f and not (d / f).is_file()]
        if not files["good"] or not (d / files["good"]).is_file():
            out["skipped"].append({"task": tid, "why": "the task has no good reference script"
                                                       + (f" ({files['good']} is missing)" if files["good"] else "")})
            continue
        if missing:
            _note(rep, f"{tid}: reference file(s) named but missing, left out: {', '.join(missing)}")
        code = {f: (d / f).read_text(encoding="utf-8") for f in
                [files["good"], *files["alternates"], *([files["bad"]] if files["bad"] else []), *files["other_bad"]]
                if (d / f).is_file()}
        bad = files["bad"] if files["bad"] in code else None
        results: dict[str, dict] = {}
        task_error = None
        if binary:
            try:
                for f, src in code.items():
                    allowed = risky_allowed(task, src)
                    results[f] = gd.run_task(tid, src, godot=binary, timeout=timeout, allow_risky=bool(allowed))
                    if allowed:
                        results[f]["allowed_calls"] = allowed
                    _count(rep, "godot_runs")
            except Exception as e:  # noqa: BLE001 - recorded; the task's behaviours are proposed instead
                task_error = f"Godot couldn't run the references: {e}"
                _error(rep, tid, e)
                results = {}
        info = {"good": _brief(results.get(files["good"]), files["good"]),
                "alternates": [_brief(results.get(a), a) for a in files["alternates"] if a in code],
                "bad": _brief(results.get(bad), bad) if bad else None,
                "other_bad": [{**(_brief(results.get(b), b) or {"file": b}),
                               **({"mistake": files["mistakes"][b]} if b in files["mistakes"] else {})}
                              for b in files["other_bad"] if b in code],
                "behaviours": [], "problems": []}
        if task_error:
            info["error"] = task_error
        for f, res in results.items():
            should_pass = f == files["good"] or f in files["alternates"]
            if res.get("stage") == "refused":
                problem = (f"{_unjudged(res, f, short)}. A reference has to run: list the call in task.json "
                           f"\"risky_ok\" if the task needs it, or take it out of {f}.")
            elif res.get("environment_error") and f != files["good"]:
                problem = f"{_unjudged(res, f, short)}."
            elif should_pass and not res["ok"]:
                problem = f"{f} should pass every check but failed: {res['summary']} Failed: {', '.join(res['failed'])}."
            elif not should_pass and res["ok"]:
                problem = (f"{f} should fail a check but passed every one, so the harness doesn't catch that mistake"
                           + (f" ({files['mistakes'][f].rstrip('.')})." if f in files["mistakes"] else "."))
            else:
                continue
            info["problems"].append(problem)
            out["suite_problems"].append({"task": tid, "file": f, "problem": problem})

        bad_res = results.get(bad) if bad else None
        bad_unjudged = _unjudged(bad_res, bad, short)
        mistake = str(files["mistakes"].get(bad) or "").strip()
        if bad_res is not None and not bad_unjudged and not bad_res["ok"]:
            feedback, feedback_from = gd.feedback_text(task, bad_res), "godot"
        elif bad and mistake:
            feedback, feedback_from = f"The mistake in this answer: {mistake}", "task"
        else:
            feedback, feedback_from = None, None

        for f in [files["good"], *[a for a in files["alternates"] if a in code]]:
            alt = f != files["good"]
            res = results.get(f)
            acc_unjudged = _unjudged(res, f, short)
            # Godot's own verdict against the pair: the accepted script fails, or the rejected one passes
            against = bool(res) and ((not acc_unjudged and not res["ok"]) or
                                     (bad_res is not None and not bad_unjudged and bad_res["ok"]))
            if why_not:
                status, reason = "proposed", why_not
            elif task_error:
                status, reason = "proposed", task_error
            elif acc_unjudged:
                status, reason = "proposed", acc_unjudged
            elif not res["ok"]:
                status, reason = "proposed", (f"Godot {short} ran {f} and it did not pass ({res['summary']} Failed: "
                                              f"{', '.join(res['failed'])}), so it can't be confirmed as the right answer")
            elif not bad:
                status, reason = "proposed", "the task has no bad reference script, so there is no wrong answer to pair"
            elif bad_unjudged:
                status, reason = "proposed", bad_unjudged
            elif bad_res["ok"]:
                status, reason = "proposed", (f"Godot {short} ran {bad} and every check passed, so Godot can't tell "
                                              f"the rejected answer from the accepted one")
            else:
                status, reason = "confirmed", None
            bid = f"b-suite-{tid}" + (f"-{Path(f).stem}" if alt else "")
            rec = {"id": bid, "system": None, "turns": [["user", task["prompt"]]], "accepted": gd._fence(code[f]),
                   "rejected": gd._fence(code[bad]) if bad else None, "feedback": feedback,
                   "weight": gd.BEHAVIOUR_WEIGHT,
                   "source": {"kind": "godot", "task": tid, "version": version if results else None, "ref": REF,
                              "file": f, "rejected_file": bad},
                   "status": status, "tags": ["godot", tid, "godot-suite"] + (["alternate"] if alt else []),
                   "godot": {"ok": res["ok"] if res else None, "verified": bool(results), "checked": at if results else None,
                             "version": version if results else None, "task": tid,
                             "checks": len(res["checks"]) if res else None,
                             "accepted": _brief(res, f), "rejected": _brief(bad_res, bad) if bad else None,
                             "feedback_from": feedback_from, "feedback_sha": _sha(feedback)}}
            if status == "confirmed":
                rec["godot"]["confirmed_by"] = "godot"
            if reason:
                rec["status_reason"] = reason
                rec["godot"]["reason"] = reason
            info["behaviours"].append(bid)

            i = by_key.get((tid, f))
            if i is None and bid in by_id and not _key(allb[by_id[bid]]):
                i = None        # an unrelated behaviour that happens to have this id: never overwritten
                rec["id"] = bid = f"{bid}-{at[:10]}"
            elif i is None:
                i = by_id.get(bid)
            if i is None:
                twin = others.get((json.dumps(rec["turns"], ensure_ascii=False), _norm(rec["accepted"])))
                if twin:
                    out["already_in_pack"].append({"id": bid, "same_as": twin})
                    continue
                new = pack.normalize_behaviour(rec, by)
                allb.append(new)
                by_key[(tid, f)] = by_id[bid] = len(allb) - 1
                out["added"].append(bid)
                changed = True
            else:
                old = allb[i]
                bid = old.get("id", bid)
                info["behaviours"][-1] = bid
                if old.get("status") == "rejected":
                    out["left_rejected"].append(bid)
                    continue
                og = old.get("godot") if isinstance(old.get("godot"), dict) else {}
                same = _content(old) == _content(rec)
                if same and not results:
                    # Nothing was checked and the prompt and scripts are the ones already there: whatever made the
                    # record what it is (an earlier Godot check, your own review or edits) stands.
                    status, reason = old.get("status"), old.get("status_reason") or reason
                    if status == "confirmed":
                        out["kept_verified" if _confirmed_by_godot(old) else "kept_confirmed"].append(bid)
                    else:
                        out["unchanged"].append(bid)
                else:
                    if same and old.get("status") == "confirmed" and status != "confirmed" and not against:
                        # this run couldn't confirm it, but nothing Godot found speaks against it: it stays confirmed
                        by_godot = _confirmed_by_godot(old)
                        rec["status"], status = "confirmed", "confirmed"
                        rec.pop("status_reason", None)
                        rec["godot"].pop("reason", None)
                        rec["godot"]["confirmed_by"] = "godot" if by_godot else "review"
                        rec["godot"]["kept_confirmed"] = reason
                        out["kept_verified" if by_godot else "kept_confirmed"].append(bid)
                        reason = None
                    if same and "feedback_sha" in og and _sha(old.get("feedback")) != og["feedback_sha"]:
                        # the feedback was edited after this module wrote it, and the scripts haven't changed
                        rec["feedback"] = old.get("feedback")
                        rec["godot"].update(feedback_sha=og["feedback_sha"], feedback_from="edited")
                        out["kept_feedback"].append(bid)
                    elif same and feedback_from != "godot" and og.get("feedback_from") == "godot" and old.get("feedback"):
                        # Godot couldn't judge the bad script this time; an earlier Godot run's account of it stands
                        rec["feedback"] = old["feedback"]
                        rec["godot"].update(feedback_sha=og.get("feedback_sha", _sha(old["feedback"])),
                                            feedback_from="godot", feedback_checked=og.get("checked"))
                    # who confirmed it is kept too: it decides what a later run that can't check it reports
                    if (all(old.get(k) == rec.get(k) for k in COMPARED)
                            and og.get("confirmed_by") == rec["godot"].get("confirmed_by")):
                        out["unchanged"].append(bid)
                    else:
                        merged = {**old, **{k: v for k, v in rec.items() if k != "id"}, "id": bid, "updated": at}
                        if not reason:
                            merged.pop("status_reason", None)
                        allb[i] = merged
                        out["updated"].append(bid)
                        changed = True
            if status == "confirmed":
                out["confirmed"].append(bid)
            else:
                out["proposed"].append({"id": bid, "reason": reason})
        out["tasks"][tid] = info

    for s in out["skipped"]:
        _note(rep, f"task {s['task']} skipped: {s['why']}")
    for p in out["suite_problems"]:
        _note(rep, f"suite problem in {p['task']}: {p['problem']}")
    for a in out["already_in_pack"]:
        _note(rep, f"{a['id']} wasn't added: behaviour {a['same_as']} already has the same prompt and accepted answer")
    if out["kept_verified"]:
        _note(rep, f"{len(out['kept_verified'])} behaviour(s) stay confirmed from an earlier Godot check (their scripts "
                   f"haven't changed and this run couldn't check them)")
    if out["kept_confirmed"]:
        _note(rep, f"{len(out['kept_confirmed'])} behaviour(s) confirmed by review stay confirmed (their scripts "
                   f"haven't changed and nothing this run found speaks against them): {', '.join(out['kept_confirmed'])}")
    if out["kept_feedback"]:
        _note(rep, f"{len(out['kept_feedback'])} behaviour(s) keep feedback that was edited after it was written here "
                   f"(their scripts haven't changed): {', '.join(out['kept_feedback'])}")
    if changed:
        pack._write_jsonl("behaviours.jsonl", allb)
        what = (f"Godot suite references: added {len(out['added'])}, updated {len(out['updated'])} behaviour(s); "
                f"{len(out['confirmed'])} confirmed" + (f" by Godot {short}" if short else "") +
                f", {len(out['proposed'])} proposed")
        pack.touch(by, what)
    for k in ("added", "updated", "unchanged", "confirmed", "proposed", "skipped", "suite_problems"):
        if out[k]:
            _count(rep, k, len(out[k]))
    rep.update(out)
    return rep
