"""A person's own data as training examples (datasets.py), over HTTP.

    POST /data/read       {"paths": […]} | {"text": "…"} | {"rows": [{"question", "answer", "system"?, "rejected"?} | {"turns", "answer"} | {"text"}]}, together with
                          "mapping"? {role: column or [columns]}, "header"?, "separator"?, "encoding"?, "max_len"?, "limit"? -> what is in it; nothing is saved:
                          {"format", "format_text", "rows", "examples", "kinds": {"chat", "text", "pair"}, "columns", "mapping", "samples": {column: its first text},
                          "roles": {role: in words}, "preview": [up to 5 rows, see below], "problems": [{"file", "line", "why"}], "more_problems", "skipped",
                          "duplicates", "tokens", "longest_tokens", "max_len", "too_long", "suggested_max_len", "exact", "files": [{"file", "format", "rows",
                          "used", "skipped", "encoding"?, "separator"?, "header"?}], "warnings": […]}
    POST /data            the same, with "name" -> saved: {"id", "name", "examples", "kinds", "created", "files", …, "warnings"}. "id": put it into that set instead
    GET  /data            {"sets": […]}, newest first
    GET  /data/{id}       ?at=0&n=50&only=&reads=0 -> {"set": {…}, "total", "rows": [{"row", …}]}. only: chat, text, pair, made (questions a model wrote), or a word
    POST /data/{id}       {"name"}: rename
    POST /data/{id}/rows  {"add": [rows], "change": {row: row}, "remove": [row]} -> the set
    POST /data/{id}/delete
    POST /data/{id}/questions   {"per_page"?: 3, "by"?: "reader" | "model", "allow_hosted"?} -> job: questions with their answers about its documents,
                          written by the reader (settings) or the open model and put into the set as rows with "made"
    POST /data/pages      {"paths", "name"?, "allow_hosted"?} -> job: PDFs whose pages are pictures, read by the reader; its result is a saved set
    GET  /data/hub        ?repo= -> {"repo", "link", "splits": [{"config", "split", "rows"}]} of a dataset on Hugging Face
    POST /data/hub        {"repo", "config"?, "split"?, "limit"?: 2000, "mapping"?, "name"?, "save"?: true} -> job: its rows, fetched. The result is the saved set with
                          "read" (as /data/read says it) and "total"; with "save": false {"path", "read", "total"}, where "path" can be read and saved like any file

A row, in a preview or in a set: {"kind": "chat" | "text" | "pair", "system", "turns": [["user", "…"], …], "answer", "rejected", "document", "examples" (how many it
is), "source", "text" (what the open model reads, letter by letter), "learned" (the end of that: what is taught), "tokens", "cut"}. With reads=1 also "reads":
[{"text", "learned", "tokens", "cut"}] for each answer of a conversation. Without an open model "text" is None for conversations.

What people teach is theirs: these routes don't answer other web pages (server.py's PRIVATE_PREFIXES has "/data", its _private_job "data-")."""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from urllib.parse import unquote

from fastapi import APIRouter, Request
from starlette.concurrency import run_in_threadpool

from . import datasets as D
from . import strand_jobs as SJ
from . import strands as st
from .engine import Stopped

router = APIRouter()
_engine = lambda: None  # noqa: E731

HUB_ROWS = 2000               # rows fetched of a dataset unless asked for more
PAGE = 100                    # as many as its server gives at once
PAGE_TEXT = 5000              # characters of a document a model writes questions about at once


def bind(engine):
    """`engine()` gives the running engine (server.py passes `lambda: E`)."""
    global _engine
    _engine = engine


class ConsentError(ValueError):
    """Text would leave this computer, and nobody has said that it may (answered with 403)."""


async def _body(req: Request) -> dict:
    raw = await req.body()
    kind = req.headers.get("content-type", "").split(";")[0].strip().lower()
    if raw.strip() and kind != "application/json" and not kind.endswith("+json"):
        raise ValueError(f"Send the body as JSON, with Content-Type: application/json (got {kind or 'no Content-Type'})")
    b = json.loads(raw) if raw.strip() else {}
    if not isinstance(b, dict):
        raise ValueError("The request body must be a JSON object")
    return b


def _number(b: dict, key: str, default: int, low: int, high: int) -> int:
    v = b.get(key)
    if v in (None, ""):
        return default
    try:
        v = int(v)
    except (TypeError, ValueError):
        raise ValueError(f'"{key}" must be a number') from None
    return max(low, min(high, v))


def _sets(E) -> D.Sets:
    return D.Sets(E.data_dir / "sources")


def _reader_of(E, b: dict | None = None) -> dict:
    """The open model's words, for datasets.read: {"tok", "arch", "max_len"}."""
    m, tok = E.model, getattr(E, "tok", None)
    asked = _number(b or {}, "max_len", getattr(SJ, "MAX_LEN", D.MAX_LEN), 16, 1 << 20)
    if m is None or tok is None:
        return {"tok": None, "arch": "", "max_len": asked}
    return {"tok": tok, "arch": E.gf.arch(), "max_len": st.fitting(m, asked)}


def _read(E, b: dict) -> D.Read:
    _number(b, "limit", 1, 1, D.MOST_ROWS)
    if b.get("mapping") is not None and not isinstance(b["mapping"], dict):
        raise ValueError('"mapping" must be an object like {"question": "Column 1", "answer": "Column 2"}')
    if not isinstance(b.get("paths") or [], (list, str)) or not isinstance(b.get("rows") or [], list):
        raise ValueError('"paths" and "rows" must be lists')
    return D.read(b, **_reader_of(E, b))


# ---------------------------------------------------------------------------------------------------- reading and saving


@router.post("/data/read")
async def data_read(req: Request):
    b, E = await _body(req), _engine()
    return await run_in_threadpool(lambda: _read(E, b).view())


@router.post("/data")
async def data_save(req: Request):
    b, E = await _body(req), _engine()

    def work():
        r = _read(E, b)
        if not r.items:
            why = r.problems[0]["why"] if r.problems else r.warnings[0] if r.warnings else ""
            raise ValueError(f"There is nothing to learn from in this. {why}".strip())
        sets, about = _sets(E), r.about()
        if b.get("id"):
            return {**sets.extend(str(b["id"]), r.items, about), "warnings": r.warnings}
        name = str(b.get("name") or "").strip() or ", ".join(about["files"])[:80] or f"Typed on {time.strftime('%d %B %Y')}"
        return {**sets.keep(name, r.items, about), "warnings": r.warnings}
    return await run_in_threadpool(work)


@router.get("/data")
def data_list():
    return {"sets": _sets(_engine()).list()}


# ---------------------------------------------------------------------------------------------------- Hugging Face


def _hub_name(text: str) -> tuple[str, str | None, str | None]:
    """(owner/name, config, split) of a dataset, from its name or a link to its page."""
    text = unquote(str(text or "").strip())
    m = re.search(r"(?:^|/)datasets/([\w.-]+(?:/[\w.-]+)?)(?:/viewer/([^/?#]+)(?:/([^/?#]+))?)?", text) if "/" in text else None
    if m:
        name = m[1].removesuffix("/viewer").removesuffix("/tree").removesuffix("/blob")
        return name, m[2], m[3]
    if re.fullmatch(r"[\w.-]+(/[\w.-]+)?", text):
        return text, None, None
    raise ValueError("That isn't the name of a dataset. It looks like owner/name, as in the address of its page on Hugging Face.")


def _ask_hub(path: str, params: dict, job=None):
    """One question to Hugging Face's server for datasets, asked again while it is busy."""
    from . import hub
    base = os.environ.get("PERISCOPE_HF_DATASETS", "https://datasets-server.huggingface.co").rstrip("/")
    token, turn = hub.token()[0], 0

    def refused(r, at):
        said = {}
        try:
            said = json.loads(r.read())
        except Exception:  # noqa: BLE001 - whatever it is, it isn't more about the error
            pass
        said = str(said.get("error") or "")[:300] if isinstance(said, dict) else ""
        if r.status_code in (401, 403, 404):
            return hub.HubError(f"Hugging Face has no dataset “{params['dataset']}” that Periscope may read. Is the name right? If it is private, or asks you to accept "
                                "its terms first, do that on its page and set a Hugging Face token here.", "missing", link=f"https://huggingface.co/datasets/{params['dataset']}")
        if r.status_code in (429, 500, 502, 503, 504) or r.headers.get("x-error-code") == "ResponseNotReady":
            return hub._refusal(r, at) if r.status_code != 200 else hub.HubError(said, "busy")
        return hub.HubError(f"Hugging Face can't show this dataset as rows. {said} Download it from its page and add the file here.".replace("  ", " "), "refused")
    while True:
        try:
            return hub._json(base + path, params, None, {"Authorization": f"Bearer {token}"} if token else {}, refused)[0]
        except hub.HubError as e:
            if e.code == "missing" and token:             # (one that is no longer valid must not keep public datasets away)
                token = None
                continue
            if e.code not in ("busy", "offline") or turn == 5 or job is None:
                raise
            until = time.monotonic() + (e.wait if e.wait is not None else 2 ** turn)
            turn += 1
            while time.monotonic() < until:
                job.check()
                time.sleep(0.1)


@router.get("/data/hub")
def data_hub_look(repo: str):
    name, config, split = _hub_name(repo)
    try:
        got = _ask_hub("/size", {"dataset": name}).get("size") or {}
        splits = [{"config": s.get("config"), "split": s.get("split"), "rows": s.get("num_rows")} for s in got.get("splits") or []]
    except ValueError as e:
        if getattr(e, "code", "") == "missing":
            raise
        splits = []
    if not splits:
        splits = [{"config": s.get("config"), "split": s.get("split"), "rows": None} for s in _ask_hub("/splits", {"dataset": name}).get("splits") or []]
    if config:
        splits.sort(key=lambda s: (s["config"] != config, split is not None and s["split"] != split))
    return {"repo": name, "link": f"https://huggingface.co/datasets/{name}", "splits": splits}


@router.post("/data/hub")
async def data_hub(req: Request):
    b, E = await _body(req), _engine()
    name, config, split = _hub_name(b.get("repo"))
    config, split = b.get("config") or config, b.get("split") or split
    limit = _number(b, "limit", HUB_ROWS, 1, D.MOST_ROWS)
    mapping = b.get("mapping") if b.get("mapping") is not None else b.get("columns")
    if mapping is not None and not isinstance(mapping, dict):
        raise ValueError('"mapping" must be an object like {"question": "a column", "answer": "another"}')
    shape = D._asked_shape(mapping) if mapping else None

    def work(job):
        nonlocal config, split
        job.step(0.01, f"Asking Hugging Face for {name}")
        if not config or not split:
            there = [s for s in _ask_hub("/splits", {"dataset": name}, job).get("splits") or [] if config in (None, s.get("config")) and split in (None, s.get("split"))]
            if not there:
                raise ValueError(f"{name} has no part called {split or config}." if split or config else f"There are no rows in {name} that Hugging Face can show.")
            best = min(there, key=lambda s: (s.get("config") not in ("default", "main"), s.get("split") != "train"))
            config, split = best["config"], best["split"]
        rows, total, features, lost, stopped = [], None, [], 0, False
        while len(rows) < limit and (total is None or len(rows) < total):
            if job.stopping:                          # what is there is kept
                stopped = True
                break
            got = _ask_hub("/rows", {"dataset": name, "config": config, "split": split, "offset": len(rows), "length": min(PAGE, limit - len(rows))}, job)
            features, total = got.get("features") or features, got.get("num_rows_total") or total
            page = got.get("rows") or []
            if not page:
                break
            rows += page
            aim = min(limit, total or limit)
            job.progress, job.msg = min(0.95, len(rows) / aim), f"{len(rows):,} of {aim:,} rows"
        if not rows:
            job.check()
        names = {f["name"]: f["type"]["names"] for f in features if isinstance(f.get("type"), dict) and isinstance(f["type"].get("names"), list)}
        plain = [_with_names(r.get("row") or {}, names) for r in rows]
        # Very long texts come cut off: such a row is of no use where they matter.
        use = shape or D.shape_of(list(plain[0]) if plain else [], [p for p, r in zip(plain[:400], rows) if not r.get("truncated_cells")][:200])
        needed = {c for v in use.mapping.values() for c in (v if isinstance(v, list) else [v])} if use else set()
        folder = E.data_dir / "datasets"
        folder.mkdir(parents=True, exist_ok=True)
        for old in folder.glob("*.jsonl"):            # (looked at once, and never saved)
            if time.time() - old.stat().st_mtime > 7 * 86400:
                old.unlink(missing_ok=True)
        path = folder / f"{re.sub(r'[^A-Za-z0-9._-]+', '-', f'{name}-{config}-{split}')[:120]}.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for row, r in zip(plain, rows):
                if needed & set(r.get("truncated_cells") or ()):
                    lost += 1
                    continue
                f.write(json.dumps(row) + "\n")
        r = D.read({"paths": [str(path)], "mapping": mapping}, **_reader_of(E, b))
        for x in (*r.problems, *r.files):
            x["file"] = name
        for it in r.items:
            it["source"] = str(it.get("source") or "").replace(path.name, name)
        if lost:
            r.warn(f"{lost} row{'s have' if lost > 1 else ' has'} a text so long that Hugging Face only gives its beginning: left out.")
        if total and len(rows) < total and not stopped:
            r.warn(f"These are the first {len(rows):,} of {total:,} rows.")
        view = r.view()
        if not r.items or b.get("save") is False:
            job.msg = f"{view['examples']:,} examples in {len(rows):,} rows" if r.items else "There is nothing to learn from in these rows as they are: say which column is what."
            return {"path": str(path), "read": view, "total": total, "stopped": stopped}
        about = {**r.about(), "files": [name], "from": {"repo": name, "config": config, "split": split, "rows": len(rows), "total": total}}
        meta = _sets(E).keep(str(b.get("name") or "").strip() or name, r.items, about)
        path.unlink(missing_ok=True)
        job.msg = f"{view['examples']:,} examples from {name}" + (" (stopped before the end)" if stopped else "")
        return {**meta, "read": view, "total": total, "stopped": stopped}
    return E.run_job("data-hub", work)


def _with_names(row: dict, names: dict) -> dict:
    """A row with its numbered classes by their names ("positive" for 1)."""
    return {k: names[k][v] if k in names and isinstance(v, int) and not isinstance(v, bool) and 0 <= v < len(names[k]) else v for k, v in row.items()}


# ---------------------------------------------------------------------------------------------------- one set


@router.get("/data/{sid}")
def data_get(sid: str, at: int = 0, n: int = 50, only: str | None = None, reads: bool = False, max_len: int | None = None):
    E = _engine()
    sets, how = _sets(E), _reader_of(E, {"max_len": max_len})
    rows, total = sets.page(sid, at, max(1, min(200, n)), (only or "").strip() or None)
    return {"set": sets.meta(sid), "total": total, "at": at, "rows": [{"row": i, **D.shown(it, every=reads, **how)} for i, it in rows]}


@router.post("/data/pages")
async def data_pages(req: Request):
    b, E = await _body(req), _engine()
    paths = [str(p) for p in b.get("paths") or [] if str(p).strip()]
    wrong = [p for p in paths if Path(p).suffix.lower() != ".pdf"]
    if not paths or wrong:
        raise ValueError(f"{Path(wrong[0]).name} isn't a PDF." if wrong else "Pick one or more PDFs.")
    await run_in_threadpool(_may_read, SJ._reader(E), b)
    return SJ.read_pdfs(E, {"paths": paths, "name": b.get("name"), "use_reader": True, "use_vision": True, "qa_per_page": _number(b, "per_page", 0, 0, 10)})


@router.post("/data/{sid}")
async def data_rename(sid: str, req: Request):
    b = await _body(req)
    if not isinstance(b.get("name"), str) or not b["name"].strip():
        raise ValueError("Give the set a name.")
    return await run_in_threadpool(_sets(_engine()).rename, sid, b["name"])


@router.post("/data/{sid}/rows")
async def data_rows(sid: str, req: Request):
    b = await _body(req)
    add, change, remove = b.get("add") or [], b.get("change") or {}, b.get("remove") or []
    if not isinstance(add, list) or not isinstance(change, dict) or not isinstance(remove, list):
        raise ValueError('"add" and "remove" are lists, "change" is an object like {"3": {"question": "…", "answer": "…"}}')
    return await run_in_threadpool(_sets(_engine()).change, sid, add, change, remove)


@router.post("/data/{sid}/delete")
def data_delete(sid: str):
    _sets(_engine()).delete(sid)
    return {"ok": True}


# ---------------------------------------------------------------------------------------------------- questions about documents


def _may_read(reader: dict, b: dict) -> bool:
    """Refuse to hand someone's documents to a model that isn't on their own machines, unless they said it may have them. Returns whether it is
    on their own."""
    from .packs import books
    if not reader or not reader.get("model"):
        raise ValueError("No reader is set. That is the model Periscope has pages read by (it has to see pictures): choose one in the Workshop, under Helpers.")
    pv = books._privacy(reader)
    if not pv["local"] and b.get("allow_hosted") is not True:
        raise ConsentError(f"Nothing was sent. The reader is {pv['model']} at {pv['host']}, which isn't on this computer or in your own network: the text of your "
                           "documents would go there. Allow that, or choose a reader that runs here.")
    return pv["local"]


def _pages(items: list[dict]) -> list[tuple[str, str]]:
    """[(where it is from, text)…]: the documents of a set, short pieces of the same one put together again."""
    out: list[list[str]] = []
    for it in items:
        if it["kind"] != "doc":
            continue
        label = str(it.get("source") or "document")
        if out and out[-1][0] == label and len(out[-1][1]) + len(it["text"]) < PAGE_TEXT:
            out[-1][1] += "\n\n" + it["text"]
        else:
            out.append([label, it["text"]])
    return [(a, b) for a, b in out if len(b) > 40]


def _pairs(said: str) -> list[dict]:
    """The questions and answers in what a model wrote: the JSON it was asked for, or what small ones write instead."""
    said = said.rpartition("</think>")[2]
    got = st.parse_qa(said)
    if not got:
        for m in re.finditer(r"\{[^{}]*\}", said):
            try:
                x = json.loads(m[0])
            except ValueError:
                continue
            q, a = (next((str(x[k]).strip() for k in x if D._key(k) in names and x[k]), "") for names in (D.QUESTION, D.ANSWER))
            got += [{"q": q, "a": a}] if q and a else []
    if not got and (rows := D.questions_in(said)) and rows[1] == "qa":
        got = [{"q": r["question"], "a": r["answer"]} for _, r in rows[0] if r["question"] and r["answer"]]
    return [x for x in got if len(x["q"]) > 5]


def _doubt(answer: str, text: str) -> str | None:
    """What in the answer the document doesn't say, as far as that can be seen without understanding it: numbers."""
    there = set(re.findall(r"\d+", text))
    odd = [x for x in re.findall(r"\d+", answer) if x not in there]
    return f"{odd[0]} isn't in the text" if odd else None


@router.post("/data/{sid}/questions")
async def data_questions(sid: str, req: Request):
    b, E = await _body(req), _engine()
    sets = _sets(E)
    items = await run_in_threadpool(sets.items, sid)
    n, pages = _number(b, "per_page", 3, 1, 20), _pages(items)
    if not pages:
        raise ValueError("There are no documents in this set to ask about.")
    reader = SJ._reader(E)
    by = b.get("by") or ("reader" if reader.get("model") else "model")
    if by not in ("reader", "model"):
        raise ValueError('"by" is "reader" or "model"')
    ours = True
    if by == "reader":
        ours = await run_in_threadpool(_may_read, reader, b)
    elif E.model is None:
        raise ValueError("Open a model to write the questions, or choose a reader in the Workshop, under Helpers.")
    m, had = E.model, {it.get("q") for it in items if it["kind"] == "qa"}

    def ask(text: str, job, at: float) -> str:
        if by == "reader":
            return st.chat_completion(reader, [{"role": "user", "content": text}], max_tokens=500 * n)
        if E.model is not m:
            raise RuntimeError("The model that wrote the questions was closed.")
        ids = E.tok.encode(st.render_dialog(E.tok, E.gf.arch(), None, [("user", text)]))
        with E.gpu:
            return E.tok.decode(E.write(ids, 120 * n, job, at, 0.95 / len(pages)))

    def work(job):
        made, failed, why = [], 0, None
        try:
            for i, (label, text) in enumerate(pages):
                job.step(0.95 * i / len(pages), f"Reading {label}: {len(made)} questions so far ({i} of {len(pages)} parts)")
                try:
                    said = ask(st.MAKE_QA.format(n=n, source=label if ours else "a document", text=text[:PAGE_TEXT + 1000]), job, 0.95 * i / len(pages))
                except (OSError, ValueError, KeyError) as e:
                    failed, why = failed + 1, str(e)
                    if failed >= 3 and not made:
                        break
                    continue
                new = [x for x in _pairs(said)[:2 * n] if x["q"] not in had]
                had.update(x["q"] for x in new)
                failed += not new
                made += [{"kind": "qa", "q": x["q"], "a": x["a"], "source": label, "made": True, **({"check": d} if (d := _doubt(x["a"], text)) else {})} for x in new]
        except Stopped:                                   # what is written by then is kept
            if not made:
                raise
        meta = sets.append(sid, made) if made else {}
        if not made:
            raise RuntimeError(f"No questions came back. {'The reader said: ' + why if why else 'This model is too small to write them: choose a bigger one as the reader.'}")
        doubts = sum("check" in x for x in made)
        job.msg = f"{len(made)} question{'s' if len(made) > 1 else ''} with answers from {len(pages)} part{'s' if len(pages) > 1 else ''} of your documents. Look through them: " + \
            (f"{doubts} say{'s' if doubts == 1 else ''} something that isn't in the text." if doubts else "a model wrote them.")
        return {**meta, "made": len(made), "doubts": doubts, "failed": failed, "stopped": job.stopping}
    return E.run_job("data-questions", work)
