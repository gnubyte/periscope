"""Pulling facts and behaviours out of what you already have: text, PDFs, and Vision chats.

Every fact the teacher proposes comes with a `span`, a quote it says it copied from the source. That quote is
checked here, locally, first: if it isn't in the text (after evening out spaces, letter case, quote marks and
dashes) the fact is dropped without spending another model call. The facts that survive are then checked by one
cheap teacher call per batch ("does this quote support this claim? yes or no"), and any it says no to are dropped
too. What comes back is a list of dicts ready for `Pack.add_facts`, all `status: "proposed"`: you confirm them.

    from periscope.packs import PackStore, Teacher
    from periscope.packs.extract import facts_from_text, facts_from_pdf, behaviours_from_episodes

    teacher = Teacher.vision(model="claude-opus-5-5")         # any model route you set up in Vision
    pack = PackStore().get("godot-4")

    report = {}
    facts = facts_from_text(open("notes.md").read(), teacher, source="notes.md", report=report)
    print(report["dropped_by_reason"])                          # e.g. {"span not in text": 3, "not supported": 1}
    pack.add_facts(facts, by="teacher")

    pages, facts = facts_from_pdf("godot-docs.pdf", teacher)    # each page read by the teacher's vision
    pack.add_source("godot-docs.pdf", pages)
    pack.add_facts(facts, by="teacher")

    from periscope.strands import read_capture
    episodes = read_capture("chat-1F3A.jsonl")                  # a Vision Periscope capture
    pack.add_behaviours(behaviours_from_episodes(episodes), by="vision")
    pack.add_facts(facts_from_episodes(episodes, teacher), by="teacher")

Nothing is dropped silently. Pass `report={}` to any function here and it fills in what was dropped and why
(`dropped`, `dropped_by_reason`), running totals (`counts`), notes, and teacher calls that failed (`errors`). Each
drop is also logged at DEBUG on the `periscope.packs` logger.

When the teacher gives back something that isn't JSON, that batch is skipped and recorded. A reply that was cut
off part-way (it ran out of tokens) is used for its complete items, and that is recorded too; each call asks for
enough reply tokens for what it requests. When the teacher can't be reached at all (every call failed), the error
is raised, so a misconfigured teacher doesn't look like an empty document.
"""
from __future__ import annotations

import base64
import html
import json
import logging
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path
from string import Template

from .pack import FACT_KINDS, fact_key
from .teacher import TeacherError

log = logging.getLogger("periscope.packs")

CHUNK_CHARS = 6000        # text is sent to the teacher in pieces about this long…
CHUNK_OVERLAP = 600       # …each overlapping the one before, so a fact on a boundary is seen whole once
VERIFY_BATCH = 20         # facts per yes/no verification call
MIN_SPAN_CHARS = 4        # a quote shorter than this proves nothing
SIGNAL_WEIGHT = {"explicit": 1.5, "followup": 1.0, "goal_complete": 1.2, "moved_on": 0.5}   # as strands uses
VISION_GIVE_UP = 3        # stop asking the teacher to read pages after this many failures in a row
PAGE_READ_TOKENS = 8000   # reply budget for reading one page (a dense page of tables needs far more than 2000)
VISION_MIN_COVERAGE = 0.8  # a page reading holding under 80% of its text layer's words probably got cut off
VISION_JUDGE_WORDS = 8     # …judged only when the text layer has at least this many words
EXTRACT_TOKENS_PER_FACT = 160   # reply budget per fact asked for (subject, statement, span… come to ~100 tokens)
MAX_REPLY_TOKENS = 16000  # the most reply tokens a call asks for, unless the teacher's own max_tokens is higher
CONTEXT_CHARS = 300       # the verifier sees this much text either side of each quote


def _strands():
    """periscope.strands, imported when first needed (it brings in torch, which the text-only paths don't need)."""
    from .. import strands
    return strands


# ====================================================================================== reports


def _report(report: dict | None) -> dict:
    """The report dict a caller passed (filled in place), or a fresh one, with the standard keys present."""
    rep = report if report is not None else {}
    rep.setdefault("counts", {})
    rep.setdefault("dropped", [])
    rep.setdefault("dropped_by_reason", {})
    rep.setdefault("errors", [])
    rep.setdefault("notes", [])
    return rep


def _brief(item, limit: int = 300):
    """A short copy of a dropped item for the report (long strings cut, marked with …)."""
    if isinstance(item, dict):
        return {k: _brief(v, limit) for k, v in item.items() if k not in ("messages",)}
    if isinstance(item, list):
        return [_brief(v, limit) for v in item[:20]] + (["…"] if len(item) > 20 else [])
    if isinstance(item, str) and len(item) > limit:
        return item[:limit] + "…"
    return item


def _count(rep: dict, key: str, n: int = 1):
    rep["counts"][key] = rep["counts"].get(key, 0) + n


def _drop(rep: dict, reason: str, stage: str, item):
    rep["dropped_by_reason"][reason] = rep["dropped_by_reason"].get(reason, 0) + 1
    rep["dropped"].append({"reason": reason, "stage": stage, "item": _brief(item)})
    log.debug("dropped (%s) at %s: %s", reason, stage, _brief(item, 120))


def _error(rep: dict, stage: str, err: Exception):
    rep["errors"].append({"stage": stage, "error": str(err)})
    log.warning("%s: %s", stage, err)


def _note(rep: dict, text: str):
    rep["notes"].append(text)
    log.info(text)


# ====================================================================================== text normalisation

_QUOTES = dict.fromkeys(map(ord, "\"'`\u00b4\u2018\u2019\u201a\u201b\u201c\u201d\u201e\u201f\u2032\u2033\u00ab\u00bb\u2039\u203a"), "'")
_DASHES = dict.fromkeys(map(ord, "\u2010\u2011\u2012\u2013\u2014\u2015\u2212"), "-")


def normalise(s: str) -> str:
    """Text evened out for comparing quotes: Unicode compatibility forms (ligatures, non-breaking spaces), every
    kind of quote mark as ', every dash as -, soft hyphens removed, runs of whitespace as one space, lower case."""
    s = (s or "").translate(_QUOTES)
    s = unicodedata.normalize("NFKC", s).replace("\u00ad", "")
    s = s.translate(_QUOTES).translate(_DASHES)
    return re.sub(r"\s+", " ", s).strip().lower()


def comparable(s: str) -> str:
    """Text reduced to lower-case words for "is this the same question?" checks: `normalise`, then every run of
    punctuation as one space."""
    return re.sub(r"[\W_]+", " ", normalise(s)).strip()


def contains_words(haystack: str, needle: str) -> bool:
    """Whether `needle` appears in `haystack` as whole words (both compared with `comparable`)."""
    n = comparable(needle)
    return bool(n) and f" {n} " in f" {comparable(haystack)} "


_TABLE_RULE = re.compile(r"^[ \t]*\|?[ \t]*:?-{3,}:?[ \t]*(\|[ \t]*:?-{3,}:?[ \t]*)*\|?[ \t]*$", re.M)


def _strip_markdown(s: str) -> str:
    """Text with Markdown's marks taken out: heading #s, table rule rows, table pipes (as spaces), code ticks, and
    the * and _ of emphasis. Pages read by vision come back as Markdown, but the teacher often quotes them without
    the marks ("Call move_and_slide() with no arguments" for "Call `move_and_slide()` with **no arguments**").
    Quotes are compared with this done to both sides, so removing every _ (move_and_slide → moveandslide) is safe."""
    s = _TABLE_RULE.sub(" ", s or "")
    s = re.sub(r"^[ \t]{0,3}#{1,6}[ \t]+", "", s, flags=re.M)
    s = s.replace("|", " ")
    return re.sub(r"[`*_]+", "", s)


# A complete character reference: `&gt;`, `&#62;`, `&#x3E;`. Only these are decoded (`decode_entities`), never
# HTML's legacy forms without the semicolon ("&copy", "&para=2" in a URL), which XML doesn't have.
_ENTITY = re.compile(r"&(?:#[0-9]+|#[xX][0-9a-fA-F]+|[A-Za-z][A-Za-z0-9]*);")


def decode_entities(text: str) -> str:
    """`text` with each complete character reference (`&gt;`, `&amp;`, `&#62;`, `&#x3E;`) replaced by the
    character it stands for, in one pass (`&amp;gt;` becomes `&gt;`, not `>`); anything else is left as written.

    Spans are stored as a reader sees the text: a fact read from a Godot class page's XML quotes "Debug > Visible
    Collision Shapes", which the file itself holds as `Debug &gt; Visible Collision Shapes`. Checking a span
    against raw XML (or other entity-escaped text) compares it with this, the source decoded; the span itself is
    never decoded."""
    if "&" not in (text or ""):
        return text or ""
    return _ENTITY.sub(lambda m: html.unescape(m.group(0)), text)


class _Haystack:
    """A source text, normalised once, that spans are looked up in. Besides the text as it is:

    - PDF text layers break words across lines with a hyphen. "Character-\\nBody2D" is found as "CharacterBody2D",
      and a hyphenated compound split at its hyphen ("well-\\nknown") as "well-known".
    - Pages read by vision are Markdown; a quote is found with or without the Markdown marks (`_strip_markdown`).
    - Raw XML (a Godot class page) escapes `<`, `>` and `&` as `&lt;`, `&gt;`, `&amp;`, while a span quotes the
      text as read (`decode_entities`): a source holding character references is also looked up decoded. Only
      the source is decoded, so a span must still match the text verbatim, character for character, once it is."""

    def __init__(self, text: str):
        text = text or ""
        texts = [text]
        decoded = decode_entities(text)
        if decoded != text:
            texts.append(decoded)
        self.forms = set()
        for t in texts:
            joined = re.sub(r"(\w)-[ \t]*\r?\n[ \t]*(\w)", r"\1\2", t)
            kept = re.sub(r"(\w)-[ \t]*\r?\n[ \t]*(\w)", r"\1-\2", t)
            self.forms |= {normalise(x) for x in (t, joined, kept)}
            self.forms |= {normalise(_strip_markdown(x)) for x in (t, joined, kept)}

    def has(self, normalised_span: str) -> bool:
        return bool(normalised_span) and any(normalised_span in f for f in self.forms)


def _clean_span(span: str) -> str:
    s = normalise(span)
    s = s.strip(" '")
    s = re.sub(r"^(\.\.\.\s*)+|(\s*\.\.\.)+$", "", s)       # a leading or trailing ellipsis just marks a cut
    return s.strip(" '.,;:!?")


def span_problem(span: str, source: "_Haystack | str") -> str | None:
    """Why a quoted span can't be accepted as coming from `source`, or None if it can. The reason strings are the
    keys you'll see in a report's `dropped_by_reason`.

    A span found in the text is accepted even if it contains "..." (code quotes do: `func sum(...args)`,
    `[...items]`, `tuple[int, ...]`). Only a span that is NOT found and contains "..." is "span elides text"."""
    hay = source if isinstance(source, _Haystack) else _Haystack(source)
    s = _clean_span(span)
    if not s:
        return "no span"
    if len(s) < MIN_SPAN_CHARS:
        return "span too short"
    if hay.has(s):
        return None
    md = _clean_span(_strip_markdown(span))
    if len(md) >= MIN_SPAN_CHARS and hay.has(md):
        return None
    if "..." in s:
        return "span elides text"
    return "span not in text"


def _context_around(text: str, span: str, width: int = CONTEXT_CHARS) -> str:
    """The text around the place `span` was quoted from, for the verifier: about `width` characters each side
    (whitespace evened out, cuts marked with …), led by the nearest Markdown heading above it if that isn't
    already in view. '' when the span can't be located."""
    text = text or ""
    words = [w for w in re.findall(r"\S+", span or "") if w.strip(".…'\"")]
    m = None
    if words:
        words[0], words[-1] = words[0].lstrip(".…'\""), words[-1].rstrip(".…'\",;:!?")
        words = [w for w in words if w]
        if words:
            m = re.search(r"\s+".join(map(re.escape, words)), text, re.I)
    if m is None:
        # Not found as written (quote marks, dashes or Markdown differ): show the normalised text around it.
        flat = normalise(text)
        s = _clean_span(span)
        i = flat.find(s) if s else -1
        if i < 0:
            return ""
        a, b = max(0, i - width), min(len(flat), i + len(s) + width)
        return ("…" if a else "") + flat[a:b] + ("…" if b < len(flat) else "")
    a, b = max(0, m.start() - width), min(len(text), m.end() + width)
    if a:                                               # start and end on word boundaries
        sp = re.search(r"\s", text[a:m.start()])
        a = a + sp.end() if sp else a
    if b < len(text):
        sp = list(re.finditer(r"\s", text[m.end():b]))
        b = m.end() + sp[-1].start() if sp else b
    excerpt = ("…" if a else "") + re.sub(r"\s+", " ", text[a:b]).strip() + ("…" if b < len(text) else "")
    heads = re.findall(r"^[ \t]{0,3}#{1,6}[ \t]+(.+?)[ \t#]*$", text[:a], re.M)
    return f"(under the heading \"{heads[-1].strip()}\") {excerpt}" if heads else excerpt


def _s(x) -> str:
    """A field as a stripped string ('' for missing, lists and objects)."""
    if x is None or isinstance(x, (dict, list, tuple, set)):
        return ""
    return str(x).strip()


def _cut(s: str, limit: int) -> str:
    """Text for a prompt, cut visibly when it's too long."""
    s = s or ""
    return s if len(s) <= limit else s[: limit - 40] + "\n…[cut: " + str(len(s) - limit + 40) + " more characters]"


# ====================================================================================== asking for JSON


_JSON_SCALAR = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?|true|false|null")
_JSON_OPEN = re.compile(r"[\[{]")
_REPAIR_TRIES = 20


def _repair_json(text: str, start: int):
    """For a JSON array or object at `start` that doesn't parse: `(value, end, how)`. `value` is everything up to
    its last complete item, closed off; `end` is where the broken JSON stopped; `how` is "cut off" (the text ended
    inside it: a reply that ran out of tokens) or "malformed" (it closed, but had an error such as a trailing
    comma). None when the text at `start` isn't JSON at all (prose with a bracket in it).

    Only cuts that keep whole items are used: between the values of the outer array or object, or between the items
    of an array directly inside an outer object (`{"facts": [...]}`). A half-written item is left out, never kept
    with its last fields missing."""
    stack: list[str] = []
    expect_key = False
    cuts: list[tuple[int, str]] = []
    n, i, how = len(text), start, "cut off"

    def mark(pos: int):
        if len(stack) == 1 or (len(stack) == 2 and stack == ["{", "["]):
            cuts.append((pos, "".join("]" if c == "[" else "}" for c in reversed(stack))))

    while i < n:
        ch = text[i]
        if ch in " \t\r\n":
            i += 1
        elif ch in "[{":
            if stack and stack[-1] == "{" and expect_key:
                return None                     # a bracket where a key should be
            stack.append(ch)
            expect_key = ch == "{"
            i += 1
            mark(i)
        elif ch in "]}":
            if not stack or stack[-1] != ("[" if ch == "]" else "{"):
                return None
            stack.pop()
            i += 1
            if not stack:
                how = "malformed"
                break
            expect_key = False
            mark(i)
        elif ch == ",":
            expect_key = stack[-1] == "{"
            i += 1
        elif ch == ":":
            if stack[-1] != "{" or not expect_key:
                return None
            expect_key = False
            i += 1
        elif ch == '"':
            j = i + 1
            while j < n and text[j] != '"':
                j += 2 if text[j] == "\\" else 1
            if j >= n:
                break                           # cut off inside a string
            i = j + 1
            if not (stack[-1] == "{" and expect_key):
                mark(i)                         # a value (a key waits for its value)
        else:
            m = _JSON_SCALAR.match(text, i)
            if not m:
                return None
            if m.end() >= n:
                break                           # a number at the very end may be cut off too
            i = m.end()
            mark(i)
    for pos, closers in reversed(cuts[-_REPAIR_TRIES:]):
        try:
            return json.loads(text[start:pos] + closers), i, how
        except json.JSONDecodeError:
            continue
    return None


def _json_values(body: str) -> list[tuple[int, object, str | None]]:
    """Every top-level JSON array or object in `body`, in order, as (length, value, how): `how` is None for JSON
    that parsed as it is, else "cut off" / "malformed" (see `_repair_json`)."""
    dec, out, i = json.JSONDecoder(), [], 0
    while True:
        m = _JSON_OPEN.search(body, i)
        if not m:
            return out
        i = m.start()
        try:
            obj, end = dec.raw_decode(body, i)
            out.append((end - i, obj, None))
            i = end
            continue
        except json.JSONDecodeError:
            pass
        fixed = _repair_json(body, i)
        if fixed is None:
            i += 1
            continue
        obj, end, how = fixed
        out.append((end - i, obj, how))
        i = max(end, i + 1)


def _holds_items(obj) -> bool:
    return (isinstance(obj, dict) and bool(obj)) or (isinstance(obj, list) and any(isinstance(x, dict) for x in obj))


def _parse_json_reply(text: str) -> tuple[object, str | None]:
    """`parse_json_reply`, also saying whether the JSON had to be repaired ("cut off", "malformed" or None)."""
    fenced = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    for body in ([fenced.group(1)] if fenced else []) + [text]:
        found = _json_values(body)
        if found:
            # Prose can hold a bracketed thing before the real answer ("From the text [1], the facts are: [...]"):
            # prefer JSON that holds objects, then the longest.
            _, obj, how = max(found, key=lambda v: (_holds_items(v[1]), v[0]))
            return obj, how
    raise ValueError("no JSON array or object found")


def parse_json_reply(text: str):
    """The JSON in a teacher reply (fenced or not, with or without prose around it). When there are several
    bracketed things, the one holding objects wins, then the longest, so a citation like "[1]" in the prose
    doesn't hide the answer. When the reply was cut off part-way (it ran out of tokens) or has a small error such
    as a trailing comma, its complete items are kept and closed off: `[a, b, {"subj` gives `[a, b]` and
    `{"facts": [a, {"subj` gives `{"facts": [a]}`. Raises ValueError when there is no JSON at all."""
    return _parse_json_reply(text)[0]


_REPAIRED = {"cut off": "was cut off (it may have run out of tokens)", "malformed": "had broken JSON"}


def ask_json_or_none(teacher, prompt: str, system: str | None = None, report: dict | None = None, stage: str = "",
                     retries: int = 1, **chat_kw):
    """Ask the teacher for JSON. Returns the parsed value, or None when the teacher never produced JSON (after
    `retries` follow-ups quoting the parse error); that is recorded in `report["errors"]`. A reply that was cut
    off or slightly broken is used for its complete items (`parse_json_reply`), and that is recorded too
    (`counts["teacher replies cut off (complete items kept)"]` and a note).

    Transport problems (the teacher is unreachable, or answers with an HTTP error) raise `TeacherError`: the caller
    decides whether one failed call should stop the whole job."""
    rep = _report(report)
    msgs = ([{"role": "system", "content": system}] if system else []) + [{"role": "user", "content": prompt}]
    last = None
    for _ in range(retries + 1):
        text = teacher.chat(msgs, **chat_kw)
        try:
            obj, how = _parse_json_reply(text)
        except ValueError as e:
            last = e
            msgs = msgs + [{"role": "assistant", "content": text},
                           {"role": "user", "content": f"That wasn't valid JSON ({e}). Reply with only the JSON."}]
            continue
        if how:
            _count(rep, f"teacher replies {how} (complete items kept)")
            _note(rep, f"{stage or 'teacher'}: the teacher's reply {_REPAIRED[how]}; only its complete items were kept")
        return obj
    _error(rep, stage or "teacher", TeacherError(f"the teacher didn't return JSON: {last}"))
    _count(rep, "teacher replies that weren't JSON")
    return None


def _reply_budget(teacher, needed: int, rep: dict, what: str) -> int:
    """`max_tokens` for a call expected to need about `needed` reply tokens. Never below the teacher's own
    `max_tokens` (a larger setting you chose is kept), and at most MAX_REPLY_TOKENS unless your setting is higher.
    When `needed` is over that cap, the call still goes ahead; a note (once per kind of call, `what`) and a count
    say so, since its replies may come back cut off: ask for fewer items per call."""
    if teacher is None:
        return needed
    own = int(getattr(teacher, "max_tokens", 0) or 0)
    cap = max(own, MAX_REPLY_TOKENS)
    if needed > cap:
        _count(rep, "calls needing more reply tokens than the cap")
        head = f"{what}: a call needs about"
        if not any(n.startswith(head) for n in rep["notes"]):
            _note(rep, f"{head} {needed} reply tokens but asks for {cap} (the cap); if its replies come back cut "
                       f"off, ask for fewer items per call")
    return max(own, min(MAX_REPLY_TOKENS, needed))


class _Calls:
    """Teacher calls made in a loop (one per piece, page, batch…). A call that fails is recorded and skipped, so one
    bad moment doesn't lose a long job. But if the first GIVE_UP_AFTER calls all fail and none has worked, the
    teacher is unreachable rather than unlucky: the first error is raised at once instead of failing every page in
    turn. `check()` at the end raises it too if every call failed."""

    GIVE_UP_AFTER = 3

    def __init__(self, teacher, rep: dict):
        self.teacher, self.rep = teacher, rep
        self.made = self.answered = 0
        self.first_error: TeacherError | None = None

    def ask(self, prompt: str, system: str | None, stage: str, **kw):
        """`ask_json_or_none` through this loop's bookkeeping: the parsed JSON, or None (no teacher, a failed call,
        or a reply that wasn't JSON; each is recorded)."""
        if self.teacher is None:
            return None
        try:
            raw = ask_json_or_none(self.teacher, prompt, system=system, report=self.rep, stage=stage, **kw)
        except TeacherError as e:
            self.failed(stage, e)
            return None
        self.succeeded()
        return raw

    def succeeded(self):
        """Count a unit of work (made some other way, e.g. a nested function) that reached the teacher."""
        self.made += 1
        self.answered += 1

    def failed(self, stage: str, err: TeacherError, record: bool = True):
        """Count a unit of work that couldn't reach the teacher (recorded in the report unless `record=False`, for an
        error a nested call already recorded); raises once the teacher looks unreachable."""
        self.made += 1
        if record:
            _error(self.rep, stage, err)
        self.first_error = self.first_error or err
        if self.answered == 0 and self.made >= self.GIVE_UP_AFTER:
            raise self.first_error

    def check(self):
        if self.made and not self.answered and self.first_error is not None:
            raise self.first_error


def as_list(obj, *keys: str) -> list:
    """A teacher's JSON reply as a list of items:

    - a list: the list itself;
    - an object with one of `keys` (e.g. `{"facts": [...]}`): what's under the first such key, where a lone object
      is one item and null, text or `{}` is no items;
    - an object without those keys that holds lists of objects under other names (`{"results": [{…}, {…}]}`):
      those lists, joined;
    - any other non-empty object: that object as the only item. A teacher that finds a single fact often returns
      it bare, and its own list fields (`aliases`, `expect`) are never mistaken for the items;
    - anything else (null, text, a number, `{}`): no items."""
    if isinstance(obj, list):
        return obj
    if not isinstance(obj, dict) or not obj:
        return []
    for k in keys:
        if k in obj:
            v = obj[k]
            if isinstance(v, list):
                return v
            return [v] if isinstance(v, dict) and v else []
    lists = [v for v in obj.values() if isinstance(v, list) and any(isinstance(x, dict) for x in v)]
    if lists:
        return [x for v in lists for x in v]
    return [obj]


# ====================================================================================== chunking


def chunk_text(text: str, size: int = CHUNK_CHARS, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Split text into pieces of at most `size` characters, each starting `overlap` characters before the previous
    one ended. Cuts are made at a paragraph break if there is one in the last 40% of the window, else at the end of
    a sentence, else at a space. Deterministic."""
    text = text or ""
    if not text.strip():
        return []
    if len(text) <= size:
        return [text]
    overlap = max(0, min(overlap, size // 2))
    chunks, start = [], 0
    while start < len(text):
        end = min(len(text), start + size)
        if end < len(text):
            window_from = start + int(size * 0.6)
            window = text[window_from:end]
            cut = -1
            for pat in (r"\n\s*\n", r"[.!?][\"')\]]?\s", r"\s"):
                ms = list(re.finditer(pat, window))
                if ms:
                    cut = window_from + ms[-1].end()
                    break
            if cut > start:
                end = cut
        chunks.append(text[start:end])
        if end >= len(text):
            break
        nxt = max(end - overlap, start + 1)
        # Start the next piece at a word boundary, not mid-word.
        m = re.search(r"\s", text[nxt:end])
        start = nxt + m.end() if m and nxt + m.end() < end else nxt
    return chunks


# ====================================================================================== facts from text

EXTRACT_SYSTEM = ("You pull atomic facts out of documents so they can be checked and taught to a model. You copy "
                  "quotes exactly, character for character, and you reply with JSON only.")

EXTRACT_PROMPT = Template("""List the facts in the text below that someone would want a model to know: specific names, numbers, versions, APIs, definitions, rules, procedures and dates. One fact per item, at most $max_facts.

For each fact give:
- "subject": the thing the fact is about, a short name as the text writes it
- "relation": a short verb phrase ("replaces", "defaults to", "is tightened to")
- "object": the value or the other thing
- "statement": one self-contained sentence stating the fact as a positive claim (put any negation inside it; name the subject instead of writing "it")
- "aliases": other names the text uses for the subject, or []
- "kind": "new" (specific to this document or recent), "update" (changes something older or commonly believed) or "terminology" (a name or a definition)
- "span": a quote copied EXACTLY from the text that shows the fact: no rewording, no ellipses, at most two sentences
- "confidence": 0 to 1, how plainly the text states it

Leave out opinions, examples and anything the text doesn't state outright.
$source_line
TEXT:
<<<
$text
>>>

Reply with JSON only: [{"subject": "...", "relation": "...", "object": "...", "statement": "...", "aliases": [], "kind": "new", "span": "...", "confidence": 0.9}]""")

VERIFY_SYSTEM = "You check claims against quotes. You are strict and you reply with JSON only."

VERIFY_PROMPT = Template("""For each numbered item: does the QUOTE support the CLAIM? Where a CONTEXT is given (the text around the quote in the document, sometimes with its section heading), read the quote in that context: a product, version or name the context makes clear counts as stated. Answer "yes" only if everything the claim says is stated in the quote or made clear by its context (names, numbers and versions must match). Otherwise answer "no".

$items

Reply with JSON only: a list with one "yes" or "no" per item, in order, for example ["yes", "no"].""")


def _source_dict(source) -> dict:
    if source is None:
        return {"kind": "note"}
    if isinstance(source, str):
        return {"kind": "note", "ref": source}
    if isinstance(source, dict):
        d = {k: v for k, v in source.items() if k != "span"}
        d.setdefault("kind", "note")
        return d
    raise TypeError("source must be None, a name, or a dict like {'kind': 'pdf', 'ref': 'manual.pdf', 'page': 3}")


def _confidence(x, default: float) -> float:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return default
    return default if v != v else max(0.0, min(1.0, v))   # NaN → default


def _aliases(x) -> list[str]:
    if isinstance(x, str):
        x = [x]
    if not isinstance(x, (list, tuple)):
        return []
    out = []
    for a in x:
        a = _s(a)
        if a and a not in out:
            out.append(a)
    return out


def _clean_fact(item, hay: _Haystack, src: dict) -> tuple[dict | None, str | None]:
    """A teacher's fact item checked locally (no model call): (fact ready for Pack.add_facts, None) or
    (None, reason it was dropped)."""
    if not isinstance(item, dict):
        return None, "not an object"
    subject, relation, obj = _s(item.get("subject")), _s(item.get("relation")), _s(item.get("object"))
    statement = _s(item.get("statement"))
    if not statement:
        if not (subject and relation and obj):
            return None, "missing statement"
        statement = f"{subject} {relation} {obj}."
    span = _s(item.get("span") or item.get("quote"))
    problem = span_problem(span, hay)
    if problem:
        return None, problem
    kind = _s(item.get("kind")).lower()
    return {"subject": subject, "relation": relation, "object": obj, "statement": statement,
            "aliases": _aliases(item.get("aliases")), "kind": kind if kind in FACT_KINDS else "new",
            "source": {**src, "span": span}, "confidence": _confidence(item.get("confidence"), 0.85),
            "status": "proposed", "added_by": "teacher", "tags": []}, None


def _dedupe_key(f: dict) -> str:
    """Pack's fact_key (subject|relation|object), or the statement when a fact has none of those."""
    k = fact_key(f)
    return k if k.strip("|") else "statement:" + comparable(f.get("statement", ""))


def _merge_into(out: list[dict], keys: dict, f: dict, rep: dict, stage: str):
    """Add a fact unless one with the same key is there already (then its aliases are merged in, and the drop is
    recorded as a duplicate)."""
    k = _dedupe_key(f)
    if k in keys:
        kept = keys[k]
        for a in f.get("aliases") or []:
            if a not in kept["aliases"]:
                kept["aliases"].append(a)
        _drop(rep, "duplicate", stage, f)
        return
    keys[k] = f
    out.append(f)


def _yes_no(x) -> bool | None:
    if isinstance(x, dict):
        for k in ("supported", "answer", "verdict", "result"):
            if k in x:
                return _yes_no(x[k])
        return None
    if isinstance(x, bool):
        return x
    if isinstance(x, str):
        v = x.strip().lower()
        if v.startswith(("yes", "true", "supported")):
            return True
        if v.startswith(("no", "false", "unsupported", "not")):
            return False
    return None


def _yes_no_list(raw, n: int, rep: dict, stage: str) -> list | None:
    """The verifier's answers as a list of n True/False/None, or None if they can't be lined up with the items."""
    items = as_list(raw, "answers", "results", "items")
    if not items:
        return None
    if all(isinstance(x, dict) for x in items):    # [{"n": 2, "supported": "no"}, …]: line up by number
        by_n = {}
        for x in items:
            idx = x.get("n", x.get("item", x.get("index")))
            if isinstance(idx, int) and 1 <= idx <= n:
                by_n[idx] = _yes_no(x)
        if by_n:
            return [by_n.get(i) for i in range(1, n + 1)]
    if len(items) != n:
        _note(rep, f"{stage}: the verifier gave {len(items)} answers for {n} items; those facts are kept as unverified")
        return None
    return [_yes_no(x) for x in items]


def verify_facts(facts: list[dict], teacher, report: dict | None = None, stage: str = "verify") -> list[dict]:
    """The facts the teacher agrees are supported by their own `source.span`, asked in batches of VERIFY_BATCH.

    An answer of "no" drops the fact. When the verifier's answer is missing or can't be read, the fact is kept but
    tagged "unverified" with its confidence capped at 0.5, so it is visibly weaker when you review it.

    Called on its own, the verifier sees each quote and claim only. `facts_from_text` also shows it the text
    around each quote, so a claim that names the product or version from a heading isn't refused."""
    return _verify_facts(facts, teacher, _report(report), stage, None)


def _verify_facts(facts: list[dict], teacher, rep: dict, stage: str, contexts: list[str] | None) -> list[dict]:
    """`verify_facts`, with `contexts[i]` (the text around fact i's quote, or '') shown to the verifier."""
    kept = []
    for start in range(0, len(facts), VERIFY_BATCH):
        batch = facts[start:start + VERIFY_BATCH]
        lines = []
        for i, f in enumerate(batch, 1):
            line = (f"{i}. QUOTE: {json.dumps(f['source'].get('span', ''), ensure_ascii=False)}\n"
                    f"   CLAIM: {json.dumps(f['statement'], ensure_ascii=False)}")
            ctx = contexts[start + i - 1] if contexts else ""
            if ctx:
                line += f"\n   CONTEXT: {json.dumps(ctx, ensure_ascii=False)}"
            lines.append(line)
        answers = None
        try:
            raw = ask_json_or_none(teacher, VERIFY_PROMPT.substitute(items="\n".join(lines)), system=VERIFY_SYSTEM,
                                   report=rep, stage=stage, temperature=0.0)
            answers = _yes_no_list(raw, len(batch), rep, stage) if raw is not None else None
        except TeacherError as e:
            _error(rep, stage, e)
        for i, f in enumerate(batch):
            a = answers[i] if answers else None
            if a is True:
                _count(rep, "verified")
                kept.append(f)
            elif a is False:
                _drop(rep, "not supported", stage, f)
            else:
                f["confidence"] = min(f.get("confidence", 0.5), 0.5)
                if "unverified" not in f["tags"]:
                    f["tags"].append("unverified")
                _count(rep, "unverified")
                kept.append(f)
    return kept


def facts_from_text(text: str, teacher, source=None, max_facts: int = 40, verify: bool = True,
                    report: dict | None = None, chunk_chars: int = CHUNK_CHARS,
                    overlap: int = CHUNK_OVERLAP) -> list[dict]:
    """Facts the teacher finds in `text`, each backed by a verbatim quote, ready for `Pack.add_facts`.

    - `source`: where the text came from: a name ("notes.md", recorded as a note), or a dict such as
      `{"kind": "pdf", "ref": "manual.pdf", "page": 3}`. Each fact's `source` is this plus its `span`.
    - `max_facts`: the most facts asked for per piece of text (long text is sent in ~6,000-character pieces that
      overlap). Any extra items the teacher returns anyway are dropped and recorded as "over max_facts".
    - `verify`: run the yes/no check on each quote (one cheap call per 20 facts), showing the verifier the text
      around each quote too. Off, every fact is "unverified".

    Facts whose quote isn't found in the text are dropped here without asking the teacher anything more. Facts that
    appear twice (same subject, relation and object, as `Pack` compares them) come back once, aliases merged. Each
    extraction call asks for enough reply tokens for `max_facts` facts (`EXTRACT_TOKENS_PER_FACT` each).
    """
    if teacher is None:
        raise ValueError("facts_from_text needs a teacher (e.g. Teacher.vision(model=...))")
    rep = _report(report)
    src = _source_dict(source)
    where = src.get("ref") or src.get("kind")
    if src.get("page") is not None:
        where = f"{where} p.{src['page']}"
    source_line = f"(Source: {where})\n" if src.get("ref") else ""
    chunks = chunk_text(text, chunk_chars, overlap)
    _count(rep, "chunks", len(chunks))
    out, keys = [], {}
    calls = _Calls(teacher, rep)
    for ci, chunk in enumerate(chunks, 1):
        stage = f"extract {where} piece {ci}/{len(chunks)}"
        prompt = EXTRACT_PROMPT.substitute(max_facts=max_facts, source_line=source_line, text=chunk)
        before = calls.answered
        raw = calls.ask(prompt, EXTRACT_SYSTEM, stage,
                        max_tokens=_reply_budget(teacher, EXTRACT_TOKENS_PER_FACT * max(1, max_facts) + 300, rep,
                                                 "extract"))
        if calls.answered == before:          # the call failed (recorded); go on with the next piece
            continue
        items = as_list(raw, "facts", "items")
        _count(rep, "proposed", len(items))
        for extra in items[max_facts:]:
            _drop(rep, "over max_facts", stage, extra)
        hay = _Haystack(chunk)
        candidates = []
        for item in items[:max_facts]:
            fact, why = _clean_fact(item, hay, src)
            if why:
                _drop(rep, why, stage, item)
            else:
                candidates.append(fact)
        if verify and candidates:
            contexts = [_context_around(chunk, f["source"]["span"]) for f in candidates]
            candidates = _verify_facts(candidates, teacher, rep, stage.replace("extract", "verify", 1), contexts)
        elif candidates:
            for f in candidates:
                f["confidence"] = min(f["confidence"], 0.5)
                f["tags"].append("unverified")
            _count(rep, "unverified", len(candidates))
        for f in candidates:
            _merge_into(out, keys, f, rep, stage)
    calls.check()
    rep["kept"] = len(out)
    return out


# ====================================================================================== PDFs


def _pdf_page_count(path: str) -> int:
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(path)
    try:
        return len(doc)
    finally:
        doc.close()


def _word_coverage(layer: str, reading: str) -> float | None:
    """The share of the text layer's words (counted with repeats, compared as `comparable` words) that the
    teacher's reading of the page also has; None when the layer has too few words to judge (a scan, a page number).
    Unlike comparing lengths, Markdown marks and figure descriptions the reader adds don't hide a cut-off reading."""
    have = Counter(comparable(layer).split())
    total = sum(have.values())
    if total < VISION_JUDGE_WORDS:
        return None
    got = Counter(comparable(reading).split())
    return sum(min(n, got[w]) for w, n in have.items()) / total


def pages_from_pdf(path: str | Path, teacher=None, use_vision: bool = True, report: dict | None = None,
                   dpi: int = 110, max_pages: int = 200) -> list[dict]:
    """Every page of a PDF as `{"page", "text", "read"}`, ready for `Pack.add_source` and `facts_from_pages`.

    With a teacher and `use_vision`, each page is rendered to a PNG and sent to the teacher to transcribe (so
    scans, tables and figures are read, not just the text layer); `read` is then "vision". Each reading may use
    PAGE_READ_TOKENS reply tokens (or the teacher's own max_tokens if that's more). If a reading holds less than
    VISION_MIN_COVERAGE (80%) of the words in the page's text layer, it was probably cut off: both are kept, the
    reading first (`read: "vision + text layer"`), and a note says so. If the call fails or comes back empty, the
    page's text layer is used instead (`read: "text layer"`) and the failure is recorded. After VISION_GIVE_UP
    failures in a row the teacher isn't asked again for this file (it probably can't see images), which is
    recorded too. Pages past `max_pages` are not read; how many is recorded."""
    rep = _report(report)
    path = str(path)
    if not os.path.isfile(path):
        raise FileNotFoundError(f"No such PDF: {path}")
    st = _strands()
    name = Path(path).name
    total = _pdf_page_count(path)
    if total > max_pages:
        _count(rep, "pages not read (over max_pages)", total - max_pages)
        _note(rep, f"{name}: read the first {max_pages} of {total} pages (max_pages={max_pages})")
    vision = teacher is not None and use_vision
    fails = 0
    pages = []
    for no, png, layer in st.pdf_pages(path, dpi=dpi, max_pages=max_pages):
        text, how = (layer or "").strip(), "text layer"
        if vision:
            url = "data:image/png;base64," + base64.b64encode(png).decode()
            try:
                seen = teacher.chat([{"role": "user", "content": [
                    {"type": "text", "text": st.READ_PAGE},
                    {"type": "image_url", "image_url": {"url": url}}]}], temperature=0.0,
                    max_tokens=max(int(teacher.max_tokens or 0), PAGE_READ_TOKENS)).strip()
                if seen:
                    fails = 0
                    cover = _word_coverage(text, seen)
                    if cover is not None and cover < VISION_MIN_COVERAGE:
                        text, how = seen + "\n\n" + text, "vision + text layer"
                        _note(rep, f"{name} p.{no}: the teacher's reading holds only {cover:.0%} of the words in the "
                                   f"page's text layer, so it was probably cut off; kept both")
                    else:
                        text, how = seen, "vision"
                else:
                    fails += 1
                    _note(rep, f"{name} p.{no}: the teacher's reading came back empty; used the text layer")
            except TeacherError as e:
                fails += 1
                _error(rep, f"read {name} p.{no} with vision (used the text layer)", e)
            if fails >= VISION_GIVE_UP:
                vision = False
                _note(rep, f"{name}: vision reading failed {fails} times in a row; the remaining pages use the text layer")
        _count(rep, {"vision": "pages read by vision", "text layer": "pages read from the text layer",
                     "vision + text layer": "pages read by vision and the text layer (reading looked cut off)"}[how])
        pages.append({"page": no, "text": text, "read": how})
    return pages


def facts_from_pages(pages: list[dict], teacher, source_name: str, max_facts: int = 40, verify: bool = True,
                     report: dict | None = None) -> list[dict]:
    """Facts from each page of a document (`[{"page", "text"}]`, e.g. from `pages_from_pdf`), each with source
    `{"kind": "pdf", "ref": source_name, "page": n, "span": …}`. Quotes are checked against the page they came
    from. Facts found on more than one page come back once (the first page's)."""
    rep = _report(report)
    out, keys = [], {}
    calls = _Calls(teacher, rep)
    for i, p in enumerate(pages, 1):
        text = (p.get("text") or "").strip()
        page_no = p.get("page", i)
        if not text:
            _count(rep, "empty pages")
            continue
        src = {"kind": "pdf", "ref": source_name, "page": page_no}
        if p.get("read"):
            src["read"] = p["read"]
        try:
            facts = facts_from_text(text, teacher, source=src, max_facts=max_facts, verify=verify, report=rep)
        except TeacherError as e:     # every piece of this page failed (already recorded)
            calls.failed(f"{source_name} p.{page_no}", e, record=False)
            continue
        calls.succeeded()
        for f in facts:
            _merge_into(out, keys, f, rep, f"{source_name} p.{page_no}")
    calls.check()
    rep["kept"] = len(out)
    return out


def facts_from_pdf(path: str | Path, teacher, use_vision: bool = True, max_facts: int = 40, verify: bool = True,
                   report: dict | None = None) -> tuple[list[dict], list[dict]]:
    """`pages_from_pdf` then `facts_from_pages`, in one call: returns (pages, facts). Keep the pages with
    `pack.add_source(name, pages)` so each fact's quote can be traced back to its page."""
    pages = pages_from_pdf(path, teacher, use_vision=use_vision, report=report)
    return pages, facts_from_pages(pages, teacher, Path(path).name, max_facts=max_facts, verify=verify, report=report)


# ====================================================================================== behaviours from chats


def _by_chat(episodes: list[dict]) -> dict[str, list[dict]]:
    """Episodes grouped by chat id, in order (turn numbers only mean something within one chat)."""
    groups: dict[str, list[dict]] = {}
    for e in episodes:
        groups.setdefault(str(e.get("chat") or ""), []).append(e)
    return groups


def _behaviour(system, turns, accepted: str, rejected, feedback, e: dict, chat: str) -> dict:
    return {"system": system, "turns": [[r, t] for r, t in turns], "accepted": accepted, "rejected": rejected,
            "feedback": feedback or None, "weight": SIGNAL_WEIGHT.get(e.get("signal"), 1.0),
            "source": {"kind": "chat", "ref": chat, "turn": e.get("turn"), "model": e.get("model"),
                       "signal": e.get("signal")},
            "tags": []}


def behaviours_from_episodes(episodes: list[dict], report: dict | None = None) -> list[dict]:
    """behaviours.jsonl records from Vision capture episodes (`periscope.trace/1`, e.g. `strands.read_capture`).
    No teacher is needed.

    - Every accepted answer becomes a behaviour: the conversation before it (`turns`), the answer (`accepted`),
      weighted by how clearly it was accepted (explicit 1.5, goal_complete 1.2, followup 1.0, moved_on 0.5).
    - Every corrected answer followed by an accepted one becomes a pair, asked the way the corrected turn was:
      `accepted` is the answer the person took, `rejected` the one they corrected, `feedback` what they said.

    Status is left for `Pack.add_behaviours(…, by=…)` to set: by="vision" (or "user") confirms them, any other
    `by` proposes them for review."""
    rep = _report(report)
    st = _strands()
    out = []
    for chat, eps in _by_chat(episodes).items():
        for e in eps:
            verdict = e.get("verdict", "unrated")
            if verdict != "accepted":
                _count(rep, f"episodes not accepted ({verdict})")
                continue
            answer = _s(e.get("response"))
            if not answer:
                _drop(rep, "empty accepted answer", f"chat {chat} turn {e.get('turn')}", e)
                continue
            system, turns = st.episode_turns(e)
            out.append(_behaviour(system, turns, answer, None, e.get("feedback"), e, chat))
        for rej, chosen in st.preference_pairs(eps):
            stage = f"chat {chat} turns {rej.get('turn')}→{chosen.get('turn')}"
            answer, wrong = _s(chosen.get("response")), _s(rej.get("response"))
            if not answer:
                _drop(rep, "empty accepted answer", stage, chosen)
                continue
            system, turns = st.episode_turns(rej)
            rec = _behaviour(system, turns, answer, wrong or None, rej.get("feedback"), chosen, chat)
            rec["source"]["corrected_turn"] = rej.get("turn")
            out.append(rec)
            _count(rep, "correction pairs")
    _count(rep, "behaviours", len(out))
    return out


# ====================================================================================== facts from corrections

CLASSIFY_SYSTEM = ("You review chats where a person corrected an AI model, and decide what each correction was "
                   "about. You reply with JSON only.")

CLASSIFY_PROMPT = Template("""A person asked a model something, didn't accept its answer, said why, and then accepted a later answer.

THE PERSON'S QUESTION:
<<<
$question
>>>

THE ANSWER THEY CORRECTED:
<<<
$rejected
>>>

THE PERSON'S FEEDBACK:
<<<
$feedback
>>>

THE ANSWER THEY ACCEPTED:
<<<
$accepted
>>>

Was the correction about a FACT (the model said something untrue or out of date: a wrong name, number, version, API, signature or date) or about BEHAVIOUR (style, length, format, tone or approach)?

If FACT, give each corrected fact as it now stands, as a positive claim, with "span": a quote copied exactly from THE PERSON'S FEEDBACK or THE ANSWER THEY ACCEPTED that shows it. If BEHAVIOUR, give "facts": [].

Reply with JSON only: {"type": "FACT" or "BEHAVIOUR", "reason": "one sentence", "facts": [{"subject": "...", "relation": "...", "object": "...", "statement": "...", "aliases": [], "span": "..."}]}""")


def facts_from_episodes(episodes: list[dict], teacher, report: dict | None = None) -> list[dict]:
    """Facts from the corrections in Vision capture episodes. For each corrected answer that has feedback and an
    accepted successor, the teacher decides whether the model got a FACT wrong or the person wanted a different
    BEHAVIOUR. For facts, it states the corrected fact (kind "update", source the chat), quoting the feedback or
    the accepted answer; the quote is checked locally like any other span.

    `report["corrections"]` lists every correction looked at with the teacher's call on it, so behaviour-type
    corrections can be followed up with `behaviours_from_episodes`. Corrections without feedback are skipped and
    counted."""
    if teacher is None:
        raise ValueError("facts_from_episodes needs a teacher (behaviours_from_episodes doesn't)")
    rep = _report(report)
    rep.setdefault("corrections", [])
    st = _strands()
    out, keys = [], {}
    calls = _Calls(teacher, rep)
    for chat, eps in _by_chat(episodes).items():
        for rej, chosen in st.preference_pairs(eps):
            stage = f"chat {chat} turn {rej.get('turn')}"
            feedback = _s(rej.get("feedback"))
            if not feedback:
                _count(rep, "corrections without feedback (skipped)")
                continue
            _, turns = st.episode_turns(rej)
            question = next((t for r, t in reversed(turns) if r == "user"), "")
            accepted = _s(chosen.get("response"))
            prompt = CLASSIFY_PROMPT.substitute(question=_cut(question, 2000), rejected=_cut(_s(rej.get("response")), 3000),
                                                feedback=_cut(feedback, 1500), accepted=_cut(accepted, 3000))
            before = calls.answered
            raw = calls.ask(prompt, CLASSIFY_SYSTEM, stage)
            if calls.answered == before:      # the call failed (recorded)
                continue
            if isinstance(raw, list) and len(raw) == 1 and isinstance(raw[0], dict):
                raw = raw[0]
            kind = _s(raw.get("type") or raw.get("classification")).upper() if isinstance(raw, dict) else ""
            # The leading word decides: "BEHAVIOUR (not a FACT)" is a behaviour, "NOT FACT" is unclear.
            m = re.match(r"\W*(FACT(?:UAL)?|BEHAVIOU?R(?:AL)?)\b", kind)
            typ = "unclear" if not m else "FACT" if m.group(1).startswith("FACT") else "BEHAVIOUR"
            rep["corrections"].append({"chat": chat, "turn": rej.get("turn"), "accepted_turn": chosen.get("turn"),
                                       "type": typ, "reason": _s(raw.get("reason")) if isinstance(raw, dict) else ""})
            _count(rep, f"corrections: {typ}")
            if typ != "FACT":
                continue
            hay = _Haystack(feedback + "\n" + accepted)
            src = {"kind": "chat", "ref": chat, "turn": chosen.get("turn"),
                   "model": chosen.get("model") or rej.get("model"), "corrected_turn": rej.get("turn")}
            for item in as_list(raw.get("facts"), "facts"):
                fact, why = _clean_fact(item, hay, src)
                if why:
                    _drop(rep, why, stage, item)
                    continue
                fact["kind"] = "update"
                fact["confidence"] = min(fact["confidence"], 0.8)
                _merge_into(out, keys, fact, rep, stage)
    calls.check()
    rep["kept"] = len(out)
    return out
