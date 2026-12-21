"""Export knowledge packs as a private training set for an outside LoRA trainer (Unsloth, TRL, axolotl…).

    from periscope.packs import PackStore
    from periscope.packs.train_export import export_training

    manifest = export_training(["godot-4", "game-feel"], "~/_lora/godot-data", store=PackStore(),
                               replay="~/general-chats.jsonl", system="You are a Godot 4 expert.")
    print(manifest["counts"]["train_rows"], manifest["dropped"]["by_reason"])

What lands in the folder:

- `train.jsonl`: one chat per line, `{"messages": [{"role": "system"?}, {"role": "user"}, …, {"role": "assistant"}],
  "source": {…}, "weight": w}`. The examples are the ones Periscope's own compile trains on
  (`compile_lora.examples_from_pack`), so an adapter trained elsewhere learns from the same data: confirmed
  behaviours (multi-turn ones keep every turn) and confirmed facts as short questions and answers. Facts held out as
  controls never come in (examples_from_pack leaves them out, and the same fact in another exported pack is left out
  too). With `holdout=True` the export also leaves out the rows that repeat a test's question (see below), so the
  manifest's `examples_from` says how many rows that took.
- `prefs.jsonl` (with `prefs=True`): `{"prompt": [messages], "chosen": [assistant], "rejected": [assistant]}` from
  every behaviour that has a rejected answer, for DPO/ORPO. This is TRL's conversational preference format.
- `heldout.json`: what was kept out and why: every probe in tests/probes.jsonl (question and expected answers), the
  regression questions, the control facts (tests_build.pack_controls), copies of a control fact found in other
  packs, and each example dropped because it overlaps one of them, with the test it matched. That keeps a later score
  of the adapter fair.
- `dropped.jsonl`: every example left out, one per line, with the reason (nothing is cut without a record).
- `manifest.json`: format `training-export/1`: the packs (key, id, name, version, licence, personal copy or not,
  and the titles of the books it holds), counts per kind of example (and how many rows each fact got), drop counts
  by reason, the weighting and order rules, replay mix, length stats, a sha256 of every other file, and
  `private: true` with a plain sentence when any pack holds text from books you own. `books` lists those books once
  per pack ({"title", "author" when known, "pack"}: pack.json's personal_copies, which name a book once per source
  document, deduplicated), `book_count` counts the different books across all packs, and `books_untitled` names the
  packs that hold personal copies but list no title, so a consent screen can name what goes where. The manifest
  stays on your machine.

Every row of train.jsonl and prefs.jsonl has the same keys with the same types, and no value is ever null, so
loaders that fix one schema from the first block of the file (Hugging Face datasets reads JSON in 10 MB blocks and
casts every later block to the first one's types) read the whole file. `source` is `{pack, pack_id, kind, id,
detail, copy, copies}`, all text except the two whole numbers: kind is "behaviour", "fact" or "replay"; detail is
"godot-verified", "godot-failed", "godot-unchecked" or "plain" for a behaviour, "question" or "statement, asked by
subject" / "statement, asked by completion" for a fact, and the file name for replay (whose pack and pack_id are "").

The order of train.jsonl: behaviours Godot has passed first (`godot.ok` true; or `source.kind` "godot" with no
`godot` verdict at all, an older record of godot.verified_behaviours, which only adds passing scripts), then the other
behaviours (a Godot task Godot never ran, `godot.ok` null, is one of these), then facts, then behaviours whose
accepted answer Godot rejected (you confirmed them, so they're kept, but a warning names them). Each group is
shuffled with `seed`. A behaviour's weight is honoured by repeating it: `round(weight)` copies (halves round up), at
least 1 and at most `MAX_COPIES`, spread through its group; `weight` in each row is the pack's weight, for reference
only, since the repetition has already applied it. `max_examples` keeps rows in that same priority order (every
first copy in a group, then that group's extra copies, and only then the next group) and lists what it cut; a row's
`copies` then counts the copies actually written.

A fact statement has no question of its own, so it is asked for: "What should I know about <subject>?" (one of a few
fixed wordings, picked by a hash of the text) when the fact has a subject, else "Complete this statement: <first
half>…". A fact with a subject and no usage items already gets "What should I know about <subject>?" from
examples_from_pack, so its statement is asked for by completion instead: such a fact always gets exactly those two
rows. The manifest records how many of each, and how many rows each fact got.

Overlap with the tests (dropped when `holdout=True`, the default). Texts are compared as lower-case words
(extract.comparable): the same text; one containing the other when the shorter is at least 24 characters; 75% or
more of the test text's word 4-grams appearing in the training text; for a user message, also the message being part
of the test text, or 75% of the message's 4-grams appearing in it. For a short question 75% means nearly all of it:
"What is the capital of Spain?" doesn't overlap "What is the capital of France?" (two of three 4-grams), so a one-word
difference keeps a different question. Which comparisons count depends on the test:

- A probe about a fact that isn't a control: a user message that repeats its question (any of the comparisons), or an
  assistant message that quotes the whole question (same or containing). Training on the fact itself is the point,
  so its statement and answers are never treated as leakage, and a prompt this export wrote from a fact's own
  statement isn't compared with probes. A cloze probe ("… ____ …") counts only against texts that have a blank
  too, compared without its "Fill in the blank:" instruction and with the blank kept as a word: a cloze is made from
  its fact's statement, so any other rule would drop the statement (longer statements first). The probes' expected answers aren't searched for: they are the key
  terms the training is meant to teach.
- A regression question (general questions whose answers must not change): every comparison, for user and assistant
  messages alike (an answer only by sameness, containment or the 4-gram share).
- A control fact (never trained on): its statement, each control probe's question, and each control cloze with its
  blank filled in by an expected answer (without its instruction, so it reads as the statement), in any message. A row is also dropped when an answer gives a control probe's
  expected answer (or the fact's object) as whole words while the conversation names the control's subject or object
  (the whole name, or at least half of its longer words), outside that answer: that is the control fact said in other
  words.

System prompts aren't compared (one is often shared by every row).

Replay: an optional JSONL of general chats (`{"messages": […]}`, or ShareGPT `{"conversations": […]}`) mixed in so
the adapter forgets less. `replay_ratio` is the share of train.jsonl that is replay (0.2 = one replay chat per four
pack rows). The file is read once to find where its lines start; then lines are drawn in an order set by the seed and
only those are parsed and checked, until enough chats are found, so a large file costs time and memory for the
chats used, not for its size. Chats are never repeated and are spread evenly through train.jsonl; the manifest
counts the lines never read. If there are too few, all are used and the ratio reached is recorded.

Packs built from personal copies of books (books.holds_personal_copies) may be exported, for your own private
training only: the manifest says so. Nothing here sends data anywhere; it writes files to `out_dir`.

Formats (`fmt=`, see `formats()`): "messages" (default), "sharegpt" (`conversations` of `from`/`value`) and
"alpaca" (`instruction`/`input`/`output`/`system`; Alpaca has no turns, so a multi-turn behaviour's earlier turns are
written into `input` as text: use messages or sharegpt to keep them as turns).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import tempfile
from array import array
from pathlib import Path

from .augment import EXCLUDE_CONTAINS_MIN
from .extract import _report, comparable
from .pack import Pack, PackStore, now_iso

FORMAT = "training-export/1"
HELDOUT_FORMAT = "training-export-heldout/1"
TRAIN_FILE, PREFS_FILE, HELDOUT_FILE, DROPPED_FILE, MANIFEST_FILE = (
    "train.jsonl", "prefs.jsonl", "heldout.json", "dropped.jsonl", "manifest.json")
MAX_COPIES = 4               # a behaviour is never repeated more than this, whatever its weight (capped ones are listed)
REPLAY_RATIO = 0.2           # default share of train.jsonl that is replay, when a replay file is given
NGRAM = 4                    # overlap is measured on word 4-grams, as tests_build measures leakage
OVERLAP_SHARE = 0.75         # this share of a test text's 4-grams found in a training text counts as overlap
CONTAIN_MIN_CHARS = EXCLUDE_CONTAINS_MIN   # containment counts only for texts at least this long (normalised)
LONG_ROW_TOKENS = 1024       # rows longer than this are counted (Unsloth's Qwen4 guide reportedly starts at 1,024)
PRIVATE_NOTE = "For your own private training only; contains text from books you own."
PRIVATE_NOTE_NO_TEXT = ("For your own private training only: made with packs built from books you own, although none "
                        "of their text is in these files this time (they had no confirmed facts or behaviours to "
                        "export yet).")
LOCAL_NOTE = "Written to this folder only; nothing was uploaded anywhere."
SOURCE_NOTE = ("Built from compile_lora.examples_from_pack: the same examples Periscope's own compile trains on.")
PLAIN = "plain"              # source.detail of a behaviour Godot has nothing to say about

SUBJECT_PROMPTS = ("What should I know about {subject}?", "Tell me about {subject}.", "What's true about {subject}?")
COMPLETE_PROMPT = "Complete this statement: {start} …"

# Priority groups, in the order they are written and kept.
TIER_GODOT, TIER_BEHAVIOUR, TIER_FACT, TIER_GODOT_FAILED = 0, 1, 2, 3
TIER_NAMES = {TIER_GODOT: "Godot-verified behaviours", TIER_BEHAVIOUR: "other behaviours", TIER_FACT: "facts",
              TIER_GODOT_FAILED: "behaviours whose accepted answer Godot rejected"}
KINDS = ("behaviour_godot_verified", "behaviour", "fact_qa", "fact_statement", "behaviour_godot_failed", "replay")

FORMATS = {
    "messages": {
        "description": "Chat messages, OpenAI style: {'messages': [{'role': 'system'|'user'|'assistant', 'content'}]}. "
                       "TRL's SFTTrainer and DPOTrainer read it as conversational data (checked here with TRL 1.20 "
                       "on a tiny model); Unsloth and axolotl chat_template datasets take the same shape (from their "
                       "docs, not run here).",
        "train_keys": ["messages", "source", "weight"],
        "prefs_keys": ["prompt", "chosen", "rejected", "source", "weight"]},
    "sharegpt": {
        "description": "ShareGPT: {'conversations': [{'from': 'system'|'human'|'gpt', 'value'}]}; preferences add "
                       "'chosen' and 'rejected' as {'from': 'gpt', 'value'} (LLaMA-Factory's layout). For Unsloth's "
                       "standardize_sharegpt and axolotl/LLaMA-Factory sharegpt datasets (from their docs, not run "
                       "here).",
        "train_keys": ["conversations", "source", "weight"],
        "prefs_keys": ["conversations", "chosen", "rejected", "source", "weight"]},
    "alpaca": {
        "description": "Alpaca: {'instruction', 'input', 'output', 'system'} in every row ('system' is '' when a row "
                       "has none; LLaMA-Factory reads it, from its docs, not run here). Alpaca has no turns, so a "
                       "multi-turn behaviour's earlier turns are written into 'input' as text; use messages or "
                       "sharegpt to keep them as turns. Preferences have 'chosen' and 'rejected' in place of "
                       "'output'.",
        "train_keys": ["instruction", "input", "output", "system", "source", "weight"],
        "prefs_keys": ["instruction", "input", "system", "chosen", "rejected", "source", "weight"]},
}
_SHAREGPT_FROM = {"system": "system", "user": "human", "assistant": "gpt"}
_ROLE_ALIASES = {"user": "user", "human": "user", "assistant": "assistant", "gpt": "assistant", "model": "assistant",
                 "bot": "assistant", "system": "system"}
_BLANK = re.compile(r"_{2,}")
_BLANK_WORD = "xblankx"      # a cloze's blank, kept as a word when cloze texts are compared
# The instruction in front of a cloze ("Fill in the blank: …", as tests_build._local_cloze writes it): the sentence
# after it is what a training text is compared with, and what a control cloze is filled in.
_CLOZE_PREFIX = re.compile(r"^\s*(?:fill in the blanks?|complete (?:the|this) (?:sentence|statement))\s*[:.\-\u2013\u2014]?\s*",
                           re.IGNORECASE)


def formats() -> dict[str, dict]:
    """The formats train.jsonl and prefs.jsonl can be written in: name → description and the keys of each row."""
    return {k: {**v, "train_keys": list(v["train_keys"]), "prefs_keys": list(v["prefs_keys"])} for k, v in FORMATS.items()}


# ====================================================================================== small helpers


def _cut(s: str, n: int = 200) -> str:
    s = re.sub(r"\s+", " ", s or "").strip()
    return s if len(s) <= n else s[:n - 1] + "…"


def _unit(key: str) -> float:
    """A number in [0, 1) from a hash of `key` (the same key always gives the same number)."""
    return int(hashlib.sha256(key.encode("utf-8")).hexdigest()[:15], 16) / 16 ** 15


def _copies(weight: float) -> tuple[int, bool]:
    """How many times an example of this weight is written: round(weight), halves up, at least 1, at most
    MAX_COPIES. Returns (copies, capped)."""
    try:
        w = float(weight)
    except (TypeError, ValueError):
        w = 1.0
    if not math.isfinite(w):
        w = 1.0
    n = max(1, int(math.floor(w + 0.5)))
    return (MAX_COPIES, True) if n > MAX_COPIES else (n, False)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _write(path: Path, text: str):
    """Write a file atomically (a temp file in the same folder, then renamed over the old one)."""
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            f.write(text)
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _jsonl(rows) -> str:
    return "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)


def _personal_copy(pack: Pack) -> bool:
    """Whether the pack holds text from personal copies of books: books.holds_personal_copies when it imports,
    else the same rule read straight from pack.json (licence "personal-copy" or contains_personal_copies)."""
    try:
        from .books import holds_personal_copies
        return bool(holds_personal_copies(pack))
    except Exception:  # noqa: BLE001 — books unavailable: read pack.json ourselves
        meta = pack.meta if isinstance(pack.meta, dict) else {}
        return any(str(meta.get(k) or "").strip().lower() == "personal-copy" for k in ("license", "licence")) \
            or bool(meta.get("contains_personal_copies"))


def _book_key(title, author) -> tuple[str, str]:
    return " ".join(str(title or "").split()).casefold(), " ".join(str(author or "").split()).casefold()


def pack_books(pack: Pack) -> list[dict]:
    """The books `pack` holds personal copies of, once each, in pack.json order: [{"title", "author" (when known)}]
    from its personal_copies (books.mark_personal_copy lists a book once per source document, so the same book read
    from an EPUB and from photos is listed twice there). Entries with no title are left out."""
    meta = pack.meta if isinstance(pack.meta, dict) else {}
    out, seen = [], set()
    for c in meta.get("personal_copies") or []:
        if not isinstance(c, dict) or not str(c.get("title") or "").strip():
            continue
        title = " ".join(str(c["title"]).split())
        author = " ".join(str(c.get("author") or "").split())
        key = _book_key(title, author)
        if key in seen:
            continue
        seen.add(key)
        out.append({"title": title, **({"author": author} if author else {})})
    return out


def books_of(packs) -> dict:
    """{"books": [{"title", "author"?, "pack"}] (each pack's books once, see pack_books), "book_count" (different
    books over all packs: the same title and author in two packs is one book), "books_untitled" (slugs of packs that
    hold personal copies but list no title)} for Pack objects `packs`."""
    books, untitled, distinct = [], [], set()
    for pack in packs:
        mine = pack_books(pack)
        for b in mine:
            books.append({**b, "pack": pack.slug})
            distinct.add(_book_key(b["title"], b.get("author")))
        if not mine and _personal_copy(pack):
            untitled.append(pack.slug)
    return {"books": books, "book_count": len(distinct), "books_untitled": untitled}


def _resolve(packs, store) -> list[tuple[str, Pack]]:
    """`packs` (a Pack, a key, "a,b", or a list of those) as [(key, Pack)], in order, each pack once."""
    items = [packs] if isinstance(packs, (str, Pack)) else list(packs or [])
    out, seen = [], set()
    for it in items:
        if isinstance(it, Pack):
            pairs = [(it.slug, it)]
        else:
            keys = [k.strip() for k in str(it).split(",") if k.strip()]
            if keys and store is None:
                store = PackStore()
            pairs = [(k, store.get(k)) for k in keys]
        for key, p in pairs:
            if p.id not in seen:
                seen.add(p.id)
                out.append((key, p))
    return out


def _source(pack: Pack | None, kind: str, sid, detail: str) -> dict:
    """The `source` of a row. Every row has the same keys with the same types and never a null (a replay row's pack
    is ""), so loaders that fix one schema from the first block of the file (Hugging Face datasets / Arrow) read it
    all."""
    return {"pack": str(pack.slug) if pack else "", "pack_id": str(pack.id) if pack else "", "kind": kind,
            "id": "" if sid is None else str(sid), "detail": str(detail), "copy": 1, "copies": 1}


# ====================================================================================== messages


def _godot_status(b: dict | None) -> str | None:
    """What Godot said about a behaviour's accepted answer: "verified", "failed", "unchecked" (made for Godot but not
    run through it, or skipped), or None (not a Godot behaviour)."""
    if not isinstance(b, dict):
        return None
    g = b.get("godot") if isinstance(b.get("godot"), dict) else None
    src = b.get("source") if isinstance(b.get("source"), dict) else {}
    if g is not None and g.get("ok") is False:
        return "failed"
    if g is not None and g.get("ok") is True and g.get("verified") is not False:
        return "verified"
    if src.get("kind") == "godot":
        if g is None:
            return "verified"      # Godot made it (verified_behaviours always records ok: true; an older record)
        return "unchecked"
    return "unchecked" if g is not None else None


def _role(t) -> str | None:
    """The chat role of a turn ([role, text]), or None when it isn't one we know."""
    if not (isinstance(t, (list, tuple)) and len(t) == 2) or t[0] is None:
        return None
    return _ROLE_ALIASES.get(str(t[0]).strip().lower())


def _turn_messages(turns, own_system: str | None = None, default_system: str | None = None) -> tuple[list[dict], str | None]:
    """Chat messages from a behaviour's turns, or ([], why not). The behaviour's own system prompt comes first: its
    `system` field and/or a system turn at the very start (joined by a blank line when it has two different ones);
    `default_system` is used only when it has neither."""
    turns = list(turns or [])
    own = [str(own_system).strip()] if (own_system or "").strip() else []
    if turns and _role(turns[0]) == "system":
        lead = str(turns[0][1] if turns[0][1] is not None else "").strip()
        if not lead:
            return [], "empty system prompt"
        if lead not in own:
            own.append(lead)
        turns = turns[1:]
    system = "\n\n".join(own) if own else (default_system or "").strip()
    msgs = [{"role": "system", "content": system}] if system else []
    for t in turns:
        r = _role(t)
        if r is None:
            role = t[0] if isinstance(t, (list, tuple)) and t else None
            return [], f"unknown role {role!r} in the conversation"
        if r == "system":
            return [], "a system message in the middle of the conversation"
        msgs.append({"role": r, "content": str(t[1] if t[1] is not None else "")})
    return msgs, None


def _check(msgs: list[dict]) -> str | None:
    """Why a chat can't be trained on, or None: every message must have text (an empty assistant turn above all),
    there must be a user message, and the conversation must end with a user message answered by the assistant."""
    if not msgs:
        return "no messages"
    for m in msgs:
        if not str(m.get("content") or "").strip():
            return {"assistant": "empty assistant turn", "user": "empty user turn"}.get(m["role"], "empty system prompt")
    body = [m for m in msgs if m["role"] != "system"]
    if any(m["role"] == "system" for m in msgs[1:]):
        return "a system message in the middle of the conversation"
    if not any(m["role"] == "user" for m in body):
        return "no user message"
    if body[-1]["role"] != "assistant":
        return "the conversation doesn't end with an assistant answer"
    if len(body) < 2 or body[-2]["role"] != "user":
        return "the conversation before the answer doesn't end with a user message"
    return None


def _doc_prompt(text: str, fact: dict | None, asked=frozenset()) -> tuple[str, str]:
    """A question for a fact statement that has none: (prompt, how) — "subject" or "completion". `asked` holds
    the prompts (comparable) the fact already has: when one of them is a subject wording (examples_from_pack asks
    "What should I know about <subject>?" for a fact without usage items), the statement is asked for by
    completion instead, so the fact isn't trained twice on one question. The wording depends only on the text and
    the pack, never on the seed, so two exports with different seeds hold the same pack rows."""
    subject = str((fact or {}).get("subject") or "").strip()
    if subject and not any(comparable(t.format(subject=subject)) in asked for t in SUBJECT_PROMPTS):
        i = int(_unit(f"doc:{text}") * len(SUBJECT_PROMPTS))
        return SUBJECT_PROMPTS[i].format(subject=subject), "subject"
    words = text.split()
    k = max(1, len(words) // 2)
    return COMPLETE_PROMPT.format(start=" ".join(words[:k])), "completion"


def _normalise_messages(raw) -> tuple[list[dict], str | None]:
    """A replay record's messages ({"messages": [{role, content}]} or {"conversations": [{from, value}]}) as chat
    messages, or ([], why not)."""
    if not isinstance(raw, dict):
        return [], "not a JSON object"
    items = raw.get("messages")
    keys = ("role", "content")
    if items is None and isinstance(raw.get("conversations"), list):
        items, keys = raw["conversations"], ("from", "value")
    if not isinstance(items, list) or not items:
        return [], "no messages"
    msgs = []
    for m in items:
        if not isinstance(m, dict):
            return [], "a message isn't an object"
        role = _ROLE_ALIASES.get(str(m.get(keys[0]) or "").strip().lower())
        content = m.get(keys[1])
        if role is None:
            return [], f"unknown role {m.get(keys[0])!r}"
        if not isinstance(content, str):
            return [], "a message's content isn't text"
        msgs.append({"role": role, "content": content})
    return msgs, None


# ====================================================================================== overlap with the tests


def _grams(words: list[str], n: int) -> set[tuple]:
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


def _cloze_body(question: str) -> str:
    """A cloze question without its instruction: "Fill in the blank: In Godot 4, ____ replaces X." -> "In Godot 4,
    ____ replaces X."."""
    return _CLOZE_PREFIX.sub("", question, count=1)


def _cloze_form(text: str) -> str:
    """A cloze text as comparable words with its blank kept as a word, so that only another text with a blank in the
    same place can match it (comparable alone would drop the blank and leave the fact's statement minus a word)."""
    return comparable(_BLANK.sub(f" {_BLANK_WORD} ", text))


# Which comparisons count for each kind of held-out text: (for a user message, for an assistant message). "made" is a
# prompt this export wrote itself from a fact's own statement ("Complete this statement: …"): it repeats no test's
# question, so only regression and control texts are compared with it. Rules in the module docstring.
_ALL = frozenset({"same", "contains", "share", "part", "prompt_share"})
_TEXT = frozenset({"same", "contains", "share"})
_QUOTE = frozenset({"same", "contains"})
_RULES = {
    "probe":         {"prompt": _ALL, "answer": _QUOTE, "made": frozenset()},
    "regression":    {"prompt": _ALL, "answer": _TEXT, "made": _QUOTE},
    "control":       {"prompt": _TEXT, "answer": _TEXT, "made": _TEXT},
    "control_probe": {"prompt": _ALL, "answer": _TEXT, "made": _TEXT},
}
_NEEDLE_REASON = {"probe": "overlaps a probe", "regression": "overlaps a regression question",
                  "control": "overlaps a control fact", "control_probe": "overlaps a control fact"}


class _Index:
    """Held-out texts (already comparable) with word n-gram indexes, so each training text is compared in detail only
    with the few it shares words with."""

    def __init__(self):
        self.items: list[dict] = []
        self.own: dict[int, dict] = {}      # n -> {gram of a needle with that n: {needle index}}
        self.all: dict[int, dict] = {}      # k -> {any k-gram of any needle: {needle index}}
        self._seen: set = set()

    def add(self, c: str, kind: str, ref: dict, label: str, short_ok: bool):
        words = c.split()
        if not words or (kind, c) in self._seen:
            return
        self._seen.add((kind, c))
        n = min(NGRAM, len(words))
        i = len(self.items)
        self.items.append({"c": c, "words": words, "n": n, "grams": _grams(words, n), "kind": kind, "ref": ref,
                           "label": label, "short_ok": short_ok})
        for g in self.items[-1]["grams"]:
            self.own.setdefault(n, {}).setdefault(g, set()).add(i)
        for k in range(1, NGRAM + 1):
            for g in _grams(words, k):
                self.all.setdefault(k, {}).setdefault(g, set()).add(i)

    def match(self, c: str, role: str) -> tuple[dict, str, float | None] | None:
        words = c.split()
        if not words or not self.items:
            return None
        tg = {n: _grams(words, n) for n in self.own}
        cand = set()
        for n, index in self.own.items():
            for g in tg[n]:
                cand |= index.get(g, set())
        k = min(NGRAM, len(words))
        mine = _grams(words, k)
        if role == "prompt":
            for g in mine:
                cand |= self.all.get(k, {}).get(g, set())
        padded = f" {c} "
        for i in sorted(cand):
            nd = self.items[i]
            rules = _RULES[nd["kind"]][role]
            if not rules:
                continue
            if c == nd["c"]:
                return nd, "same", None
            long_enough = len(nd["c"]) >= CONTAIN_MIN_CHARS or (nd["short_ok"] and len(nd["words"]) >= 2)
            if "contains" in rules and long_enough and f" {nd['c']} " in padded:
                return nd, "contains", None
            if "share" in rules and len(nd["words"]) >= NGRAM:
                share = len(nd["grams"] & tg[nd["n"]]) / len(nd["grams"])
                if share >= OVERLAP_SHARE:
                    return nd, "share", share
            if "part" in rules and len(c) >= CONTAIN_MIN_CHARS and padded in f" {nd['c']} ":
                return nd, "part", None
            if "prompt_share" in rules and len(words) >= NGRAM:
                share = len(mine & _grams(nd["words"], k)) / len(mine)
                if share >= OVERLAP_SHARE:
                    return nd, "prompt_share", share
        return None


class _Needles:
    """The held-out texts: probe and regression questions, control facts' statements, control probes' questions and
    their clozes filled in. A cloze question (one with a blank) is kept in its own index and compared only with
    training texts that have a blank too, with the blank kept as a word."""

    def __init__(self):
        self.plain = _Index()
        self.cloze = _Index()

    def add(self, text: str, kind: str, ref: dict, label: str, filled: bool = False):
        """Add a held-out text. The same text of the same kind twice (the built-in regression questions of two packs)
        is indexed once, under the first one's ref. `filled`: a cloze with its blank filled in (containment then
        counts from two words up, however short)."""
        if _BLANK.search(text or ""):
            self.cloze.add(_cloze_form(_cloze_body(text)), kind, ref, label, True)
        else:
            self.plain.add(comparable(text), kind, ref, label, filled)

    def __len__(self):
        return len(self.plain.items) + len(self.cloze.items)

    def match(self, text: str, role: str) -> tuple[dict, str, float | None] | None:
        """The first held-out text that `text` overlaps, as (needle, how, share): how is "same", "contains", "part",
        "share" or "prompt_share". `role`: "prompt" (a user message), "answer" (an assistant message) or "made" (a
        prompt this export wrote from a fact's statement). None when nothing overlaps."""
        hit = self.plain.match(comparable(text), role)
        if hit is None and _BLANK.search(text or ""):
            hit = self.cloze.match(_cloze_form(text), role)
        return hit


def _how(what: str, code: str, share: float | None, label: str) -> str:
    return {"same": f"{what} is the same as the {label}",
            "contains": f"{what} contains the {label}",
            "part": f"{what} is part of the {label}",
            "share": f"{what} has {share or 0:.0%} of the {label}'s word 4-grams",
            "prompt_share": f"{share or 0:.0%} of {what}'s word 4-grams are in the {label}"}[code]


_STOPWORDS = frozenset("a an the of in on at to for and or is are was be by with as from its it this that".split())


def _phrase_in(phrase: str, padded: str) -> bool:
    return bool(phrase) and f" {phrase} " in padded


class _ControlTerms:
    """Control facts said in other words. For each control fact: the answers a control probe expects (and the fact's
    object), and the names it is about (its subject and object). A row is caught when an assistant message gives one
    of those answers as whole words while the conversation, outside that answer, names one of the other names: the
    whole name, or at least half of its longer words (so "Which hex colour does the editor use?" names "editor theme
    colour")."""

    def __init__(self):
        self.items: list[dict] = []

    def add(self, fact: dict, expect, ref: dict):
        names = {}
        for key in ("subject", "object"):
            raw = str(fact.get(key) or "").strip()
            if comparable(raw):
                names.setdefault(comparable(raw), raw)
        answers = {}
        for raw in [*(expect or []), fact.get("object")]:
            raw = str(raw or "").strip()
            if comparable(raw):
                answers.setdefault(comparable(raw), raw)
        if names and answers:
            self.items.append({"names": names, "answers": answers, "ref": ref})

    def __len__(self):
        return len(self.items)

    @staticmethod
    def _named(name: str, padded: str) -> bool:
        if _phrase_in(name, padded):
            return True
        words = [w for w in name.split() if len(w) > 2 and w not in _STOPWORDS]
        if len(words) < 2:
            return False
        have = set(padded.split())
        return sum(1 for w in words if w in have) >= math.ceil(len(words) / 2)

    def match(self, texts: list[tuple[str, str]]) -> dict | None:
        """`texts`: [(role, text)] of a row (system prompts left out). {how, matched, message, text} for the first
        control fact the row gives away, or None."""
        if not self.items:
            return None
        comp = [(role, comparable(t)) for role, t in texts]
        whole = " " + " | ".join(c for _, c in comp) + " "
        for nd in self.items:
            for k, (role, c) in enumerate(comp):
                if role != "assistant":
                    continue
                for ans, ans_raw in nd["answers"].items():
                    if not _phrase_in(ans, f" {c} "):
                        continue
                    rest = re.sub(rf"(?<!\S){re.escape(ans)}(?!\S)", "|", whole)
                    for name, name_raw in nd["names"].items():
                        if name != ans and self._named(name, rest):
                            return {"how": (f"the answer gives the control fact's answer {ans_raw!r} and the "
                                            f"conversation names {name_raw!r}"),
                                    "matched": nd["ref"], "message": k, "text": _cut(texts[k][1])}
        return None


def _overlap(needles: _Needles, controls: _ControlTerms | None, msgs: list[dict], extra_answers=(),
             made_prompt: bool = False) -> dict | None:
    """Whether a chat overlaps the held-out tests: {reason, how, matched, message, text} for the first match, or None.
    User messages are compared as prompts (or as "made" prompts when `made_prompt`: the export wrote the prompt from
    a fact's own statement), assistant messages (and `extra_answers`, e.g. a rejected answer) as answers; the system
    prompt isn't compared (one system prompt is often shared by every row). Then the control facts' answers and names
    (_ControlTerms)."""
    texts = [(m["role"], m["content"]) for m in msgs if m["role"] != "system"] + [("assistant", a) for a in extra_answers]
    for k, (role, text) in enumerate(texts):
        how_role = ("made" if made_prompt else "prompt") if role == "user" else "answer"
        hit = needles.match(text, how_role)
        if hit:
            nd, code, share = hit
            what = "the prompt" if role == "user" else "the answer"
            return {"reason": _NEEDLE_REASON[nd["kind"]], "how": _how(what, code, share, nd["label"]),
                    "matched": nd["ref"], "message": k, "text": _cut(text)}
    hit = controls.match(texts) if controls is not None else None
    if hit:
        return {"reason": _NEEDLE_REASON["control"], **hit}
    return None


# ====================================================================================== formats


def _earlier_turns(body: list[dict]) -> str:
    """Earlier turns written out as text, for alpaca's input (alpaca has no turns)."""
    lines = [f"{'User' if m['role'] == 'user' else 'Assistant'}: {m['content']}" for m in body]
    return "Earlier in the conversation:\n" + "\n".join(lines)


def _alpaca_prompt(msgs: list[dict], stats: dict) -> dict:
    """instruction / input / system for alpaca, the same keys and types in every row: system is "" when there is
    none, and earlier turns go into input as text. (An optional "history" list would be null-typed in a block of
    single-turn rows, and Hugging Face datasets then refuses the first block that has one.)"""
    system = "\n\n".join(m["content"] for m in msgs if m["role"] == "system")
    body = [m for m in msgs if m["role"] != "system"]
    rec = {"instruction": body[-1]["content"], "input": ""}
    if body[:-1]:
        rec["input"] = _earlier_turns(body[:-1])
        stats["alpaca_turns_as_input"] = stats.get("alpaca_turns_as_input", 0) + 1
    rec["system"] = system
    return rec


def _format_train(row: dict, fmt: str, stats: dict) -> dict:
    msgs = row["messages"]
    if fmt == "messages":
        return {"messages": msgs, "source": row["source"], "weight": row["weight"]}
    if fmt == "sharegpt":
        return {"conversations": [{"from": _SHAREGPT_FROM[m["role"]], "value": m["content"]} for m in msgs],
                "source": row["source"], "weight": row["weight"]}
    rec = _alpaca_prompt(msgs[:-1], stats)
    return {"instruction": rec["instruction"], "input": rec["input"], "output": msgs[-1]["content"],
            "system": rec["system"], "source": row["source"], "weight": row["weight"]}


def _format_pref(p: dict, fmt: str, stats: dict) -> dict:
    if fmt == "messages":
        return {"prompt": p["prompt"], "chosen": [{"role": "assistant", "content": p["chosen"]}],
                "rejected": [{"role": "assistant", "content": p["rejected"]}], "source": p["source"], "weight": p["weight"]}
    if fmt == "sharegpt":
        return {"conversations": [{"from": _SHAREGPT_FROM[m["role"]], "value": m["content"]} for m in p["prompt"]],
                "chosen": {"from": "gpt", "value": p["chosen"]}, "rejected": {"from": "gpt", "value": p["rejected"]},
                "source": p["source"], "weight": p["weight"]}
    rec = _alpaca_prompt(p["prompt"], stats)
    return {**rec, "chosen": p["chosen"], "rejected": p["rejected"], "source": p["source"], "weight": p["weight"]}


# ====================================================================================== lengths


def _token_counter(path):
    """A function counting a chat's tokens, and how it counts: (fn(messages) -> int, method). `path` is a
    tokenizer.json (tokenizers), a Hugging Face tokenizer folder (transformers, with its chat template when it has
    one; else its tokenizer.json), or a GGUF (Periscope's tokenizer built from the GGUF's vocabulary)."""
    p = Path(str(path)).expanduser()
    if not p.exists():
        raise FileNotFoundError(f"no tokenizer at {p}")
    if p.is_file() and p.suffix.lower() == ".gguf":
        from ..gguf_io import GGUFFile
        from ..tokenizer import make_tokenizer
        tok = make_tokenizer(GGUFFile.open(str(p)))
        return (lambda msgs: sum(len(tok.encode(m["content"])) for m in msgs),
                "the GGUF's vocabulary (Periscope's tokenizer); message text only, without chat-template tokens")
    if p.is_dir():
        try:
            from transformers import AutoTokenizer
        except Exception:  # noqa: BLE001 — no transformers: fall back to the folder's tokenizer.json
            AutoTokenizer = None
        tok = None
        if AutoTokenizer is not None:
            try:
                tok = AutoTokenizer.from_pretrained(str(p), local_files_only=True)
            except Exception:  # noqa: BLE001 — not a folder transformers can read: try its tokenizer.json below
                if not (p / "tokenizer.json").is_file():
                    raise
        if tok is not None:
            if getattr(tok, "chat_template", None):
                def count(msgs):
                    ids = tok.apply_chat_template(msgs, tokenize=True)
                    if isinstance(ids, dict) or hasattr(ids, "keys"):
                        ids = ids["input_ids"]
                    return len(ids)
                return count, "transformers, with the tokenizer's chat template (every token the trainer sees)"
            return (lambda msgs: sum(len(tok.encode(m["content"], add_special_tokens=False)) for m in msgs),
                    "transformers (the folder has no chat template); message text only")
        if (p / "tokenizer.json").is_file():
            p = p / "tokenizer.json"
        else:
            raise ValueError(f"{p} has no tokenizer.json, and transformers isn't installed to read it")
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(str(p))
    return (lambda msgs: sum(len(tok.encode(m["content"], add_special_tokens=False).ids) for m in msgs),
            "tokenizers (tokenizer.json); message text only, without chat-template tokens")


def _stats(values: list[int]) -> dict | None:
    if not values:
        return None
    v = sorted(values)
    n = len(v)
    median = v[n // 2] if n % 2 else (v[n // 2 - 1] + v[n // 2]) / 2
    p95 = v[min(n - 1, max(0, math.ceil(0.95 * n) - 1))]
    return {"min": v[0], "max": v[-1], "mean": round(sum(v) / n, 1), "median": median, "p95": p95, "total": sum(v)}


def _lengths(rows: list[dict], tokenizer, warnings: list) -> dict:
    chars = [sum(len(m["content"]) for m in r["messages"]) for r in rows]
    out = {"rows": len(rows), "chars": _stats(chars),
           "answer_chars": _stats([len(r["messages"][-1]["content"]) for r in rows]), "tokens": None}
    if chars:
        i = max(range(len(chars)), key=lambda j: (chars[j], -j))
        out["longest_row"] = {"row": i, "chars": chars[i], "source": rows[i]["source"]}
    if tokenizer:
        try:
            count, method = _token_counter(tokenizer)
            toks = [count(r["messages"]) for r in rows]
            long_rows = [i for i, t in enumerate(toks) if t > LONG_ROW_TOKENS]
            out["tokens"] = {"method": method, "tokenizer": str(tokenizer), **(_stats(toks) or {}),
                             f"over_{LONG_ROW_TOKENS}": len(long_rows), f"rows_over_{LONG_ROW_TOKENS}": long_rows}
            if long_rows:
                warnings.append(f"{len(long_rows)} row(s) are longer than {LONG_ROW_TOKENS} tokens (rows listed under "
                                f"lengths.tokens): raise the trainer's max sequence length or they will be cut.")
        except Exception as e:  # noqa: BLE001 — a bad tokenizer path doesn't spoil the export; it is reported
            out["tokens"] = {"error": f"{type(e).__name__}: {e}", "tokenizer": str(tokenizer)}
            warnings.append(f"Tokens weren't counted: {type(e).__name__}: {e}")
    return out


# ====================================================================================== the export


def _ref_id(ex: dict) -> str:
    """The behaviour or fact id an example came from (examples_from_pack writes "behaviour <id>" / "fact <id>")."""
    src = str(ex.get("source") or "")
    return src.split(" ", 1)[1] if " " in src else ""


def _fact_identities(f: dict) -> list[tuple]:
    """What makes two facts the same across packs (whose fact ids differ): the statement as comparable words, and the
    subject/relation/object as comparable words when it has all three."""
    out = []
    statement = comparable(str(f.get("statement") or ""))
    if statement:
        out.append(("statement", statement))
    sro = tuple(comparable(str(f.get(k) or "")) for k in ("subject", "relation", "object"))
    if all(sro):
        out.append(("triple", sro))
    return out


def _chat_hash(msgs: list[dict]) -> str:
    return hashlib.sha256(json.dumps(msgs, ensure_ascii=False).encode("utf-8")).hexdigest()


def _seeded_order(n: int, rng: random.Random):
    """0 … n-1 in an order set by `rng`, drawn lazily: a Fisher-Yates shuffle that keeps only the swaps it has made,
    so taking the first k costs time and memory for k, however large n is."""
    swapped: dict[int, int] = {}
    for i in range(n):
        j = rng.randrange(i, n)
        pick = swapped.get(j, j)
        here = swapped.pop(i, i)
        if j != i:
            swapped[j] = here
        yield pick


def _line_index(path: Path) -> tuple[array, array]:
    """Where each non-empty line of a file starts (byte offsets) and its line number, in one pass that parses
    nothing (16 bytes a line)."""
    starts, numbers = array("q"), array("q")
    pos = 0
    with open(path, "rb") as f:
        for ln, raw in enumerate(f, 1):
            if raw.strip():
                starts.append(pos)
                numbers.append(ln)
            pos += len(raw)
    return starts, numbers


def _draw_replay(path: Path, wanted: int, seed: int, pack_rows: list[dict], needles, controls, drop,
                 heldout_drops: list) -> tuple[list[dict], dict]:
    """Up to `wanted` replay chats from `path`, in file order, and what it took ({lines, lines_read, lines_not_read,
    rejected, bad_lines}). Lines are drawn in an order set by the seed; each one drawn is parsed, checked (a chat
    that ends with an answer, no overlap with the tests when `needles` is given, not a chat already in the file) and
    either taken or dropped with its reason, and a rejected line is simply replaced by the next one drawn. Lines
    never drawn are never parsed. Chats are compared by a hash of their JSON, not kept whole."""
    starts, numbers = _line_index(path)
    taken = {_chat_hash(r["messages"]): r["source"] for r in pack_rows}
    picked: list[tuple[int, dict]] = []
    read = bad = rejected = 0
    if wanted > 0 and len(starts):
        rng = random.Random(f"training-export:{seed}:replay")
        with open(path, "rb") as f:
            for i in _seeded_order(len(starts), rng):
                if len(picked) >= wanted:
                    break
                f.seek(starts[i])
                line = f.readline().decode("utf-8", errors="replace")
                read += 1
                src = _source(None, "replay", f"line {numbers[i]}", path.name)
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError:
                    bad += 1
                    rejected += 1
                    drop("replay line isn't JSON", "replay", src)
                    continue
                msgs, why = _normalise_messages(rec)
                why = why or _check(msgs)
                if why:
                    rejected += 1
                    drop(f"replay: {why}", "replay", src)
                    continue
                if needles is not None:
                    hit = _overlap(needles, controls, msgs)
                    if hit:
                        rejected += 1
                        drop(hit["reason"], "holdout (replay)", src, how=hit["how"], matched=hit["matched"],
                             text=hit["text"])
                        heldout_drops.append({"file": TRAIN_FILE, "source": src, **hit})
                        continue
                h = _chat_hash(msgs)
                if h in taken:
                    rejected += 1
                    drop("duplicate", "dedupe (replay)", src, duplicate_of=taken[h])
                    continue
                taken[h] = src
                picked.append((numbers[i], {"messages": msgs, "kind": "replay", "source": src, "weight": 1.0}))
    picked.sort(key=lambda t: t[0])
    info = {"lines": len(starts), "lines_read": read, "lines_not_read": len(starts) - read, "rejected": rejected,
            "bad_lines": bad}
    return [r for _, r in picked], info


def export_training(packs, out_dir, *, store: PackStore | None = None, prefs: bool = True, facts: bool = True,
                    replay=None, replay_ratio: float = REPLAY_RATIO, system: str | None = None, seed: int = 0,
                    holdout: bool = True, max_examples: int | None = None, fmt: str = "messages", tokenizer=None,
                    report: dict | None = None, log=None) -> dict:
    """Write `packs` as a training set into `out_dir` and return the manifest (also written as manifest.json, with
    "out": the folder added to the returned copy). See the module docstring for the files and rules.

    - `packs`: a Pack, a pack key (id, slug or folder name, looked up in `store`, default PackStore()), "a,b", or
      a list of those.
    - `prefs`: write prefs.jsonl from behaviours with a rejected answer. `facts=False` leaves facts out.
    - `replay`: a JSONL of general chats mixed in at `replay_ratio` (the share of train.jsonl that is replay).
    - `system`: a system prompt for every pack row that has none of its own (a behaviour's own system prompt wins;
      replay chats are left as they are).
    - `seed`: the order within each priority group (and so which rows `max_examples` cuts inside a group) and the
      replay sample. It never changes the wording of a row.
    - `holdout=False` keeps examples that overlap the tests (heldout.json still lists the tests, and the manifest
      warns that scores on them won't be fair).
    - `max_examples`: the most rows taken from the packs (replay comes on top, at its ratio); what's cut is listed.
    - `fmt`: "messages", "sharegpt" or "alpaca" (see formats()). `tokenizer`: a tokenizer.json, a Hugging Face
      tokenizer folder or a GGUF, to count tokens as well as characters.
    - `report` is filled in place (counts, dropped, dropped_by_reason, errors, notes); `log` gets progress lines.

    Raises ValueError for bad arguments and RuntimeError when the packs have nothing confirmed to train on."""
    from .compile_lora import examples_from_pack
    from .tests_build import KNOWLEDGE_FAMILIES, default_regression, pack_controls

    rep = _report(report)
    say = log or (lambda s: None)
    if fmt not in FORMATS:
        raise ValueError(f"fmt must be one of {', '.join(FORMATS)}, not {fmt!r}")
    try:
        replay_ratio = float(replay_ratio)
    except (TypeError, ValueError):
        raise ValueError(f"replay_ratio must be a number from 0 up to (not including) 1, not {replay_ratio!r}") from None
    if not 0.0 <= replay_ratio < 1.0:
        raise ValueError(f"replay_ratio must be from 0 up to (not including) 1, not {replay_ratio}")
    if max_examples is not None and (isinstance(max_examples, bool) or not isinstance(max_examples, int)
                                     or max_examples < 0):
        raise ValueError(f"max_examples must be a whole number of rows (0 or more), not {max_examples!r}")
    resolved = _resolve(packs, store)
    if not resolved:
        raise ValueError("No packs given to export")
    replay_path = Path(str(replay)).expanduser() if replay else None
    if replay_path is not None and not replay_path.is_file():
        raise ValueError(f"The replay file {replay_path} doesn't exist")
    out = Path(str(out_dir)).expanduser()
    out.mkdir(parents=True, exist_ok=True)

    warnings: list[str] = []
    notes: list[str] = []
    dropped: list[dict] = []

    def drop(reason: str, stage: str, source: dict, **extra):
        item = {"reason": reason, "stage": stage, "source": source, **extra}
        dropped.append(item)
        rep["dropped_by_reason"][reason] = rep["dropped_by_reason"].get(reason, 0) + 1
        rep["dropped"].append(item)

    # ---------------------------------------------------------------- what is held out
    needles = _Needles()
    control_terms = _ControlTerms()
    control_ids: dict[str, dict] = {}        # control fact identity (statement or subject/relation/object) -> ref
    held = {"probes": [], "regression": [], "controls": [], "control_copies": []}
    pack_entries = []
    for key, pack in resolved:
        personal = _personal_copy(pack)
        spellings = [pack.meta.get(k) for k in ("license", "licence") if pack.meta.get(k)]
        lic = next((v for v in spellings if str(v).strip().lower() == "personal-copy"), spellings[0] if spellings else None)
        entry = {"key": key, "id": pack.id, "name": pack.name, "version": pack.version, "license": lic,
                 "personal_copy": personal}
        books = [b["title"] for b in pack_books(pack)]
        if books:
            entry["books"] = books
        pack_entries.append(entry)
        controls = {str(c) for c in pack_controls(pack)}
        control_expect: dict[str, list[str]] = {}
        for p in pack.probes():
            q = str(p.get("question") or "").strip()
            # as tests_build.control_fact_ids reads probes: the flag, or a knowledge probe about a control fact (a
            # locality probe of a control fact asks about something else, and tests_build marks it not a control)
            knowledge = p.get("family") in KNOWLEDGE_FAMILIES and bool(p.get("fact_id"))
            is_control = bool(p.get("control")) or (knowledge and str(p.get("fact_id")) in controls)
            rec = {"pack": pack.slug, "id": p.get("id"), "fact_id": p.get("fact_id"), "family": p.get("family"),
                   "question": q, "expect": [str(e) for e in p.get("expect") or []],
                   "reject": [str(e) for e in p.get("reject") or []], "control": is_control}
            held["probes"].append(rec)
            ref = {"pack": pack.slug, "kind": "probe", "id": p.get("id"), "family": p.get("family"), "question": q,
                   "control": is_control}
            cloze = bool(_BLANK.search(q))
            if not is_control:
                needles.add(q, "probe", ref, "cloze probe's question" if cloze else "probe's question")
                continue
            needles.add(q, "control_probe", ref, "control probe's cloze question" if cloze else "control probe's question")
            if knowledge:                  # a two-hop probe's answers may belong to its other fact
                control_expect.setdefault(str(p.get("fact_id")), []).extend(e for e in rec["expect"] if e.strip())
            body = _cloze_body(q) if cloze else ""
            m = _BLANK.search(body) if cloze else None
            for e in rec["expect"] if m else ():
                if e.strip():          # sliced in, not re.sub: an answer like \d+ or C:\Users is text, not a template
                    needles.add(body[:m.start()] + e + body[m.end():], "control", {**ref, "filled_with": e},
                                "control probe's cloze with its blank filled in", filled=True)
        regression = pack.regression()
        built_in = not regression
        for r in regression or default_regression():
            q = str(r.get("question") or "").strip()
            held["regression"].append({"pack": pack.slug, "id": r.get("id"), "question": q,
                                       "expect": list(r.get("expect") or []), "built_in": built_in})
            needles.add(q, "regression", {"pack": pack.slug, "kind": "regression", "id": r.get("id"), "question": q},
                        "regression question")
        by_id = {str(f.get("id")): f for f in pack.all_facts()}
        for fid in sorted(controls):
            f = by_id.get(fid) or {}
            expect = list(dict.fromkeys(control_expect.get(fid, [])))
            held["controls"].append({"pack": pack.slug, "fact_id": fid, "statement": f.get("statement"),
                                     "subject": f.get("subject"), "object": f.get("object"), "expect": expect})
            ref = {"pack": pack.slug, "kind": "control", "id": fid, "statement": f.get("statement")}
            if (f.get("statement") or "").strip():
                needles.add(f["statement"], "control", ref, "control fact's statement")
            control_terms.add(f, expect, ref)
            for ident in _fact_identities(f):
                control_ids.setdefault(ident, ref)
    private = any(e["personal_copy"] for e in pack_entries)

    # ---------------------------------------------------------------- candidates from the packs
    cands: list[dict] = []
    pref_cands: list[dict] = []
    per_pack: dict[str, dict] = {}
    doc_how = {"subject": 0, "completion": 0}
    godot_failed: list[str] = []
    raw_total = 0
    for pi, (key, pack) in enumerate(resolved):
        examples, counts = examples_from_pack(pack)
        raw_total += len(examples)
        say(f"{pack.name}: {len(examples)} examples")
        behaviours = {str(b.get("id")): b for b in pack.behaviours()}
        facts_by_id = {str(f.get("id")): f for f in pack.facts()}
        controls = {str(c) for c in pack_controls(pack)}
        all_b, all_f = pack.all_behaviours(), pack.all_facts()
        samples = pack._read_jsonl("samples.jsonl")
        per_pack[key] = {"examples_from_pack": counts, "not_confirmed": {
            "behaviours": sum(1 for b in all_b if b.get("status") != "confirmed"),
            "facts": sum(1 for f in all_f if f.get("status") != "confirmed")}, "samples_not_exported": len(samples)}
        if samples:
            notes.append(f"{pack.name}: {len(samples)} code sample(s) in samples.jsonl weren't exported: a sample has "
                         f"no prompt to answer (behaviours carry checked code as answers).")
        asked: dict[str, set] = {}             # fact id -> the prompts its question examples already ask
        for ex in examples:
            if ex.get("origin") == "fact" and ex.get("kind") != "doc":
                fid = _ref_id(ex)
                asked.setdefault(fid, set()).update(comparable(str(t[1])) for t in ex.get("turns") or []
                                                    if _role(t) == "user")
        for ei, ex in enumerate(examples):
            origin = ex.get("origin")
            ref_id = _ref_id(ex)
            order = (pi, ei)
            if origin == "behaviour":
                b = behaviours.get(ref_id)
                status = _godot_status(b)
                tier = {"verified": TIER_GODOT, "failed": TIER_GODOT_FAILED}.get(status, TIER_BEHAVIOUR)
                kind = {"verified": "behaviour_godot_verified", "failed": "behaviour_godot_failed"}.get(status, "behaviour")
                src = _source(pack, "behaviour", ref_id, f"godot-{status}" if status else PLAIN)
                msgs, why = _turn_messages(ex.get("turns") or [], ex.get("system"), system)
                if not why:
                    msgs.append({"role": "assistant", "content": str(ex.get("target") or "")})
                    why = _check(msgs)
                if why:
                    drop(why, "behaviour", src, text=_cut(str(ex.get("target") or "")))
                    continue
                if status == "failed":
                    godot_failed.append(f"{pack.slug}:{ref_id}")
                cand = {"messages": msgs, "kind": kind, "tier": tier, "weight": float(ex.get("weight") or 1.0),
                        "source": src, "order": order}
                cands.append(cand)
                pair = ex.get("pair")
                if prefs and isinstance(pair, dict) and (pair.get("rejected") or "").strip():
                    g = (b or {}).get("godot") if isinstance((b or {}).get("godot"), dict) else {}
                    both = status == "verified" and isinstance(g.get("rejected"), dict) and g["rejected"].get("ok") is True
                    pref_cands.append({"prompt": msgs[:-1], "chosen": msgs[-1]["content"], "rejected": str(pair["rejected"]),
                                       "kind": kind, "tier": tier, "weight": cand["weight"], "source": dict(src),
                                       "order": order, "godot_passed_both": both})
                continue
            # a fact
            is_doc = ex.get("kind") == "doc"
            src = _source(pack, "fact", ref_id, "statement" if is_doc else "question")
            if not facts:
                drop("facts left out (facts=False)", "fact", src)
                continue
            if ref_id in controls:
                drop("control fact (held out of training)", "fact", src)
                continue
            fact = facts_by_id.get(ref_id) or {}
            same = next(((i, control_ids[i]) for i in _fact_identities(fact) if i in control_ids), None)
            if same is not None:           # the same fact is a control in an exported pack: never trained on either
                ident, same_as = same
                how = (f"the same fact as control {same_as['id']} in pack {same_as['pack']} ("
                       + ("same statement" if ident[0] == "statement" else "same subject, relation and object") + ")")
                drop("control fact (held out of training)", "fact", src, same_as=same_as, how=how)
                if not any(c["fact_id"] == ref_id and c["pack"] == pack.slug for c in held["control_copies"]):
                    held["control_copies"].append({"pack": pack.slug, "fact_id": ref_id,
                                                   "statement": fact.get("statement"), "same_as": same_as, "how": how})
                continue
            if is_doc:
                text = str(ex.get("text") or "").strip()
                prompt, how = _doc_prompt(text, facts_by_id.get(ref_id), asked.get(ref_id, set()))
                src["detail"] = f"statement, asked by {how}"
                msgs = ([{"role": "system", "content": system.strip()}] if (system or "").strip() else []) + \
                    [{"role": "user", "content": prompt}, {"role": "assistant", "content": text}]
                kind = "fact_statement"
            else:
                msgs, why = _turn_messages(ex.get("turns") or [], None, system)
                msgs = msgs + [{"role": "assistant", "content": str(ex.get("target") or "")}]
                kind = "fact_qa"
            why = _check(msgs)
            if why:
                drop(why, "fact", src, text=_cut(msgs[-1]["content"]))
                continue
            if kind == "fact_statement":
                doc_how[how] += 1
            cands.append({"messages": msgs, "kind": kind, "tier": TIER_FACT, "weight": float(ex.get("weight") or 1.0),
                          "source": src, "order": order, "made_prompt": kind == "fact_statement"})
    if raw_total == 0:
        names = ", ".join(f"“{p.name}”" for _, p in resolved)
        raise RuntimeError(f"Nothing to export in {names}: confirm some facts or add behaviours first.")
    if godot_failed:
        warnings.append(f"{len(godot_failed)} confirmed behaviour(s) have an accepted answer Godot rejected: "
                        f"{', '.join(godot_failed)}. They were kept (you confirmed them) but written last; fix or "
                        f"un-confirm them before training.")
    if held["control_copies"]:
        notes.append(f"{len(held['control_copies'])} fact(s) are the same as a control fact in an exported pack and "
                     f"were left out like it (listed in {HELDOUT_FILE} under control_copies).")

    # ---------------------------------------------------------------- overlap with the tests
    heldout_drops: list[dict] = []
    if holdout:
        say(f"checking {len(cands)} examples against {len(needles)} held-out texts and {len(control_terms)} control "
            f"facts")
        kept = []
        for c in cands:
            hit = _overlap(needles, control_terms, c["messages"], made_prompt=c.get("made_prompt", False))
            if hit:
                drop(hit["reason"], "holdout", c["source"], how=hit["how"], matched=hit["matched"], text=hit["text"])
                heldout_drops.append({"file": TRAIN_FILE, "source": c["source"], **hit})
            else:
                kept.append(c)
        cands = kept
        kept = []
        for p in pref_cands:
            hit = _overlap(needles, control_terms, p["prompt"] + [{"role": "assistant", "content": p["chosen"]}],
                           [p["rejected"]])
            if hit:
                drop(hit["reason"], "holdout (prefs)", p["source"], how=hit["how"], matched=hit["matched"], text=hit["text"])
                heldout_drops.append({"file": PREFS_FILE, "source": p["source"], **hit})
            else:
                kept.append(p)
        pref_cands = kept
    else:
        warnings.append("holdout=False: examples that overlap the pack's probes, regression questions or control facts "
                        "were kept, so scores on those tests won't be fair.")

    # ---------------------------------------------------------------- dedupe, order, repeat, cap
    cands.sort(key=lambda c: (c["tier"], c["order"]))
    seen: dict[str, dict] = {}
    unique = []
    for c in cands:
        k = json.dumps(c["messages"], ensure_ascii=False)
        first = seen.get(k)
        if first is not None:
            drop("duplicate", "dedupe", c["source"], duplicate_of=first["source"])
            if c["weight"] > first["weight"]:
                first["weight"] = c["weight"]      # the copy kept takes the larger weight of the two
            continue
        seen[k] = c
        unique.append(c)
    capped = []
    rows_ranked = []
    for tier in sorted(TIER_NAMES):
        group = [c for c in unique if c["tier"] == tier]
        rows = []
        for c in group:
            n, was_capped = _copies(c["weight"]) if c["source"]["kind"] == "behaviour" else (1, False)
            if was_capped:
                capped.append({"source": {**c["source"], "copies": n}, "weight": c["weight"], "copies": n})
            c["copies"] = n
            rows += [(c, k) for k in range(1, n + 1)]
        random.Random(f"training-export:{seed}:tier{tier}").shuffle(rows)
        rows_ranked += [(tier, k > 1, pos, c, k) for pos, (c, k) in enumerate(rows)]
    # Kept in this order: a group's first copies, then its extra copies, then the next group.
    rows_ranked.sort(key=lambda r: (r[0], r[1], r[2]))
    if max_examples is not None and len(rows_ranked) > max_examples:
        cut, rows_ranked = rows_ranked[max_examples:], rows_ranked[:max_examples]
        kept_copies: dict[int, int] = {}
        for _, _, _, c, _ in rows_ranked:
            kept_copies[id(c)] = kept_copies.get(id(c), 0) + 1
        for _, _, _, c, k in cut:
            drop("over max_examples", "max_examples", {**c["source"], "copy": k, "copies": c["copies"]},
                 copies_kept=kept_copies.get(id(c), 0))
        notes.append(f"max_examples={max_examples}: {len(cut)} row(s) cut, kept in priority order "
                     f"({', '.join(TIER_NAMES[t] for t in sorted(TIER_NAMES))}; within a group every first copy, "
                     f"then the extra copies, before the next group). A row's copies counts the copies written.")
    rows_ranked.sort(key=lambda r: (r[0], r[2]))
    written_copies: dict[int, int] = {}
    for _, _, _, c, _ in rows_ranked:
        written_copies[id(c)] = written_copies.get(id(c), 0) + 1
    pack_rows = []
    numbered: dict[int, int] = {}
    for _, _, _, c, _ in rows_ranked:
        numbered[id(c)] = numbered.get(id(c), 0) + 1        # copies renumbered 1..n in file order after any cut
        pack_rows.append({"messages": c["messages"], "kind": c["kind"],
                          "source": {**c["source"], "copy": numbered[id(c)], "copies": written_copies[id(c)]},
                          "weight": c["weight"]})
    if capped:
        warnings.append(f"{len(capped)} behaviour(s) weigh more than {MAX_COPIES}: each was written {MAX_COPIES} times "
                        f"(listed under weighting.capped).")

    # ---------------------------------------------------------------- preferences
    pref_rows = []
    if prefs:
        pref_cands.sort(key=lambda p: (p["tier"], p["order"]))
        pseen = set()
        uniq = []
        for p in pref_cands:
            if p["chosen"].strip() == p["rejected"].strip():
                drop("rejected answer is the same as the accepted one", "prefs", p["source"])
                continue
            k = json.dumps([p["prompt"], p["chosen"], p["rejected"]], ensure_ascii=False)
            if k in pseen:
                drop("duplicate", "dedupe (prefs)", p["source"])
                continue
            pseen.add(k)
            uniq.append(p)
        for tier in sorted(TIER_NAMES):
            group = [p for p in uniq if p["tier"] == tier]
            random.Random(f"training-export:{seed}:prefs:tier{tier}").shuffle(group)
            pref_rows += group
        both = sum(1 for p in pref_rows if p.get("godot_passed_both"))
        if both:
            notes.append(f"{both} preference pair(s) have a rejected answer that also passed Godot's checks: the "
                         f"preference there is yours, not Godot's.")

    # ---------------------------------------------------------------- replay
    replay_info = None
    replay_rows: list[dict] = []
    if replay_path is not None:
        wanted = round(len(pack_rows) * replay_ratio / (1.0 - replay_ratio)) if replay_ratio > 0 else 0
        say(f"drawing {wanted} replay chat(s) from {replay_path.name}")
        replay_rows, replay_info = _draw_replay(replay_path, wanted, seed, pack_rows,
                                                needles if holdout else None, control_terms if holdout else None,
                                                drop, heldout_drops)
        total = len(pack_rows) + len(replay_rows)
        achieved = round(len(replay_rows) / total, 4) if total else 0.0
        replay_info = {"file": str(replay_path), "ratio_asked": replay_ratio, "ratio_achieved": achieved,
                       "rows": len(replay_rows), "wanted": wanted, **replay_info,
                       "how": ("replay_ratio is the share of train.jsonl that is replay: wanted = round(pack rows x "
                               "ratio / (1 - ratio)). The file's line starts are found in one pass; lines are then "
                               "drawn in an order set by the seed and only those are parsed and checked, until enough "
                               "chats are found. Chats are never repeated and are spread evenly through the file.")}
        if len(replay_rows) < wanted:
            warnings.append(f"The replay file has {len(replay_rows)} usable chat(s), fewer than the {wanted} wanted for "
                            f"a replay ratio of {replay_ratio:g}: all were used (ratio reached {achieved:g}).")

    # ---------------------------------------------------------------- mix and write
    if replay_rows and pack_rows:
        P, R = len(pack_rows), len(replay_rows)
        keyed = [((i + 0.5) / P, 0, i, r) for i, r in enumerate(pack_rows)] + \
                [((k + 0.5) / R, 1, k, r) for k, r in enumerate(replay_rows)]
        keyed.sort(key=lambda t: (t[0], t[1], t[2]))
        train_rows = [t[3] for t in keyed]
    else:
        train_rows = pack_rows + replay_rows
    if not pack_rows:
        warnings.append("train.jsonl has no rows from the packs: everything was dropped (see dropped.jsonl).")

    previous = out / MANIFEST_FILE
    stale = []
    if previous.is_file():
        try:
            old = json.loads(previous.read_text(encoding="utf-8"))
            if isinstance(old, dict) and old.get("format") == FORMAT:
                stale = [name for name in (old.get("files") or {}) if name in (PREFS_FILE,)]
        except (OSError, json.JSONDecodeError):
            pass
    fstats: dict = {}
    _write(out / TRAIN_FILE, _jsonl(_format_train(r, fmt, fstats) for r in train_rows))
    written = [TRAIN_FILE]
    if prefs:
        _write(out / PREFS_FILE, _jsonl(_format_pref(p, fmt, fstats) for p in pref_rows))
        written.append(PREFS_FILE)
    for name in stale:
        if name not in written and (out / name).is_file():
            (out / name).unlink()
            notes.append(f"Removed {name} left by an earlier export into this folder (prefs=False this time).")
    heldout_doc = {
        "format": HELDOUT_FORMAT, "holdout": holdout,
        "why": ("These were kept out of training so that scoring an adapter on them later is fair: the pack's probes "
                "(questions and expected answers), its regression questions (answers that must not change), its "
                "control facts (never trained on, to tell what a compile learned from what generalised; the same "
                "fact in another exported pack is left out too, under control_copies), and every example that "
                "overlapped one of them. The facts the other probes test are trained on, as in Periscope's own "
                "compile: only rows that repeat a probe's question were dropped."),
        "rules": {"ngram": NGRAM, "overlap_share": OVERLAP_SHARE, "contain_min_chars": CONTAIN_MIN_CHARS,
                  "how": ("Texts compared as lower-case words: the same; one containing the other (shorter text >= "
                          "contain_min_chars); >= overlap_share of the test text's word 4-grams in the training text; "
                          "for a user message also being part of the test text or having >= overlap_share of its "
                          "4-grams in it. Probe about a fact that isn't a control: a user message repeating its "
                          "question, or an answer quoting the whole question; a cloze probe only against texts with a "
                          "blank, blank kept as a word; a prompt the export wrote from a fact's own statement isn't "
                          "compared with probes. Regression question: every rule. Control fact: its statement, its "
                          "probes' questions and filled-in clozes in any message, and an answer that gives a control "
                          "probe's expected answer (or the fact's object) while the conversation names the control's "
                          "subject or object. System prompts aren't compared.")},
        "probes": held["probes"], "regression": held["regression"], "controls": held["controls"],
        "control_copies": held["control_copies"], "dropped_for_overlap": heldout_drops}
    _write(out / HELDOUT_FILE, json.dumps(heldout_doc, ensure_ascii=False, indent=1) + "\n")
    _write(out / DROPPED_FILE, _jsonl(dropped))
    written += [HELDOUT_FILE, DROPPED_FILE]

    rows_by_kind = {k: 0 for k in KINDS}
    for r in train_rows:
        rows_by_kind[r["kind"]] += 1
    examples_by_kind = {k: 0 for k in KINDS}
    for r in train_rows:
        if r["source"]["copy"] == 1:
            examples_by_kind[r["kind"]] += 1
    prefs_by_kind = {k: 0 for k in KINDS if k.startswith("behaviour")}
    for p in pref_rows:
        prefs_by_kind[p["kind"]] += 1
    for key in per_pack:
        slug = next(p.slug for k, p in resolved if k == key)
        per_pack[key]["train_rows"] = sum(1 for r in train_rows if r["source"]["pack"] == slug)
        per_pack[key]["prefs"] = sum(1 for p in pref_rows if p["source"]["pack"] == slug)
        per_pack[key]["dropped"] = sum(1 for d in dropped if (d.get("source") or {}).get("pack") == slug)
    # Whether any text from the packs built from books is in the files (training rows, preference pairs, dropped
    # rows or held-out items): the export stays private either way; the note says which.
    book_keys = [e["key"] for e in pack_entries if e["personal_copy"]]
    book_slugs = {p.slug for k, p in resolved if k in book_keys}
    book_text = (any(per_pack.get(k, {}).get(n) for k in book_keys for n in ("train_rows", "prefs", "dropped"))
                 or any(rec.get("pack") in book_slugs and not rec.get("built_in")   # Periscope's own questions
                        for part in held.values() for rec in part)
                 or any((d.get("source") or {}).get("pack") in book_slugs for d in heldout_drops))
    rows_n = {TRAIN_FILE: len(train_rows), PREFS_FILE: len(pref_rows), DROPPED_FILE: len(dropped)}
    files = {name: {"sha256": _sha256(out / name), "bytes": (out / name).stat().st_size,
                    **({"rows": rows_n[name]} if name in rows_n else {})} for name in written}
    if fmt == "alpaca" and fstats.get("alpaca_turns_as_input"):
        notes.append(f"{fstats['alpaca_turns_as_input']} alpaca row(s) have earlier turns, written into 'input' as text "
                     f"(alpaca has no turns; export with fmt='messages' or 'sharegpt' to keep them as turns).")
    same_role = sum(1 for r in train_rows if any(a["role"] == b["role"] for a, b in zip(r["messages"], r["messages"][1:])))
    if same_role:
        notes.append(f"{same_role} row(s) have two messages in a row from the same role; some chat templates refuse that.")
    lengths = _lengths(train_rows, tokenizer, warnings)
    by_reason: dict[str, int] = {}
    for d in dropped:                  # this export's own drops (a reused `report` may hold earlier ones)
        by_reason[d["reason"]] = by_reason.get(d["reason"], 0) + 1
    by_reason = dict(sorted(by_reason.items()))
    holdout_dropped = sum(1 for d in heldout_drops if d["file"] == TRAIN_FILE)
    fact_rows: dict[tuple, int] = {}
    for r in train_rows:
        if r["source"]["kind"] == "fact":
            fk = (r["source"]["pack_id"], r["source"]["id"])
            fact_rows[fk] = fact_rows.get(fk, 0) + 1
    rows_per_fact: dict[str, int] = {}
    for n in fact_rows.values():
        rows_per_fact[str(n)] = rows_per_fact.get(str(n), 0) + 1
    rows_per_fact = dict(sorted(rows_per_fact.items(), key=lambda kv: int(kv[0])))
    pack_holdout = sum(1 for d in heldout_drops if d["file"] == TRAIN_FILE and d["source"]["kind"] != "replay")
    examples_from = SOURCE_NOTE + (
        f" {pack_holdout} of them were left out because they repeat a test's question or teach a control fact "
        f"(listed in {HELDOUT_FILE}); the facts the other probes test are still trained on." if pack_holdout else "")
    if held["control_copies"]:
        examples_from += (f" {len(held['control_copies'])} fact(s) that are a control in another exported pack were "
                          f"left out like the controls.")

    manifest = {
        "format": FORMAT, "created": now_iso(), "private": private,
        "privacy": (PRIVATE_NOTE if book_text else PRIVATE_NOTE_NO_TEXT) if private else None,
        "book_text_included": bool(book_text) if private else False,
        "personal_copy_packs": [e["key"] for e in pack_entries if e["personal_copy"]],
        **books_of([pack for _key, pack in resolved]),
        "local_only": LOCAL_NOTE,
        "packs": pack_entries, "fmt": fmt, "format_description": FORMATS[fmt]["description"],
        "examples_from": examples_from,
        "files": files,
        "counts": {"train_rows": len(train_rows), "pack_rows": len(pack_rows), "replay_rows": len(replay_rows),
                   "train_examples": sum(examples_by_kind.values()), "rows_by_kind": rows_by_kind,
                   "examples_by_kind": examples_by_kind, "prefs": len(pref_rows), "prefs_by_kind": prefs_by_kind,
                   "probes_held_out": len(held["probes"]), "regression_held_out": len(held["regression"]),
                   "controls_held_out": len(held["controls"]), "control_copies_held_out": len(held["control_copies"]),
                   "facts_trained": len(fact_rows), "rows_per_fact": rows_per_fact, "per_pack": per_pack},
        "dropped": {"total": len(dropped), "by_reason": by_reason, "listed_in": DROPPED_FILE},
        "holdout": {"enabled": holdout, "dropped_train": holdout_dropped,
                    "dropped_prefs": sum(1 for d in heldout_drops if d["file"] == PREFS_FILE),
                    "listed_in": HELDOUT_FILE},
        "weighting": {"method": "repetition",
                      "rule": (f"each behaviour is written round(weight) times (halves round up), at least once and at "
                               f"most {MAX_COPIES} times; each fact example once (a fact gives one row per usage item, "
                               f"or, with none, a question about its subject and a completion of its statement; "
                               f"counts.rows_per_fact); copies are spread through their group"),
                      "max_copies": MAX_COPIES, "capped": capped,
                      "weight_field": ("the pack's weight, for reference: repetition has already applied it, so don't "
                                       "scale the loss by it as well")},
        "order": (f"{', then '.join(TIER_NAMES[t] for t in sorted(TIER_NAMES))}; each group shuffled with seed {seed}"
                  + ("; replay chats spread evenly through the file" if replay_rows else "")
                  + ". Hugging Face's Trainer (used by TRL and Unsloth) shuffles the training set again by default."),
        "fact_statements": {"how": ("a fact statement is asked for with 'What should I know about <subject>?' or one "
                                    "of two other fixed wordings (picked by a hash of the text) when the fact "
                                    "has a subject and isn't already asked about by its subject, else 'Complete "
                                    "this statement: <first half> …'"),
                            "by_subject": doc_how["subject"], "by_completion": doc_how["completion"]},
        "replay": replay_info,
        "lengths": lengths,
        "settings": {"prefs": prefs, "facts": facts, "system": system, "seed": seed, "holdout": holdout,
                     "max_examples": max_examples, "fmt": fmt, "replay": str(replay_path) if replay_path else None,
                     "replay_ratio": replay_ratio if replay_path else None,
                     "tokenizer": str(tokenizer) if tokenizer else None},
        "warnings": warnings, "notes": notes,
    }
    _write(out / MANIFEST_FILE, json.dumps(manifest, ensure_ascii=False, indent=1) + "\n")
    for k in ("train_rows", "pack_rows", "replay_rows", "prefs"):
        rep["counts"][k] = manifest["counts"][k]
    rep["notes"] += notes + warnings
    say(describe(manifest))
    return {**manifest, "out": str(out)}


def describe(manifest: dict) -> str:
    """A few plain lines about an export, for the command line and job logs."""
    c = manifest.get("counts") or {}
    k = c.get("rows_by_kind") or {}
    parts = [f"{c.get('train_rows', 0)} training rows ({k.get('behaviour_godot_verified', 0)} Godot-verified, "
             f"{k.get('behaviour', 0)} other behaviours, {k.get('fact_qa', 0) + k.get('fact_statement', 0)} facts, "
             f"{k.get('replay', 0)} replay"
             + (f", {k['behaviour_godot_failed']} Godot-rejected" if k.get("behaviour_godot_failed") else "") + ")"]
    if (manifest.get("settings") or {}).get("prefs"):
        parts.append(f"{c.get('prefs', 0)} preference pairs")
    d = manifest.get("dropped") or {}
    if d.get("total"):
        parts.append(f"{d['total']} dropped (" + ", ".join(f"{n} {r}" for r, n in (d.get("by_reason") or {}).items()) + ")")
    lines = ["; ".join(parts) + "."]
    if manifest.get("private"):
        lines.append(manifest.get("privacy") or PRIVATE_NOTE)
    n_books = manifest.get("book_count") or 0
    if n_books:
        titles = list(dict.fromkeys(b.get("title") for b in manifest.get("books") or [] if isinstance(b, dict)))
        lead = (f"Text from {n_books} book{'s' if n_books != 1 else ''} you own: "
                if manifest.get("book_text_included", True) else
                f"Made with packs built from {n_books} book{'s' if n_books != 1 else ''} you own (none of their text "
                f"is in these files): ")
        lines.append(lead + "; ".join(titles[:5]) + (f" and {len(titles) - 5} more" if len(titles) > 5 else "") + ".")
    lines += list(manifest.get("warnings") or [])
    return "\n".join(lines)
