"""Training text ("usage") from a pack's facts: many different ways of saying and asking each fact, so a model that
learns them can recall a fact however it's asked, not just the one sentence it was shown.

    from periscope.packs import PackStore, Teacher
    from periscope.packs.augment import usage_corpus
    from periscope.packs.tests_build import pack_controls

    pack = PackStore().get("godot-4")
    teacher = Teacher.vision(model="claude-opus-5-5", cache_dir="~/.periscope/teacher-cache")
    held_out = pack_controls(pack)                    # control facts are never trained on (see tests_build)
    report = {}
    items = usage_corpus([f for f in pack.facts() if f["id"] not in held_out], teacher, seed=0, report=report,
                         exclude_texts={p["question"] for p in pack.probes()})   # never train on a test question
    pack.write_usage(items)

Each item is `{"fact_id", "family", "text", "answer", "recipe", "generator", "seed"}`. Families:

- `statement`: a sentence stating the fact. Some are made here, without the teacher: the statement with its
  subject written in other casings ("characterbody2d", "CHARACTERBODY2D"…). Models such as Qwen4 look up some
  memory by exact token ids with no case folding, so a fact taught only as "CharacterBody2D" isn't found when
  someone types "characterbody2d".
- `question` (with `answer`), `cloze` (the key term replaced by "____", `answer` fills it), `paraphrase`,
  `chat_turn` (a user's message as typed in a chat, `answer` the reply), `reverse` (asked from the object's side).
- `filler`: known general facts, mixed in at about 10% only if you pass `filler=[…]`, so training doesn't drift
  the model's other knowledge.

`answer` is "" for statement, paraphrase and filler items. The same facts, recipe and seed always produce the same
prompts, so a teacher with `cache_dir` set makes a rerun free and identical.
"""
from __future__ import annotations

import hashlib
import random
import re
from string import Template

from .extract import _Calls, _count, _drop, _note, _reply_budget, _report, _s, as_list, comparable
from .pack import fact_key

FAMILIES = ("statement", "question", "cloze", "paraphrase", "chat_turn", "reverse")
ANSWER_FAMILIES = {"question", "cloze", "chat_turn", "reverse"}
_FAMILY_ALIASES = {"chat": "chat_turn", "chatturn": "chat_turn", "qa": "question", "q": "question",
                   "fill_in": "cloze", "fill_in_the_blank": "cloze", "reversed": "reverse", "rephrase": "paraphrase"}
BLANK = "____"
EXCLUDE_CONTAINS_MIN = 24    # an excluded text this long (normalised) also excludes any item that contains it
TOKENS_PER_ITEM = 90         # reply budget per training item asked for


def casing_variants(s: str) -> list[str]:
    """The ways a person is likely to type a name, in a fixed order with repeats removed: as given, lower case,
    Title Case (each word capitalised, the rest lower), UPPER CASE, and for several words, run together without
    spaces. `casing_variants("Godot engine")` → ["Godot engine", "godot engine", "Godot Engine", "GODOT ENGINE",
    "Godotengine"]."""
    if not (s or "").strip():
        return []
    words = s.split()
    cands = [s, s.lower(), " ".join(w.capitalize() for w in words), s.upper()]
    if len(words) > 1:
        cands.append("".join(words))
    out = []
    for c in cands:
        if c not in out:
            out.append(c)
    return out


def stable_fact_id(f: dict) -> str:
    """A fact's id, or (for a fact not stored in a pack yet) one derived from its subject/relation/object, so the
    same fact always gets the same id."""
    if f.get("id"):
        return str(f["id"])
    k = fact_key(f)
    if not k.strip("|"):
        k = comparable(f.get("statement", ""))
    return "f-" + hashlib.sha1(k.encode("utf-8")).hexdigest()[:10]


def fact_block(f: dict, extra: str = "") -> str:
    """How a fact is shown to the teacher in a prompt: its id and statement, then its parts."""
    parts = [f"subject: {_s(f.get('subject'))}", f"relation: {_s(f.get('relation'))}", f"object: {_s(f.get('object'))}"]
    aliases = [a for a in (f.get("aliases") or []) if _s(a)]
    if aliases:
        parts.append("aliases: " + ", ".join(map(str, aliases)))
    if f.get("kind"):
        parts.append(f"kind: {f['kind']}")
    lines = [f"[{stable_fact_id(f)}] {_s(f.get('statement'))}", "    " + " | ".join(parts)]
    if extra:
        lines.append("    " + extra)
    return "\n".join(lines)


def _family(x) -> str:
    v = _s(x).lower().replace("-", "_").replace(" ", "_")
    return _FAMILY_ALIASES.get(v, v)


def _whole(term: str) -> re.Pattern:
    """`term` as a whole token: not part of a longer name, so "Node" matches in "Node is…" but not in "Node2D"."""
    return re.compile(rf"(?<!\w){re.escape(term)}(?!\w)")


def _batch_fact_id(item: dict, batch: list[str]) -> str:
    """The fact a teacher's item is about. The id as written when it is one of the batch's fact ids (ids such as
    "3" are possible: Pack keeps the ids you give it); otherwise a number from 1 is read as a position in the
    batch ("fact": 2 → the batch's second fact). Returns the id ('' or an unknown id when neither fits)."""
    fid = _s(item.get("fact_id") or item.get("fact") or item.get("id"))
    if fid not in batch and fid.isdigit() and 1 <= int(fid) <= len(batch):
        return batch[int(fid) - 1]
    return fid


# ====================================================================================== recipes

USAGE_V1_SYSTEM = ("You write varied training text that teaches a language model facts. You never add claims the "
                   "fact doesn't make, and you reply with JSON only.")

USAGE_V1_PROMPT = Template("""Write training text for each fact below. Under each fact, "write:" says how many items of each family to write for it.

Families:
- statement: a plain sentence stating the fact; vary the wording and the surrounding context, sometimes use an alias.
- question: a natural question someone would ask, and its answer (a short phrase taken from the fact).
- cloze: a sentence stating the fact with its key term replaced by "____", and the answer that fills the blank.
- paraphrase: the fact said in different words, possibly inside a short paragraph of relevant context.
- chat_turn: a message a user might type in a chat (casual, sometimes lower case or with a typo) that needs the fact, and the assistant's reply that uses it.
- reverse: a question asked from the object's side (for example "What replaced X?"), answered with the subject.

Use only what each fact says. Every item must make sense on its own (name things; no "it" or "this fact"). Variation seed: $seed.

Facts:
$facts

Reply with JSON only: [{"fact_id": "...", "family": "...", "text": "...", "answer": "..."}] ("answer" is "" for statement and paraphrase).""")

RECIPES = {"v1": {"system": USAGE_V1_SYSTEM, "prompt": USAGE_V1_PROMPT}}


def _quotas(n: int) -> dict[str, int]:
    """n teacher items spread over the families as evenly as possible (earlier families get any remainder)."""
    base, extra = divmod(max(0, n), len(FAMILIES))
    return {fam: base + (1 if i < extra else 0) for i, fam in enumerate(FAMILIES)}


def _local_casing(f: dict, n: int) -> list[str]:
    """Up to n statements of the fact with its subject written in other casings.

    Only whole-token occurrences of the subject are re-cased ("Node" is, "Node2D" isn't), and never inside the
    fact's object: the answer keeps its exact spelling, since engram writes store exact token n-grams and a
    re-cased answer would teach a wrong one. When the statement doesn't name the subject that way, the variant is
    written as "<subject> <relation> <object>."."""
    subject, statement = _s(f.get("subject")), _s(f.get("statement"))
    relation, obj = _s(f.get("relation")), _s(f.get("object"))
    if not subject:
        return []
    subj_spans = [m.span() for m in _whole(subject).finditer(statement)]
    # The object's own occurrences are kept as written, unless one sits inside the subject ("Godot 4" / "4").
    keep = [(a, b) for a, b in ((m.span() for m in _whole(obj).finditer(statement)) if obj else ())
            if not any(sa <= a and b <= sb for sa, sb in subj_spans)]
    hits = [(a, b) for a, b in subj_spans if not any(a < kb and ka < b for ka, kb in keep)]
    out = []
    for v in casing_variants(subject)[1:]:
        if len(out) >= n:
            break
        if hits:
            parts, last = [], 0
            for a, b in hits:
                parts += [statement[last:a], v]
                last = b
            out.append("".join(parts) + statement[last:])
        elif relation and obj:
            out.append(f"{v} {relation} {obj}.")
    return out


def _filler_items(filler) -> list[tuple[str, str]]:
    out = []
    for x in filler or []:
        if isinstance(x, str):
            text, answer = x.strip(), ""
        elif isinstance(x, dict):
            text = _s(x.get("text") or x.get("statement") or x.get("question"))
            answer = _s(x.get("answer"))
        else:
            continue
        if text:
            out.append((text, answer))
    return out


class _Excluder:
    """Decides whether a text matches one of the texts that must never be trained on (test questions)."""

    def __init__(self, texts):
        self.exact = {comparable(t) for t in texts or () if _s(t)}
        self.exact.discard("")
        self.long = [t for t in self.exact if len(t) >= EXCLUDE_CONTAINS_MIN]

    def hit(self, *texts: str) -> bool:
        for t in texts:
            c = comparable(t)
            if not c:
                continue
            if c in self.exact or any(e in c for e in self.long):
                return True
        return False


def usage_corpus(facts: list[dict], teacher, recipe: str = "v1", seed: int = 0, n_per_fact: int = 24,
                 filler: list | None = None, exclude_texts=frozenset(), facts_per_call: int = 4,
                 report: dict | None = None) -> list[dict]:
    """Training items for `facts` (see the module docstring for the families and fields).

    - `n_per_fact`: items per fact. Up to a sixth of them are local casing variants of the statement; the teacher
      writes the rest, split evenly over the six families. Extra items the teacher writes are dropped ("over
      quota"); items it didn't write are counted in `report["counts"]["short of quota"]`.
    - `recipe`: which prompt to use (`RECIPES`). Recorded on every item, so a scorecard can tell recipes apart.
    - `seed`: written into the prompt (so a new seed gets new text from the teacher), and used to pick filler.
    - `filler`: known general facts (strings, or dicts with `text`/`answer`) mixed in at about 10% of the corpus.
    - `exclude_texts`: texts that must never appear (test questions). An item equal to one of them (ignoring case
      and punctuation), or containing a long one, is dropped and recorded as "matches an excluded text".
    - `teacher` may be None: then only the local casing variants are made (and a note says so).
    - Leave the pack's control facts out of `facts` (`tests_build.pack_controls(pack)`): they are held out of
      training so a scorecard can tell learned from generalised.

    Each call asks for TOKENS_PER_ITEM reply tokens per item it requests (never less than the teacher's own
    max_tokens; past 16,000 a note suggests a smaller `facts_per_call`). Items the teacher gets wrong (an unknown
    fact id or family, no text, a question without an answer, a cloze without a blank) are dropped and recorded. A
    teacher fact id is read as an id first, and only as a position in the batch ("fact": 2) if no fact has that id.
    A batch that comes back as non-JSON is recorded and skipped; if the teacher can't be reached at all, the error
    is raised.
    """
    if recipe not in RECIPES:
        raise ValueError(f"Unknown usage recipe {recipe!r}; known: {', '.join(RECIPES)}")
    rep = _report(report)
    rec = RECIPES[recipe]
    generator = f"teacher:{teacher.model or 'default'}" if teacher is not None else "none"
    excl = _Excluder(exclude_texts)

    by_id: dict[str, dict] = {}
    for f in facts:
        fid = stable_fact_id(f)
        if fid in by_id:
            _drop(rep, "duplicate fact id", "usage", {"id": fid, "statement": f.get("statement")})
            continue
        by_id[fid] = f
    ids = sorted(by_id)        # order-independent: the same facts always make the same prompts

    per_fact: dict[str, list[dict]] = {fid: [] for fid in ids}
    seen: dict[str, set] = {fid: set() for fid in ids}
    quotas: dict[str, dict[str, int]] = {}

    def add(fid: str, family: str, text: str, answer: str, gen: str, stage: str) -> bool:
        # Duplicates are judged case-sensitively: "characterbody2d" and "CharacterBody2D" are different token ids,
        # and teaching both is the point of the casing variants.
        key = re.sub(r"\s+", " ", text).strip() + " || " + re.sub(r"\s+", " ", answer).strip()
        if excl.hit(text):
            _drop(rep, "matches an excluded text", stage, {"fact_id": fid, "family": family, "text": text})
            return False
        if key in seen[fid]:
            _drop(rep, "duplicate", stage, {"fact_id": fid, "family": family, "text": text})
            return False
        seen[fid].add(key)
        per_fact[fid].append({"fact_id": fid, "family": family, "text": text, "answer": answer,
                              "recipe": recipe, "generator": gen, "seed": seed})
        return True

    # Local casing variants first: they cost nothing and don't depend on the teacher.
    for fid in ids:
        local = _local_casing(by_id[fid], max(0, n_per_fact // 6))
        made = sum(add(fid, "statement", t, "", "local:casing", "usage casing") for t in local)
        _count(rep, "local casing items", made)
        quotas[fid] = _quotas(n_per_fact - made)

    # The teacher writes the rest, a few facts per call.
    calls = _Calls(teacher, rep)
    if teacher is None and ids:
        _note(rep, "usage: no teacher given, so only the local casing variants were made")
    for b in range(0, len(ids) if teacher is not None else 0, max(1, facts_per_call)):
        batch = ids[b:b + max(1, facts_per_call)]
        blocks = []
        for fid in batch:
            want = ", ".join(f"{n} {fam}" for fam, n in quotas[fid].items() if n)
            if want:
                blocks.append(fact_block(by_id[fid], extra="write: " + want))
        if not blocks:
            continue
        n_items = sum(sum(quotas[fid].values()) for fid in batch)
        stage = f"usage batch {b // max(1, facts_per_call) + 1}"
        prompt = rec["prompt"].substitute(seed=seed, facts="\n\n".join(blocks))
        before = calls.answered
        raw = calls.ask(prompt, rec["system"], stage,
                        max_tokens=_reply_budget(teacher, TOKENS_PER_ITEM * n_items + 300, rep, "usage"))
        if calls.answered == before:     # the call failed (recorded); those facts keep only their local items
            continue
        got: dict[tuple[str, str], int] = {}
        for item in as_list(raw, "items", "usage"):
            if not isinstance(item, dict):
                _drop(rep, "not an object", stage, item)
                continue
            fid = _batch_fact_id(item, batch)
            if fid not in batch:
                _drop(rep, "unknown fact_id", stage, item)
                continue
            family = _family(item.get("family") or item.get("type"))
            if family not in FAMILIES:
                _drop(rep, "unknown family", stage, item)
                continue
            text, answer = _s(item.get("text")), _s(item.get("answer"))
            if not text:
                _drop(rep, "empty text", stage, item)
                continue
            if family in ANSWER_FAMILIES and not answer:
                _drop(rep, "missing answer", stage, item)
                continue
            if family == "cloze" and "__" not in text:
                if answer in text:
                    text = text.replace(answer, BLANK, 1)
                else:
                    _drop(rep, "cloze without a blank", stage, item)
                    continue
            if family not in ANSWER_FAMILIES:
                answer = ""
            if got.get((fid, family), 0) >= quotas[fid][family]:
                _drop(rep, "over quota", stage, item)
                continue
            if add(fid, family, text, answer, generator, stage):
                got[(fid, family)] = got.get((fid, family), 0) + 1
        short = sum(max(0, quotas[fid][fam] - got.get((fid, fam), 0)) for fid in batch for fam in FAMILIES)
        if short:
            _count(rep, "short of quota", short)
    calls.check()

    order = {fam: i for i, fam in enumerate(FAMILIES)}
    items = []
    for fid in ids:
        # Local items first, then the teacher's by family; within a family, as the teacher wrote them.
        items += sorted(per_fact[fid], key=lambda it: (it["generator"] != "local:casing", order[it["family"]]))

    if filler:
        pool = [(t, a) for t, a in _filler_items(filler) if not excl.hit(t)]
        want = round(len(items) / 9)              # filler ≈ 10% of the final corpus
        if want > len(pool):
            _note(rep, f"filler: wanted {want} items for ~10%, only {len(pool)} usable were given")
            want = len(pool)
        chosen = random.Random(f"filler:{recipe}:{seed}").sample(pool, want) if want else []
        fill = [{"fact_id": None, "family": "filler", "text": t, "answer": a, "recipe": recipe,
                 "generator": "filler", "seed": seed} for t, a in chosen]
        _count(rep, "filler items", len(fill))
        if fill:
            step = len(items) / len(fill)
            mixed, fi = [], 0
            for i, it in enumerate(items, 1):
                mixed.append(it)
                while fi < len(fill) and i >= round((fi + 1) * step):
                    mixed.append(fill[fi])
                    fi += 1
            items = mixed + fill[fi:]
    _count(rep, "usage items", len(items))
    return items
