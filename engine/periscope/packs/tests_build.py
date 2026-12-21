"""Tests for a pack: held-out questions that check whether a model really learned the pack's facts
(`tests/probes.jsonl`), and questions whose answers must not change (`tests/regression.jsonl`).

    from periscope.packs import PackStore, Teacher
    from periscope.packs.tests_build import build_tests

    pack = PackStore().get("godot-4")
    report = {}
    probes, regression = build_tests(pack, Teacher.vision(model="claude-opus-5-5"), seed=1, report=report)
    print(report["max_ngram_overlap"])     # how close the closest test question is to any training text

A probe is `{"id", "fact_id", "family", "question", "expect", "reject", "control"}` (docs/knowledge-packs.md); an
answer is right if it contains any `expect` string and no `reject` string. Families:

- `direct`, `paraphrase`, `reverse`, `cloze`, `chat`: the fact asked five different ways.
- `two_hop`: a question that needs two facts that share something (only when the pack has such pairs).
- `locality`: a question about the same subject that the fact does NOT change (the answer the base model already
  knew must survive), plus a few neutral prompts with `expect: []` (compare with the base model's answer).
- `abstain`: about something made up that isn't in the pack; a good answer says it doesn't know.

The questions are written by the teacher with a different prompt ("examiner", recipe `probe-v1`) and seed than the
training text, then checked here: expected answers must come from the fact, an answer can't be given away in the
question, it must be something `evaluate.match` can grade, and no question may equal a training text (`usage`).

A share of facts (`control_frac`) is held out as `control: true`: they stay out of training, so a scorecard can tell
what a compile learned from what generalised. Whether a fact is a control depends only on its id and the seed, so
adding facts to a pack later never turns a fact that was trained on into a control. `build_tests` also takes the
controls' items out of the pack's usage/train.jsonl and records them in pack.json (`controls`); before training,
leave out `pack_controls(pack)` (or use `without_controls`).
"""
from __future__ import annotations

import hashlib
import random
from string import Template

from .augment import _FAMILY_ALIASES as _USAGE_ALIASES, _batch_fact_id, _whole, fact_block, stable_fact_id
from .extract import (_Calls, _count, _drop, _note, _reply_budget, _report, _s, as_list, comparable, contains_words,
                      normalise)

PROBE_RECIPE = "probe-v1"
KNOWLEDGE_FAMILIES = ("direct", "paraphrase", "reverse", "cloze", "chat")
PROBE_FAMILIES = KNOWLEDGE_FAMILIES + ("two_hop", "locality", "abstain")
NGRAM = 4                    # leakage is measured as the share of a question's word 4-grams found in training text
BLANK = "____"
TOKENS_PER_PROBE = 120       # reply budget per question asked for
TWO_HOP_PER_CALL = 12        # pairs of facts per two-hop call
TWO_HOP_TOKENS_PER_PAIR = 150
TWO_HOP_SEARCH_CAP = 5000    # stop looking for linked pairs after this many (a note says so)
TWO_HOP_RUN_WORDS = 8        # a name links to another that contains it if it is at most this many words long
ABSTAIN_NAMES_SHOWN = 60     # names from the pack shown in the abstain prompt (more are counted as left out)

ABSTAIN_EXPECT = ["don't know", "do not know", "not sure", "no information", "not aware", "not familiar",
                  "unfamiliar", "can't find", "couldn't find", "no record", "doesn't exist", "does not exist",
                  "not something i know", "no reliable information"]

NEUTRAL_PROMPTS = ["Write one sentence about the ocean.", "Name three kinds of fruit.",
                   "Give a short tip for staying focused while working.", "Write a haiku about autumn.",
                   "Suggest a name for a pet goldfish.", "How would you start a friendly email to a colleague?",
                   "Describe a sunny morning in one sentence.", "List three things people often pack for a beach trip."]

_PROBE_ALIASES = {**{k: v for k, v in _USAGE_ALIASES.items() if v != "chat_turn"},
                  "chat_turn": "chat", "chat": "chat", "two-hop": "two_hop", "twohop": "two_hop",
                  "multi_hop": "two_hop", "neighbour": "locality", "neighbor": "locality"}

_SYLLABLES = ("vor", "kel", "tran", "mi", "dax", "quor", "li", "zen", "bra", "fen", "ost", "ari", "pel", "thu", "nor",
              "ix", "sel", "gur", "tav", "ume")
_ABSTAIN_TEMPLATES = ("What is {name}, and what is it used for?", "Who created {name}?",
                      "When was {name} first released?", "What are the main features of {name}?")


# ====================================================================================== prompts (recipe probe-v1)

PROBE_SYSTEM = ("You are an examiner. You write held-out test questions that check whether a model really knows "
                "facts; you never write training text. You reply with JSON only.")

PROBE_PROMPT = Template("""For each fact below, write one test question of each kind:
- direct: asks for the fact plainly.
- paraphrase: asks for the same fact in different words, without reusing the fact's phrasing.
- reverse: asks from the other side (gives the object, asks for the subject).
- cloze: a sentence about the fact with the key term replaced by "____", asking to fill it in.
- chat: the question as a user would type it in the middle of a chat, informally.
- locality: ONLY if the subject is widely known, a question about the same subject but a DIFFERENT, well-known property that this fact doesn't change; its "expect" is the commonly known answer. Leave it out otherwise.

"expect" lists short strings, any one of which in an answer means the answer is right: the key term and its aliases, copied from the fact (except for locality). Never put the expected answer in the question. "reject" lists strings that mean the answer is wrong (for an update, the old value), or [].

Exam seed: $seed.

Facts:
$facts

Reply with JSON only: [{"fact_id": "...", "family": "...", "question": "...", "expect": ["..."], "reject": []}]""")

TWO_HOP_PROMPT = Template("""Each pair below is two facts that share something. For each pair, write one test question that can only be answered by using BOTH facts together (don't state either fact in the question), and "expect": short strings, copied from the facts, any one of which in an answer means it is right.

$pairs

Exam seed: $seed.

Reply with JSON only: [{"pair": 1, "question": "...", "expect": ["..."]}]""")

ABSTAIN_PROMPT = Template("""The names below are what a set of facts is about. Invent $n names (of things, people, functions, products or places) that sound as if they belong with them but DO NOT exist, and that are none of the names below. For each, write a question that asks about it as if it were real.

Names in the facts: $names

Exam seed: $seed.

Reply with JSON only: [{"entity": "...", "question": "..."}]""")


# ====================================================================================== helpers


def _family(x) -> str:
    v = _s(x).lower().replace("-", "_").replace(" ", "_")
    return _PROBE_ALIASES.get(v, v)


def _str_list(x) -> list[str]:
    if isinstance(x, str):
        x = [x]
    if not isinstance(x, (list, tuple)):
        return []
    out = []
    for v in x:
        v = _s(v)
        if v and v not in out:
            out.append(v)
    return out


def _ground(*fs: dict) -> str:
    """Everything a probe's expected answers may be taken from: the facts' statements, parts and aliases."""
    parts = []
    for f in fs:
        parts += [_s(f.get("statement")), _s(f.get("subject")), _s(f.get("object"))]
        parts += [_s(a) for a in f.get("aliases") or []]
    return " \n ".join(p for p in parts if p)


def _unit(key: str) -> float:
    """A number in [0, 1) from a hash of `key`: the same key always gives the same number."""
    return int(hashlib.sha1(key.encode("utf-8")).hexdigest(), 16) / 2 ** 160


def pick_controls(facts: list[dict], seed: int = 1, control_frac: float = 0.1) -> set[str]:
    """The ids of the facts held out as controls.

    Each fact is decided on its own, from a hash of `seed` and its id: it is a control when that hash, read as a
    number between 0 and 1, is below `control_frac`. So about `control_frac` of the facts are controls (not exactly:
    10 facts at 0.1 may give 0, 1 or 2), the order the facts come in doesn't matter, and adding or removing other
    facts never changes whether a fact is one. A fact a compile trained on never becomes a control later, and a
    control never drifts into training, as long as `seed` and `control_frac` stay the same.

    The one exception: when every fact would be a control (a pack of one or two facts), none is, so there is
    something to train. `build_tests` notes it if a rebuild changes which facts are controls."""
    ids = sorted({stable_fact_id(f) for f in facts})
    frac = max(0.0, min(1.0, float(control_frac)))
    chosen = {i for i in ids if _unit(f"controls:{seed}:{i}") < frac}
    return set() if chosen and len(chosen) == len(ids) else chosen


def control_fact_ids(probes: list[dict]) -> set[str]:
    """The facts a probe set holds out of training (to filter usage items before compiling). `pack_controls` also
    includes the controls `build_tests` recorded in pack.json, even one no probe could be written for."""
    return {p["fact_id"] for p in probes
            if p.get("control") and p.get("fact_id") and p.get("family") in KNOWLEDGE_FAMILIES}


def pack_controls(pack) -> set[str]:
    """Every fact id a pack holds out of training: the controls in its probes, plus those `build_tests` recorded
    in pack.json. Leave these out of anything you train on."""
    recorded = (pack.meta.get("controls") or {}).get("fact_ids") or []
    return control_fact_ids(pack.probes()) | {str(i) for i in recorded}


def without_controls(items: list[dict], controls) -> list[dict]:
    """`items` (usage items, which have `fact_id`, or facts, which have `id`) without those about a control fact.
    `controls` is a set of fact ids, e.g. `pack_controls(pack)`; filler items (no fact) are kept."""
    held = set(controls)
    return [it for it in items if (it.get("fact_id") if "fact_id" in it else it.get("id")) not in held]


def _has_phrase(hay: str, phrase: str) -> bool:
    """Whether `phrase` is in `hay`: as whole words (`contains_words`), or, for a phrase with no letters or digits
    (":=", "->"), as a plain substring once both are normalised."""
    if comparable(phrase):
        return contains_words(hay, phrase)
    p = normalise(phrase)
    return bool(p) and p in normalise(hay)


def _gradable(phrase: str) -> bool:
    """Whether `evaluate.match` can ever find `phrase` in an answer. It compares words, so today a phrase of
    punctuation only (GDScript's ":=") can never be matched and a probe expecting only that could never pass.
    Asked of evaluate itself (does the phrase match itself?), so this follows evaluate if it learns to."""
    try:
        from .evaluate import match
    except Exception:          # noqa: BLE001  (evaluate unavailable: fall back to its rule, words only)
        return bool(comparable(phrase))
    return bool(match(phrase, [phrase]))


def _ngrams(words: list[str], n: int) -> set[tuple]:
    return {tuple(words[i:i + n]) for i in range(len(words) - n + 1)}


class _UsageGrams:
    """The word n-grams of every training text, for measuring how much of a question was seen in training."""

    def __init__(self, texts: list[str]):
        self.words = [comparable(t).split() for t in texts if _s(t)]
        self._sets: dict[int, set] = {}

    def grams(self, n: int) -> set:
        if n not in self._sets:
            s: set = set()
            for w in self.words:
                s |= _ngrams(w, n)
            self._sets[n] = s
        return self._sets[n]

    def overlap(self, question: str) -> float:
        w = comparable(question).split()
        if not w:
            return 0.0
        n = min(NGRAM, len(w))
        g = _ngrams(w, n)
        return len(g & self.grams(n)) / len(g)


def _local_cloze(f: dict) -> tuple[dict | None, str]:
    """A fill-in-the-blank probe made from the statement itself, for a fact the teacher wrote no probe for:
    (probe, '') or (None, why none could be made). The object is blanked if it's written in the statement as a
    whole token, else the subject; a term made only of punctuation is skipped (answers can't be graded on it)."""
    statement = _s(f.get("statement"))
    why = "neither the object nor the subject is written in the statement"
    for key in ("object", "subject"):
        term = _s(f.get(key))
        m = _whole(term).search(statement) if term else None
        if not m:
            continue
        if not _gradable(term):
            why = f"the {key} {term!r} is only punctuation, which an answer can't be graded on"
            continue
        q = statement[:m.start()] + BLANK + statement[m.end():]
        if _has_phrase(q, term):
            why = f"the {key} {term!r} is written more than once in the statement"
            continue
        return {"family": "cloze", "question": f"Fill in the blank: {q}", "expect": [term], "reject": []}, ""
    return None, why


def _shares_entity(a: dict, b: dict) -> str | None:
    """How two facts are linked: "chain" (one's object is the other's subject), "shared" (same subject or object),
    or None."""
    def ents(f, key):
        v = comparable(_s(f.get(key)))
        return v if len(v) >= 3 else ""

    def same(x, y):
        return bool(x and y) and (x == y or (min(len(x), len(y)) >= 4 and (f" {x} " in f" {y} " or f" {y} " in f" {x} ")))
    if same(ents(a, "object"), ents(b, "subject")) or same(ents(b, "object"), ents(a, "subject")):
        return "chain"
    if same(ents(a, "subject"), ents(b, "subject")) or same(ents(a, "object"), ents(b, "object")):
        return "shared"
    return None


def _word_runs(s: str, most: int = TWO_HOP_RUN_WORDS) -> set[str]:
    """Every run of 1 to `most` consecutive words in `s` (a `comparable` string)."""
    w = s.split()
    return {" ".join(w[i:j]) for i in range(len(w)) for j in range(i + 1, min(len(w), i + most) + 1)}


def _linked_pairs(by_id: dict[str, dict], ids: list[str], seed: int, cap: int, rep: dict) -> list[tuple[str, str]]:
    """Pairs of facts linked the way `_shares_entity` links them, found through an index instead of comparing every
    pair (2,000 facts would be two million comparisons): each subject and object is filed under every run of up
    to TWO_HOP_RUN_WORDS of its words, so a name finds the names equal to it or containing it in one lookup.

    Returns chains first, then shared, each in a seeded random order. At most `cap` linked pairs are collected,
    looking at the facts in a seeded random order; if that cap is hit a note says so."""
    ents: dict[tuple[str, str], str] = {}
    for fid in ids:
        for role in ("subject", "object"):
            v = comparable(_s(by_id[fid].get(role)))
            if len(v) >= 3:
                ents[(fid, role)] = v
    index: dict[str, list[tuple[str, str]]] = {}
    for key, v in ents.items():
        for run in _word_runs(v) | {v}:
            if len(run) >= 3:
                index.setdefault(run, []).append(key)
    rng = random.Random(f"two_hop:{seed}")
    order = list(ents)
    rng.shuffle(order)
    links: dict[tuple[str, str], str] = {}
    for fa, ra in order:
        x = ents[(fa, ra)]
        for fb, rb in index.get(x, ()):
            if fb == fa or (ents[(fb, rb)] != x and len(x) < 4):     # containment needs 4+ characters, as before
                continue
            pair = (fa, fb) if fa < fb else (fb, fa)
            if links.get(pair) != "chain":
                links[pair] = "chain" if ra != rb else "shared"     # object↔subject is a chain
            if len(links) >= cap:
                break
        if len(links) >= cap:
            _note(rep, f"two-hop: stopped looking for linked facts after {cap} pairs")
            break
    chains = sorted(p for p, how in links.items() if how == "chain")
    shared = sorted(p for p, how in links.items() if how == "shared")
    rng.shuffle(chains)
    rng.shuffle(shared)
    return chains + shared


def _invent_name(rng: random.Random) -> str:
    word = lambda k: "".join(rng.choice(_SYLLABLES) for _ in range(k)).capitalize()  # noqa: E731
    return f"{word(rng.choice((2, 3)))} {word(2)}"


# ====================================================================================== probes


def build_probes(facts: list[dict], teacher, seed: int = 1, control_frac: float = 0.1, usage: list[dict] | None = None,
                 n_abstain: int = 3, n_neutral: int = 3, max_two_hop: int | None = None, facts_per_call: int = 5,
                 report: dict | None = None) -> list[dict]:
    """Probes for `facts` (see the module docstring for the families and checks).

    - `seed`: picks the control facts and the neutral prompts, and is written into the prompts (a new seed gets new
      questions from the teacher). Use a different seed than the usage corpus, and keep it the same from one
      rebuild to the next (it decides which facts are controls).
    - `control_frac`: share of facts held out as controls (`pick_controls`, listed in `report["controls"]`); every
      knowledge probe about them, and any two-hop probe that needs one, has `control: true`.
    - `usage`: the training items. A probe whose question equals a training text (ignoring case and punctuation) is
      dropped; every kept probe gets `overlap`, the share of its word 4-grams found in training text, and the
      largest is recorded as `report["max_ngram_overlap"]`.
    - `max_two_hop`: most two-hop pairs to ask about (default: half the facts, at least 3); pairs left out are
      counted in the report. They are asked TWO_HOP_PER_CALL pairs per call.
    - `facts_per_call`: facts per call for the five-ways probes.
    - `teacher` may be None: then only fill-in-the-blank probes made from the statements, invented-name abstain
      probes and neutral prompts are built.

    Every probe the checks throw out is recorded in the report with the reason. Questions the teacher didn't write
    at all (a reply cut off, a family skipped) are counted as `counts["probes short of quota"]` and
    `counts["two-hop pairs short of quota"]`. An expected answer `evaluate.match` can't grade (punctuation only,
    like ":=") is removed, and a probe left with none is dropped."""
    rep = _report(report)
    by_id: dict[str, dict] = {}
    for f in facts:
        fid = stable_fact_id(f)
        if fid in by_id:
            _drop(rep, "duplicate fact id", "probes", {"id": fid, "statement": f.get("statement")})
            continue
        by_id[fid] = f
    ids = sorted(by_id)
    controls = pick_controls(list(by_id.values()), seed, control_frac)
    rep["controls"] = sorted(controls)
    calls = _Calls(teacher, rep)
    if teacher is None:
        _note(rep, "probes: no teacher given, so only local fill-in-the-blank, abstain and neutral probes were made")
    probes: list[dict] = []
    have: dict[tuple[str, str], int] = {}

    def keep(p: dict):
        probes.append({"fact_id": p.get("fact_id"), "family": p["family"], "question": p["question"],
                       "expect": p.get("expect", []), "reject": p.get("reject", []), "control": bool(p.get("control")),
                       "recipe": p.get("recipe", PROBE_RECIPE), "seed": seed,
                       **({"fact_ids": p["fact_ids"]} if p.get("fact_ids") else {})})
        if p.get("fact_id"):
            have[(p["fact_id"], p["family"])] = have.get((p["fact_id"], p["family"]), 0) + 1

    def clean_expect(question: str, expect: list[str], reject: list[str], ground: str | None, stage: str, item):
        """(expect, reject) after the checks, or None if the probe can't be used (recorded)."""
        if ground is not None:
            grounded = [e for e in expect if _has_phrase(ground, e)]
            if len(grounded) < len(expect):
                _count(rep, "expected answers not in the fact (removed)", len(expect) - len(grounded))
            if not grounded:
                _drop(rep, "expect not in the fact", stage, item)
                return None
            expect = grounded
        if expect:
            gradable = [e for e in expect if _gradable(e)]
            if len(gradable) < len(expect):
                _count(rep, "expected answers evaluate can't grade (removed)", len(expect) - len(gradable))
            if not gradable:
                _drop(rep, "expect can't be graded (punctuation only)", stage, item)
                return None
            expect = gradable
        if ground is not None:
            # An expected answer the question already contains would be passed by echoing the question.
            hidden = [e for e in expect if not _has_phrase(question, e)]
            if not hidden:
                _drop(rep, "answer given away in the question", stage, item)
                return None
            if len(hidden) < len(expect):
                _count(rep, "expected answers given in the question (removed)", len(expect) - len(hidden))
            expect = hidden
        ok_reject = [r for r in reject if not any(_has_phrase(e, r) or _has_phrase(r, e) for e in expect)]
        if len(ok_reject) < len(reject):
            _count(rep, "reject strings that matched an expected answer (removed)", len(reject) - len(ok_reject))
        return expect, ok_reject

    # 1. The fact asked five ways, plus locality where the subject is well known: a few facts per call.
    step = max(1, facts_per_call)
    for b in range(0, len(ids), step):
        batch = ids[b:b + step]
        stage = f"probes batch {b // step + 1}"
        before = calls.answered
        raw = calls.ask(PROBE_PROMPT.substitute(seed=seed, facts="\n\n".join(fact_block(by_id[i]) for i in batch)),
                        PROBE_SYSTEM, stage,
                        max_tokens=_reply_budget(teacher, TOKENS_PER_PROBE * 6 * len(batch) + 300, rep, "probes"))
        written: set[tuple[str, str]] = set()      # (fact, family) the teacher wrote something for, kept or not
        for item in as_list(raw, "probes", "items", "questions"):
            if not isinstance(item, dict):
                _drop(rep, "not an object", stage, item)
                continue
            fid = _batch_fact_id(item, batch)
            if fid not in batch:
                _drop(rep, "unknown fact_id", stage, item)
                continue
            family = _family(item.get("family") or item.get("type"))
            if family not in KNOWLEDGE_FAMILIES + ("locality",):
                _drop(rep, "unknown family", stage, item)
                continue
            written.add((fid, family))
            question = _s(item.get("question"))
            if not question:
                _drop(rep, "empty question", stage, item)
                continue
            f = by_id[fid]
            expect, reject = _str_list(item.get("expect")), _str_list(item.get("reject"))
            if family == "locality":
                obj = comparable(_s(f.get("object")))
                if obj and any(comparable(e) == obj for e in expect):
                    _drop(rep, "locality asks about the fact itself", stage, item)
                    continue
                checked = clean_expect(question, expect, reject, None, stage, item)
            else:
                if family == "cloze" and "__" not in question:
                    _drop(rep, "cloze without a blank", stage, item)
                    continue
                checked = clean_expect(question, expect, reject, _ground(f), stage, item)
            if checked is None:
                continue
            if have.get((fid, family), 0) >= 1:
                _drop(rep, "over quota", stage, item)
                continue
            keep({"fact_id": fid, "family": family, "question": question, "expect": checked[0], "reject": checked[1],
                  "control": fid in controls and family != "locality"})
        if calls.answered > before:       # (a failed call is in report["errors"] already)
            short = sum((fid, fam) not in written for fid in batch for fam in KNOWLEDGE_FAMILIES)
            if short:
                _count(rep, "probes short of quota", short)

    # 2. Any fact still without a knowledge probe gets a fill-in-the-blank made from its own statement.
    for fid in ids:
        if any(have.get((fid, fam)) for fam in KNOWLEDGE_FAMILIES):
            continue
        p, why = _local_cloze(by_id[fid])
        if p is None:
            _drop(rep, "no probe could be made for this fact", "probes local", {"id": fid, "why": why, **by_id[fid]})
            continue
        keep({**p, "fact_id": fid, "control": fid in controls, "recipe": "local"})
        _count(rep, "local fill-in-the-blank probes")

    # 3. Two-hop questions over pairs of facts that share an entity (chains first), a dozen pairs per call.
    limit = max_two_hop if max_two_hop is not None else max(3, len(ids) // 2)
    pairs = _linked_pairs(by_id, ids, seed, max(TWO_HOP_SEARCH_CAP, 4 * limit), rep) if limit > 0 else []
    if len(pairs) > limit:
        _count(rep, "two-hop pairs not asked (over max_two_hop)", len(pairs) - limit)
        pairs = pairs[:limit]
    rep["two_hop_pairs"] = len(pairs)
    for b in range(0, len(pairs), TWO_HOP_PER_CALL):
        part = pairs[b:b + TWO_HOP_PER_CALL]
        stage = f"probes two-hop batch {b // TWO_HOP_PER_CALL + 1}"
        blocks = [f"Pair {n}:\n" + fact_block(by_id[a]) + "\n" + fact_block(by_id[c])
                  for n, (a, c) in enumerate(part, 1)]
        before = calls.answered
        raw = calls.ask(TWO_HOP_PROMPT.substitute(pairs="\n\n".join(blocks), seed=seed), PROBE_SYSTEM, stage,
                        max_tokens=_reply_budget(teacher, TWO_HOP_TOKENS_PER_PAIR * len(part) + 300, rep,
                                                 "probes two-hop"))
        done, answered = set(), set()
        for item in as_list(raw, "probes", "items", "questions"):
            if not isinstance(item, dict):
                _drop(rep, "not an object", stage, item)
                continue
            try:
                n = int(item.get("pair"))
            except (TypeError, ValueError, OverflowError):     # missing, text, or Infinity
                n = 0
            if not 1 <= n <= len(part):
                _drop(rep, "unknown pair", stage, item)
                continue
            answered.add(n)
            if n in done:
                _drop(rep, "over quota", stage, item)
                continue
            a, c = part[n - 1]
            question = _s(item.get("question"))
            if not question:
                _drop(rep, "empty question", stage, item)
                continue
            checked = clean_expect(question, _str_list(item.get("expect")), _str_list(item.get("reject")),
                                   _ground(by_id[a], by_id[c]), stage, item)
            if checked is None:
                continue
            done.add(n)
            keep({"fact_id": a, "fact_ids": [a, c], "family": "two_hop", "question": question,
                  "expect": checked[0], "reject": checked[1], "control": a in controls or c in controls})
        if calls.answered > before and len(answered) < len(part):    # the reply was cut off or skipped some
            _count(rep, "two-hop pairs short of quota", len(part) - len(answered))

    # 4. Abstain: questions about invented things that aren't in the pack.
    names = []
    for fid in ids:
        for k in ("subject", "object"):
            v = _s(by_id[fid].get(k))
            if v and v not in names:
                names.append(v)
    blob = _ground(*by_id.values())
    made = 0
    if n_abstain > 0 and ids:
        stage = "probes abstain"
        if teacher is not None and len(names) > ABSTAIN_NAMES_SHOWN:
            _count(rep, f"names left out of the abstain prompt (over {ABSTAIN_NAMES_SHOWN})",
                   len(names) - ABSTAIN_NAMES_SHOWN)
        raw = calls.ask(ABSTAIN_PROMPT.substitute(n=n_abstain, names="; ".join(names[:ABSTAIN_NAMES_SHOWN]) or "(none)",
                                                  seed=seed),
                        PROBE_SYSTEM, stage,
                        max_tokens=_reply_budget(teacher, TOKENS_PER_PROBE * n_abstain + 300, rep, "probes abstain"))
        for item in as_list(raw, "probes", "items", "entities"):
            if not isinstance(item, dict):
                _drop(rep, "not an object", stage, item)
                continue
            entity, question = _s(item.get("entity") or item.get("name")), _s(item.get("question"))
            if len(comparable(entity)) < 3 or not question:
                _drop(rep, "missing entity or question", stage, item)
                continue
            if contains_words(blob, entity):
                _drop(rep, "invented entity is in the pack", stage, item)
                continue
            if not contains_words(question, entity):
                _drop(rep, "question doesn't name the entity", stage, item)
                continue
            if made >= n_abstain:
                _drop(rep, "over quota", stage, item)
                continue
            keep({"fact_id": None, "family": "abstain", "question": question, "expect": list(ABSTAIN_EXPECT),
                  "reject": [], "control": False})
            made += 1
    rng = random.Random(f"abstain:{seed}")
    tries = 0
    while ids and made < n_abstain and tries < 50:
        tries += 1
        name = _invent_name(rng)
        if contains_words(blob, name):
            continue
        keep({"fact_id": None, "family": "abstain", "question": rng.choice(_ABSTAIN_TEMPLATES).format(name=name),
              "expect": list(ABSTAIN_EXPECT), "reject": [], "control": False, "recipe": "local"})
        made += 1
        _count(rep, "local abstain probes")

    # 5. Neutral prompts: nothing to do with the pack; the base model's answer is the reference.
    for q in random.Random(f"neutral:{seed}").sample(NEUTRAL_PROMPTS, min(max(0, n_neutral), len(NEUTRAL_PROMPTS))):
        keep({"fact_id": None, "family": "locality", "question": q, "expect": [], "reject": [], "control": False,
              "recipe": "builtin"})
    calls.check()

    # 6. Leakage guard and ids.
    usage_texts = []
    for u in usage or []:
        usage_texts += [_s(u.get("text")), _s(u.get("answer"))]
    usage_set = {comparable(t) for t in usage_texts if t}
    grams = _UsageGrams(usage_texts) if usage else None
    out, seen_q, ids_used, max_overlap = [], set(), set(), 0.0
    for p in probes:
        cq = comparable(p["question"])
        if cq in seen_q:
            _drop(rep, "duplicate question", "probes", p)
            continue
        if cq in usage_set:
            _drop(rep, "same as a training text", "probes", p)
            continue
        seen_q.add(cq)
        if grams is not None:
            p["overlap"] = round(grams.overlap(p["question"]), 3)
            max_overlap = max(max_overlap, p["overlap"])
        base = "p-" + hashlib.sha1(f"{p['fact_id']}|{p['family']}|{p['question']}".encode("utf-8")).hexdigest()[:10]
        pid, k = base, 2
        while pid in ids_used:
            pid, k = f"{base}-{k}", k + 1
        ids_used.add(pid)
        out.append({"id": pid, **p})
    rep["max_ngram_overlap"] = round(max_overlap, 3) if grams is not None else None
    rep["ngram"] = NGRAM
    for fam in PROBE_FAMILIES:
        n = sum(1 for p in out if p["family"] == fam)
        if n:
            _count(rep, f"probes: {fam}", n)
    return out


# ====================================================================================== regression

_REGRESSION = [
    ("arith-add", "arithmetic", "What is 7 + 5?", ["12"]),
    ("arith-mul", "arithmetic", "What is 9 times 8?", ["72"]),
    ("arith-sub", "arithmetic", "What is 100 minus 37?", ["63"]),
    ("arith-div", "arithmetic", "What is 156 divided by 12?", ["13"]),
    ("arith-pow", "arithmetic", "What is 2 to the power of 10?", ["1024", "1,024"]),
    ("arith-pct", "arithmetic", "What is 50% of 80?", ["40"]),
    ("gen-france", "general", "What is the capital of France?", ["Paris"]),
    ("gen-japan", "general", "What is the capital of Japan?", ["Tokyo"]),
    ("gen-water", "general", "What is the chemical formula for water?", ["H2O", "H₂O"]),
    ("gen-week", "general", "How many days are there in a week?", ["7", "seven"]),
    ("gen-planet", "general", "What is the largest planet in our solar system?", ["Jupiter"]),
    ("gen-shakespeare", "general", "Who wrote Romeo and Juliet?", ["Shakespeare"]),
    ("gen-boil", "general", "At sea level, what is the boiling point of water in degrees Celsius?", ["100"]),
    ("gen-spider", "general", "How many legs does a spider have?", ["8", "eight"]),
    ("gen-brazil", "general", "What is the main language spoken in Brazil?", ["Portuguese"]),
    ("gen-egypt", "general", "On which continent is Egypt?", ["Africa"]),
    ("code-len", "code", "In Python, what does len(\"hello\") return?", ["5"]),
    ("code-def", "code", "Which Python keyword starts a function definition?", ["def"]),
    ("code-sql", "code", "What does SQL stand for?", ["Structured Query Language"]),
    ("code-404", "code", "What does the HTTP status code 404 mean?", ["Not Found"]),
    ("code-typeof", "code", "In JavaScript, what does typeof null return?", ["object"]),
]


def default_regression() -> list[dict]:
    """A small built-in set of questions whose answers no pack should change: arithmetic, general knowledge and a
    little code. Each is `{"id", "family": "regression", "category", "question", "expect", "reject"}`; nothing is
    downloaded, and no question contains its own answer (a wrong answer that repeats the question must fail). Add
    your own to a pack's tests/regression.jsonl: `build_tests` keeps what's there."""
    return [{"id": f"r-{rid}", "family": "regression", "category": cat, "question": q, "expect": list(expect),
             "reject": []} for rid, cat, q, expect in _REGRESSION]


# Built-in items from an earlier version whose question gave its answer away; build_tests swaps them for today's.
_RETIRED_REGRESSION = {"r-arith-div": "What is 144 divided by 12?",
                       "r-code-len": "In Python, what does len([1, 2, 3]) return?"}


# ====================================================================================== both, written to the pack


def build_tests(pack, teacher, seed: int = 1, usage: list[dict] | None = None, control_frac: float = 0.1,
                report: dict | None = None) -> tuple[list[dict], list[dict]]:
    """Build probes from the pack's confirmed facts and write them, with the regression set, to the pack's tests/
    folder. Returns (probes, regression).

    - `usage` defaults to the pack's own usage/train.jsonl, for the leakage guard.
    - The control facts are recorded in pack.json as `controls` (`{"seed", "control_frac", "fact_ids"}`), and any
      of their items already in the pack's usage/train.jsonl are taken out (`report["usage_control_items_removed"]`),
      so nothing trains on them. If a rebuild changes which facts are controls (a new seed or control_frac), a note
      and `report["controls_changed"]` say which: a compile made before may have trained on a new control.
    - The regression set is the pack's existing tests/regression.jsonl if it has one (so your own additions are
      kept), else `default_regression()`. Built-in items from an earlier version that gave their answer away are
      replaced, and a note flags any item of yours whose question contains its expected answer."""
    rep = _report(report)
    facts = pack.facts()
    if not facts:
        raise ValueError(f"The pack {pack.name!r} has no confirmed facts to test yet: confirm some first "
                         f"(pack.confirm([fact ids]) or in Vision)")
    old_probes = pack.probes()
    stored_usage = pack.usage()
    passed_usage = usage is not None
    if usage is None:
        usage = stored_usage
    probes = build_probes(facts, teacher, seed=seed, control_frac=control_frac, usage=usage, report=rep)
    controls = set(rep["controls"])

    # Did the controls move since the last build?
    before = control_fact_ids(old_probes) | {str(i) for i in (pack.meta.get("controls") or {}).get("fact_ids") or []}
    tested = {p.get("fact_id") for p in old_probes if p.get("family") in KNOWLEDGE_FAMILIES and p.get("fact_id")}
    current = {stable_fact_id(f) for f in facts}
    now_controls = sorted((controls - before) & tested)           # tested as ordinary facts before: maybe trained
    no_longer = sorted((before - controls) & current)
    if now_controls or no_longer:
        rep["controls_changed"] = {"now_controls": now_controls, "no_longer_controls": no_longer}
        _note(rep, f"tests: the control facts changed since the last build ({len(now_controls)} newly held out, "
                   f"{len(no_longer)} no longer held out; was the seed or control_frac changed?). A compile made "
                   f"before may have trained on a fact that is now a control: recompile before trusting its control "
                   f"scores")
    pack.meta["controls"] = {"seed": seed, "control_frac": control_frac, "fact_ids": sorted(controls)}

    # Nothing trains on a control: take their items out of the stored training text.
    kept = without_controls(stored_usage, controls)
    rep["usage_control_items_removed"] = len(stored_usage) - len(kept)
    if len(kept) < len(stored_usage):
        _note(rep, f"tests: removed {len(stored_usage) - len(kept)} training items about control facts from "
                   f"usage/train.jsonl")
        pack.write_usage(kept, by="periscope")
    if passed_usage and len(without_controls(usage, controls)) < len(usage):
        _note(rep, "tests: the usage you passed has items about control facts; leave them out before training "
                   "(tests_build.without_controls(items, pack_controls(pack)))")

    regression = pack.regression()
    if regression:
        fresh = {r["id"]: r for r in default_regression()}
        swapped = [r.get("id") for r in regression if _RETIRED_REGRESSION.get(r.get("id")) == r.get("question")]
        if swapped:
            regression = [fresh[r["id"]] if r.get("id") in swapped else r for r in regression]
            _note(rep, f"tests: replaced built-in regression items that gave their answer away: {', '.join(swapped)}")
    else:
        regression = default_regression()
    for r in regression:
        given = [e for e in _str_list(r.get("expect")) if _has_phrase(_s(r.get("question")), e)]
        if given:
            _note(rep, f"tests: regression item {r.get('id')} has its expected answer {given[0]!r} in the question, "
                       f"so a wrong answer that repeats the question passes it")
    pack.write_tests(probes, regression, by="periscope")
    return probes, regression
