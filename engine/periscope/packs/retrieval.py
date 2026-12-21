"""Retrieval over a pack's facts: find the facts that bear on a question and show them to the model as a short block.

Research keeps finding that retrieval beats editing the weights on most tests, so every scorecard runs a
"retrieval" condition next to the closed-book one: it is the bar a compiled model has to clear to be worth it.

    from periscope.packs.retrieval import FactIndex, facts_block
    index = FactIndex(pack.facts())
    for score, fact in index.search("what replaced KinematicBody2D?", k=3):
        print(f"{score:.2f}  {fact['statement']}")
    print(facts_block(index, "what replaced KinematicBody2D?", pack_name=pack.name))

The ranking is plain BM25 written out in Python (no dependencies, a few thousand facts in well under a second), and
the block's text format is mirrored in Vision (Swift), so the two apps put the same facts in front of a model.
"""
from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter

# Words too common to say anything about which fact a question is about. Kept short on purpose: a word dropped here
# can never match, so only true filler goes in. "s" and "t" are what's left of "what's" / "don't" after splitting.
STOPWORDS = frozenset("""
a an and are as at be by can do does for from how i in is it its of on or s t that the this to was were what when
where which who why will with you your
""".split())

_WORD = re.compile(r"[^\W_]+")   # runs of Unicode letters and digits: "_" and all punctuation split words


def tokenize(text: str) -> list[str]:
    """Words for matching: NFKC-normalise, lowercase, split on anything that isn't a letter or digit (so
    `move_and_slide()` is `move`, `slide` once "and" is dropped and `Godot 4.3` is `godot`, `4`, `3`), and drop
    STOPWORDS. Digits are kept: version numbers matter here. `CharacterBody2D` stays one word, `characterbody2d`."""
    text = unicodedata.normalize("NFKC", str(text or "")).lower()
    return [w for w in _WORD.findall(text) if w not in STOPWORDS]


def _names(fact: dict) -> list[str]:
    """The fact's subject and aliases: the names a question would use for what the fact is about."""
    names = [fact.get("subject")]
    aliases = fact.get("aliases") or []
    if isinstance(aliases, str):
        aliases = [aliases]
    names += list(aliases)
    return [str(n) for n in names if n and str(n).strip()]


def _contains_run(haystack: list[str], needle: list[str]) -> bool:
    """True when the words of `needle` appear next to each other, in order, in `haystack`."""
    n = len(needle)
    if not n or n > len(haystack):
        return False
    return any(haystack[i:i + n] == needle for i in range(len(haystack) - n + 1))


class FactIndex:
    """BM25 over facts, with a small boost when the question names a fact's subject or one of its aliases.

    Each fact is indexed as the words of its `statement`, `subject`, `aliases` and `object` together (see
    `tokenize`). A query scores, for each distinct query word `t` the fact contains,

        idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * len / avg_len))
        idf(t) = ln(1 + (N - df + 0.5) / (df + 0.5))

    where `tf` is how often `t` occurs in the fact, `len` the fact's word count, `N` the number of facts and `df` the
    number of facts containing `t` (the usual Okapi BM25, with the always-positive Lucene idf). On top of that, when
    the query contains a fact's subject or an alias as a run of words ("DGX Spark" in "how much memory does a DGX
    Spark have"), the fact gets `boost` times the summed idf of that name's words; only the best-matching name
    counts, so a fact can't stack boosts. `boost=0` turns it off.

    Facts are used as given (dicts in the knowledge-pack/1 fact shape); missing or odd fields are read as empty.
    """

    def __init__(self, facts: list[dict], k1: float = 1.5, b: float = 0.75, boost: float = 0.5):
        self.facts = [f for f in (facts or []) if isinstance(f, dict)]
        self.k1, self.b, self.boost = float(k1), float(b), float(boost)
        self._docs: list[Counter] = []
        self._lens: list[int] = []
        self._names: list[list[list[str]]] = []
        df: Counter = Counter()
        for f in self.facts:
            aliases = f.get("aliases") or []
            if isinstance(aliases, str):
                aliases = [aliases]
            text = " ".join(str(x) for x in [f.get("statement"), f.get("subject"), *aliases, f.get("object")] if x)
            words = tokenize(text)
            counts = Counter(words)
            self._docs.append(counts)
            self._lens.append(len(words))
            self._names.append([toks for toks in (tokenize(n) for n in _names(f)) if toks])
            df.update(counts.keys())
        self._n = len(self.facts)
        self._avg = (sum(self._lens) / self._n) if self._n else 0.0
        self._idf = {t: math.log(1.0 + (self._n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def __len__(self) -> int:
        return self._n

    def idf(self, word: str) -> float:
        """The idf of one (already tokenized) word; 0 for a word no fact contains."""
        return self._idf.get(word, 0.0)

    def score(self, query: str | list[str], i: int) -> float:
        """The score of fact number `i` for `query` (a string, or words from `tokenize`)."""
        q = tokenize(query) if isinstance(query, str) else list(query)
        counts, length = self._docs[i], self._lens[i]
        norm = self.k1 * (1.0 - self.b + self.b * (length / self._avg if self._avg else 0.0))
        s = 0.0
        for t in dict.fromkeys(q):              # distinct words, in order
            tf = counts.get(t, 0)
            if tf:
                s += self._idf[t] * tf * (self.k1 + 1.0) / (tf + norm)
        if self.boost and s > 0:
            best = max((sum(self.idf(t) for t in name) for name in self._names[i] if _contains_run(q, name)),
                       default=0.0)
            s += self.boost * best
        return s

    def search(self, query: str, k: int = 5, min_score: float = 0.0) -> list[tuple[float, dict]]:
        """The `k` best facts for `query` as `(score, fact)`, best first. Only facts scoring above `min_score` come
        back, so a fact sharing no word with the query (score 0) never does; ties keep the facts' original order."""
        if k is None or k <= 0 or not self._n:
            return []
        q = tokenize(query)
        if not q:
            return []
        scored = [(self.score(q, i), i) for i in range(self._n)]
        scored = [(s, i) for s, i in scored if s > min_score]
        scored.sort(key=lambda si: (-si[0], si[1]))
        return [(s, self.facts[i]) for s, i in scored[:k]]


def source_label(fact: dict) -> str:
    """The bracketed source note facts_block puts after a statement: "[ref p.page]", "[ref]", or "" (no ref)."""
    src = fact.get("source") if isinstance(fact.get("source"), dict) else {}
    ref = " ".join(str(src.get("ref") or "").split())
    if not ref:
        return ""
    page = src.get("page")
    if page is not None and str(page).strip() != "":
        return f"[{ref} p.{str(page).strip()}]"
    return f"[{ref}]"


def _statement(fact: dict) -> str:
    """The fact's statement with every run of whitespace (newlines included) turned into one space."""
    return " ".join(str(fact.get("statement") or "").split())


def top_facts(facts_or_index: list[dict] | FactIndex, query: str, k: int = 6) -> list[dict]:
    """The facts `facts_block` would show for `query`, best first: the `k` best-scoring facts that have a statement
    (a fact whose statement is empty or only whitespace is passed over, and the next one takes its place). Use it to
    record which facts a model was shown."""
    if k is None or k <= 0:
        return []
    index = facts_or_index if isinstance(facts_or_index, FactIndex) else FactIndex(facts_or_index or [])
    return [fact for _, fact in index.search(query, k=len(index)) if _statement(fact)][:k]


def facts_block(facts_or_index: list[dict] | FactIndex, query: str, k: int = 6, pack_name: str | None = None) -> str:
    """The facts that bear on `query`, as the text block a model is shown (as a system message) — or "" when no fact
    scores above zero, in which case nothing should be shown at all.

    The format, exactly (Vision builds the same string in Swift, so change both or neither):

        Known facts (pack <pack_name>):
        - <statement> [<source ref> p.<source page>]
        - <statement> [<source ref>]
        - <statement>

    - The first line is `Known facts (pack <pack_name>):`, or `Known facts:` when `pack_name` is None or blank. Every
      run of whitespace in `pack_name` (newlines included) is shown as one space, and it is trimmed at both ends.
    - Then one line per fact, best match first, at most `k` lines: `- ` and the fact's `statement` with every run of
      whitespace (newlines included) turned into one space.
    - A fact whose statement is empty (or only whitespace) is never shown: it is skipped and the next best fact
      takes its line. If that leaves no fact, the result is "".
    - If the fact's `source.ref` is set, a space and a bracketed note follow: `[<ref> p.<page>]` when `source.page`
      is set (0 counts as set), else `[<ref>]`. The ref is shown with whitespace collapsed the same way;
      `source.turn` and `source.span` are never shown. No ref, no brackets.
    - Lines are joined with a single "\\n"; there is no trailing newline.

    `facts_or_index` is a list of facts (indexed on the spot) or a FactIndex you built once and reuse. `top_facts`
    gives the facts themselves.
    """
    return format_facts(top_facts(facts_or_index, query, k=k), pack_name=pack_name)


def format_facts(facts: list[dict], pack_name: str | None = None) -> str:
    """The facts_block text for facts you already picked, in the order given (facts with an empty statement are
    skipped, as in facts_block); "" when no fact is left. Use it when you searched yourself and want to know which
    facts were shown."""
    lines = []
    for fact in facts or []:
        statement = _statement(fact) if isinstance(fact, dict) else ""
        if not statement:
            continue
        label = source_label(fact)
        lines.append(f"- {statement} {label}" if label else f"- {statement}")
    if not lines:
        return ""
    name = " ".join(str(pack_name or "").split())
    return "\n".join([f"Known facts (pack {name}):" if name else "Known facts:"] + lines)
