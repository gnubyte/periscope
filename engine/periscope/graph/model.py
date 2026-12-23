"""A model of any architecture llama.cpp knows, open in Periscope: to read with, to look into, to change and to teach.

    model = Model("Qwen3-8B-Q4_K_M.gguf", device="mps")
    text = model.text()                                             # a text and the model's memory of it
    read = text.read(model.tokenizer.encode("The capital of France is"))
    read.logits[-1].argmax()                                        # the next word; text.read([that]) goes on from here

llama.py says what llama.cpp would compute, run.py computes it with the weights in the file, anatomy.py knows which part of
the model each number belongs to. This file keeps the three together: it makes one program for every shape of step, and it
lets any number of texts take turns, though llama.cpp's bookkeeping follows only one at a time.

To look at values, or to change them, give `read` a function. It gets the parts of the model (an `Anatomy`) and says which
values it wants:

    def look(parts):
        layer = parts.layers[3]
        return {layer["residual_out"]: lambda i, x: seen.append(x.clone()),        # recorded
                layer["heads"]["node"]: lambda i, x: without_head_5(x)}             # what it returns takes the value's place

To teach, put something that learns in a weight's place (`model.W[name] = LoRAWeight(model.W[name], ...)`, as
strands.attach does) and call `model.gradients(texts, loss)`."""
from __future__ import annotations

import threading

import torch

from ..big.store import Store
from ..gguf_io import GGUFSet, _open_reader
from .anatomy import Anatomy
from .llama import Llama, LlamaError, Tokenizer
from .run import FileWeights, Live, Program, Step, run, walk_back_many

ROOM = 1 << 28             # numbers in one layer's attention, and in the masks of one pass: longer texts go in pieces
PIECE = 256                # of so many words, or a multiple


class Read:
    """What came of reading some words.

    logits    [words, vocabulary]: every word's, the last one's, or None, as asked for
    parts     which value is which part of the model (an Anatomy); program, step: what was computed, and with which inputs
              (of a long text, which goes in pieces when nobody looks: the last piece)
    start     how many words were read before these; n: how many these are"""

    def __init__(self, model, plan, step):
        self.model, self.step, self.start, self.n = model, step, step.pos, step.n_tokens
        self.program, self.parts, self.logits = plan.program, plan.parts, None

    def _done(self, out, outputs):
        i = self.program.logits
        if i is not None and outputs != "none":
            x = out[i]
            x = x.reshape(-1, x.shape[-1])
            self.logits = x[-1:] if outputs == "last" else x        # (a few models always give every word's)
        return self

    def lens(self, value, grad: bool = False) -> torch.Tensor:
        """[words, vocabulary]: the logits, were the model over after a layer. value: what that layer's `lens` held."""
        return self.parts.look(self.program, self.model.W, self.step.blob, value, self.model.device, grad)


class _Plan:
    """What is made once for every shape of step."""

    def __init__(self, model, graph):
        self.program = Program(graph)
        self.parts = Anatomy(self.program, model.meta, model.windows)


class Text:
    """A text a model is reading. ids: the words read so far; state: the model's memory of them."""

    def __init__(self, model):
        self.model, self.ids, self.state, self._torn = model, [], {}, False

    def __len__(self):
        return len(self.ids)

    def read(self, ids, outputs: str = "last", look=None) -> Read:
        """Reads these words after the ones before. outputs: whose logits are wanted: "last", "all" or "none".
        look(parts) -> {value: function(value's number, value)}. When anything goes wrong, a `look` that raises included,
        the text is as it was.

        A value has a row for each of these words, but for the end of the model: once the last layer has looked back,
        llama.cpp goes on with only the words whose logits are wanted. Ask for "all" to see every word there too.

        A look sees all these words at once, so attention takes heads × words × (all words so far) numbers for each layer.
        Without one, thousands of words are no problem: they go in pieces."""
        return self.model.read([self], [ids], outputs, [look])[0]

    def rewind(self, n: int) -> int:
        """Forgets all but the first n words, where the model's memory allows it, else everything. Returns how many are
        still read: go on from there."""
        n = max(0, min(int(n), len(self.ids)))
        if n < len(self.ids) and (self._torn or not n or not self.model._back(self, n)):
            self.clear()
        else:
            del self.ids[n:]
        return len(self.ids)

    def clear(self):
        self.ids, self.state, self._torn = [], {}, False


class Model:
    """An open model.

    path     a GGUF of any architecture llama.cpp knows; any part of a split one
    n_ctx    the longest text it will be given. A large number costs little: memory grows with the text
    budget   bytes of weights to keep in memory (None: what suits this computer); the rest is read when it is needed
    gguf     the same file(s), when they are open already: who opened them closes them

    info     what llama.cpp says about it (see Llama.info); meta: the file's own metadata
    W        {name: weight}, as run.FileWeights: what stands in there is what is computed with
    L, D, vocab: layers in the file, width, size of the vocabulary"""

    big = True                             # its weights stay in the file (what strands.py asks)

    def __init__(self, path, device="cpu", n_ctx: int = 4096, budget: float | None = None, log=lambda *_: None,
                 gguf=None):
        self.device, self._own_file = torch.device(device), gguf is None
        self.llama = Llama(path, n_ctx=n_ctx)
        try:
            self.info = self.llama.info
            if self.info["why_not"]:
                raise LlamaError(self.info["why_not"])
            self.gguf = gguf if gguf is not None else GGUFSet(self.llama.paths, [_open_reader(p) for p in self.llama.paths])
            self.meta, self.n_ctx = self.gguf.meta, self.info["n_ctx"]
            self.store = Store(self.gguf, self.device, budget, log)
            self.W = FileWeights(self.store, names=self.info["tensors"])
            self.L, self.D, self.vocab = self.info["layers"], self.info["n_embd"], self.info["vocab_size"]
            self._turn, self._now, self._tokenizer = threading.RLock(), None, None
            self.windows = list(self.info["windows"])      # how many words back each layer looks (0: all, None: not known yet)
            first = self.plan().program
            first.check()                  # says now, not in the middle of a text, when an operation isn't known
            self.W.plain = frozenset(first.plain())
            self._follows = first.follows()
            self._heads = max((m["heads"]["n"] for l in self.plan().parts.layers for m in l["mixers"] if m["heads"]), default=1)
        except BaseException:
            self.close()
            raise

    # ---- what it is
    @property
    def tokenizer(self) -> Tokenizer:
        if self._tokenizer is None:
            self._tokenizer = Tokenizer(self.llama)
        return self._tokenizer

    def plan(self, n: int = 1, outputs: str = "last"):
        """.program and .parts for reading n words at the start of a text, without reading any."""
        def ask():
            self._now = None
            self.llama.clear()
            return self._plan(self.llama.step([0] * n, outputs))
        return self._ask(ask)

    def describe(self) -> dict:
        """{"name", "kind", "plain"}: what kind of model this is, for a person who has never heard of any of it."""
        return self.plan().parts.describe()

    def lora_targets(self) -> set[str]:
        """The weights an adapter reaches in llama.cpp: teach only these, if what is learned is to be used there."""
        return self.llama.lora_targets()

    # ---- reading
    def text(self) -> Text:
        return Text(self)

    def read(self, texts: list[Text], ids: list, outputs="last", looks=None) -> list[Read]:
        """Several texts at once, each its next words: they go through the model layer by layer together, so what comes
        from the file is read once for all of them. outputs: for all, or a list with one for each text."""
        outputs = [outputs] * len(texts) if isinstance(outputs, str) else list(outputs)
        looks, ids = looks or [None] * len(texts), [_list(x) for x in ids]
        if len({id(t) for t in texts}) < len(texts):
            raise ValueError("A text can only be read once at a time")
        for t, x in zip(texts, ids):
            if len(t) + len(x) > self.n_ctx:
                raise LlamaError(f"This text is longer than the {self.n_ctx} tokens this model was opened for.")
        for t in texts:
            if t._torn:                        # something went wrong in the middle of it: its memory is made anew
                words = t.ids
                t.clear()
                t.read(words, "none")
        had, queue, got = [len(t) for t in texts], [], [[] for _ in texts]
        for n, (t, x, o) in enumerate(zip(texts, ids, outputs)):
            whole = looks[n] or not self.info["causal"]                 # (a diffusion model's words see the later ones too)
            most = max(1, len(x) if whole else PIECE * max(1, ROOM // (self._heads * (len(t) + len(x))) // PIECE))
            for a in range(0, max(1, len(x)), most):
                queue.append((n, x[a:a + most], o if o != "last" or a + most >= len(x) else "none"))
        try:
            while queue:
                job, room = [], ROOM
                while queue and (not job or room > 0 and (self._follows or queue[0][0] not in {n for n, *_ in job})):
                    job.append(queue.pop(0))
                    room -= len(job[-1][1]) * (len(texts[job[-1][0]]) + len(job[-1][1]))
                for (n, *_), r in zip(job, self._pass(texts, job, looks)):
                    got[n].append(r)
        except BaseException:
            for t, k in zip(texts, had):
                if len(t) > k:
                    t._torn = True
                    del t.ids[k:]
                if not t.ids:
                    t.clear()
            raise
        for rs in got:
            r = rs[-1]
            r.start, r.n = rs[0].start, sum(x.n for x in rs)
            if len(rs) > 1 and rs[0].logits is not None:
                r.logits = torch.cat([x.logits for x in rs])
        return [rs[-1] for rs in got]

    def _pass(self, texts, job, looks) -> list[Read]:
        """Once through the model. job: [(number of the text, its next words, outputs)]; a text can have several."""
        reads, words = [], {n: list(texts[n].ids) for n, *_ in job}
        for n, x, o in job:
            reads.append(self._start(texts[n], x, o, words[n]))
            words[n] += x
        hooks = [looks[n](r.parts) if looks[n] else None for (n, *_), r in zip(job, reads)]
        live, least = [None] * len(job), {}
        for k in reversed(range(len(job))):    # (the last words of a text know how large its caches will be)
            n, r = job[k][0], reads[k]
            live[k] = Live()
            live[k].step = Step(r.program, self.W, r.step.blob, texts[n].state, self.device, least.get(n))
            least.setdefault(n, live[k].step.cells())
        for n in words:
            texts[n]._torn = bool(texts[n].ids)
        pieces = [r.program.segments for r in reads]
        if len({len(p) for p in pieces}) != 1:
            raise RuntimeError("These texts don't go through the same layers")
        for k in range(len(pieces[0])):
            for i, ((n, *_), r) in enumerate(zip(job, reads)):
                p = pieces[i][k]
                live[i] = run(r.program, self.W, r.step.blob, texts[n].state, self.device, p.start, p.stop, live[i], hooks[i])
        for n, x in words.items():
            texts[n].ids, texts[n]._torn = x, False
        return [r._done(out, o) for r, out, (_, _, o) in zip(reads, live, job)]

    def gradients(self, batch: list, loss, looks=None, stop: int = 0) -> tuple[list, list]:
        """Reads each text of `batch` (lists of words) from its start and goes back through the model, with one layer's
        history in memory at a time. loss(n, logits) gives a number for text n from its logits [words, vocabulary].
        Gradients add up in the `.grad` of whatever learns in `W`. stop: the first layer to go back to (0: all of them),
        when nothing before it learns.

        Returns ([the losses], [Read of each]). A `look` is called on both ways; on the way back its values have gradients."""
        reads = [self._start(Text(self), x, "all", []) for x in batch]
        hooks = [look(r.parts) if look else None for look, r in zip(looks or [None] * len(batch), reads)]
        texts = [(r.program, r.step.blob, {}, h, None) for r, h in zip(reads, hooks)]

        def one(n, out):
            return loss(n, reads[n]._done(out, "all").logits)
        first = next((k for k, s in enumerate(reads[0].program.segments) if s.layer is not None and s.layer >= stop), 0) if stop else 0
        values, _ = walk_back_many(texts, self.W, self.device, one, first)
        for r in reads:
            r.logits = r.logits.detach()
        return values, reads

    # ---- llama.cpp's side: it follows one text at a time
    def _ask(self, question):
        with self._turn:
            try:
                return question()
            except LlamaError:
                self._now = None
                if self.llama.alive and not self.llama.lost:
                    raise
                return question()              # its program was gone, but not the text: a new one can follow it

    def _start(self, text, ids, outputs, before) -> Read:
        """These words of a text, after the ones before."""
        def ask():
            self._follow(text, before)
            self._now = None
            step = self.llama.step(ids, outputs)
            self._now = [*before, *ids]
            return Read(self, self._plan(step), step)
        return self._ask(ask)

    def _follow(self, text, words):
        """llama.cpp's bookkeeping stands behind these words. It doesn't matter which text it followed before: what the two
        begin with alike is kept, where its memory can go back."""
        now, words = self._now, list(words)
        if now == words:
            return
        self._now, n = None, 0
        if now:
            n = next((k for k, (a, b) in enumerate(zip(now, words)) if a != b), min(len(now), len(words)))
            if n < len(now) and not (n and self.llama.rewind(n)):
                n = 0
        if not n:
            self.llama.clear()
        if len(words) > n:
            self.llama.skip(words[n:])
        self._now = words

    def _back(self, text, n) -> bool:
        def ask():
            self._follow(text, text.ids)
            done = self.llama.rewind(n)
            if done:
                self._now = text.ids[:n]
            return done
        return self._ask(ask)

    def _plan(self, step) -> _Plan:
        g = step.graph
        plan = getattr(g, "plan", None)
        if plan is None:
            plan = g.plan = _Plan(self, g)     # (goes when llama.py lets the graph go)
        if any(l["window"] is None and l["mask"] is not None for l in plan.parts.layers):
            plan.parts.see(step.blob)          # (a text longer than the window shows it)
            for l in plan.parts.layers:
                if l["window"] is not None and l["block"] is not None and l["block"] < len(self.windows):
                    self.windows[l["block"]] = l["window"]
        return plan

    def close(self):
        for x in (getattr(self, "store", None), getattr(self, "gguf", None) if self._own_file else None, self.llama):
            if x is not None:
                x.close()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def _list(ids) -> list[int]:
    return ids.tolist() if hasattr(ids, "tolist") else list(ids)
