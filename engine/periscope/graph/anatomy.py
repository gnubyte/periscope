"""Which tensor of a recorded graph is which part of the model.

llama.cpp describes every architecture as a graph of basic operations (llama.py records it, run.py runs it). This file
reads such a graph and says: here is the stream every layer adds to, this is what the attention wrote, this tensor holds
its heads side by side, here the router picks its experts. It uses only what is true of every GGUF: the standard names of
the weights and how the operations hang together. There is no list of architectures, and where a model doesn't have a
part, the answer is None.

How the layers are found: a model reads its text by adding to a running state, the residual stream. Walking backward
from the logits, every step of that stream is a sum of "the state so far" and "what a block wrote". The state so far can
be followed back to the word embeddings through additions, scalings and norms only; what a block wrote always went
through one of its weight matrices. That tells the two apart in every architecture, also with hyper-connections (several
streams), attention residuals (a bank of earlier states) or parallel blocks.
"""
from __future__ import annotations

import re

VIEWS = {"VIEW", "RESHAPE", "PERMUTE", "TRANSPOSE"}
SAME = VIEWS | {"CONT", "DUP", "CPY", "REPEAT"}                     # the same numbers, laid out differently
NORMS = {"NORM", "RMS_NORM", "L2_NORM"}
PASS = SAME | NORMS | {"SCALE", "SUM", "SUM_ROWS", "MEAN", "CLAMP", "DSV4_HC_PRE"}   # the state so far goes through src 0
SEQ = {"GATED_DELTA_NET": "linear attention", "GATED_LINEAR_ATTN": "linear attention", "RWKV_WKV6": "rwkv",
       "RWKV_WKV7": "rwkv", "SSM_SCAN": "state space"}

BLOCK = re.compile(r"^(?:enc\.|dec\.)?blk\.(\d+)\.(.+)$")
# what kind of part a block's weight belongs to
MIXER = re.compile(r"^(attn_|cross_attn_|ssm_|time_mix_|shortconv\.|cca_|indexer|local_mix|laurel_)")
FFN = re.compile(r"^(ffn_|ffn\.|channel_mix_)|_(exps|shexp|chexps)(\.|$)")
EXTRA = re.compile(r"^(engram|ple_|inp_gate|proj\.|post_norm|per_layer|altup|laurel_|layer_output_scale)")
WIRING = re.compile(r"^(hc_|mudd_)|_norm(_\d+)?(\.|$)|norm\.|_res(id)?_(score|scale|alpha|beta)|^layer_output|_scale_hs|"
                    r"^exp_probs_b|post_attention|post_ffw|pre_ffw")
EXPS = re.compile(r"^ffn_(up|gate|gate_up)(_exps|_shexp|_chexps)?\.")
OUT = re.compile(r"^(attn_output|attn_output_b|attn_out|cross_attn_output|ssm_out|shortconv\.out_proj|time_mix_output)\.")
WRITES = re.compile(OUT.pattern + r"|^(ffn_(down|latent_up|routed_up)|channel_mix_value)[a-z_]*\.")     # a block's last matrix


def base(name: str) -> str:
    """A weight's name without its block: blk.3.attn_q.weight -> attn_q.weight"""
    m = BLOCK.match(name)
    return m.group(2) if m else name


class Graph:
    """The recording with its real order of dependence: a read of a cache depends on what was written to it before."""

    def __init__(self, graph):
        self.t = T = graph["tensors"]
        self.n = n = len(T)
        self.op = [t["op"] for t in T]
        self.src = [t["src"] for t in T]
        self.ne = [t["ne"] for t in T]
        self.weight = [t["name"] if t.get("use") == "weight" else None for t in T]
        self.deps, last = [], {}
        for i, t in enumerate(T):
            d = [s for s in t["src"] if s >= 0]
            for s in list(d):
                w = last.get(T[s].get("view", s))
                if w is not None and w not in d:
                    d.append(w)
            self.deps.append(d)
            if "view" in t and t["op"] not in VIEWS and t["op"] != "NONE":
                last[t["view"]] = i
        end = [i for i, t in enumerate(T) if t["name"] == "result_output"]
        self.logits = end[-1] if end else max(i for i in range(n) if self.op[i] != "NONE")
        self.live = self.above([self.logits])
        self.users = [[] for _ in range(n)]
        for i in range(n):
            if self.live[i]:
                for s in self.src[i]:
                    if s >= 0:
                        self.users[s].append(i)

    def above(self, ends, stop=()) -> list:
        """Everything the given nodes are made from."""
        seen, todo = [False] * self.n, [e for e in ends]
        for e in todo:
            seen[e] = True
        while todo:
            i = todo.pop()
            for d in self.deps[i]:
                if not seen[d] and d not in stop:
                    seen[d] = True
                    todo.append(d)
        return seen

    def shape(self, i) -> list:
        """The size without trailing ones, in ggml's order (torch's is the reverse)."""
        ne = list(self.ne[i])
        while len(ne) > 1 and ne[-1] == 1:
            ne.pop()
        return ne

    def count(self, i) -> int:
        ne = self.ne[i]
        return ne[0] * ne[1] * ne[2] * ne[3]

    def under(self, i) -> int:
        """The node whose numbers these are: through reshapes and copies."""
        while self.op[i] in ("RESHAPE", "CONT", "DUP", "CPY", "VIEW", "PERMUTE", "TRANSPOSE") and self.src[i][0] >= 0:
            i = self.src[i][0]
        return i

    def weight_of(self, i) -> str | None:
        """The weight a product multiplies with, also when only a part of it is taken."""
        s = self.src[i][0]
        while s >= 0 and self.weight[s] is None and self.op[s] in VIEWS | {"CONT", "ADD", "SCALE", "MUL"}:
            s = self.src[s][0]
        return self.weight[s] if s >= 0 else None


class Anatomy:
    """The parts of one recorded step. Every number is the id of a tensor of the graph (what run.py's hooks take) unless
    said otherwise; None: this model has no such thing.

    embed the words as the first layer gets them; last the state after the last layer; final the same, normed; logits;
    width, n_tokens; kind "dense", "moe" or "hybrid"; layers, in the order they run, each a dict:

    block             its number in the file; the same number again for a layer that runs again
    kind, type        "attention", "linear attention", "state space", "rwkv", "convolution", None, or two joined by " + ";
                      and in the screens' codes: attn local global mla kda deltanet linear ssm rwkv conv none
    residual_in/_out  the state before and after
    mixer_out         what the attention (or its like), the feed-forward part and anything else wrote; a list if several.
    ffn_out, extra_out   ..._add is the same as it goes into the sum: differs only where there are several streams
    adds, not_plain   whether residual_in + everything written = residual_out; if not, why: "normed", "scaled", "streams",
                      "restarted"
    heads             {n, dim, node, axis}: node holds the heads before the output matrix, `dim` numbers each along the last
                      axis (-1), or one row each (-2)
    pattern           [heads, words, cells]: who looks at whom. cells: how many of them are words; slots: the input that says
                      in which cell each word of this step is; mask: the input that hides words
    window            how many words back it looks, 0 all, None unknown (see() finds out); sparse: only at those a search
                      picks; memory: also at squeezed older text
    mixers            all its mixers {kind, out, weight, core, heads, pattern, channels}, where there are two; heads, pattern
                      and channels above are the first one's. channels: for mixers without heads
    neurons           {n, node, axis, shown, out, weight}: the units of the ordinary feed-forward part; shown: their own
                      strength, where node has it scaled. shared: the same for the experts' shared part
    experts           {n, k, ids, scores, logits, probs, weights, out, weighed, total, kept, units, weight}: ids are the picks,
                      made from the highest scores; out what each pick wrote, weighed "after" that or "before"; total their
                      sum; kept 0 for words that skip them; units the experts' own neurons. more_experts: further pools;
                      value_experts: a pool inside the attention
    mixer_in, ffn_in  what the parts read, normed; mixer_reads, ffn_reads: before the norm
    lens              the state to give look() for this layer; streams: how many states it keeps side by side
    n_tokens          how many words it computes, the last ones of the step: a layer whose memory nobody needs leaves out words
                      that no logits are asked for
    words             the input that says with which words the last layer goes on; borrows: layers whose memory it uses
    """

    def __init__(self, graph, meta: dict | None = None, windows: list | None = None):
        """graph: a recording, or run.py's Program of one. meta: the GGUF's metadata, for what the graph doesn't say.
        windows: how many words back each layer of the file looks, 0 for all, None where llama.cpp hasn't said."""
        graph = getattr(graph, "graph", graph)
        self.g = Graph(graph)
        self.meta, self.windows = meta or {}, windows
        self._embed()
        self._stream()
        self._walk()
        self._split()
        self._own()
        self._group()
        for l in self.layers:
            self._layer(l)
        self._windows()
        self._readout()
        pools = [l["experts"] for l in self.layers if l["experts"]]
        kinds = {l["kind"] for l in self.layers if l["kind"]}
        self.kind = "moe" if pools else "hybrid" if len(kinds) > 1 or not kinds <= {"attention"} else "dense"

    # ---------- the residual stream ----------
    def _embed(self):
        """The words' vectors: rows of the token table, or vectors handed in from outside (images)."""
        g = self.g
        rows = [i for i in range(g.n) if g.live[i] and g.op[i] == "GET_ROWS" and g.weight[g.src[i][0]] == "token_embd.weight"]
        given = [i for i in range(g.n) if g.live[i] and g.t[i]["name"] in ("inp_embd", "inp_mixed_embd")
                 and g.t[i].get("use") == "input"]
        self.tokens = rows[0] if rows else given[0] if given else None
        if self.tokens is None:
            raise ValueError("no word embeddings found in this graph")
        self.width, self.n_tokens = g.ne[self.tokens][0], g.ne[self.tokens][1]

    def _carried(self, i) -> list | None:
        """Where the state so far can come in at node i ([] = nowhere), for operations that only pass it on."""
        g, op, src = self.g, self.g.op[i], self.g.src[i]
        if op in PASS:
            return [src[0]]
        if op in ("ADD", "SUB", "MUL", "DIV"):
            return [s for s in src[:2] if s >= 0]
        if op == "CONCAT":
            return [s for s in src[:2] if s >= 0]
        if op == "GET_ROWS" and g.weight[src[0]] is None:
            return [src[0]]
        if op == "DSV4_HC_POST":
            return [src[1]]
        if op == "MUL_MAT" and (g.weight_of(i) or "").split(".")[-2:-1] and base(g.weight_of(i) or "").startswith("hc_"):
            return [src[1]] if re.match(r"hc_\w+_(mix|read)\.", base(g.weight_of(i))) else []
        if op == "MUL_MAT" and g.op[g.under(src[1])] == "CONCAT" and g.op[g.under(src[0])] == "SOFT_MAX" \
                and max(g.src[g.under(src[0])][1:], default=-1) < 0:
            return [src[1]]                                     # a blend of earlier states
        return []

    def _stream(self):
        """valid: this node is the state so far (possibly normed, scaled, gathered); depth: how many blocks wrote to it."""
        g = self.g
        made = [False] * g.n                    # made from the words
        inside = [False] * g.n                  # ...with a block's weights
        for i in range(g.n):
            w = g.weight[i]
            made[i] = i == self.tokens or any(made[d] for d in g.deps[i])
            inside[i] = bool(w and BLOCK.match(w)) or any(inside[d] for d in g.deps[i])
        self.made, starts = made, {}
        for _ in range(2):                      # the second round knows where a stream starts anew
            depth = [None] * g.n
            for i in range(g.n):
                if not g.live[i] or not made[i]:
                    continue
                if i == self.tokens or (not inside[i] and g.op[i] == "MUL_MAT"):
                    depth[i] = 0
                    continue
                if i in starts:
                    depth[i] = starts[i]
                    continue
                c = [s for s in self._carried(i) if made[s]]
                v = [s for s in c if depth[s] is not None]
                if g.op[i] == "ADD" and len(c) == 2 and not v:
                    a, b = sorted(c)
                    if self._writer(a) and self._made_by_block(b, a):   # b is what a block wrote about a: a new stream
                        depth[a] = starts[a] = self._reads(a, depth) + 1
                        v = [a]
                if g.op[i] == "CONCAT" and len(v) == 1 and len(c) == 2 and g.ne[i][0] == self.width:
                    a = [s for s in c if s not in v][0]                  # a bank of states: each block's text is one
                    depth[a] = starts[a] = self._reads(a, depth) + 1
                    v = c
                if v:
                    joins = g.op[i] == "DSV4_HC_POST" or (g.op[i] == "ADD" and len(c) == 2 and len(v) == 1)
                    depth[i] = max(depth[s] for s in v) + joins
        self.depth, self.starts = depth, starts

    def _made_by_block(self, b, a) -> bool:
        """b was made from a, and not only by mixing a in: a block read it."""
        g, seen, todo = self.g, {b}, [b]
        for i in todo:
            for s in self._carried(i):
                if s not in seen and self.made[s]:
                    seen.add(s)
                    todo.append(s)
        if a in seen or not g.above([b])[a]:
            return False
        between = g.above([b], stop={a})                        # a filter over a's own words is no block
        return any(between[i] and g.op[i] in ("MUL_MAT", "MUL_MAT_ID") and WRITES.match(base(g.weight_of(i) or ""))
                   for i in range(a, b + 1))

    def _writer(self, i) -> bool:
        """Whether this is what a block wrote, and nothing else: only its last matrices are below it."""
        g, seen, todo, found = self.g, {i}, [i], False
        for i in todo:
            if g.op[i] in ("MUL_MAT", "MUL_MAT_ID") and g.weight_of(i):
                if not WRITES.match(base(g.weight_of(i))):
                    return False
                found = True
                continue
            if i == self.tokens:
                return False
            for s in g.src[i]:
                if s >= 0 and s not in seen and self.made[s] and g.t[g.t[s].get("view", s)].get("use") != "state":
                    seen.add(s)
                    todo.append(s)
        return found

    def _reads(self, i, depth) -> int:
        """How deep the state was that this block read."""
        g, best, seen, todo = self.g, 0, {i}, [i]
        while todo:
            for d in g.deps[todo.pop()]:
                if d not in seen and self.made[d]:
                    seen.add(d)
                    if depth[d] is not None:
                        best = max(best, depth[d])
                    else:
                        todo.append(d)
        return best

    def _walk(self):
        """From the logits back to the words: the nodes of the stream and the steps that wrote to it."""
        g, depth = self.g, self.depth
        near, seen, todo = [], {g.logits}, [g.logits]            # the state the logits are read from
        while todo:
            i = todo.pop()
            if depth[i] is not None:
                near.append(i)
                continue
            for d in g.deps[i]:
                if d not in seen and self.made[d]:
                    seen.add(d)
                    todo.append(d)
        i = max(near, key=lambda s: (depth[s], s))
        self.final = i                                          # what the output matrix reads, normed
        chain, steps = [], []
        while i is not None:
            chain.append(i)
            if i in self.starts:
                back = self._frontier([i], skip=i)
                steps.append({"to": i, "wrote": [i], "kept": None, "how": "restarted"})
                i = max(back) if back else None
                continue
            c = [s for s in self._carried(i) if self.made[s]]
            v = sorted((s for s in c if depth[s] is not None), key=lambda s: (-depth[s], s))
            if not v:
                break
            if g.op[i] == "DSV4_HC_POST":
                steps.append({"to": i, "wrote": [g.src[i][0]], "kept": v[0], "how": "hyper"})
            elif g.op[i] in ("ADD", "SUB") and len(c) == 2:
                steps.append({"to": i, "wrote": [s for s in c if s != v[0]], "kept": v[0],
                              "how": "added" if len(v) == 1 else "mixed"})
            elif g.op[i] == "CONCAT" and len(v) == 2:
                fan = self._fan(i)
                if fan:
                    steps.append({"to": i, "wrote": [fan[0]], "kept": fan[1], "how": "hyper"})
                    i = fan[1]
                    continue
                v.sort(key=lambda s: -g.under(s))               # the newest state of the bank
            i = v[0]
        self.chain, self.steps = chain[::-1], steps[::-1]
        self.on = set(self.chain)

    def _fan(self, i) -> tuple | None:
        """Several streams, each written to on its own and put side by side again: (what the block wrote to all of them, the
        streams before it)."""
        g, kept, wrote, todo = self.g, set(), [], [i]
        while todo:
            x = g.under(todo.pop())
            if g.op[x] == "CONCAT":
                todo += g.src[x][:2]
                continue
            c = [s for s in g.src[x][:2] if s >= 0 and self.made[s]] if g.op[x] == "ADD" else []
            old = [s for s in c if self.depth[s] is not None]
            if len(c) != 2 or len(old) != 1:
                return None
            kept.add(g.under(old[0]))
            new = c[1 - c.index(old[0])]
            wrote.append({new} | {s for s in g.src[new] if s >= 0 and self.made[s]})
        both = set.intersection(*wrote)
        return (max(both), kept.pop()) if len(wrote) > 1 and len(kept) == 1 and both else None

    def _frontier(self, ends, skip=None) -> list:
        """The nearest states of the stream these nodes are made from."""
        g, out, seen, todo = self.g, [], set(ends), list(ends)
        while todo:
            i = todo.pop()
            if self.depth[i] is not None and i != skip:
                out.append(i)
                continue
            for d in g.deps[i]:
                if d not in seen and self.made[d]:
                    seen.add(d)
                    todo.append(d)
        return out

    # ---------- blocks ----------
    def _part(self, i) -> str:
        """What wrote this: the nearest weight matrix below it says."""
        g, seen, todo = self.g, {i}, [i]
        for i in todo:                                          # nearest first
            if g.op[i] in ("MUL_MAT", "MUL_MAT_ID"):
                w = g.weight_of(i)
                b = base(w or "")
                if w and not (WIRING.search(b) and not OUT.match(b)):
                    if EXTRA.match(b) or not BLOCK.match(w):
                        return "extra"
                    if FFN.search(b):
                        return "ffn"
                    if MIXER.match(b):
                        return "mixer"
            for d in self.g.deps[i]:
                if d not in seen and self.made[d] and d not in self.on:
                    seen.add(d)
                    todo.append(d)
        names = [base(g.weight[s]) for i in todo for s in g.src[i] if s >= 0 and g.weight[s]]
        return "ffn" if any(re.search("ffn|ffw", b) for b in names) else "mixer" if any("att" in b for b in names) else "extra"

    def _split(self):
        """Blocks side by side (attention and MLP reading the same state) are summed before they are added: take them
        apart again."""
        g = self.g
        for s in self.steps:
            out, todo = [], list(s["wrote"])
            while todo:
                i = todo.pop(0)
                c = [d for d in g.src[i][:2] if d >= 0 and self.made[d]]
                if g.op[i] == "ADD" and len(c) == 2 and s["how"] != "mixed" and self._part(c[0]) != self._part(c[1]):
                    todo = c + todo
                    continue
                out.append((i, "extra" if s["how"] == "mixed" else self._part(i)))
            s["wrote"] = out

    def _own(self):
        """Which nodes belong to which step: everything made for it that no earlier step made."""
        g = self.g
        self.owner = owner = [None] * g.n                       # (step, which of its writes)
        for k, s in enumerate(self.steps):
            s["nodes"], s["weights"] = [], []
            for j, (top, part) in enumerate(sorted(s["wrote"])):
                mine, names, seen, todo = [], [], {top}, [top]
                while todo:
                    i = todo.pop()
                    if g.weight[i] is not None:
                        names.append(g.weight[i])
                    if g.op[i] == "NONE" or owner[i] is not None:
                        continue
                    owner[i] = (k, part)
                    mine.append(i)
                    for d in g.deps[i]:
                        if d not in seen and d not in self.on:
                            seen.add(d)
                            todo.append(d)
                s["nodes"].append(sorted(mine))
                s["weights"].append(names)
            s["wrote"] = sorted(s["wrote"])

    def _group(self):
        """Steps with the same block number make a layer; a layer that runs again (looped models) is a new entry."""
        g, layers = self.g, []
        for k, s in enumerate(self.steps):
            nums = [int(BLOCK.match(w).group(1)) for names in s["weights"] for w in names
                    if BLOCK.match(w) and not re.search(r"^hc_", base(w))]
            s["block"] = max(sorted(set(nums)), key=nums.count) if nums else None
            own = {w for names, (i, part) in zip(s["weights"], s["wrote"]) if part in ("mixer", "ffn") for w in names
                   if BLOCK.match(w) and not WIRING.search(base(w))}
            cur = layers[-1] if layers else None
            if cur is None or (s["block"] is not None and cur["block"] is not None and s["block"] != cur["block"]) \
                    or own & cur["own"]:
                cur = {"l": len(layers), "block": s["block"], "steps": [], "own": set()}
                layers.append(cur)
            if cur["block"] is None:
                cur["block"] = s["block"]
            cur["steps"].append(k)
            cur["own"] |= own
        # what is only gathered after the last block (states mixed, streams made one) belongs to the readout
        while layers and len(layers[-1]["steps"]) > 1:
            s = self.steps[layers[-1]["steps"][-1]]
            if s["block"] is not None or not (s["how"] == "mixed" or g.count(s["to"]) < g.count(self.steps[0]["to"])
                                              and all(part == "extra" for _, part in s["wrote"])):
                break
            layers[-1]["steps"].pop()
        self.layers = layers
        place = {i: p for p, i in enumerate(self.chain)}
        for l in layers:
            first, last = self.steps[l["steps"][0]], self.steps[l["steps"][-1]]
            mine = {i for k in l["steps"] for nodes in self.steps[k]["nodes"] for i in nodes}
            before = place[self.steps[l["steps"][0] - 1]["to"]] if l["steps"][0] else 0
            until = place[first["kept"]] if first["kept"] is not None else place[first["to"]] - 1
            gap = self.chain[before:until + 1]
            if first["how"] == "restarted" and len(gap) > 1:     # what it read out of the bank
                gap = [i for i in gap if g.op[i] == "DSV4_HC_PRE"][-1:] or gap
            read = [i for i in gap if any(u in mine for u in g.users[i])]
            at = gap.index((read or gap[-1:])[0])
            for p in range(1, at + 1):                           # the block's own norm is not the state yet
                if self._blocks(gap[p]) == {l["block"]}:
                    at = p - 1
                    while at and g.op[gap[at]] in NORMS:
                        at -= 1
                    break
            l["residual_in"] = gap[at]
            l["residual_out"] = last["to"]
        for l, after in zip(layers, layers[1:]):
            if self.steps[after["steps"][0]]["how"] != "restarted":
                i = after["residual_in"]
                while g.op[i] == "GET_ROWS" and i != self.steps[l["steps"][-1]]["to"]:
                    i = g.src[i][0]                              # only some words go on
                l["residual_out"] = i
        if layers:                                               # the last layer may still scale its sum
            p, whole = place[layers[-1]["residual_out"]], g.count(layers[-1]["residual_in"])
            for i in self.chain[p + 1:]:                         # or put its streams side by side again
                if self._blocks(i) or (g.op[i] == "CONCAT" and g.count(i) == whole > self.width * self.n_tokens):
                    layers[-1]["residual_out"] = i

    def _blocks(self, i) -> set:
        g = self.g
        return {int(BLOCK.match(g.weight[s]).group(1)) for s in g.src[i] if s >= 0 and g.weight[s] and BLOCK.match(g.weight[s])}

    # ---------- inside a layer ----------
    def _nodes(self, l, part) -> list:
        return sorted(i for k in l["steps"] for nodes, (_, p) in zip(self.steps[k]["nodes"], self.steps[k]["wrote"])
                      if p == part for i in nodes)

    def _single(self, i) -> int:
        """What a block wrote, before it was spread over several streams."""
        g, first = self.g, i
        while g.ne[i][0] != self.width or g.ne[i][2] * g.ne[i][3] > 1:
            c = [s for s in g.src[i][:2] if s >= 0 and self.made[s]]
            if len(c) != 1 or g.op[i] == "NONE" or (g.op[i] == "MUL_MAT" and not base(g.weight_of(i) or "").startswith("hc_")):
                return first
            i = c[0]
        return i

    def _layer(self, l):
        g = self.g
        one = lambda v: v[0] if len(v) == 1 else (v or None)
        for part in ("mixer", "ffn", "extra"):
            wrote = [i for k in l["steps"] for i, p in self.steps[k]["wrote"] if p == part]
            l[part + "_add"], l[part + "_out"] = one(wrote), one([self._single(i) for i in wrote])
        mix, ffn = self._nodes(l, "mixer"), self._nodes(l, "ffn")
        l["mixers"] = [self._mixer(i, set(mix)) for i in mix
                       if g.op[i] == "MUL_MAT" and OUT.match(base(g.weight_of(i) or ""))]
        l["mixers"].sort(key=lambda m: m["kind"] != "attention")            # attention first, where there are two
        main = l["mixers"][0] if l["mixers"] else {}
        kinds = [m["kind"] for m in l["mixers"] if m["kind"]]
        l["kind"] = " + ".join(dict.fromkeys(kinds)) or None
        l["heads"], l["pattern"], l["channels"] = main.get("heads"), main.get("pattern"), main.get("channels")
        l["mixer_in"], l["mixer_reads"] = self._input(mix, MIXER)
        l["ffn_in"], l["ffn_reads"] = self._input(ffn, EXPS, FFN)
        dense = self._dense(ffn)
        l["neurons"] = next((d for d in dense if not d["shared"]), None)
        l["shared"] = next((d for d in dense if d["shared"]), None)
        experts = self._experts(ffn)
        l["experts"], l["more_experts"] = experts[0] if experts else None, experts[1:]
        l["value_experts"] = next(iter(self._experts(mix)), None)
        l["borrows"] = self._borrows(l, mix)
        self._sum(l)

    def _input(self, nodes, *names) -> tuple:
        """What a part multiplies with its first matrix, and the state it took that from (before its norm)."""
        g = self.g
        for kind in names:
            for i in nodes:
                if g.op[i] not in ("MUL_MAT", "MUL_MAT_ID"):
                    continue
                b, x = base(g.weight_of(i) or ""), g.src[i][1]
                if not kind.search(b) or (WIRING.search(b) and not OUT.match(b)) or self.depth[x] is None:
                    continue
                if g.ne[x][0] != self.width or g.count(x) > self.width * self.n_tokens:
                    continue                                    # already weighed for each pick
                while g.op[x] in VIEWS and g.src[x][0] not in self.on:
                    x = g.src[x][0]
                r = x
                while True:
                    c = [s for s in g.src[r][:2] if s >= 0 and self.made[s]]
                    if len(c) != 1 or g.op[r] not in NORMS | VIEWS | {"CONT", "MUL", "ADD", "SCALE"} or \
                            g.count(c[0]) != g.count(r):
                        break
                    if r in self.on and g.op[r] not in NORMS and not self._blocks(r):
                        break
                    r = c[0]
                return x, r
        return None, None

    def _borrows(self, l, nodes) -> list:
        """Earlier layers whose keys and values (or other inner numbers) this one's mixer uses."""
        g, out = self.g, set()
        for i in nodes:
            for d in g.deps[i]:
                k = self.owner[d]
                if k is not None and k[1] == "mixer" and k[0] not in l["steps"] and self.made[d]:
                    out.add(next(o["l"] for o in self.layers if k[0] in o["steps"]))
        return sorted(out)

    def _sum(self, l):
        """Whether residual_in + everything written == residual_out, and if not, why."""
        g, place, notes = self.g, {i: p for p, i in enumerate(self.chain)}, []
        at = place[l["residual_in"]]
        for k in l["steps"]:
            s = self.steps[k]
            if s["how"] == "restarted":
                notes.append("restarted")
                continue
            if s["how"] == "hyper":
                notes.append("streams")
            for i in self.chain[at + 1:place[s["kept"]] + 1]:
                if g.op[i] in NORMS:
                    notes.append("normed")
                elif g.op[i] == "MUL_MAT":
                    notes.append("streams")
                elif g.op[i] not in SAME | {"GET_ROWS"}:
                    notes.append("scaled")
            at = place[s["to"]]
        for i in self.chain[at + 1:place[l["residual_out"]] + 1]:
            if g.op[i] not in SAME | {"GET_ROWS"}:
                notes.append("normed" if g.op[i] in NORMS else "scaled")
        l["not_plain"] = sorted(set(notes))
        l["adds"] = not notes
        # the last layer often goes on with only the words whose logits are wanted: the input that says which
        a, b = place[l["residual_in"]], place[l["residual_out"]]
        l["words"] = next((g.under(g.src[i][1]) for i in self.chain[a + 1:b + 1] if g.op[i] == "GET_ROWS"), None)
        l["n_tokens"] = self.n_tokens if l["pattern"] is None else g.ne[l["pattern"]][1]
        l["streams"] = max(1, g.count(l["residual_in"]) // (self.width * (l["n_tokens"] or self.n_tokens)))

    def _core(self, x, inside) -> int | None:
        """The operation that mixes words, nearest to what is projected out."""
        g, seen, todo = self.g, {x}, [x]
        for i in todo:
            if g.op[i] in SEQ or (g.op[i] == "SOFT_MAX" and g.src[i][1] >= 0):
                return i
            if g.op[i] == "SSM_CONV" and any(s >= 0 and "shortconv" in (g.weight[s] or "") for s in g.src[i]):
                return i
            for d in g.src[i]:
                if d >= 0 and d not in seen and d in inside:
                    seen.add(d)
                    todo.append(d)
        return None

    def _mixer(self, p, inside) -> dict:
        """One output projection: what it projects is the heads side by side."""
        g, weight = self.g, self.g.weight_of(p)
        x = g.src[p][1]
        two = g.under(x)
        if g.op[two] == "MUL_MAT" and base(g.weight_of(two) or "").startswith("attn_output_a"):
            x, weight = g.src[two][1], g.weight_of(two)         # projected in two steps, the first in groups
            x = g.under(x)
        core = self._core(x, inside)
        op = g.op[core] if core is not None else None
        kind = {"SOFT_MAX": "attention", "SSM_CONV": "convolution"}.get(op) or SEQ.get(op)
        names = {base(g.weight[s]) for i in inside for s in g.src[i] if s >= 0 and g.weight[s]}
        if kind is None and any(re.match(r"attn_(q|qkv)\.", b) for b in names):
            kind = "linear attention"                           # queries and keys, but no softmax between words
        n, flat = None, g.ne[x][0]
        if op == "SOFT_MAX":
            n = g.ne[core][2]
        elif op in SEQ:
            k = g.ne[g.src[core][2 if op == "GATED_DELTA_NET" else 1]]     # (several of its heads can share a key)
            n = k[1] if op != "SSM_SCAN" or k[0] > 1 else None  # Mamba-1 has channels, not heads
        elif kind == "linear attention":
            seen = [x]                                          # as the numbers lie before they are put side by side
            for i in seen:
                if g.ne[i][1] > 1 and g.ne[i][0] * g.ne[i][1] == flat and g.ne[i][2] == g.ne[x][1]:
                    n = g.ne[i][1]
                    break
                seen += [d for d in g.src[i] if d in inside and d not in seen]
        heads = None
        if n and g.ne[x][1] == n and (g.ne[x][2] > 1 or self.n_tokens == 1 < n):
            heads = {"n": n, "dim": flat, "node": x, "axis": -2, "groups": g.ne[two][2]}
        elif n and flat % n == 0:
            heads = {"n": n, "dim": flat // n, "node": x, "axis": -1}
        return {"kind": kind, "out": p, "weight": weight, "core": core, "heads": heads,
                "pattern": core if op == "SOFT_MAX" else None,
                "channels": {"n": flat, "node": x, "axis": -1} if not heads and x != g.src[g.under(x)][0] else None}

    def _dense(self, nodes) -> list:
        """Plain feed-forward parts: their units are the columns of the matrix that writes."""
        g, out = self.g, []
        for i in nodes:
            b = base(g.weight_of(i) or "") if g.op[i] == "MUL_MAT" else ""
            if re.match(r"(ffn_down(_shexp)?|channel_mix_value)\.", b):
                x, own = g.src[i][1], self.g.above([i], stop=self.on)
                read = self._input([u for u in nodes if own[u] and g.op[u] == "MUL_MAT"], EXPS, FFN)
                out.append({"n": g.ne[x][0], "node": x, "axis": -1, "shown": self._shown(x), "out": i,
                            "weight": g.weight_of(i), "shared": "shexp" in b, "in": read[0], "reads": read[1]})
        return out

    def _shown(self, x) -> int:
        """The units' own strength: some models divide them by their largest first and multiply it back later."""
        g = self.g
        if g.op[x] == "DIV" and self.made[g.src[x][1]]:
            return g.src[x][0]
        return x

    def _experts(self, nodes) -> list:
        g, out = self.g, []
        for i in nodes:
            b = base(g.weight_of(i) or "") if g.op[i] == "MUL_MAT_ID" else ""
            if not re.match(r"ffn_down_(ch)?exps|attn_v_exps", b):
                continue
            ids, x = g.src[i][2], g.src[i][1]
            pick = g.under(ids)
            scores = g.src[pick][0] if g.op[pick] in ("ARGSORT", "TOP_K") else None
            e = {"n": g.ne[g.src[i][0]][2], "k": g.ne[ids][0], "ids": ids, "scores": scores, "out": i,
                 "weight": g.weight_of(i), "logits": self._logits(scores), "probs": None, "weights": None, "total": None,
                 "weighed": None, "kept": None}
            if b.startswith("ffn"):
                e["units"] = {"n": g.ne[x][0], "node": x, "axis": -1, "shown": self._shown(x)}
            e["in"], e["reads"] = self._input([u for u in nodes if u <= i and (g.op[u] != "MUL_MAT_ID" or g.src[u][2] == ids)],
                                              EXPS, FFN)
            mine, w, last = {i}, set(), i                       # the picks' outputs; their weights; the newest output
            for u in nodes:
                c = [s for s in g.src[u][:2] if s >= 0]
                if g.op[u] == "GET_ROWS" and g.under(c[1]) == pick and self.made[c[0]] and e["probs"] is None:
                    e["probs"] = g.under(c[0])
                    w.add(u)
                elif g.op[u] in ("ADD", "VIEW", "RESHAPE", "PERMUTE", "TRANSPOSE", "CONT", "SUM_ROWS") and \
                        all(s in mine for s in c):
                    mine.add(u)
                    if g.ne[u][1] == g.ne[ids][1] and g.ne[u][2] == 1:
                        e["total"] = u                          # the picks added up
                    elif u > last and g.ne[u][1:3] == g.ne[i][1:3]:
                        last = u
                elif e["total"] in c and g.op[u] == "MUL" and g.ne[c[1]][0] == 1 and self.made[c[1]]:
                    e["kept"] = c[1]                            # words that may skip all experts: 0 there
                elif any(s in mine for s in c) and (g.op[u] in NORMS | {"MUL", "DIV", "ADD_ID", "SCALE"}):
                    mine.add(u)
                    by = next((s for s in c if s in w), None)
                    if by is not None:
                        e["weights"], e["weighed"], e["out"] = by, "after", last
                    last = u
                elif any(s in w for s in c) and u not in mine:
                    if g.op[u] == "MUL" and e["weights"] is None and any(s not in w and g.ne[s][0] == self.width for s in c):
                        e["weights"], e["weighed"] = next(s for s in c if s in w), "before"
                    elif g.op[u] != "MUL_MAT_ID":
                        w.add(u)
            if e["weighed"] != "after":
                e["out"] = last
            out.append(e)
        return out

    def _logits(self, scores) -> int | None:
        """The router's numbers: the product nearest before the pick, with its own bias."""
        g = self.g
        if scores is None:
            return None
        seen, todo = {scores}, [scores]
        for i in todo:
            if g.op[i] == "MUL_MAT":
                for u in g.users[i]:
                    if g.op[u] == "ADD" and any(re.match(r"ffn_gate_inp\.bias|attn_v_gate\.bias", base(g.weight[s] or ""))
                                                for s in g.src[u] if s >= 0):
                        return u
                return i
            for d in g.src[i]:
                if d >= 0 and d not in seen and self.made[d]:
                    seen.add(d)
                    todo.append(d)
        return None

    # ---------- the logits ----------
    def _readout(self):
        """Everything between the last state and the logits. The logit lens runs these nodes with another layer's state."""
        g = self.g
        self.last = last = self.layers[-1]["residual_out"] if self.layers else self.final
        self.logits, self.embed = g.logits, self.chain[0]
        for i in self.chain:                                    # the words as the first layer gets them
            if self.layers and i == self.layers[0]["residual_in"]:
                self.embed = i

        def after(stop):
            nodes, needs, seen, todo = [], set(), {g.logits}, [g.logits]
            while todo:
                i = todo.pop()
                if i == stop:
                    continue
                if self.made[i] and (i in before or (self.owner[i] is not None and self.owner[i][0] <= done)):
                    needs.add(i)                                # made in an earlier layer
                    continue
                nodes.append(i)
                for d in g.deps[i]:
                    if d not in seen:
                        seen.add(d)
                        todo.append(d)
            return sorted(nodes), sorted(needs)

        place = {i: p for p, i in enumerate(self.chain)}
        before = set(self.chain[:place[last]])
        done = self.layers[-1]["steps"][-1] if self.layers else -1
        self.lens_at = last
        self.readout, needs = after(last)
        for l, nxt in zip(self.layers, self.layers[1:] + [None]):
            l["lens"] = l["residual_out"]
        if needs:                                               # reads more than one state: start where they are one
            for i in self.chain[place[last] + 1:]:
                if g.count(i) in (self.width * self.n_tokens, self.width * g.ne[g.logits][1]) and not after(i)[1]:
                    self.lens_at = i
                    self.readout = after(i)[0]
                    break
            for l, nxt in zip(self.layers, self.layers[1:] + [None]):
                l["lens"] = nxt["mixer_reads"] or nxt["ffn_reads"] if nxt else self.lens_at
        self.readout = [i for i in self.readout if g.op[i] != "NONE"]
        self.words_dim = -2                                     # of a state: where its words are, counted from the end
        many = next((g.ne[l["residual_in"]] for l in self.layers if l["streams"] > 1), None)
        if many:
            shapes, n = [g.ne[i] for i in self.chain], self.n_tokens
            if many[1] != n or (many[2] == n and not any(x[1] == n and 1 < x[2] != n for x in shapes)):
                self.words_dim = -3
        self.lens_words = next((g.under(g.src[i][1]) for i in self.readout if i in self.on and g.op[i] == "GET_ROWS"), None)

    def look(self, program, weights, blob, value, device, grad: bool = False):
        """The logit lens: [words, vocabulary], the logits if `value`, a layer's `lens`, were where the layers end. It may
        hold any number of words (with several streams they are in dimension words_dim). It runs for as many words at a time
        as the graph gives logits for."""
        import torch

        from .run import Live, run
        r, rows, at = program.root[self.lens_at], self.g.ne[self.logits][1], None
        words, shape = rows, program.memory(r)[0]
        if self.lens_words is not None:                         # it takes all words of the step and picks some
            t = program.tensors[self.lens_words]
            words = self.g.count(self.lens_at) // (self.width * (self.layers[-1]["streams"] if self.lens_at == self.last else 1))
            at = torch.frombuffer(bytearray(blob), dtype=torch.int32, count=rows, offset=t["at"]).long()
        start = min(program.at[i] for i in self.readout if i in program.at)
        each = torch.Size(shape).numel() // words               # numbers per word
        across = self.words_dim == -2 and each > self.width     # [streams, words, width]: turn it to words first
        if across:
            value = value.transpose(-2, -3)
        out, value = [], value.reshape(-1, each)
        for part in value.split(rows):
            n = len(part)
            if n < rows:                                        # filled up with its last word
                part = torch.cat((part, part[-1:].expand(rows - n, -1)))
            if at is not None:
                part = part.new_zeros(words, part.shape[1]).index_put((at.to(part.device),), part)
            if across:
                part = part.reshape(words, -1, self.width).transpose(0, 1)
            y = run(program, weights, blob, {}, device, start=start, live=Live({r: part.reshape(shape)}), grad=grad)
            out.append(y[program.outputs[0]].reshape(rows, -1)[:n])
        return torch.cat(out)

    # ---------- what kind of layer, in the screens' words ----------
    def _windows(self):
        """How far back each layer looks: a number of words, 0 for all of them, None where the file doesn't say."""
        g, masks = self.g, []
        for l in self.layers:
            l["sparse"], l["memory"], l["cells"], l["slots"], l["mask"] = False, False, None, None, None
            i = l["pattern"]
            if i is None:
                masks.append(None)
                continue
            found, todo, fits = [], [g.src[i][1]], False        # the tables that say which words are hidden
            while todo:
                x = todo.pop(0)
                fits = g.ne[x][1] == g.ne[i][1] or fits and g.op[x] == "NONE"     # (or its rows for the last words are taken)
                if g.op[x] == "NONE":
                    found += [x] * (g.t[x].get("use") == "input" and fits and g.t[x]["type"][0] == "f")
                elif g.op[x] == "FILL":                         # (only its shape counts)
                    continue
                elif g.op[x] == "TOP_K_MASK":                   # only the words a small search found
                    l["sparse"], todo = True, [g.src[x][0]] + todo
                elif g.op[x] in ("CONCAT", "ADD"):              # (added to a bias for how far apart two words are)
                    todo = [d for d in g.src[x][:2] if d >= 0] + todo
                elif g.src[x][0] >= 0:
                    todo.insert(0, g.src[x][0])
            l["memory"] = len(found) > 1                        # beside the words themselves, squeezed older ones
            l["cells"] = g.ne[found[0]][0] if l["memory"] else g.ne[i][0]
            l["slots"] = self._slots(i)
            l["mask"] = found[0] if found else None
            masks.append(l["mask"])
        said = _get(self.meta, "attention.sliding_window") or 0
        rule = _get(self.meta, "attention.sliding_window_pattern")
        groups = sorted({m for m in masks if m is not None})
        for l, m in zip(self.layers, masks):
            b, w = l["block"], None
            if l["pattern"] is not None and self.windows and b is not None and b < len(self.windows) and self.windows[b] is not None:
                w = self.windows[b]
            elif m is None or not isinstance(said, int):
                w = None
            elif not said:
                w = 0
            elif isinstance(rule, (list, tuple)) and b is not None and b < len(rule):
                near = any(bool(rule[o["block"]]) for o, n in zip(self.layers, masks) if n == m)
                both = any(bool(rule[o["block"]]) != near for o, n in zip(self.layers, masks) if n is not None)
                w = said if near and (both == (len(groups) > 1) or len(groups) > 1) else 0
            elif len(groups) == 2 and g.ne[groups[0]][0] != g.ne[groups[1]][0]:
                w = said if g.ne[m][0] == min(g.ne[x][0] for x in groups) else 0     # a window needs less memory
            l["window"] = w
        self._types()

    def see(self, blob) -> bool:
        """Fills in the windows the file doesn't tell from the masks of a step (its blob): a text longer than the window
        shows them. Whether all are known now."""
        import torch
        g, said, seen = self.g, _get(self.meta, "attention.sliding_window") or 0, {}
        for l in self.layers:
            if l["mask"] is not None and g.t[l["mask"]]["type"] == "f32":
                t = g.t[l["mask"]]
                x = torch.frombuffer(bytearray(blob[t["at"]:t["at"] + 4 * g.count(l["mask"])]), dtype=torch.float32)
                seen[l["l"]] = int((x.reshape(-1, g.ne[l["mask"]][0])[-1] > -1e9).sum())      # the last word's
        for l in self.layers:
            n = seen.get(l["l"])
            if n is not None and l["window"] is None:
                l["window"] = 0 if n > said else said if n < max(seen.values()) or self.n_tokens > said else None
        self._types()
        return all(l["window"] is not None for l in self.layers if l["l"] in seen)

    def _types(self):
        g = self.g
        mixed = len({bool(l["window"]) for l in self.layers if l["window"] is not None}) > 1
        for l in self.layers:
            names = {base(w) for k in l["steps"] for ws in self.steps[k]["weights"] for w in ws}
            l["type"] = {"attention": "mla" if any(re.match("attn_(kv_a|q_a|kv_b|k_b)", b) for b in names) else
                         "local" if l["window"] else "global" if mixed else "attn",
                         "linear attention": "kda" if "ssm_conv1d_q.weight" in names else "deltanet" if l["mixers"] and
                         g.op[l["mixers"][0]["core"] or 0] == "GATED_DELTA_NET" else "linear",
                         "state space": "ssm", "rwkv": "rwkv", "convolution": "conv", None: "none"}.get(
                             (l["kind"] or "").split(" + ")[0] or None, "attn")

    def _slots(self, i) -> int | None:
        """The input that says in which cell of the memory each of this step's words was put (one column of the pattern
        each); None when there is no memory and the columns are the words themselves."""
        g = self.g
        seen, todo = {i}, [g.src[i][0]]
        for x in todo:
            root = g.t[x].get("view", x)
            if g.t[root].get("use") == "state":
                for w in g.deps[x]:
                    if g.op[w] == "SET_ROWS" and g.t[w].get("view") == root:
                        return g.under(g.src[w][1])
            for d in g.deps[x]:
                if d >= 0 and d not in seen:
                    seen.add(d)
                    todo.append(d)
        return None

    def describe(self) -> dict:
        """{"name", "kind", "plain"} for a person who has never heard of any of this, as in engine.FAMILY."""
        rows = [{"kind": l["kind"], "window": l["window"], "sparse": l["sparse"], "memory": l["memory"], "block": l["block"],
                 "experts": (l["experts"]["n"], l["experts"]["k"]) if l["experts"] else None,
                 "ffn": bool(l["experts"] or l["neurons"] or l["shared"] or l["ffn_out"] is not None)} for l in self.layers]
        return _describe(self.meta, rows, self.kind, streams=max([l["streams"] for l in self.layers], default=1))


# ---------- what the values of these parts say ----------
def units(part: dict, x):
    """The value of a part's `node` as [words, n, dim]: what each of its heads, channels or neurons (dim 1) holds."""
    return x.reshape(-1, part["n"], part.get("dim", 1))


def looks(x, words: int):
    """The value of a layer's `pattern` as [heads, words of this step, words so far]: how much each one looks at each."""
    return x.reshape(-1, *x.shape[-2:])[..., :words]


def shares(pool: dict, ids, weights, kept=None):
    """How much each expert counts for each word, [words, n]: 0 for those that weren't picked. From the values of the
    pool's `ids`, `weights` and, where it has one, `kept`."""
    ids = ids.reshape(-1, pool["k"]).long()
    w = weights.reshape(len(ids), -1).float()
    if kept is not None:
        w = w * kept.reshape(len(ids), -1)
    return w.new_zeros(len(ids), pool["n"]).scatter_add(1, ids, w.expand(ids.shape))


# ---------- plain words ----------
def _get(meta, key, default=None):
    return meta.get(f"{meta.get('general.architecture')}.{key}", default)


def describe(meta: dict, names=(), windows: list | None = None) -> dict:
    """The same description without a graph, for the list of models: from the metadata and the names of the tensors (better:
    then it knows which layers have what), and `windows` as for Anatomy. What only the graph tells (a search for the words
    that matter, several scratchpads) isn't said."""
    L = _get(meta, "block_count") or 0
    of = [set() for _ in range(L)]
    for n in names:
        m = BLOCK.match(n)
        if m and int(m.group(1)) < L:
            of[int(m.group(1))].add(m.group(2))

    def each(key, default=0):
        v = _get(meta, key, default)
        return list(v) + [default] * (L - len(v)) if isinstance(v, (list, tuple)) else [v] * L

    listed = lambda key: isinstance(_get(meta, key), (list, tuple))
    heads, kv, slow = each("attention.head_count"), each("attention.head_count_kv"), each("attention.recurrent_layers")
    ff = each("feed_forward_length")
    every, ssm = _get(meta, "full_attention_interval") or 0, _get(meta, "ssm.state_size") or _get(meta, "ssm.conv_kernel")
    conv, said, rule = _get(meta, "shortconv.l_cache"), _get(meta, "attention.sliding_window") or 0, \
        _get(meta, "attention.sliding_window_pattern")
    n, k = _get(meta, "expert_count") or 0, _get(meta, "expert_used_count") or 0
    lead = _get(meta, "leading_dense_block_count") or 0
    rows = []
    for l in range(L):
        if names and not of[l]:
            continue                                            # counted, but no weights of its own: a layer run again
        has = lambda *p: any(t.startswith(p) for t in of[l])
        kinds = []
        if of[l]:
            if has("attn_out") and not has("ssm_conv1d_q"):
                kinds.append("attention")
            if has("time_mix"):
                kinds.append("rwkv")
            if has("ssm_out", "ssm_conv1d_q"):
                kinds.append("state space")
            if has("shortconv"):
                kinds.append("convolution")
        else:
            other = "rwkv" if _get(meta, "wkv.head_size") else "convolution" if conv else "state space" if ssm or every else None
            alone = not heads[l] or (listed("attention.head_count_kv") and not kv[l]) or \
                (listed("attention.recurrent_layers") and slow[l]) or (every and (l + 1) % every)
            some = alone or any(listed("attention." + v) for v in ("head_count_kv", "recurrent_layers")) or every
            kinds = [other] if other and alone else ["attention"] if some or not other else ["attention", other]
            if other and listed("feed_forward_length") and not all(ff) and ff[l] or listed("attention.head_count") and \
                    not heads[l] and not other:
                kinds = []                                      # only a feed-forward part
        window = 0 if not said else None
        if windows and l < len(windows) and windows[l] is not None:
            window = windows[l]
        elif said and isinstance(rule, (list, tuple)) and l < len(rule):
            window = said if rule[l] else 0
        pool = has("ffn_down_exps") if of[l] else n > 1 and l >= lead
        rows.append({"kind": " + ".join(kinds) or None, "window": window, "sparse": False, "memory": False, "block": l,
                     "ffn": has("ffn_", "channel_mix") if of[l] else bool(ff[l] or pool or not listed("feed_forward_length")),
                     "experts": (n, min(k, n) or n) if pool else None})
    kinds = {r["kind"] for r in rows}
    return _describe(meta, rows, "moe" if any(r["experts"] for r in rows) else "hybrid" if kinds - {"attention"} else "dense")


WRITTEN = {"gemma3": "Gemma 3", "qwen35": "Qwen 3.5", "qwen35moe": "Qwen 3.5 MoE", "deepseek2": "DeepSeek", "smollm3": "SmolLM3", "minimax-m2": "MiniMax M2",
           "granitehybrid": "Granite Hybrid"}


def _name(meta) -> str:
    name = meta.get("general.basename")
    if isinstance(name, str) and name.strip():
        name = name.strip().replace("-", " ").replace("_", " ")
        return name[:1].upper() + name[1:] if name.islower() else name
    if (arch := str(meta.get("general.architecture") or "")) in WRITTEN:
        return WRITTEN[arch]
    out = []
    for w in re.split(r"[-_ ]+", re.sub(r"(?<=[a-z0-9]{3})moe\b", " moe", str(meta.get("general.architecture") or ""))):
        short = not re.search("[aeiou]", w) or (out and re.fullmatch("[a-z]{1,3}", w))
        out.append("MoE" if w == "moe" else w.upper() if short else w[:1].upper() + w[1:])
    return " ".join(w for w in out if w) or "This model"


COUNT = ("no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten")


def _count(n: int) -> str:
    return COUNT[n] if n < len(COUNT) else f"{n:,}"


def _which(on: list) -> tuple[str, bool]:
    """'every layer', 'the first three layers', 'every 4th layer', 'half of the layers', '12 of the 48 layers'; and whether
    that is one."""
    L, n = len(on), sum(on)
    at = [i for i, v in enumerate(on) if v]
    if n == L:
        return "every layer", True
    if n == 1:
        return ("the first layer" if at == [0] else "the last layer" if at == [L - 1] else "one layer"), True
    if at == list(range(n)):
        return f"the first {_count(n)} layers", False
    if at == list(range(L - n, L)):
        return f"the last {_count(n)} layers", False
    step = at[1] - at[0]
    if step > 1 and at == list(range(at[0], L, step)) and at[0] < step and n > 2:
        return ("every other layer" if step == 2 else f"every {step}{ {3: 'rd'}.get(step, 'th') } layer"), True
    if n * 2 == L:
        return "half of the layers", False
    if n * 3 > L * 2:
        return "most layers", False
    return f"{_count(n)} of the {_count(L)} layers", False


def _describe(meta, rows, kind, streams: int = 1) -> dict:
    said, runs = [], {}
    for r in rows:
        runs.setdefault(r["block"], []).append(r)
    loops = sorted({len(v) for v in runs.values()})             # layers that run again count once
    rows = [v[0] for _, v in sorted(runs.items(), key=lambda t: t[0] if t[0] is not None else -1)]
    many, short = _count, _get(meta, "attention.sliding_window")
    if not rows:
        return {"name": _name(meta), "kind": kind, "plain": "The file doesn't say how this model is built."}

    def does(r, one):
        s = "s" if one else ""
        parts = []
        for k in (r["kind"] or "").split(" + "):
            if k == "attention" and r["sparse"] and not r["memory"]:
                parts.append(f"look{s} back at the earlier words that matter most right now")
            elif k == "attention" and r["window"] and r["memory"]:
                parts.append(f"look{s} back at the last {many(r['window'])} words and at a short version of everything before them")
            elif k == "attention" and r["window"]:
                parts.append(f"look{s} back at the last {many(r['window'])} words only")
            elif k == "attention":
                parts.append("can look back at any earlier word" if r["window"] == 0 else f"look{s} back at earlier words" +
                             (f", some perhaps only at the last {many(short)}" if short else ""))
            elif k in ("linear attention", "state space", "rwkv"):
                parts.append(f"keep{s} a running summary of the text")
            elif k == "convolution":
                parts.append(f"blend{s} each word with the few just before it")
        if not parts:
            parts.append(f"think{s} about each word on its own")
        return " and ".join(dict.fromkeys(parts))

    sorts = {}
    for i, r in enumerate(rows):
        sorts.setdefault(does(r, False), []).append(i)
    order = sorted(sorts.values(), key=len, reverse=True)
    lines = []
    for at in order:
        on = [i in at for i in range(len(rows))]
        who, one = _which(on)
        if len(order) == 2 and at is order[1] and not re.match(r"every \d", who):
            who, one = ("the others" if len(at) > 1 else "the other one"), len(at) == 1
        lines.append(f"{who} {does(rows[at[0]], one)}")
    looks = "; ".join(lines)
    looks = looks[:1].upper() + looks[1:] + "." if looks else ""
    notes = {"linear attention", "state space", "rwkv"}
    used = {k for r in rows for k in (r["kind"] or "").split(" + ") if k}
    pools = [r["experts"] for r in rows if r["experts"]]
    if pools:
        n, k = max(pools, key=pools.count)
        on = [bool(r["experts"]) for r in rows]
        who, one = _which(on)
        goes = f"sends each word to just {_count(k)} of them" if 1 < k < n else "sends each word to one of them" if k == 1 else \
            "decides how much each of them counts for each word"
        said.append(f"A mixture of experts: {who} ha{'s' if one else 've'} a pool of {many(n)} small specialist networks and a "
                    f"router that {goes}.")
        if not all(on):
            rest = sum(1 for r in rows if not r["experts"] and r["ffn"])
            said.append("" if rest < len(rows) - sum(on) else f"The other{f' {_count(rest)} layers have' if rest > 1 else ' layer has'} "
                        "one ordinary network that every word goes through.")
    elif kind == "dense":
        said.append("A classic transformer. Every word goes through every part.")
    elif used and used <= notes:
        said.append("A model that takes notes instead of looking back: it never rereads the text, so long texts cost it no more "
                    "than short ones.")
    elif len(sorts) > 1:
        said.append(f"Mixes {({2: 'two', 3: 'three', 4: 'four'}).get(len(sorts), 'several')} kinds of layers.")
    else:
        said.append("Reads the text in two ways at once.")
    said.append(looks)
    if loops and loops[-1] > 1:
        times = {2: "twice"}.get(loops[-1], f"{loops[-1]} times")
        said.append(f"It goes through its {_count(len(rows))} layers {times} for every word." if len(loops) == 1
                    else "It goes through its layers more than once for every word.")
    if streams > 1:
        said.append(f"Its layers share {_count(streams)} scratchpads instead of one.")
    return {"name": _name(meta), "kind": kind, "plain": " ".join(t for t in said if t)}
