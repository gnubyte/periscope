"""Every part graph/anatomy.py finds is what it says, on llama.cpp's tiny models of every architecture.

For each model: the layers add up; switching a head, a neuron, an expert, a whole mixer or a whole feed-forward part off
while the model runs gives the logits of a file in which that part's weights are zero; an expert that is blocked is never
picked; the experts times their weights are what the layer adds; the logit lens at the last layer gives the logits; the parts
are where llama.cpp's own names for its tensors are; and the sentences about the model are right.

    python tests/graph_anatomy_test.py                    # all models, from the recordings in tests/fixtures
    DEVICE=mps python tests/graph_anatomy_test.py         # on Apple's GPU
    MODELS=falcon-h1-dense,gemma3-dense EVERY=1 ...       # some models; EVERY=1: every layer (else one of each sort)
    PERISCOPE_TINY=FOLDER ...                             # with the weights of the tiny models `python native/build.py tests
                                                          # FOLDER` writes (else made-up weights of the same shapes)
    python tests/graph_anatomy_test.py record FOLDER      # makes the recordings anew, from those tiny models
"""
import collections
import io
import json
import os
import re
import sys
import tarfile
import tempfile
import unittest
import zlib
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

from periscope.graph import anatomy  # noqa: E402
from periscope.graph.run import Program, run  # noqa: E402

DEVICE = os.environ.get("DEVICE", "cpu")
EVERY = os.environ.get("EVERY") == "1"
TINY = os.environ.get("PERISCOPE_TINY")
ONLY = [n for n in os.environ.get("MODELS", "").split(",") if n]
RECORDINGS = Path(os.environ.get("RECORDINGS", HERE / "fixtures" / "graph_recordings.tar.xz"))
LAST, WIDE, LONG = "@last", "@wide", "@long"
MADE = "-made"
WORDS_READ = {LONG: ([(7 * i * i + 3 * i + 1) % 120 for i in range(40)],)}      # (longer than the tiny models' window of 32)
SAME = 2e-6 if DEVICE == "cpu" else 2e-4                       # how far two ways to the same logits may be apart
torch.set_num_threads(1)
# llama.cpp calls the last sum of these models' layers by the name of the one before it
NAMED_BEFORE = {"nemotron_h-dense", "nemotron_h_moe-dense"}


class Model:
    """One recorded model: a few steps (six words, then one at a time), their inputs, its metadata and its weights."""

    def __init__(self, name, graphs, blob, meta):
        self.name, self.graphs, self.blob, self.meta = name, graphs, blob, meta
        self.parts = [anatomy.Anatomy(g, meta) for g in graphs]
        self.programs = [Program(g) for g in graphs]
        self.have, self.shapes = {}, {t["name"]: t["ne"][::-1] for g in graphs for t in g["tensors"] if t.get("use") == "weight"}
        self.types = {t["name"]: t["type"] for g in graphs for t in g["tensors"] if t.get("use") == "weight"}
        self.file = None
        if TINY and not name.endswith(WIDE) and MADE not in name:
            from periscope.gguf_io import import_gguf
            f = Path(TINY) / f"{name.split('@')[0]}.gguf"
            self.file = {t.name: t for t in import_gguf().GGUFReader(str(f)).tensors}

    def weight(self, name):
        w = self.have.get(name)
        if w is None:
            if self.file:
                w = torch.from_numpy(np.array(self.file[name].data))
                w = w.float() if w.is_floating_point() else w.long()
            else:
                w = made_up(name, self.shapes[name], self.types[name])
            w = self.have[name] = w.to(DEVICE)
        return w

    def run(self, over=None, hooks=None, keep=None):
        """The logits of all steps, one after another. over: other weights; hooks: {node: function(value)} per step;
        keep: ids of values to give back, per step."""
        state, out, kept, hooks = {}, [], [], hooks or [{}] * len(self.programs)
        for s, p in enumerate(self.programs):
            got = {}

            def hook(i, x, mine=hooks[s], got=got, wish=set(keep[s] if keep else ())):
                y = mine[i](x) if i in mine else None
                if i in wish:
                    got[i] = (x if y is None else y).detach().clone()
                return y
            nodes = set(hooks[s]) | set(keep[s] if keep else ())
            there = {i: hook for i in nodes}
            live = run(p, lambda n: over[n] if over and n in over else self.weight(n), self.blob, state, DEVICE,
                       hook=there or None)
            out.append(live[p.outputs[0]].detach().float().reshape(-1).cpu())
            kept.append(got)
        return torch.cat(out), kept


def made_up(name, shape, kind):
    """Weights for a model nobody trained: the same for the same name, about as large as those of a real one."""
    r = np.random.default_rng(zlib.crc32(name.encode()))
    if kind in ("i32", "i64"):
        return torch.from_numpy(r.integers(0, 2, shape))
    w = r.standard_normal(shape).astype(np.float32)
    if re.search(r"norm|scale|rope_(freqs|factors)", name):
        return torch.from_numpy(1 + 0.1 * w)
    return torch.from_numpy(w * (0.1 if name.endswith("bias") or len([n for n in shape if n > 1]) < 2 else shape[-1] ** -0.5))


def recordings():
    """One recorded model after another: (name, its files). The names of those that give only the last word's logits, as when
    a model writes, end in LAST; those of mixtures with five experts in WIDE; those of a text longer than the window in LONG."""
    with tarfile.open(RECORDINGS) as tar:
        got = {}
        for m in tar:
            name, _, what = m.name.rpartition(".")
            if ONLY and name.split("@")[0] not in ONLY:
                continue
            got.setdefault(name, {})[what] = tar.extractfile(m).read()
            if len(got[name]) == 3:
                yield name, got.pop(name)


def record(folder):
    """Asks llama.cpp for the graphs of all tiny models in a folder, and of those made here: with every word's logits; with
    only the last word's; of the mixtures of experts with more experts than are picked; and a longer text for those with a
    short window."""
    from periscope.gguf_io import GGUFFile
    from periscope.graph.llama import Llama, LlamaError
    with tarfile.open(RECORDINGS, "w:xz", preset=9) as tar, tempfile.TemporaryDirectory() as tmp:
        by_hand(Path(tmp))
        for f in [*sorted(Path(folder).glob("*.gguf")), *sorted(Path(tmp).glob("*" + MADE + ".gguf"))]:
            for outputs, end in (("all", ""), ("last", LAST), ("all", WIDE), ("last", LONG)):
                path = wider(f, Path(tmp) / ("wide-" + f.name)) if end == WIDE else f
                if path is None or (end == LONG and not 0 < window_of(GGUFFile.open(str(f)).meta) < 40):
                    continue
                graphs, blob = [], b""
                try:
                    with Llama(path, n_ctx=256) as m:
                        for ids in WORDS_READ.get(end, ([1, 5, 9, 23, 42, 77], [17])):
                            step = m.step(ids, outputs=outputs)
                            graphs.append(json.loads(json.dumps(step.graph)))
                            for t in graphs[-1]["tensors"]:
                                if "at" in t:
                                    t["at"] += len(blob)
                            blob += step.blob
                except LlamaError as e:
                    print(f"{f.stem}{end} is left out: {e}")
                    continue
                meta = {k: v for k, v in GGUFFile.open(str(path)).meta.items() if not k.startswith("tokenizer.")}
                for what, data in (("json", json.dumps(graphs, separators=(",", ":")).encode()), ("bin", blob),
                                   ("meta", json.dumps(meta, default=lambda v: v.tolist()).encode())):
                    t = tarfile.TarInfo(f"{f.stem}{end}.{what}")
                    t.size = len(data)
                    tar.addfile(t, io.BytesIO(data))
    print(f"{RECORDINGS}: {RECORDINGS.stat().st_size / 1e3:.0f} KB")


def by_hand(folder):
    """Small files of kinds llama.cpp has no tiny models of: RWKV, Gemma 3n, BitNet, PLM, Step 3.5."""
    from periscope.gguf_io import import_gguf
    G = import_gguf()
    W, F, V, H = 64, 96, 128, 16

    def of(names, *shape):
        return {f"{n}.weight": shape for n in names.split()}

    def make(arch, layers, meta, rest, block):
        w = G.GGUFWriter(str(folder / f"{arch}{MADE}.gguf"), arch)
        w.add_string("tokenizer.ggml.model", "none")
        rest = {**of("token_embd", W, V), **of("output_norm", W), **rest}
        for k, v in {"vocab_size": V, "context_length": 256, "block_count": layers, "embedding_length": W, "feed_forward_length": F,
                     "attention.head_count": 2, "attention.layer_norm_rms_epsilon": 1e-5, "attention.layer_norm_epsilon": 1e-5,
                     **meta}.items():
            add = w.add_array if isinstance(v, list) else w.add_bool if isinstance(v, bool) else \
                w.add_float32 if isinstance(v, float) else w.add_uint32
            add(f"{arch}.{k}", v)
        for i in range(layers):
            rest.update({f"blk.{i}.{n}": s for n, s in (block(i) if callable(block) else block).items()})
        for n, s in rest.items():
            w.add_tensor(n, made_up(n, s[::-1], "f32").numpy())
        w.write_header_to_file()
        w.write_kv_data_to_file()
        w.write_tensors_to_file()
        w.close()

    def bias(d):
        return {**d, **{n.replace(".weight", ".bias"): s for n, s in d.items()}}

    output, attn = of("output", W, V), of("attn_q attn_k attn_v attn_output", W, W)
    ffn = {**of("ffn_gate ffn_up", W, F), **of("ffn_down", F, W)}
    norms = of("attn_norm ffn_norm", W)
    make("bitnet", 2, {}, {}, {**norms, **attn, **ffn, **of("attn_sub_norm", W), **of("ffn_sub_norm", F)})
    make("plm", 2, {"attention.kv_lora_rank": 12, "rope.dimension_count": 16}, {}, {
        **norms, **of("attn_q attn_output", W, W), **of("attn_kv_a_mqa", W, 28), **of("attn_kv_a_norm", 12),
        **of("attn_kv_b", 12, 2 * (16 + 32)), **of("ffn_up", W, F), **of("ffn_down", F, W)})
    make("step35", 4, {"expert_count": 5, "expert_used_count": 2, "expert_feed_forward_length": F, "attention.sliding_window": 32,
                       "expert_shared_feed_forward_length": F, "leading_dense_block_count": 1,
                       "attention.sliding_window_pattern": [False, True, True, False]}, output, lambda i: {
        **norms, **attn, **of("attn_q_norm attn_k_norm", 32), **of("attn_gate", W, 2), **(ffn if not i else {
            **of("ffn_gate_inp", W, 5), "exp_probs_b.bias": (5,), **of("ffn_gate_exps ffn_up_exps", W, F, 5),
            **of("ffn_down_exps", F, W, 5), **of("ffn_gate_shexp ffn_up_shexp", W, F), **of("ffn_down_shexp", F, W)})})
    n, a = 23, 256                                              # (its layers share memory from the 21st on)
    make("gemma3n", n, {"attention.sliding_window": 32, "attention.sliding_window_pattern": [i % 5 < 4 for i in range(n)]}, {
        **of("altup_proj altup_unembd_proj", W, W, 3), **of("per_layer_token_embd", a * n, V), **of("per_layer_model_proj", W, a * n),
        **of("per_layer_proj_norm", a)}, {
        **norms, **attn, **ffn, **of("attn_q_norm attn_k_norm", 32), **of("inp_gate", W, a), **of("proj", a, W),
        **of("post_attention_norm post_ffw_norm post_norm altup_correct_scale altup_router_norm laurel_post_norm", W),
        **of("altup_correct_coef", 4, 4), **of("altup_predict_coef", 4, 16), **of("altup_router", W, 4),
        **of("laurel_l laurel_r", W, W)})

    lora = {f"attention.{x}_lora_rank": 8 for x in ("decay", "iclr", "value_residual_mix", "gate")}
    seven = {**of("time_mix_w0 time_mix_a0 time_mix_v0 time_mix_k_k time_mix_k_a time_mix_r_k", W), **bias(of("time_mix_ln", W)),
             **of("time_mix_w1 time_mix_a1 time_mix_v1 time_mix_g1", W, 8), **of("time_mix_w2 time_mix_a2 time_mix_v2 time_mix_g2", 8, W),
             **of("time_mix_lerp_fused", W, 1, 1, 6), **of("time_mix_key time_mix_value time_mix_receptance time_mix_output", W, W)}
    six = {**of("time_mix_w1", W, 40), **of("time_mix_w2", 8, W, 5), **of("time_mix_lerp_x", W, 1, 1), **of("time_mix_decay_w1", W, 8),
           **of("time_mix_lerp_fused", W, 1, 1, 5), **of("time_mix_decay", W), **of("time_mix_decay_w2", 8, W),
           **of("time_mix_key time_mix_value time_mix_receptance time_mix_gate time_mix_output", W, W)}
    first = {**output, **bias(of("token_embd_norm", W)), "output_norm.bias": (W,)}
    both = {**bias(of("attn_norm attn_norm_2", W)), **of("channel_mix_lerp_k", W, 1, 1), **of("channel_mix_key", W, F),
            **of("channel_mix_value", F, W)}
    rwkv = {"wkv.head_size": H, "attention.head_count": 0}
    extra = {"time_mix_extra_dim": 8, "time_decay_extra_dim": 8}
    make("rwkv7", 3, {**rwkv, **lora, "token_shift_count": 2}, first, {**both, **seven})
    make("arwkv7", 3, {**rwkv, **lora, "token_shift_count": 1}, output, {**norms, **ffn, **seven})
    make("rwkv6", 3, {**rwkv, **extra, "token_shift_count": 2, "rescale_every_n_layers": 2}, first, {
        **both, **six, **of("time_mix_first", H, W // H), **bias(of("time_mix_ln", W)), **of("channel_mix_lerp_r", W, 1, 1),
        **of("channel_mix_receptance", W, W)})
    make("rwkv6qwen2", 3, {**rwkv, **extra, "token_shift_count": 1, "attention.head_count_kv": 2}, output, {
        **norms, **ffn, **six, **of("time_mix_key time_mix_value", W, 2 * H)})


def window_of(meta) -> int:
    v = meta.get(f"{meta['general.architecture']}.attention.sliding_window") or 0
    return v if isinstance(v, int) else 0


def wider(path, out, n=5):
    """The same mixture of experts with n experts (the tiny models have as many as they pick, mostly); None for others."""
    from periscope.gguf_io import import_gguf
    G = import_gguf()
    r = G.GGUFReader(str(path))
    arch = r.fields["general.architecture"].contents()
    had, k = (r.fields[f"{arch}.{x}"].contents() if f"{arch}.{x}" in r.fields else 0 for x in ("expert_count", "expert_used_count"))
    if not 0 < had < 4 or not k:
        return None
    w = G.GGUFWriter(str(out), arch)
    for key, f in r.fields.items():
        v, t = f.contents(), f.types[0]
        if key.startswith("GGUF.") or key == "general.architecture" or (t == G.GGUFValueType.ARRAY and not len(v)):
            continue
        w.add_key_value(key, n if key == f"{arch}.expert_count" else v, t,
                        sub_type=f.types[-1] if t == G.GGUFValueType.ARRAY else None)
    for t in r.tensors:
        d = np.array(t.data)
        while d.ndim > 1 and d.shape[0] == 1:
            d = d[0]
        if re.search(r"\.(ffn_(\w+_(ch)?exps|gate_inp|exp_embd|router\w*|post_exp_norm)\.|exp_probs_b)", t.name) and \
                not re.search("ffn_norm_exps", t.name) and d.shape[0] in (had, had + 1):
            d = np.concatenate([d[:1]] * (n - had) + [d])
        w.add_tensor(t.name, d)
    w.write_header_to_file()
    w.write_kv_data_to_file()
    w.write_tensors_to_file()
    w.close()
    return out


def apart(a, b, base) -> float:
    return float((a - b).abs().max() / base.abs().max().clamp(min=1e-9))


def as_list(v):
    return v if isinstance(v, list) else [] if v is None else [v]


def pools(l):
    return [e for e in [l["experts"], l["value_experts"], *l["more_experts"]] if e]


def without(w, *at):
    w = w.clone()
    w[at] = 0
    return w


class Edits:
    """All the ways to switch parts of one layer off: (what, hooks per step, other weights)."""

    def __init__(self, model, seen, l):
        self.m, self.seen, self.l = model, seen, l
        self.layers = [p.layers for p in model.parts]
        names = {w for k in model.parts[0].layers[l]["steps"] for ws in model.parts[0].steps[k]["weights"] for w in ws}
        self.again = [i for i, o in enumerate(self.layers[0]) if i != l and names & {
            w for k in o["steps"] for ws in model.parts[0].steps[k]["weights"] for w in ws if ".blk." in "." + w}]
        self.names = names
        self.had = False                                       # whether what was switched off was anything but 0

    def everywhere(self, find, change):
        """Hooks for this layer and for every other run of the same weights."""
        out = []
        for layers in self.layers:
            h = {}
            for l in [self.l, *self.again]:
                for node in as_list(find(layers[l])):
                    h[node] = change
            out.append(h)
        return out

    def zeroed(self, names):
        have = set(self.m.shapes)
        names = [n for w in names for n in (w, re.sub(r"weight$", "bias", w)) if n in have]
        return {n: torch.zeros_like(self.m.weight(n)) for n in names}

    def all(self, only=""):
        L = self.layers[0][self.l]
        if only:
            for k in range(len(pools(L))):
                yield from self.expert("experts", lambda x, k=k: pools(x)[k])
            return
        for k, m in enumerate(L["mixers"]):
            h = m["heads"] or m["channels"]
            if h:
                yield from self.columns(f"{'head' if m['heads'] else 'channel'} of {m['kind']}", m["weight"], h,
                                        lambda x, k=k: x["mixers"][k]["heads"] or x["mixers"][k]["channels"])
        if L["mixers"]:
            self.had = True
            yield "mixer", self.everywhere(lambda x: x["mixer_out"], torch.zeros_like), self.zeroed(
                [m["weight"] for m in L["mixers"]])
        for key in ("neurons", "shared"):
            if L[key]:
                yield from self.columns(key, L[key]["weight"], L[key], lambda x, key=key: x[key])
        for key, k in [("experts", None), ("value_experts", None)] + [("more_experts", k) for k in range(len(L["more_experts"]))]:
            pick = lambda x, key=key, k=k: x[key] if k is None else x[key][k]  # noqa: E731
            if pick(L):
                yield from self.expert(key, pick)
        if L["ffn_out"] is not None:
            names = [n for n in self.names if re.search(r"\.(ffn_down|channel_mix_value)[a-z_]*\.", n)]
            self.had = any(bool(self.seen[0][i].any()) for i in as_list(L["ffn_add"]))
            if names:
                yield "ffn", self.everywhere(lambda x: x["ffn_out"], torch.zeros_like), self.zeroed(names)

    def columns(self, what, weight, h, find):
        """One head, channel or neuron: its numbers are 0, or its columns of the matrix that reads them."""
        dim, one = h.get("dim", 1), h["n"] // 2
        x = self.seen[0][h["node"]]
        size = x.abs().sum(-1).reshape(-1, h["n"]).sum(0) if h["axis"] == -2 else x.abs().reshape(-1, h["n"], dim).sum((0, 2))
        if not size[one]:                                      # a unit that did nothing proves nothing
            one = int(size.argmax())
        self.had = bool(size[one])
        w = self.m.weight(weight)

        def change(x):
            return without(x, ..., one, slice(None)) if h["axis"] == -2 else without(x, ..., slice(one * dim, (one + 1) * dim))
        if h["axis"] == -2:                                    # one matrix per group of heads
            each = h["n"] // h["groups"]
            cut = without(w.reshape(h["groups"], -1, w.shape[-1]), one // each, slice(None),
                          slice(one % each * dim, (one % each + 1) * dim)).reshape(w.shape)
        else:
            cut = without(w, ..., slice(one * dim, (one + 1) * dim))
        yield f"{what} {one}", self.everywhere(lambda x: find(x)["node"], change), {weight: cut}

    def expert(self, what, find):
        """One expert: what it says is 0 wherever it was picked, or its matrix is."""
        e = find(self.layers[0][self.l])
        picks = torch.cat([self.seen[0][find(self.layers[0][l])["ids"]].reshape(-1) for l in [self.l, *self.again]]).long().cpu()
        one = int(picks.bincount(minlength=e["n"])[:e["n"]].argmax())
        hooks, self.had = [], False
        for s, layers in enumerate(self.layers):
            h = {}
            for l in [self.l, *self.again]:
                x = find(layers[l])
                ids = self.seen[s][x["ids"]].reshape(-1)
                on = ids == one if x["kept"] is None else (ids == one) & (self.seen[s][x["kept"]].reshape(-1) != 0)
                self.had |= bool(on.any())

                def change(v, ids=ids):
                    v = v.clone()
                    v.reshape(-1, v.shape[-1])[ids == one] = 0
                    return v
                h[x["out"]] = change
            hooks.append(h)
        over = {}
        for n in (e["weight"], re.sub(r"weight$", "bias", e["weight"])):
            if n in self.m.shapes:
                w = self.m.weight(n)
                over[n] = without(w.reshape(e["n"], -1), one).reshape(w.shape)
        yield f"{what} {one}", hooks, over


def one_of_each(a):
    """The layers worth trying: all, or the first of each sort."""
    if EVERY:
        return range(len(a.layers))
    seen = {}
    for l in a.layers:
        key = (l["kind"], l["type"], bool(l["experts"]), bool(l["neurons"]), bool(l["shared"]), tuple(l["not_plain"]),
               bool(l["borrows"]), l["memory"])
        seen.setdefault(key, l["l"])
    return sorted(seen.values())


class Every(unittest.TestCase):
    def finish(self, bad, said):
        print(f"{said}, {len(bad)} wrong")
        self.assertFalse(bad, "\n" + "\n".join(bad))

    def test_parts(self):
        bad, n, edits = [], 0, 0
        for name, x in recordings():
            if name.endswith(LONG):
                continue
            m = Model(name, json.loads(x["json"]), x["bin"], json.loads(x["meta"]))
            n += 1
            say = lambda text, m=m: bad.append(f"{m.name}: {text}")  # noqa: E731
            wish = [[i for l in a.layers for i in (
                l["lens"], l["residual_in"], l["residual_out"], l["pattern"],
                *[i for k in ("mixer_add", "ffn_add", "extra_add") for i in as_list(l[k])],
                *[e[k] for e in pools(l) for k in ("ids", "out", "weights", "total", "scores", "kept")],
                *[h["node"] for h in [*[m["heads"] or m["channels"] for m in l["mixers"]], l["neurons"], l["shared"]] if h])
                if i is not None] + [a.lens_at] for a in m.parts]
            base, seen = m.run(keep=[[i for i in w if p.use[p.root[i]] is None] for p, w in zip(m.programs, wish)])
            if not torch.isfinite(base).all():
                say("the logits aren't numbers")
                continue
            for s, a in enumerate(m.parts):
                self.sums(a, seen[s], lambda t, s=s: say(f"step {s}, {t}"))
                self.lens(m, s, seen[s], base, lambda t, s=s: say(f"step {s}, {t}"))
                self.names(m, a, lambda t, s=s: say(f"step {s}, {t}"))
            if name.endswith(LAST):                            # the same parts as above: the sums and the lens will do
                continue
            for l in one_of_each(m.parts[0]):
                ways = Edits(m, seen, l)
                for what, hooks, over in ways.all(only="expert" if name.endswith(WIDE) else ""):
                    edits += 1
                    x, y = m.run(hooks=hooks)[0], m.run(over=over)[0]
                    if apart(x, y, base) > SAME:
                        say(f"layer {l}, {what}: switched off {apart(x, y, base):.1e} from zero weights "
                            f"({apart(x, base, base):.1e} from untouched)")
                    if ways.had and apart(y, base, base) == 0:
                        say(f"layer {l}, {what}: nothing changed")
                self.block(m, l, say)
                if not name.endswith(WIDE):
                    self.heads(m, l, say)
        self.assertGreater(n, 0)
        self.finish(bad, f"{n} recordings, {edits} parts switched off")

    def block(self, m, l, say):
        """An expert whose score is as low as can be isn't picked any more, where there are others to pick."""
        e = m.parts[0].layers[l]["experts"]
        if not e or e["scores"] is None or e["k"] >= e["n"]:
            return
        one = int(m.run(keep=[[e["ids"]]] + [[]] * (len(m.parts) - 1))[1][0][e["ids"]].reshape(-1)[0])

        def low(x):
            x = x.clone()
            x[..., one] = -1e30
            return x
        got = m.run(hooks=[{a.layers[l]["experts"]["scores"]: low} for a in m.parts],
                    keep=[[a.layers[l]["experts"]["ids"]] for a in m.parts])[1]
        if any((v == one).any() for k in got for v in k.values()):
            say(f"layer {l}: expert {one} is blocked and still picked")

    def heads(self, m, l, say):
        """A head whose attention is 0 everywhere writes 0, where its numbers are said to be, and the others don't. There are
        as many as the file says."""
        for mix in m.parts[0].layers[l]["mixers"]:
            h, p = mix["heads"], mix["pattern"]
            if not h:
                continue
            said = anatomy._get(m.meta, "attention.head_count")
            said = said[m.parts[0].layers[l]["block"]] if isinstance(said, list) else said
            if mix["kind"] == "attention" and h["n"] != said:
                say(f"layer {l}: {h['n']} heads, not {said}")
            if p is None:
                continue
            one = h["n"] // 2

            def blind(x, one=one):
                return without(x, ..., one, slice(None), slice(None))
            rest = len(m.parts) - 1
            x = m.run(hooks=[{p: blind}] + [{}] * rest, keep=[[h["node"]]] + [[]] * rest)[1][0][h["node"]]
            size = x.abs().sum(-1).reshape(-1, h["n"]) if h["axis"] == -2 else x.reshape(-1, h["n"], h["dim"]).abs().sum(-1)
            if size[:, one].any() or not size.sum(0)[[k for k in range(h["n"]) if k != one]].all():
                say(f"layer {l}: with head {one} blind the heads write {size.sum(0).tolist()}")

    def names(self, m, a, say):
        """Where llama.cpp has a name for a part, it is this part or inside it."""
        g, by, runs = a.g, collections.defaultdict(list), collections.Counter(l["block"] for l in a.layers)
        for t in g.t:
            if g.live[t["i"]]:
                by[t["name"]].append(t["i"])
        for l in a.layers:
            if runs[l["block"]] > 1:                           # a layer run twice: which of the names is it?
                continue
            e, mixers = l["experts"], l["mixers"]
            for name, mine in (("l_out", [l["residual_out"]]), ("ffn_moe_topk", [e["ids"]] if e else []),
                               ("ffn_moe_out", [e["total"]] if e else []), ("kq_soft_max", [x["pattern"] for x in mixers])):
                theirs = {g.under(i) for i in by.get(f"{name}-{l['block']}", ())}
                if theirs and not any(i is not None and g.under(i) in theirs for i in mine) and \
                        not (name == "l_out" and m.name.split("@")[0] in NAMED_BEFORE):
                    say(f"layer {l['l']}: {name} is {theirs}, not {mine}")
            for name, part in (("attn_out", "mixer"), ("kqv_out", "mixer"), ("ffn_moe_logits", "ffn"), ("ffn_out", "ffn")):
                for i in by.get(f"{name}-{l['block']}", ()):
                    if part != "mixer" or mixers:
                        own = a.owner[g.under(i)]
                        if g.under(i) != g.under(l["residual_out"]) and own is not None and \
                                (own[0] not in l["steps"] or own[1] != part):
                            say(f"layer {l['l']}: {name} is part of {own}")

    def sums(self, a, seen, say):
        for l in a.layers:
            if l["pattern"] is not None:
                p = seen[l["pattern"]]
                if float((p.sum(-1) - 1).abs().max()) > 1e-3 and float(p.sum(-1).abs().max()) > 1.001:
                    say(f"layer {l['l']}: the attention adds up to {float(p.sum(-1).max()):.3f}")
            if l["residual_in"] not in seen or l["residual_out"] not in seen:
                continue
            x, y = seen[l["residual_in"]], seen[l["residual_out"]]
            add = [seen[i] for k in ("mixer_add", "ffn_add", "extra_add") for i in as_list(l[k])]
            if l["words"] is not None:                         # only the last word goes on: the one with the logits
                x, *add = [v if v.numel() <= y.numel() else v.reshape(-1, y.numel())[-1] for v in [x, *add]]
            if x.numel() != y.numel() or any(v.numel() != y.numel() for v in add):
                if l["adds"]:
                    say(f"layer {l['l']}: the pieces have different sizes")
                continue
            d = float((sum((v.reshape(-1) for v in add), x.reshape(-1)) - y.reshape(-1)).abs().max() / y.abs().max())
            if l["adds"] != (d < 1e-5):
                say(f"layer {l['l']}: adds is {l['adds']} but the sum is off by {d:.1e} {l['not_plain']}")
            for e in pools(l):
                if e["weights"] is not None and e["total"] is not None:
                    o, w = seen[e["out"]], seen[e["weights"]]
                    if e["weighed"] == "before":
                        w = torch.ones_like(w)
                    t = (o.reshape(-1, e["k"], o.shape[-1]) * w.reshape(-1, e["k"], 1)).sum(1)
                    d = float((t.reshape(-1) - seen[e["total"]].reshape(-1)).abs().max() / t.abs().max().clamp(min=1e-9))
                    if d > 1e-5:
                        say(f"layer {l['l']}: experts times weights is off by {d:.1e} from their sum")

    def lens(self, m, s, seen, base, say):
        a, p = m.parts[s], m.programs[s]
        at = sum(int(np.prod(q.shape(q.outputs[0]))) for q in m.programs[:s])
        want = base[at:at + int(np.prod(p.shape(p.outputs[0])))]
        try:
            x = seen[a.lens_at]
            n = p.shape(p.outputs[0])[-2]                      # (the recordings ask for all words, or for the last)
            if a.lens_words is not None:
                many = a.layers[-1]["streams"] if a.lens_at == a.last else 1
                if many > 1 and a.words_dim == -2:             # [streams, words, width]
                    x = x[..., -n:, :]
                else:
                    x = x.reshape(x.numel() // (a.width * many), -1)[-n:]
            got = a.look(p, m.weight, m.blob, x, DEVICE).float().reshape(-1).cpu()
        except Exception as x:  # noqa: BLE001
            return say(f"the lens fails: {type(x).__name__} {x}")
        if apart(got, want, want) > SAME:
            say(f"the lens is {apart(got, want, want):.1e} from the logits")
        for l in a.layers[:-1]:                                # an earlier state goes in just as well, any number of words
            x = seen[l["lens"]]
            y = a.look(p, m.weight, m.blob, x, DEVICE)
            words = x.numel() // (a.width * (l["streams"] if l["lens"] == l["residual_out"] else 1))
            if y.shape != (words, want.numel() // n) or not torch.isfinite(y).all():
                say(f"layer {l['l']}: the lens gives {tuple(y.shape)}")


    # ---- in words
    def test_words(self):
        """What a model is, said for people: the same from the graph and from the file's metadata alone."""
        bad, said, n = [], {}, 0
        for name, x in recordings():
            if name.endswith((LAST, LONG)):
                continue
            n += 1
            graph, meta = json.loads(x["json"])[0], json.loads(x["meta"])
            weights = {t["name"] for t in graph["tensors"] if t.get("use") == "weight"}
            a = said[name] = anatomy.Anatomy(graph, meta).describe()
            for d in (a, anatomy.describe(meta, weights), anatomy.describe(meta)):
                text = d["plain"]
                if not re.fullmatch(r"([A-Z0-9][^.!?]*\. ?)+", text) or "  " in text or text.endswith(" ") or \
                        re.search(r"None|\bnan\b|\{|\b1 (words|layers)|\b(\w+) \2\b", text):
                    bad.append(f"{name}: {text}")
                if d["kind"] not in ("dense", "moe", "hybrid") or not d["name"]:
                    bad.append(f"{name}: {d}")
            b = anatomy.describe(meta, weights)
            if a["kind"] != b["kind"] and name not in ("refact-moe",):      # (its test file says experts and has none)
                bad.append(f"{name}: {a['kind']} by the graph, {b['kind']} by the file")
        for name, want in WORDS.items():
            if name in said and said[name]["plain"] != want:
                bad.append(f"{name}: {said[name]['plain']}")
        self.finish(bad, f"{n} models described")


    def test_windows(self):
        """How far back a layer looks is what the masks of a text longer than that show, also when the file doesn't say which
        layers have a window."""
        bad, n = [], 0
        for name, x in recordings():
            if not name.endswith(LONG):
                continue
            graph, meta = json.loads(x["json"])[0], json.loads(x["meta"])
            known = anatomy.Anatomy(graph, meta)
            told = anatomy.Anatomy(graph, {k: v for k, v in meta.items() if "sliding_window_pattern" not in k})
            told.see(x["bin"])
            for a, b in zip(known.layers, told.layers):
                if a["mask"] is None:
                    continue
                n += 1
                t = graph["tensors"][a["mask"]]
                mask = np.frombuffer(x["bin"], np.float32, int(np.prod(t["ne"])), t["at"]).reshape(-1, t["ne"][0])
                sees = int((mask[-1] > -1e9).sum())
                if a["window"] is None and _said(meta):        # (a file that doesn't say which: moshi)
                    a = b
                if sees != min(40, a["window"] or 40) or (a["window"], a["type"]) != (b["window"], b["type"]):
                    bad.append(f"{name}, layer {a['l']}: {a['window']} {a['type']} by the file, {b['window']} {b['type']} by the "
                               f"masks, which show {sees} words")
        self.finish(bad, f"{n} layers' windows")


def _said(meta):
    return not isinstance(meta.get(f"{meta['general.architecture']}.attention.sliding_window_pattern"), list)


WORDS = {
    "beam-moe":
        "A mixture of experts: the last three layers have a pool of eight small specialist networks and a "
        "router that sends each word to just two of them. The other layer has one ordinary network that every"
        " word goes through. Half of the layers can look back at any earlier word; the others look back at "
        "the last 32 words only.",
    "deepseek4-moe":
        "A mixture of experts: every layer has a pool of two small specialist networks and a router that "
        "decides how much each of them counts for each word. The first two layers look back at the last 32 "
        "words only; the others look back at the last 32 words and at a short version of everything before "
        "them. Its layers share four scratchpads instead of one.",
    "falcon-h1-dense":
        "Reads the text in two ways at once. Every layer can look back at any earlier word and keeps a "
        "running summary of the text.",
    "gemma2-dense":
        "A classic transformer. Every word goes through every part. The first layer looks back at the last 32"
        " words only; the other one can look back at any earlier word.",
    "gemma3-dense":
        "A classic transformer. Every word goes through every part. The first layer looks back at the last 32"
        " words only; the other one can look back at any earlier word.",
    "glm-dsa-moe":
        "A mixture of experts: the last layer has a pool of two small specialist networks and a router that "
        "decides how much each of them counts for each word. The other layer has one ordinary network that "
        "every word goes through. Every layer looks back at the earlier words that matter most right now.",
    "gpt-oss-moe":
        "A mixture of experts: every layer has a pool of two small specialist networks and a router that "
        "decides how much each of them counts for each word. The first layer looks back at the last 32 words "
        "only; the other one can look back at any earlier word.",
    "hrm_text-dense":
        "A classic transformer. Every word goes through every part. Every layer can look back at any earlier "
        "word. It goes through its layers more than once for every word.",
    "kimi-linear-moe":
        "A mixture of experts: the last layer has a pool of two small specialist networks and a router that "
        "decides how much each of them counts for each word. The other layer has one ordinary network that "
        "every word goes through. The first layer can look back at any earlier word; the other one keeps a "
        "running summary of the text.",
    "lfm2-dense":
        "Mixes two kinds of layers. The first layer looks back at the last 32 words only; the other one "
        "blends each word with the few just before it.",
    "llama-dense":
        "A classic transformer. Every word goes through every part. Every layer can look back at any earlier "
        "word.",
    "mamba-dense":
        "A model that takes notes instead of looking back: it never rereads the text, so long texts cost it "
        "no more than short ones. Every layer keeps a running summary of the text.",
    "metis16-moe":
        "A mixture of experts: every layer has a pool of two small specialist networks and a router that "
        "decides how much each of them counts for each word. The first layer can look back at any earlier "
        "word; the other one keeps a running summary of the text. It goes through its two layers twice for "
        "every word. Its layers share four scratchpads instead of one.",
    "moshi-dense":
        "A classic transformer. Every word goes through every part. Every layer looks back at earlier words, "
        "some perhaps only at the last 32.",
    "nemotron_h-dense":
        "Mixes three kinds of layers. The first layer can look back at any earlier word; one layer keeps a "
        "running summary of the text; the last layer thinks about each word on its own.",
    "quark-dense":
        "Reads the text in two ways at once. Every layer looks back at the last 32 words only and blends each"
        " word with the few just before it.",
    "zaya1-moe":
        "A mixture of experts: every layer has a pool of two small specialist networks and a router that "
        "sends each word to one of them. Every layer can look back at any earlier word.",
}


if __name__ == "__main__":
    if sys.argv[1:2] == ["record"]:
        record(sys.argv[2])
    else:
        unittest.main()
