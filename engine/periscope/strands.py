"""Strands: weights learned from what a person actually accepted, kept as a portable unit and reapplied to models.

A strand is built in three steps, the way a compiler's debugger is used on a program:

1. **Evidence.** Episodes from Vision's Periscope capture (`periscope.trace/1` JSONL: the conversation, the answer,
   and the point where the person accepted it or corrected it) and documents read from PDFs (each page read by a
   vision model, or its text layer). Accepted answers become targets; an answer the person corrected, paired with
   the answer they then accepted, becomes a preference pair.
2. **Analysis with hooks.** The loaded model runs the evidence with Periscope's hooks on: a gradient probe on every
   layer's output projections shows where the accepted behaviour pulls on the model (saliency), the
   recorder finds which heads and neuron clusters carry the accepted answers, and the residual stream gives the
   accepted-minus-rejected direction per layer (a steering vector).
3. **Weights.** A low-rank delta (LoRA: W += B·A · α/r) is trained on the output projections of the last two thirds of
   the layers, or of those the probe points at (`pick_targets`) — next-token loss on accepted answers, plus a DPO
   term on the pairs — with the base weights frozen, until it has learned them. Then it is asked what it was taught.

The strand keeps the evidence, the analysis and one delta per model it was fitted on. On the same checkpoint, or
another quantization of it (told apart by fingerprint, see periscope.packs.fingerprint), the delta is applied as it
is; on any other model — even one with the same shapes but other weights — it is re-fitted from the same evidence
(raw weights don't carry across checkpoints, the evidence does). A delta can run live (switch it on and off), or be
merged into the weights as a Periscope edit, so the Weights screen shows it and Export writes it into a GGUF for
Ollama.
"""
from __future__ import annotations

import base64
import functools
import gc
import hashlib
import io
import json
import math
import os
import re
import shutil
import struct
import sys
import time
import urllib.request
import uuid
import zipfile
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .big import memory
from .tokenizer import own_dialog, split_reasoning

CAPTURE_FORMAT = "periscope.trace/1"

# ====================================================================================== where captures come from


def capture_folders(extra: list[str] = ()) -> list[Path]:
    """Folders Vision (or anything else) drops Periscope captures into."""
    home = Path.home()
    dirs = [home / "Library" / "Application Support" / "Vision" / "periscope-captures",
            home / ".periscope" / "inbox"]
    if os.environ.get("PERISCOPE_CAPTURES"):
        dirs += [Path(p) for p in os.environ["PERISCOPE_CAPTURES"].split(os.pathsep) if p]
    dirs += [Path(p).expanduser() for p in extra]
    out, seen = [], set()
    for d in dirs:
        key = str(d.resolve()) if d.exists() else str(d)
        if key not in seen:
            seen.add(key)
            out.append(d)
    return out


def read_capture(path: str | Path) -> list[dict]:
    """The episodes in one capture file (one JSON object per line; lines that aren't episodes are skipped)."""
    eps = []
    for line in Path(path).read_text(encoding="utf-8", errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            e = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(e, dict) and str(e.get("format", "")).startswith("periscope.trace/") and e.get("response") is not None:
            eps.append(e)
    return eps


def list_captures(extra: list[str] = ()) -> list[dict]:
    out = []
    for d in capture_folders(extra):
        if not d.is_dir():
            continue
        for p in sorted(d.glob("*.jsonl"), key=lambda p: p.stat().st_mtime, reverse=True):
            eps = read_capture(p)
            if not eps:
                continue
            verdicts = {}
            for e in eps:
                verdicts[e.get("verdict", "unrated")] = verdicts.get(e.get("verdict", "unrated"), 0) + 1
            first = eps[0]
            out.append({"path": str(p), "folder": str(d), "title": first.get("title") or p.stem,
                        "model": first.get("model"), "route": first.get("route"), "episodes": len(eps),
                        "verdicts": verdicts, "modified": p.stat().st_mtime, "pairs": len(preference_pairs(eps))})
    return out


# ====================================================================================== evidence → examples


def flatten_message(m: dict, limit: int = 4000) -> tuple[str, str] | None:
    """A transcript message as a (role, text) chat turn: tool calls and results are written out as text."""
    role = m.get("role")
    text = m.get("content") or ""
    if isinstance(text, list):   # content parts
        text = "\n".join(p.get("text", "") for p in text if isinstance(p, dict))
    if role == "tool":
        name = m.get("name") or "tool"
        body = text if len(text) <= limit else text[: limit // 2] + "\n…\n" + text[-limit // 2:]
        return ("user", f"[result of {name}]\n{body}")
    if role == "assistant":
        calls = m.get("tool_calls") or []
        parts = [text] if text else []
        for c in calls:
            args = c.get("arguments")
            if not isinstance(args, str):
                args = json.dumps(args)
            parts.append(f"[calls {c.get('name')}({args[:600]})]")
        return ("assistant", "\n".join(parts)) if parts else None
    if role in ("user", "system"):
        return (role, text) if text else None
    return None


def episode_turns(e: dict) -> tuple[str | None, list[tuple[str, str]]]:
    """(system prompt, [(role, text)…]) for an episode's context, consecutive same-role turns merged."""
    system = None
    turns: list[tuple[str, str]] = []
    for m in e.get("messages") or []:
        ft = flatten_message(m)
        if not ft:
            continue
        role, text = ft
        if role == "system":
            system = (system + "\n\n" + text) if system else text
            continue
        if turns and turns[-1][0] == role:
            turns[-1] = (role, turns[-1][1] + "\n\n" + text)
        else:
            turns.append((role, text))
    if turns and turns[0][0] != "user":
        turns.insert(0, ("user", "(continuing)"))
    if not turns or turns[-1][0] != "user":
        turns.append(("user", "(continue)"))
    return system, turns


def preference_pairs(eps: list[dict]) -> list[tuple[dict, dict]]:
    """(rejected, chosen) episode pairs: a turn the person corrected, and the turn they then accepted for it."""
    by_turn = {e.get("turn"): e for e in eps}
    pairs = []
    for e in eps:
        if e.get("verdict") != "accepted":
            continue
        prev = e.get("correction_of")
        seen = set()
        while prev is not None and prev in by_turn and prev not in seen:
            seen.add(prev)
            r = by_turn[prev]
            if r.get("verdict") in ("corrected", "rejected"):
                pairs.append((r, e))
            prev = r.get("correction_of")
    return pairs


def examples_from_episodes(eps: list[dict], include_unrated: bool = False) -> list[dict]:
    """Training examples: accepted answers (weighted by how clearly they were accepted) and preference pairs."""
    out = []
    weight = {"explicit": 1.5, "followup": 1.0, "goal_complete": 1.2, "moved_on": 0.5}
    pairs = preference_pairs(eps)
    rejected_for = {id(c): r for r, c in pairs}
    for e in eps:
        v = e.get("verdict", "unrated")
        if v == "accepted" or (include_unrated and v == "unrated"):
            system, turns = episode_turns(e)
            rej = rejected_for.get(id(e))
            ex = {"kind": "chat", "system": system, "turns": turns, "target": e["response"],
                  "weight": weight.get(e.get("signal"), 1.0) if v == "accepted" else 0.3,
                  "source": f"{e.get('chat', '')}#{e.get('turn', '')}", "feedback": e.get("feedback")}
            if rej is not None:
                # The pair is asked as the corrected turn was: same question, the accepted answer preferred.
                rs, rt = episode_turns(rej)
                ex["pair"] = {"system": rs, "turns": rt, "rejected": rej["response"]}
            out.append(ex)
    return out


def examples_from_source(items: list[dict]) -> list[dict]:
    """Training examples from a saved set (datasets.py says what its rows are): one for every answer of a conversation, with all that was
    said before it. A page read from a PDF is learned in pieces short enough to be read whole."""
    from . import datasets
    out = []
    for it in items:
        if it.get("kind") == "chat":
            turns, skip = [(str(r), str(t)) for r, t in it.get("turns") or ()], it.get("skip") or ()
            for i, (role, text) in enumerate(turns):
                if role != "assistant" or not i or i in skip:
                    continue
                ex = {"kind": "chat", "system": it.get("system"), "turns": turns[:i], "target": text, "weight": float(it.get("weight") or 1.0),
                      "source": it.get("source", ""), "origin": "chat"}
                if it.get("rejected") and i == len(turns) - 1:
                    ex["pair"] = {"system": ex["system"], "turns": ex["turns"], "rejected": it["rejected"]}
                out.append(ex)
            continue
        if it.get("kind") == "qa" and it.get("q") and it.get("a"):
            out.append({"kind": "chat", "system": None, "turns": [("user", it["q"])], "target": it["a"],
                        "weight": 1.0, "source": it.get("source", ""), "origin": "qa"})
        elif it.get("kind") == "doc" and it.get("text"):
            for n, text in enumerate(datasets.cut(it["text"]) if it.get("read") else [it["text"]], 1):
                out.append({"kind": "doc", "text": text, "weight": 0.7, "source": it.get("source", "") + (f" ({n})" if n > 1 else ""), "origin": "doc"})
    return out


# ====================================================================================== chat rendering


END_OF_TURN = {"qwen": "<|im_end|>", "gemma": "<end_of_turn>", "granite": "<|end_of_text|>", "llama3": "<|eot_id|>",
               "mistral": "</s>"}


def family(arch: str, tok) -> str:
    if arch.startswith("qwen"):
        return "qwen"
    if arch.startswith("gemma"):
        return "gemma"
    if arch.startswith("granite"):
        return "granite"
    if arch.startswith("glm"):
        return "glm"
    if arch == "llama" and "<|start_header_id|>" in tok.vocab:
        return "llama3"
    return "mistral"


def _own_chat(tok):
    """The chat of a model that is read as its file says (graph/llama.py's `Chat`: the file's own template), or None for
    the families whose format is written out here."""
    chat = getattr(tok, "chat", None)
    return chat if hasattr(chat, "dialog") else None


def end_of_turn(arch: str, tok) -> str:
    """The text that ends an answer. GLM's turns have no end of their own: there it is the opening of the next one."""
    chat = _own_chat(tok)
    if chat is not None:
        return chat.end_of_turn
    fam = family(arch, tok)
    return "<|user|>" if fam == "glm" else END_OF_TURN.get(fam, "")


def _before_answer(tok) -> str:
    """What a model's template puts between the place where a prompt ends and the first word of the answer: a space after
    "Assistant:", or the mark of the channel that answers go to. The model writes that itself, so it is taught with the
    answer. (Vocabularies that put a space in front of every text already have theirs.)"""
    chat = _own_chat(tok)
    if chat is None:
        return ""
    lead = getattr(tok, "_before_answer", None)
    if lead is None:
        said, lead = "qzxAnswerqzx", ""
        try:
            opened = chat.dialog(None, [("user", "Hi")])
            whole = chat.dialog(None, [("user", "Hi"), ("assistant", said)], answer=False)
            if whole.startswith(opened) and said in whole:
                lead = whole[len(opened):].partition(said)[0]
        except ValueError:                      # (a template that can't write an answer)
            pass
        if len(lead) > 100 or lead.isspace() and tok.decode(tok.encode("a")).startswith(" "):
            lead = ""
        tok._before_answer = lead
    return lead


def render_dialog(tok, arch: str, system: str | None, turns: list[tuple[str, str]]) -> str:
    """The model's own chat format for a multi-turn dialog, ending where the assistant's next reply starts (with
    thinking off)."""
    chat = _own_chat(tok)
    if chat is not None:
        return chat.dialog(system, turns)
    own = own_dialog(arch, tok)
    if own:
        return own(system, turns)
    fam = family(arch, tok)
    if fam == "qwen":
        s = f"<|im_start|>system\n{system}<|im_end|>\n" if system else ""
        for role, text in turns:
            s += f"<|im_start|>{role}\n{text}<|im_end|>\n"
        s += "<|im_start|>assistant\n"
        if arch in ("qwen35", "qwen4exp"):
            s += "<think>\n\n</think>\n\n"
        return s
    if fam == "gemma":
        s = "<bos>"
        for i, (role, text) in enumerate(turns):
            if i == 0 and system and role == "user":
                text = f"{system}\n\n{text}"
            s += f"<start_of_turn>{'model' if role == 'assistant' else 'user'}\n{text}<end_of_turn>\n"
        return s + "<start_of_turn>model\n"
    if fam == "granite":
        s = f"<|start_of_role|>system<|end_of_role|>{system or 'You are a helpful AI assistant.'}<|end_of_text|>\n"
        for role, text in turns:
            s += f"<|start_of_role|>{role}<|end_of_role|>{text}<|end_of_text|>\n"
        return s + "<|start_of_role|>assistant<|end_of_role|>"
    if fam == "llama3":
        s = "<|begin_of_text|>"
        if system:
            s += f"<|start_header_id|>system<|end_header_id|>\n\n{system}<|eot_id|>"
        for role, text in turns:
            s += f"<|start_header_id|>{role}<|end_header_id|>\n\n{text}<|eot_id|>"
        return s + "<|start_header_id|>assistant<|end_header_id|>\n\n"
    s = tok.bos_text
    for i, (role, text) in enumerate(turns):
        if role == "user":
            u = f"{system}\n\n{text}" if (system and i == 0) else text
            s += f"[INST] {u} [/INST]"
        else:
            s += f" {text}</s>"
    return s


def encode_example(tok, arch: str, ex: dict, max_len: int, pair: bool = False) -> tuple[list[int], int] | None:
    """(token ids, index of the first target token). The context is cut from the front to fit `max_len`."""
    if ex["kind"] == "doc":
        ids = tok.doc(ex["text"])[:max_len]
        return (ids, 1) if len(ids) > 2 else None
    if pair:
        p = ex["pair"]
        prompt = render_dialog(tok, arch, p["system"], p["turns"])
        target = p["rejected"]
    else:
        prompt = render_dialog(tok, arch, ex.get("system"), ex["turns"])
        target = ex["target"]
    if _own_chat(tok) or own_dialog(arch, tok):       # as these models' templates write an answer
        if target.lstrip().startswith("<think>"):
            target = split_reasoning(target)[1]     # the prompt already ends with the (empty) thinking block
        target = target.strip()
    p_ids = tok.encode(prompt)
    t_ids = tok.encode(_before_answer(tok) + target + end_of_turn(arch, tok))
    if not t_ids:
        return None
    t_ids = t_ids[: max(8, max_len // 2)]
    keep = max(4, max_len - len(t_ids))
    if len(p_ids) > keep:
        p_ids = p_ids[:2] + p_ids[-(keep - 2):]   # keep the start-of-sequence and the end of the context
    return p_ids + t_ids, len(p_ids)


def encode_chosen_for_pair(tok, arch, ex, max_len):
    """The accepted answer asked the way the corrected turn was asked (the DPO pair shares one prompt)."""
    p = ex["pair"]
    alt = {"kind": "chat", "system": p["system"], "turns": p["turns"], "target": ex["target"]}
    return encode_example(tok, arch, alt, max_len)


# ====================================================================================== the low-rank delta


class LoRAWeight:
    """A projection with a trainable low-rank delta on top of Periscope's frozen int8 weight: y = Wx + s·B(Ax).

    It stands in for the weight in `model.W`, so every analysis, trace and test in the app runs with it.
    Everything else (q, s, full, set, numpy, shape) passes through to the frozen weight."""

    def __init__(self, base, r: int, alpha: float, device, A: torch.Tensor | None = None, B: torch.Tensor | None = None):
        self.base = base
        out_f, in_f = base.shape
        self.r, self.alpha = r, alpha
        self.scale = alpha / r
        g = torch.Generator().manual_seed(1234 + out_f * 7 + in_f)
        self.A = (A if A is not None else torch.randn(r, in_f, generator=g) / math.sqrt(in_f)).float().to(device)
        self.B = (B if B is not None else torch.zeros(out_f, r)).float().to(device)
        self.A.requires_grad_(False)
        self.B.requires_grad_(False)
        self.on = True
        self.k = 1.0   # strength multiplier at apply time

    def trainable(self, flag: bool = True):
        self.A.requires_grad_(flag)
        self.B.requires_grad_(flag)
        return [self.A, self.B]

    def mm(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base.mm(x)
        if not self.on:
            return y
        sh = x.shape
        x2 = x.reshape(-1, sh[-1]).float()
        d = (x2 @ self.A.T) @ self.B.T
        return y + (d * (self.scale * self.k)).view(*sh[:-1], -1)

    def delta(self) -> np.ndarray:
        return ((self.B @ self.A) * self.scale).detach().cpu().numpy().astype(np.float32)

    def __getattr__(self, name):
        return getattr(self.__dict__["base"], name)


# What a mixer writes into the stream (and a plain FFN): where a strand lives unless asked otherwise. These two lists are for
# the families written out in Periscope; for every other model they come from what it is made of (`_parts_of`).
OUTPUTS = ("attn_output", "ssm_out", "ffn_down")
# What a mixer reads the stream with. An option ("mixer"): several times the matrices, so slower steps and a bigger
# adapter, for when the outputs alone don't learn enough. The names are those of every layout of the GGUFs.
INPUTS = ("attn_q", "attn_k", "attn_v", "attn_qkv", "attn_gate", "attn_qkv_gate", "attn_q_a", "attn_q_b", "attn_kv_a_mqa")
# Never: routed experts and their router (each expert sees a few tokens of a batch, too little to learn from, and a
# router that moves sends tokens to experts that never saw them), the n-gram tables, the index of the sparse attention
# (it picks, so no gradient reaches it) and the residual streams' own mixing.
OFF_LIMITS = re.compile(r"exps|gate_inp|_router_|attn_v_gate|indexer|ple_|engram|hc_|mudd_|per_layer|norm")


def _kind(name: str) -> str:
    """blk.3.attn_q.weight -> attn_q"""
    return name.split(".", 2)[2].removesuffix(".weight")


def _by_layer(names) -> list[str]:
    return sorted(names, key=lambda n: (int(n.split(".")[1]), n))


def attachable(model) -> list[str]:
    """Every projection a low-rank delta can be put on, here and in llama.cpp's LoRA loader: single matrices of a layer.
    (Which matrices an adapter reaches in a model that isn't written out here, llama.cpp itself says.)"""
    if hasattr(model, "lora_targets"):
        return _by_layer(n for n in model.lora_targets() if n.startswith("blk.") and n.endswith(".weight")
                         and not OFF_LIMITS.search(n) and n in model.W and len(model.store.shape(n)) == 2)
    return [n for n, W in model.W.items() if n.startswith("blk.") and n.endswith(".weight") and not OFF_LIMITS.search(n)
            and hasattr(W, "mm") and not isinstance(W, torch.Tensor) and len(getattr(W, "shape", None) or ()) == 2]


def _parts_of(model, names, mixer: bool) -> list[str]:
    """`candidate_targets` for a model that isn't written out in Periscope: what its own graph says its layers write with (and
    with `mixer` the other matrices of whatever reads the text there: attention, state space, convolution…)."""
    from .graph.anatomy import MIXER, base
    layers = model.parts if hasattr(model, "parts") else model.plan().parts.layers                  # (GraphModel, graph.model.Model)
    out, dense = {}, not any(a["experts"] for a in layers)
    for a in layers:                                                # (a layer that runs twice is there twice)
        last = [x["weight"] for x in a["mixers"]]
        if a["neurons"] and dense:
            last.append(a["neurons"]["weight"])
        # DeepSeek 4's output is two matrices, one for each head and then one for all
        last = [n.replace("attn_output_a.", "attn_output_b.") for n in last if n]
        more = [n for n in names if n.startswith(f"blk.{a['block']}.") and MIXER.match(base(n))] if mixer else []
        out.update((n, None) for n in (*last, *more) if n in names)
    return _by_layer(out)


def candidate_targets(model, what: str | list[str] = "output") -> list[str]:
    """The projections a strand may live in. `what`: "output", each layer's mixer output (and FFN down projection, where
    it isn't made of experts); "mixer", the mixer's other matrices too; "all", every single matrix of the layers; or a list of
    names or name parts (["attn_output", "ffn_down_shexp"]), each of which must be one a delta can be put on."""
    names = {n: None for n in attachable(model)}
    if what == "all":
        return _by_layer(names)
    if isinstance(what, str) and what not in ("output", "mixer"):
        what = [w.strip() for w in what.split(",") if w.strip()]
    if not isinstance(what, str):
        out = [n for n in names if n in what or _kind(n) in what]
        for w in what:
            if not any(n == w or _kind(n) == w for n in out):
                raise RuntimeError(f"A strand can't live in {w}: this model has no single matrix of that name to train."
                                   + (f" It has: {', '.join(sorted({_kind(n) for n in names}))}." if names else ""))
        return _by_layer(out)
    if hasattr(model, "lora_targets"):
        return _parts_of(model, names, what == "mixer")
    # The few layers of a big model whose FFN is one plain matrix are at its bottom: training them would make every step
    # go back through the whole model.
    parts = [p for p in OUTPUTS if p != "ffn_down" or not (getattr(model, "big", False) and getattr(model, "n_exp", 0))]
    parts += INPUTS if what == "mixer" else ()
    return [n for l in range(model.L) for p in parts if (n := f"blk.{l}.{p}.weight") in names]


def attach(model, names: list[str], r: int, alpha: float, deltas: dict | None = None) -> dict[str, LoRAWeight]:
    """Put LoRA weights on `names` (replacing any already there). `deltas`: {name: (A, B)} to start from."""
    out = {}
    for n in names:
        base = model.W[n]
        if isinstance(base, LoRAWeight):
            base = base.base
        # (copies: what is learned from here on isn't written into the caller's arrays)
        A, B = (None if x is None else torch.from_numpy(np.array(x, np.float32)) for x in (deltas or {}).get(n, (None, None)))
        lw = LoRAWeight(base, r, alpha, model.device, A, B)
        model.W[n] = lw
        out[n] = lw
    return out


def detach(model, names=None):
    """Take LoRA weights off (all of them, or `names`), putting the frozen weights back."""
    for n, W in live(model).items():
        if names is None or n in names:
            model.W[n] = W.base


def live(model) -> dict[str, LoRAWeight]:
    # (`over`: what stands in for weights of the file; going through all the others would read them)
    return {n: W for n, W in getattr(model.W, "over", model.W).items() if isinstance(W, LoRAWeight)}


def _check(job):
    """Raise if the user stopped the job (engine.Job.check)."""
    f = getattr(job, "check", None)
    if f is not None:
        f()


def _through(model, texts: list[list[int]], see, recs=None, job=None) -> None:
    """Send texts through a big model side by side, without gradients: `see(i, l, x)` gets text i's streams after layer l.
    A stop takes effect within a layer."""
    def hook(i):
        def f(l, x):
            _check(job)
            see(i, l, x)
        return {"streams": f}
    model.forward_many(texts, None, recs, None, "none", [hook(i) for i in range(len(texts))])


def target_logprobs(model, seqs: list[tuple[list[int], int]], grad: bool, job=None) -> list[tuple[torch.Tensor, int]]:
    """For each (ids, start): the sum of the log-probabilities of ids[start:], and how many tokens that is.

    A big model takes them all in one pass there and one back: its weights come from the drive and are expanded as they are
    used, and that serves every text. A stop takes effect within a layer, on the way back too."""
    if not getattr(model, "big", False):
        fwd = getattr(type(model).forward, "__wrapped__", type(model).forward)
        out = []
        for ids, start in seqs:
            with torch.enable_grad() if grad else torch.no_grad():
                logits, _ = fwd(model, ids, model.new_state(), None, None, logits_for="all")
                lp = logits[start - 1:-1].float().log_softmax(-1)
                tgt = torch.tensor(ids[start:], device=lp.device)
                out.append((lp.gather(1, tgt[:, None])[:, 0].sum(), len(ids) - start))
        return out

    def look(l, x):
        _check(job)
        if x.requires_grad:
            x.register_hook(lambda g: _check(job))
    hooks = [{"streams": look}] + [None] * (len(seqs) - 1) if seqs and hasattr(job, "check") else None
    with torch.enable_grad() if grad else torch.no_grad():
        # (the method as it is: wrapped in no_grad it is for inference)
        lps = type(model).logprobs_many.__wrapped__(model, [ids for ids, _ in seqs], [s for _, s in seqs], hooks=hooks)
        return [(lp.sum(), len(lp)) for lp in lps]


def target_logprob(model, ids: list[int], start: int, grad: bool) -> tuple[torch.Tensor, int]:
    """Sum of log-probabilities of tokens ids[start:], and how many there are."""
    return target_logprobs(model, [(ids, start)], grad)[0]


# ====================================================================================== memory


def out_of_memory(e: BaseException) -> bool:
    """Did this fail because the memory was full? Every device says it in its own words, the Mac's GPU in two ways:
    "MPS backend out of memory" when PyTorch can't get any more, and "Insufficient Memory (…OutOfMemory)" when Metal gives up on
    work it had taken already. (Metal gives up in other words too when the memory is so full that the GPU waits for the drive:
    "GPU Hang", "Timeout", "Innocent Victim". Less at a time and less kept there is what helps then as well.)"""
    if isinstance(e, (MemoryError, getattr(torch, "OutOfMemoryError", torch.cuda.OutOfMemoryError))):
        return True
    said = str(e).lower().replace(" ", "")
    return isinstance(e, RuntimeError) and any(w in said for w in ("outofmemory", "insufficientmemory", "notenoughmemory", "commandbuffercallbackerror",
                                                                   "allocatememory"))


def _settle(model) -> None:
    """Wait until the Mac's GPU has done all it was given. It says late that it ran out of memory: in whatever line waits for it
    next. Asked at the end of a pass, the pass that did it is still at hand and can be done again."""
    if model.device.type == "mps":
        torch.mps.synchronize()


def _let_go() -> None:
    """PyTorch keeps what a `backward` that broke off hadn't done yet, and with it the whole pass, until this thread's next one."""
    with torch.enable_grad():
        torch.zeros(1, requires_grad=True).sum().backward()


def _empty(model) -> None:
    """After a pass that ran out of memory: forget all of it. On the GPU of a Mac what was under way when it broke off holds
    anything at all, weights that were just being brought there included, so nothing the store keeps is used again."""
    _let_go()
    gc.collect()
    gpu, store = model.device.type, getattr(model, "store", None)
    for _ in range(8 if gpu == "mps" else 0):                          # what else was under way fails too, each on its own
        try:
            torch.mps.synchronize()
            break
        except RuntimeError as e:
            if not out_of_memory(e):
                raise
    if store is not None and gpu != "cpu":
        store.clear()
    if gpu == "mps":
        torch.mps.empty_cache()
    elif gpu == "cuda":
        torch.cuda.empty_cache()


class Room:
    """The memory a training has. How much a pass may take at once is estimated first (`tokens_at_once`); a pass that runs out of
    memory all the same is done again, with fewer texts at once and then with less of the model kept in memory too: the
    same numbers, only slower. What was found out stays with the open model (`ran_out`), for the next plan and training.

        with Room(model) as room:
            for got in room.passes(texts, _tokens, work): …"""

    def __init__(self, model, log=print):
        self.model, self.log, self.store = model, log, getattr(model, "store", None)
        self.big = getattr(model, "big", False)
        self.short, self.least, self.tried = 0, 0, False   # how often it wasn't enough; the fewest texts at once since then

    def __enter__(self):
        self.budget = self.store.budget if self.store is not None else 0.0
        kept = (getattr(self.model, "ran_out", None) or {}).get("budget", math.inf)
        if kept < self.budget:
            self.store.budget = kept
        return self

    def __exit__(self, *exc):
        if self.store is not None and self.store.budget != self.budget:
            self.store.budget = self.budget                                          # (what comes after takes less)

    def passes(self, items: list, size, work, params: list = (), longest: int | None = None, targets=None):
        """`work(part)` for all the items, as many at once as there is room for: what it gave, part by part. With `params` it
        goes back too and adds to their gradients. A part that fails leaves nothing behind."""
        todo, grad = list(items), bool(params)
        while todo:
            part = _parts(todo, size, tokens_at_once(self.model, grad, longest, targets) if self.big else 0)[0]
            before = [None if p.grad is None else p.grad.clone() for p in params]
            try:
                _settle(self.model)
                got = work(part)
                _settle(self.model)
            except Exception as e:
                for p, g in zip(params, before):
                    p.grad = g
                _let_go()
                if not out_of_memory(e):
                    raise
                said = str(e)
            else:
                if self.short:
                    self.least = min(self.least or len(part), len(part))
                yield got
                del todo[:len(part)]
                continue
            self._less(len(part), sum(map(size, part)), grad, said)       # (here, where the failed pass's own frames are gone)

    def _less(self, n: int, tokens: int, grad: bool, said: str) -> None:
        """Make room after a pass of `n` texts ran out of memory, or say that there is none to be made."""
        self.short += 1
        _empty(self.model)
        known = self.model.__dict__.setdefault("ran_out", {})
        gave = []
        if n > 1:
            known[grad] = min(known.get(grad, math.inf), tokens / 2)
            gave.append("half as much at once")
        if self.store is not None and (n == 1 or self.short > 1) and self.store.budget > memory.FLOOR:
            self.store.budget = known["budget"] = max(memory.FLOOR, self.store.budget / 2)
            gave.append(f"only {self.store.budget / 1e9:.1f} GB of the model kept in memory")
        if not gave and not self.tried:                                  # another program may have had the memory just then
            self.tried = True
            gave.append("the same once more")
        if not gave:
            raise RuntimeError(f"There isn't enough memory to train this model on this computer, not even with one text of {tokens} "
                               "tokens at a time. Close other programs, use shorter examples, or take a smaller model or a smaller "
                               f"file of this one. (What the computer said: {said[:200]})")
        print(f"[training] {said[:300]}", file=sys.stderr, flush=True)
        self.log("not enough memory for that: trying again with " + " and ".join(gave))


def _in_room(f):
    """A function of the training that is given a `Room` of its own unless it is called with one."""
    @functools.wraps(f)
    def g(model, *a, room: Room | None = None, **k):
        if room is not None:
            return f(model, *a, room=room, **k)
        with Room(model, k.get("log") or (lambda s: None)) as room:
            return f(model, *a, room=room, **k)
    return g


# ====================================================================================== analysis (hooks)


@_in_room
def saliency(model, tok, arch, examples: list[dict], max_len: int = 384, n: int = 6, log=print,
             what: str | list[str] = "output", job=None, *, room: Room) -> dict[str, float]:
    """Gradient probe: with a zero delta on every candidate projection, how strongly the loss on the accepted answers
    pulls on each one (‖∂L/∂B‖, normalised by the projection's size). The strand goes where the pull is.

    A big model takes the examples in one pass, so there it is the pull of all of them together, which is the pull a
    delta that has to serve them all will feel. The others add up the pulls of one example at a time."""
    names, max_len, big = candidate_targets(model, what), fitting(model, max_len), getattr(model, "big", False)
    probes = attach(model, names, r=4, alpha=4.0)
    params = [lw.B.requires_grad_(True) for lw in probes.values()]
    score = {n_: 0.0 for n_ in names}
    seqs = [enc for ex in examples[:n] if (enc := encode_example(tok, arch, ex, max_len))]

    def back(part):
        if not big:
            for p in params:
                p.grad = None
        sum(-lp / max(cnt, 1) for lp, cnt in target_logprobs(model, part, True, job)).backward()
        if not big:
            add()

    def add():
        for name, lw in probes.items():
            if lw.B.grad is not None:
                score[name] += float(lw.B.grad.norm()) / math.sqrt(lw.B.shape[0])
    try:
        if big:
            log(f"analysing {len(seqs)} examples in one pass")
        for i, _ in enumerate(room.passes(seqs, _tokens, back, params, longest=max(map(_tokens, seqs), default=1)), 1):
            if not big:
                log(f"analysing {i}/{len(seqs)}")
        if big:
            add()
    finally:
        detach(model, names)
    top = max(score.values()) or 1.0
    return {k: round(v / top, 4) for k, v in score.items()} if seqs else score


def pick_targets(sal: dict[str, float], model, layers: str | int = "auto") -> list[str]:
    """The projections to train, whole layers of them: "auto", the last two thirds of the layers; "probe", the two thirds that the probe
    ranks highest; a number, so many of the highest; "all".

    The probe likes the first layers best, since everything after them hangs on them. That is why it isn't asked by default. Twelve
    facts on Qwen3 0.6B and SmolLM2 135M, right of 16 new questions / kept of 22 and 21 old ones / drift of an everyday chat:
        the last two thirds     14, 18, 0.15      13, 18, 0.97
        the probe's layers      13, 18, 0.35      12, 16, 1.35
        single matrices by it   12, 18, 0.39      12, 16, 1.50
        all layers              13, 16, 0.27      12, 15, 1.01
    And the way back ends at the first layer that learns, so a step took 16 s instead of 21 (Qwen3)."""
    if layers == "all":
        return _by_layer(sal)
    by: dict[int, list[str]] = {}
    for n in _by_layer(sal):
        by.setdefault(int(n.split(".")[1]), []).append(n)
    k = min(len(by), max(1, int(layers) if str(layers).isdigit() else round(len(by) * 2 / 3)))
    best = sorted(by)[-k:] if layers == "auto" else sorted(sorted(by, key=lambda l: -sum(sal[n] for n in by[l]))[:k])
    return [n for l in best for n in by[l]]


def likely_targets(model, what, layers) -> list[str]:
    """The projections that will be trained, before the probe has spoken: all of them, where it is asked."""
    return pick_targets(dict.fromkeys(candidate_targets(model, what), 1.0), model, "auto" if layers in ("auto", None) else "all")


def way_back(model, names: list[str]) -> int:
    """How many layers a pass goes back through: down to the first one that learns. (Some models run some of their layers again.)"""
    first = {int(n.split(".")[1]) for n in names}
    return model.L - next((l for l in range(model.L) if (model.block(l) if hasattr(model, "block") else l) in first), model.L)


@torch.no_grad()
@_in_room
def contrast(model, tok, arch, examples: list[dict], max_len: int = 384, n: int = 8, job=None, *, room: Room) -> dict:
    """Recorder pass over the accepted answers (and, for pairs, the rejected ones): the components most active on
    accepted answer tokens compared with the context, and the accepted-minus-rejected residual direction per layer."""
    from .qwen35 import Recorder
    L, max_len = model.L, fitting(model, max_len)
    if getattr(model, "big", False):
        return _contrast_together(model, tok, arch, examples[:n], max_len, job, room)
    comp_score = None
    resid_c, resid_r, n_pairs, n_used = None, None, 0, 0
    for ex in examples[:n]:
        enc = encode_example(tok, arch, ex, max_len)
        if not enc:
            continue
        ids, start = enc
        rec = Recorder(L, keep_resid=True)
        model.forward(ids, model.new_state(), rec, None, logits_for="none")
        R = rec.cat()
        s = _lift(R, start)                                      # [L, H+G]
        comp_score = s if comp_score is None else comp_score + s
        n_used += 1
        if ex.get("pair"):
            cenc = encode_chosen_for_pair(tok, arch, ex, max_len)
            renc = encode_example(tok, arch, ex, max_len, pair=True)
            if cenc and renc:
                vecs = []
                for ids2, st2 in (cenc, renc):
                    rec2 = Recorder(L, keep_resid=True)
                    model.forward(ids2, model.new_state(), rec2, None, logits_for="none")
                    vecs.append(rec2.cat()["resid"].float()[1:, st2:].mean(1))   # [L, D] after each layer
                resid_c = vecs[0] if resid_c is None else resid_c + vecs[0]
                resid_r = vecs[1] if resid_r is None else resid_r + vecs[1]
                n_pairs += 1
    return _contrast_result(model, comp_score, n_used, resid_c, resid_r, n_pairs)


def _lift(R: dict, start: int) -> torch.Tensor:
    """[L, components]: how much more active each one is on the answer than on what came before it."""
    mix, ffn = R["mix"].float(), R["ffn"].float()
    return torch.cat([a[:, start:].mean(1) / (a[:, :start].mean(1) + 1e-6) for a in (mix, ffn)], 1)


def _contrast_together(model, tok, arch, examples, max_len, job, room) -> dict:
    """`contrast` for a big model: all the texts in one pass, and of the residual stream only the mean over each answer
    kept, layer by layer."""
    from .qwen35 import Recorder
    seqs, rec_at, pairs = [], [], []                  # texts, those whose components are recorded, (accepted, rejected)

    def add(enc):
        if enc not in seqs:
            seqs.append(enc)
        return seqs.index(enc)
    for ex in examples:
        enc = encode_example(tok, arch, ex, max_len)
        if enc:
            rec_at.append(add(enc))
        c, r = (encode_chosen_for_pair(tok, arch, ex, max_len), encode_example(tok, arch, ex, max_len, pair=True)) \
            if enc and ex.get("pair") else (None, None)
        if c and r:
            pairs.append((add(c), add(r)))
    means = {i: [None] * model.L for p in pairs for i in p}

    def record(part):
        recs, lift = [Recorder(model.L) if i in rec_at else None for i, _ in part], []

        def see(j, l, x):
            i, (_, start) = part[j]
            if l >= 0 and i in means:
                means[i][l] = model.mean(x)[start:].float().mean(0).cpu()
        _through(model, [ids for _, (ids, _) in part], see, recs, job)
        for (i, (_, start)), rec in zip(part, recs):
            if rec is not None:
                lift.append(_lift(rec.cat(), start) * rec_at.count(i))
        return lift
    lifts = [v for got in room.passes(list(enumerate(seqs)), lambda q: _tokens(q[1]), record) for v in got]
    lift = sum(lifts[1:], lifts[0]) if lifts else None
    rc, rr = (sum(torch.stack(means[p[k]]) for p in pairs) for k in (0, 1)) if pairs else (None, None)
    return _contrast_result(model, lift, len(rec_at), rc, rr, len(pairs))


def _contrast_result(model, comp_score, n_used, resid_c, resid_r, n_pairs) -> dict:
    L = model.L
    out = {"components": [], "steer": None, "pairs": n_pairs}
    if comp_score is not None:
        comp_score = comp_score / n_used
        H = model.n_mix
        flat = [(float(comp_score[l, j]), l, j) for l in range(L) for j in range(comp_score.shape[1])]
        flat.sort(reverse=True)
        for v, l, j in flat[:16]:
            cid = f"L{l}.H{j}" if j < H else f"L{l}.G{j - H}"
            out["components"].append({"id": cid, "lift": round(v, 3)})
    if n_pairs:
        d = (resid_c - resid_r) / n_pairs                              # [L, D]
        out["steer"] = d.cpu().numpy().astype(np.float32)
        out["steer_norm"] = [round(float(x), 4) for x in d.norm(dim=-1)]
    return out


# ====================================================================================== training: how much, how many

LOOK = 8                    # examples whose loss is taken before and after (of the training set, and held out)
BATCH = 8                   # examples per step, memory permitting
ROUNDS = 15                 # how often a small set may be gone through until it is learned
TOLD_APART = 0.35           # a pair's own loss (it starts at 0.69) below which the two answers count as told apart


# Where the numbers of `defaults` come from: real models (4 and 8 bits, one core of a processor) that were taught twelve facts about an
# invented robot, a step having 8 of them, and were then asked 16 questions about it in other words, and the 21 to 27 old ones they had
# got right before. New ones right / old ones still right / steps until the loss of a round was below `enough`:
#
#                                               SmolLM2 135M     Gemma 3 270M     Qwen3 0.6B       Llama 3.2 1B
#   the outputs of the last layers, lr 5e-4     13  18/21  32    12  22/27  14    14  18/22  14    16  21/25  10
#     until 0.05 instead of 0.1                 12  17     35    11  22     15    15  21     15
#     lr 1e-3, until 0.05                       13  18     23    13  18     15    14  21     12
#   every matrix (most trainers), lr 2e-4       12  18     30    13  21     15    15  16     11    a step takes half as long again
#   rank 8; 32                                                   12, 11  22, 24  17, 11
#
# (One run each, so one or two more or less say nothing.) At 1e-3 the loss of Gemma jumps about, and it said more of what it was taught
# where it didn't belong; at 2e-3 SmolLM2 did so in 8 of 12 old answers; at 3e-4 it had learned 3 of 8 after 40 steps. Without some of
# its own answers in every step (`own`) Gemma kept 3 of 12 old ones, with four of them 10. In a style they stand in the way (30 examples:
# 4 of 12 answers in it, 11 without), so there are none.
# How long: SmolLM2 took 104 steps for sixty facts about five things, 14 rounds of them, and Gemma 57; hence ROUNDS and "small".
def defaults(model, n: int, preset: str | None = None) -> dict:
    """How a strand is trained when nobody says otherwise, on `n` examples. `preset`: one of PRESETS."""
    if preset not in (None, "", *PRESETS):
        raise ValueError(f"There is no preset “{preset}”: take {', '.join(PRESETS)}.")
    return {"rank": 16, "alpha": None, "lr": 5e-4, "beta": 0.1, "steps": None, "rounds": 3, "least": 60, "small": 120, "most": 300, "batch": None,
            "warmup": None, "final_lr": 0.1, "hold_out": 0.1, "eval_every": None, "patience": 3, "targets": "output", "layers": "auto",
            "enough": 0.1, "own": None, **PRESETS.get(preset or "balanced", {})}


# "quick": to see in half the time whether something can be learned at all (the twelve facts in 16 steps on SmolLM2, where rank 8 at 5e-4
# hadn't learned them in 30, and 9 on Gemma; of what it was taught it then gave 6 and 7 of 8). "thorough": where balanced didn't learn
# enough. With every matrix it learns in fewer, longer steps (the sixty facts in 71 instead of 104, documents to a loss of 0.11 instead
# of 0.31), but knows no more of small sets and keeps a little less of the old, so it isn't the default. (Nor did rank 32 do better there.)
PRESETS = {"quick": {"lr": 1e-3, "enough": 0.3, "rounds": 1, "least": 30, "small": 60, "most": 100, "hold_out": 0.0},
           "balanced": {},
           "thorough": {"targets": "all", "layers": "all", "lr": 2e-4, "enough": 0.05, "rounds": 6, "least": 120, "small": 240, "most": 1000}}


def settings(model, sizes: list[int], cfg: dict | None = None, most: int | None = None, examples: list[dict] = ()) -> dict:
    """`defaults` with what `cfg` asks for and the rest worked out. `sizes`: the tokens of each example (`example_size`);
    most: of the longest text among them (`longest`); examples: they themselves, if they are there already."""
    n, asked = max(1, len(sizes)), {k: v for k, v in (cfg or {}).items() if v is not None}
    whole = asked.get("preset") != "quick"                 # every example at least once, however many there are
    out = {**defaults(model, n, asked.pop("preset", None)), **asked}
    if out["alpha"] is None:
        out["alpha"] = 2.0 * int(out["rank"])
    if out["batch"] is None:
        room, sizes = tokens_at_once(model, longest=most or max(sizes, default=1)), sorted(sizes, reverse=True)
        out["batch"] = next((b for b in range(min(BATCH, n), 1, -1) if sum(sizes[:b]) <= room), 1)
    out["batch"] = max(1, min(int(out["batch"]), n))
    # Asked for so many steps, or rounds, that is what it takes; else it goes on until it has learned.
    until = out.pop("until", None) or ("learned" if "enough" in asked or not {"steps", "rounds"} & set(asked) else "steps")
    if until != "learned":
        out["enough"] = None
    least, small, limit, turn = out.pop("least"), out.pop("small"), out.pop("most"), n / out["batch"]
    if out["steps"] is None:
        out["steps"] = math.ceil(out["rounds"] * turn if "rounds" in asked or until != "learned" else
                                 min(max(limit, turn if whole else 0), max(least, min(small, ROUNDS * turn), out["rounds"] * turn)))
    if out["own"] is None:
        out["own"] = math.ceil(out["batch"] / 2) if own_questions(examples) else 0
    if out["warmup"] is None:
        out["warmup"] = max(2, round(out["steps"] * 0.05))
    if out["eval_every"] is None:
        out["eval_every"] = max(5, out["steps"] // 8)
    return out


def fitting(model, max_len: int) -> int:
    """How long an example may be: max_len, or what this model can read at once."""
    return min(int(max_len), int(getattr(model, "n_ctx", None) or max_len))


def _tokens(seq) -> int:
    return len(seq[0])


def longest(items: list[dict]) -> int:
    """The tokens of the longest text among encoded examples."""
    return max((_tokens(q) for it in items for q in _texts([it])[0]), default=1)


def example_size(item: dict) -> int:
    """The tokens a step has to read for an encoded example, its pair included."""
    return sum(map(_tokens, _texts([item])[0]))


def tokens_at_once(model, grad: bool = True, longest: int | None = None, targets: list[str] | None = None) -> float:
    """How many tokens a big model may take in one pass on this computer (big/common.py): with gradients, what goes into
    every layer is kept for the way back. longest: tokens of the longest text, where it matters (every token looks at every
    other: graph/general.py). targets: what is trained; the layers below the first of them keep nothing."""
    if not getattr(model, "big", False):
        return math.inf
    layers = 0 if not grad else way_back(model, targets) if targets else model.L
    n = model.batch_tokens(layers, longest) if grad and hasattr(model, "lora_targets") else model.batch_tokens(layers)
    if model.device.type == "mps":
        n *= MAC
    return max(1, min(n, (getattr(model, "ran_out", None) or {}).get(grad, math.inf)))


# Of what the estimate allows, this much on a Mac: there the GPU shares the memory with everything else, buffers that were freed
# stay with PyTorch for a while, and a pass that asks for too much dies late and takes others with it. (Seen: Qwen4 35B-A3B on
# a Mac with 7 GB, 3 of them for the weights; the estimate allowed eight examples at once, the GPU didn't.)
MAC = 0.5


def _parts(items: list, size, room: float) -> list[list]:
    """The items in groups that fit in `room` together (at least one each)."""
    out, used = [], 0.0
    for it in items:
        n = size(it)
        if not out or used + n > room:
            out.append([])
            used = 0.0
        out[-1].append(it)
        used += n
    return out


def hold_out(examples: list[dict], share: float, seed: int = 0, asked: bool = False) -> tuple[list[dict], list[dict]]:
    """(examples to train on, examples to check on): about `share` of them, at most LOOK. Only one of three or more that
    teach the same thing (the same fact or page) is set aside, so nothing goes untaught; of 200 or more, where a few matter
    less than knowing when to stop, and when the share was `asked` for, any."""
    by: dict[str, list[int]] = {}
    for i, ex in enumerate(examples):
        if not ex.get("pair"):
            by.setdefault(str(ex.get("source") or f"example {i}"), []).append(i)
    rng = np.random.default_rng(seed)
    spare = [g[int(rng.integers(len(g)))] for g in by.values() if len(g) >= 3]
    n = min(LOOK, round(share * len(examples)))
    if len(spare) < 2 and share and (asked or len(examples) >= 200):
        spare, n = [i for g in by.values() for i in g], min(max(n, 1), len(examples) - 1)
    n = min(n, len(spare))
    held = set(rng.permutation(spare)[:n].tolist()) if n >= (1 if asked else 2) else set()
    return [ex for i, ex in enumerate(examples) if i not in held], [examples[i] for i in sorted(held)]


# ====================================================================================== training: a run on disk


def _read_json(path: Path, default=None):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return default


class Run:
    """A training run on disk: the delta, the optimizer and the counters, written every few steps, so that a crash, a
    drive pulled out or a stop costs a few steps and not the evening. The same evidence and settings on the same model
    find their run again (`Runs.open`) and go on from there, to the same numbers an undisturbed run gives."""

    def __init__(self, folder: Path, about: dict | None = None):
        self.dir = Path(folder)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.about = {"created": time.time(), **_read_json(self.dir / "about.json", {}), **(about or {})}
        self.write("about.json", self.about)

    def write(self, name: str, data) -> None:
        """All of it or nothing: a file under its name is always complete."""
        raw = data if isinstance(data, bytes) else json.dumps(data).encode()
        part = self.dir / (name + ".partial")
        with open(part, "wb") as f:
            f.write(raw)
            f.flush()
            os.fsync(f.fileno())
        os.replace(part, self.dir / name)

    def once(self, name: str, work):
        """What `work()` gave the first time this run asked (anything JSON can hold)."""
        got = _read_json(self.dir / name)
        if got is None:
            got = work()
            self.write(name, got)
        return got

    def save(self, meta: dict, arrays: dict[str, np.ndarray]) -> None:
        buf = io.BytesIO()
        np.savez(buf, __meta__=np.frombuffer(json.dumps(meta).encode(), np.uint8), **arrays)
        self.write("state.npz", buf.getvalue())
        self.about.update(step=meta["step"], steps=meta["steps"], updated=time.time())
        self.write("about.json", self.about)

    def load(self) -> tuple[dict, dict] | None:
        try:
            with np.load(self.dir / "state.npz") as z:
                arrays = {k: z[k] for k in z.files}
        except (OSError, ValueError, KeyError, zipfile.BadZipFile):
            return None
        return json.loads(arrays.pop("__meta__").tobytes()), arrays

    def remove(self) -> None:
        shutil.rmtree(self.dir, ignore_errors=True)


class Runs:
    """The runs that haven't been finished (`<data>/training`)."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def open(self, key: dict, about: dict, fresh: bool = False) -> Run:
        """The run of exactly this `key` (model, evidence, settings), new or found again."""
        rid = hashlib.sha256(json.dumps(key, sort_keys=True, default=str).encode()).hexdigest()[:12]
        if fresh:
            shutil.rmtree(self.root / rid, ignore_errors=True)
        for old in self.list()[8:]:                       # each is as big as four adapters
            shutil.rmtree(self.root / old["id"], ignore_errors=True)
        return Run(self.root / rid, {"id": rid, **about})

    def list(self) -> list[dict]:
        out = [a for f in self.root.glob("*/about.json") if (a := _read_json(f)) and a.get("step")]
        return sorted(out, key=lambda a: -a.get("updated", 0))


# ====================================================================================== training


def encode_all(tok, arch: str, examples: list[dict], max_len: int) -> list[dict]:
    out = []
    for ex in examples:
        enc = encode_example(tok, arch, ex, max_len)
        if not enc:
            continue
        item = {"ids": enc[0], "start": enc[1], "w": float(ex.get("weight", 1.0))}
        if ex.get("pair"):
            c = encode_chosen_for_pair(tok, arch, ex, max_len)
            rj = encode_example(tok, arch, ex, max_len, pair=True)
            if c and rj:
                item["pair"] = (c, rj)
        out.append(item)
    return out


def _texts(items: list[dict], share: bool = True) -> tuple[list[tuple], list[list[int]]]:
    """The texts a step has to read for these examples, and for each example which are its own: [accepted] or [accepted,
    accepted as asked in the pair, rejected]. A text needed twice (a pack's pairs ask the same question) is read once."""
    seqs, where = [], []
    for it in items:
        mine = []
        for q in [(it["ids"], it["start"]), *it.get("pair", ())]:
            q = (q[0], q[1])
            if not (share and q in seqs):
                seqs.append(q)
            mine.append(seqs.index(q) if share else len(seqs) - 1)
        where.append(mine)
    return seqs, where


def _order(n: int, seed: int, at: int) -> int:
    """Which example comes `at`-th: every round goes through all of them in another order."""
    turn = at // n
    return int(np.random.default_rng(seed if not turn else seed + turn * n - 1).permutation(n)[at % n])


@_in_room
def train(model, tok, arch, examples: list[dict], targets: list[str], r: int = 8, alpha: float = 16.0, steps: int = 60,
          lr: float = 3e-4, beta: float = 0.1, max_len: int = 384, init: dict | None = None, job=None, log=print,
          seed: int = 0, batch: int = 1, warmup: int = 0, final_lr: float = 1.0, held: list[dict] = (), eval_every: int = 0,
          patience: int = 0, enough: float | None = None, own: list[dict] = (), own_batch: int = 0, run: Run | None = None,
          report: dict | None = None, pace: float | None = None, after: float = 0.0, *,
          room: Room) -> tuple[dict[str, LoRAWeight], list[float]]:
    """Fit a low-rank delta on `targets`: next-token loss on accepted answers and documents, plus DPO on pairs
    (the reference is the same model with the delta off). Returns the live LoRA weights and the loss curve.

    A step takes `batch` examples; on a big model they share one pass there and back (several, if they don't fit in memory
    together). The learning rate rises over `warmup` steps and falls to `final_lr` of itself along a cosine.

    `enough`: go on only until it has learned: training ends when the loss of the last round of examples is below this, or
    doesn't fall any more; `steps` is then the most it takes, and the learning rate stays up for the first half of them.
    `own`: what the model says by itself (`own_answers`), `own_batch` of them in every step, so that it goes on saying it.
    `held`: examples that are only looked at. Every `eval_every` steps their loss is taken; the delta that did best on them
    is the one returned, and after `patience` looks without a new best, training ends by itself: from there on it is
    learning its examples by heart. `run` keeps everything on disk (see Run) and picks up where it was. If the job is
    stopped, what there is so far is returned like a finished run. `report` is filled with what happened: loss before and
    after, on the examples and on the held-out ones, and in words. For the time left: `pace`, seconds a step should take,
    until one has been timed, and `after`, seconds the job goes on for when the training is over."""
    torch.manual_seed(seed)
    big, max_len = getattr(model, "big", False), fitting(model, max_len)
    encoded = encode_all(tok, arch, examples, max_len)
    if not encoded:
        raise RuntimeError("Nothing to learn from: no accepted answers or document text in the evidence.")
    n, batch = len(encoded), max(1, min(batch, len(encoded)))
    own, own_batch = list(own), min(own_batch, len(own))
    lws = attach(model, targets, r, alpha, init)
    params = [p for lw in lws.values() for p in lw.trainable(True)]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    cost = {id(it): example_size(it) for it in encoded + own}
    most = longest(encoded + own)

    def loss_of(items, share):
        """The mean loss of a step's items (as a sum over these, each a `share`th), of those to learn, and of how much
        each of those is still to be learned: plain loss per token, and for pairs how far they are from being told apart."""
        seqs, where = _texts(items, big)
        lps = target_logprobs(model, seqs, True, job)
        total, seen, left = None, [], []
        for it, mine in zip(items, where):
            lp, cnt = lps[mine[0]]
            loss = -(lp / max(cnt, 1)) * it["w"]
            left.append((it, -lp.detach() / max(cnt, 1)))
            if "pair" in it:
                pc, pr = lps[mine[1]][0], lps[mine[2]][0]
                rc, rr = it["ref"]
                apart = -F.logsigmoid(torch.tensor(beta, device=pc.device) * ((pc - rc) - (pr - rr)))
                loss = loss + apart
                left[-1] = (it, left[-1][1] + (apart.detach() - TOLD_APART).clamp(min=0))
            seen.append((it, loss.detach()))
            total = loss if total is None else total + loss
        return total / share if share > 1 else total, seen, left

    def pass_back(items) -> tuple[float, float, float | None]:
        """The gradients of a step's loss, in as few passes as memory allows: (the loss, how much is still to be learned, the
        loss on what the model says by itself)."""
        def back(part):
            loss, seen, left = loss_of(part, share)
            loss.backward()
            return [(it, float(x)) for it, x in seen], [(it, float(x)) for it, x in left]
        share, mine = batch, {id(it) for it in own}
        got, todo = [], []
        for a, b in room.passes(items, lambda it: cost[id(it)], back, params, longest=most, targets=targets):
            got += a
            todo += b
        old = [x for it, x in got if id(it) in mine]
        return (sum(x for it, x in got if id(it) not in mine) / batch, sum(x for it, x in todo if id(it) not in mine) / batch,
                sum(old) / len(old) if old else None)

    def look(seqs) -> list[float]:
        """Loss per text, without gradients."""
        read = lambda part: [-float(lp) / max(c, 1) for lp, c in target_logprobs(model, part, False, job)]           # noqa: E731
        return [x for part in room.passes(seqs, _tokens, read) for x in part]

    rng = np.random.default_rng(seed + 1)
    spot = [encoded[i] for i in sorted(rng.permutation(n)[:LOOK].tolist())] if eval_every else []
    spot = [(it["ids"], it["start"]) for it in spot]
    held = [(it["ids"], it["start"]) for it in encode_all(tok, arch, held or [], max_len)] if eval_every else []

    def glance(step):
        got = look(spot + held)
        a, b = got[:len(spot)], got[len(spot):]
        looks.append([step, round(sum(a) / len(a), 4), round(sum(b) / len(b), 4) if b else None])
        return looks[-1]

    try:
        curve, left, olds, looks, best, step, spent, since = [], [], [], [], None, 0, 0.0, 0
        saved = run.load() if run is not None else None
        pairs = [it for it in encoded if "pair" in it]
        if saved is not None and saved[0].get("targets") == list(targets) and saved[0].get("rank") == r:
            meta, arrays = saved
            with torch.no_grad():
                for i, p in enumerate(params):
                    p.copy_(torch.from_numpy(arrays[f"p{i}"]))
            if "m0" in arrays:
                sd = opt.state_dict()                     # (its own count of steps: one without a finite loss isn't in it)
                sd["state"] = {i: {"step": torch.tensor(float(meta["adam"])), "exp_avg": torch.from_numpy(arrays[f"m{i}"]),
                                   "exp_avg_sq": torch.from_numpy(arrays[f"v{i}"])} for i in range(len(params))}
                opt.load_state_dict(sd)
            curve, looks, step, spent, since, batch = (meta[k] for k in ("curve", "looks", "step", "spent", "since", "batch"))
            left, olds = meta.get("left") or list(curve), meta.get("olds") or []
            if meta["best"] is not None:
                best = (meta["best"][0], meta["best"][1], [arrays[f"b{i}"] for i in range(len(params))])
            for it, ref in zip(pairs, meta["refs"]):
                it["ref"] = tuple(ref)
            log(f"going on from step {step} of {steps}")
        else:
            saved = None
            # Reference log-probabilities for the pairs (delta off).
            for lw in lws.values():
                lw.on = False
            seqs, where = _texts([{"ids": c[0], "start": c[1], "pair": (r,)} for c, r in (it["pair"] for it in pairs)], big)
            got = [x for part in room.passes(seqs, _tokens, lambda part: [float(lp) for lp, _ in target_logprobs(model, part, False, job)])
                   for x in part]
            for it, mine in zip(pairs, where):
                it["ref"] = tuple(got[i] for i in mine)
            for lw in lws.values():
                lw.on = True
    except BaseException:
        detach(model, targets)
        raise

    def keep():
        if run is None:
            return
        cpu = {f"p{i}": p.detach().cpu().numpy() for i, p in enumerate(params)}
        for i, p in enumerate(params):
            if p in opt.state:
                cpu[f"m{i}"], cpu[f"v{i}"] = (opt.state[p][k].cpu().numpy() for k in ("exp_avg", "exp_avg_sq"))
        if best is not None:
            cpu |= {f"b{i}": a for i, a in enumerate(best[2])}
        run.save({"step": step, "steps": steps, "curve": curve, "left": left, "olds": olds, "looks": looks, "spent": spent,
                  "since": since, "batch": batch, "best": best and [best[0], best[1]], "refs": [it["ref"] for it in pairs],
                  "adam": max((float(v["step"]) for v in opt.state.values()), default=0.0),
                  "targets": list(targets), "rank": r}, cpu)

    def weigh():
        """The look that is due after this step, and whether the delta is the best so far. Asked again when a run goes on:
        a stop may have come in the middle of the look."""
        nonlocal best, since
        if not eval_every or (step % eval_every and step != steps) or looks[-1][0] == step:
            return
        _, _, h = glance(step)
        if held and (best is None or h < best[1]):
            best, since = (step, h, [p.detach().cpu().numpy().copy() for p in params]), 0
        elif held:
            since += 1

    def tell():
        """How far it is, for whoever watches the job."""
        if job is None:
            return
        each = sorted(times[-9:])[len(times[-9:]) // 2]
        to_go = each * _steps_left(left, step, steps, turn, enough)
        job.data = {**progress(curve, looks, olds, step, steps), "left": round(to_go, 1),
                    "tokens_per_second": round(sum(sizes[-9:]) / max(1e-9, sum(times[-9:])), 1)}
        _say(job, f"training {step}/{'at most ' if enough else ''}{steps} · loss {curve[-1]:.3f}", 0.3 + 0.65 * step / steps, after + to_go)

    began, first, ended, bad = time.monotonic(), step, "", 0
    times, sizes, turn = [], [], -(-n // batch)                  # seconds and tokens of each step; steps to a round of examples
    kept_at, kept_step = time.monotonic(), step
    try:
        if eval_every and not looks:
            _say(job, "looking at the examples before training", 0.3, pace and after + pace * (steps - step))
            glance(0)
        weigh()
        while step < steps:
            if patience and since >= patience:
                ended = "worse"
                break
            if enough and (ended := _learned(left, turn, warmup, enough)):
                break
            _check(job)
            t0 = time.monotonic()
            items = [encoded[_order(n, seed, step * batch + j)] for j in range(batch)]
            items += [own[_order(len(own), seed + 7, step * own_batch + j)] for j in range(own_batch)]
            for g in opt.param_groups:
                g["lr"] = lr * _slope(step, steps, warmup, final_lr, 0.5 if enough else 0.0)
            opt.zero_grad()
            loss, more, old = pass_back(items)
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            if math.isfinite(loss) and math.isfinite(float(norm)):
                opt.step()
                bad = 0
            else:                                              # a step into nowhere would spoil the delta for good
                bad += 1
                if bad == 3:
                    raise RuntimeError(f"The training went wrong at step {step + 1}: the loss is no longer a number. "
                                       "A lower learning rate usually helps.")
            curve.append(round(loss, 4))
            left.append(round(more, 4))
            if old is not None:
                olds.append(round(old, 4))
            step += 1
            weigh()
            times.append(time.monotonic() - t0)
            sizes.append(sum(cost[id(it)] for it in items))
            tell()
            if (step - 1) % 10 == 0:
                log(f"step {step - 1}: loss {curve[-1]:.4f}")
            if step - kept_step >= 5 or time.monotonic() - kept_at > 60:
                spent += time.monotonic() - began
                began = time.monotonic()
                keep()
                kept_at, kept_step = time.monotonic(), step
    except Exception:
        if not getattr(job, "stopping", False) or not step:
            detach(model, targets)                             # (the last checkpoint is on disk)
            raise
        ended = "stopped"
        opt.zero_grad()
    spent += time.monotonic() - began
    if run is not None and not (saved and step == first):
        keep()
    last = step
    if best is not None and best[0] != step:                   # the delta that did best on what it wasn't trained on
        with torch.no_grad():
            for p, a in zip(params, best[2]):
                p.copy_(torch.from_numpy(a))
        last = best[0]
    for lw in lws.values():
        lw.trainable(False)
    if report is not None:
        report.update(_report(curve, looks, last, step, steps, batch, n, len(held), ended, spent, first, enough))
        if room.least:
            report["at_once"] = room.least
        if job is not None and big:
            job.msg = report["text"]
    return lws, curve


def _slope(step: int, steps: int, warmup: int, final: float, stay: float = 0.0) -> float:
    """What the learning rate is multiplied with. `stay`: the part of the steps it stays up before it falls."""
    if step < warmup:
        return (step + 1) / (warmup + 1)
    if final == 1.0:
        return 1.0
    at = (step - warmup) / max(1, steps - 1 - warmup)
    return final + (1 - final) * 0.5 * (1 + math.cos(math.pi * min(1.0, max(0.0, at - stay) / (1 - stay))))


def _learned(left: list[float], turn: int, warmup: int, enough: float) -> str:
    """Whether to go on, from what was left to learn at every step (`turn` steps are a round of the examples): "learned" when it
    is little over a whole round, "stalled" when it hasn't become less over three, "" to go on."""
    few, many = max(4, turn), max(8, turn)
    if len(left) >= warmup + few and sum(left[-few:]) / few < enough:
        return "learned"
    if len(left) >= warmup + 3 * many:
        a, b, c = (sum(left[len(left) - k * many:len(left) - (k - 1) * many]) / many for k in (3, 2, 1))
        if c > 0.99 * min(a, b):
            return "stalled"
    return ""


def _steps_left(left: list[float], step: int, steps: int, turn: int, enough: float | None) -> int:
    """How many more steps it will take, if what is left to learn goes on falling as it did. Before that shows: half of those there may
    be (sets of 12 to 60 examples took 10 to 43 of 60 steps, 57 and 104 of 113)."""
    rest, w = steps - step, max(4, turn)
    if not enough or 2 * w > steps:
        return rest
    if len(left) < 2 * w:
        return math.ceil(rest / 2)
    before, now = sum(left[-2 * w:-w]) / w, sum(left[-w:]) / w
    if now <= enough:
        return 0
    if now >= before:
        return rest
    return min(rest, max(1, math.ceil(w * math.log(now / enough) / math.log(before / now))))


def progress(curve, looks, olds, step: int, steps: int) -> dict:
    """What a chart of the training needs (Job.data): {"curve": [[step, loss]…] of the examples in each step, "held": the same of
    the held-out ones, "own": of what the model said before, "step", "steps"}."""
    every = max(1, -(-len(curve) // 400))
    line = lambda ys: [[i, y] for i, y in enumerate(ys, 1) if i % every == 0 or i == len(ys)]                      # noqa: E731
    return {"curve": line(curve), "held": [[s, h] for s, _, h in looks if h is not None], "own": line(olds), "step": step,
            "steps": steps}


def _say(job, msg: str, progress: float, left: float | None = None) -> None:
    """Tell the job how far it is. With `left` seconds known, its progress is the share of the time that is behind it, so
    that the time left the app works out from it is that."""
    if job is None:
        return
    job.msg, t0 = msg, getattr(job, "_t0", None)
    if left is not None and t0 is not None:
        gone = max(1e-3, time.monotonic() - t0)
        job.expect, progress = gone + left, gone / (gone + left)
    job.progress = min(0.99, progress)


def _report(curve, looks, last, step, steps, batch, n, held, ended, spent, first, enough=None) -> dict:
    """What came out of a run, in numbers and in words. Whether it learned anything only asking it can tell (`judge`)."""
    out = {"steps": step, "planned": steps, "batch": batch, "examples": n, "held_out": held, "kept_step": last,
           "stopped": ended == "stopped", "ended": ended or "limit", "resumed_from": first or None, "seconds": round(spent, 1),
           "looks": looks, "seconds_per_step": round(spent / step, 2) if step else None, "learned": False, "checked": False}
    k = max(1, min(-(-n // batch), len(curve) // 3))                     # a round of examples at either end
    before, after = sum(curve[:k]) / k, sum(curve[-k:]) / k
    done = [x for x in looks if x[0] <= last]
    if len(done) > 1:
        before, after = looks[0][1], done[-1][1]
        if held:
            out["held_loss"] = {"before": looks[0][2], "after": done[-1][2]}
    out["loss"] = {"before": round(before, 4), "after": round(after, 4)}
    # Losses are in nats per token: a hundredth of one, or of what there was to lose, is noise.
    out["fell"] = bool(before - after > max(0.01, 0.01 * before)) if step else False
    text = [f"{step} steps of {batch} example{'s' if batch > 1 else ''}: loss {before:.2f} → {after:.2f}."]
    if ended == "stopped":
        text[0] = f"Stopped after {step} of {'at most ' if enough else ''}{steps} steps: loss {before:.2f} → {after:.2f}."
    elif ended == "worse":
        text.append(f"It ended by itself at step {step}: since step {last} the examples it wasn't trained on got worse.")
    elif ended == "learned":
        text.append("It ended by itself when the loss was low for all of them.")
    elif ended == "stalled":
        text.append("It ended by itself because the loss didn't fall any more.")
    elif enough:
        text.append(f"It ended at the limit of {steps} steps, before the loss was low.")
    if not out["fell"]:
        text.append("It learned nothing: the loss hardly moved. More steps or a higher learning rate may help; as it is, "
                    "this strand isn't worth keeping.")
    h = out.get("held_loss")
    if h:
        text.append(f"On {held} examples it wasn't trained on: {h['before']:.2f} → {h['after']:.2f}"
                    + (", so what it learned carries over." if h["after"] < h["before"] - 0.01 else
                       ", so it may only have learned its examples by heart."))
    if last != step and ended != "worse":
        text.append(f"The strand is the one of step {last}, which did best on those.")
    out["text"] = " ".join(text)
    return out


# ====================================================================================== after training: does it know it?

# Words that don't tell one answer from another. (Other languages': words of one or two letters.)
SMALL_WORDS = frozenset("a an the is are was were be been am do does did has have had of in on at to for and or but it its he she they "
                        "his her their this that these those with by from as not no yes you your i we our can will would there "
                        "here what which who whom whose when where why how".split())
SAID = 64                   # words (tokens) of an answer that are written for a check


def _telling(text: str) -> set[str]:
    """The words of a text that say something, lower case; of a script without spaces its characters."""
    words = re.findall(r"[\u0e00-\u0eff\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]|[^\W_]+", text.lower())
    return {w for w in words if w not in SMALL_WORDS and (len(w) > 2 or w.isdigit() or ord(w[0]) > 0xe00)}


def same_answer(said: str, meant: str, question: str = "") -> bool:
    """Does an answer say what was meant? Compared are the telling words the question doesn't hold already; six in ten of them have
    to be there. (How it is put doesn't matter, and nor does what is said besides.)"""
    want = _telling(meant) - _telling(question) or _telling(meant)
    if not want:
        return said.strip().lower().rstrip(".!") == meant.strip().lower().rstrip(".!")
    return len(want & _telling(said)) >= 0.6 * len(want)


def _stops(tok, arch: str) -> set[int]:
    end = tok.encode(end_of_turn(arch, tok)) if end_of_turn(arch, tok) else []
    return set(getattr(tok, "stop_ids", ())) | (set(end) if len(end) == 1 else set())


@torch.no_grad()
@_in_room
def write(model, prompts: list[list[int]], most: int, stop: set[int], job=None, *, room: Room, said=None) -> list[list[int]]:
    """The answers to several prompts, each word the likeliest; on a big model side by side, since what a pass costs there are the
    weights. `said(k)`: called when k words of the longest are written."""
    if not getattr(model, "big", False):
        out = []
        for ids in prompts:
            out.append(model.generate(ids, max_new=most, stop_ids=stop, on_token=lambda t: _check(job)))
            if said:
                said(round(most * len(out) / len(prompts)))
        return out

    def some(part):
        states, out, on, feed = [model.new_state() for _ in part], [[] for _ in part], list(range(len(part))), list(part)
        look = {"streams": lambda l, x: _check(job)}
        for k in range(most):
            got = model.forward_many([feed[i] for i in on], [states[i] for i in on], hooks=[look] + [None] * (len(on) - 1))
            for i, (lg, _) in list(zip(on, got)):
                word = int(lg.argmax())
                if word in stop:
                    on.remove(i)
                else:
                    out[i].append(word)
                    feed[i] = [word]
            if said:
                said(k + 1)
            if not on:
                break
        return out
    return [o for part in room.passes(prompts, len, some) for o in part]


def _question(ex: dict) -> str:
    return next((t for r, t in reversed(ex["turns"]) if r == "user"), "")


@torch.no_grad()
@_in_room
def examine(model, tok, arch: str, examples: list[dict], held: list[dict] = (), max_len: int = 384, n: int = 8, job=None,
            seed: int = 0, *, room: Room) -> dict:
    """Ask the model, as it is now, up to `n` of the questions it was trained on and `n` held-out ones, and see whether it answers what
    it was taught (`same_answer`). Of documents, whether it could write them on: eight words in ten right.

    {"asked": how many, "right", "remembers": "7 of 8", "held_asked", "held_right", "held_out": "2 of 3" or None, "documents":
    whether that is what was asked, "answers": [{"question", "meant", "said", "right", "held"}]}

    One pass over all of them finds those it says word for word; only the others are written out, side by side."""
    max_len, rng = fitting(model, max_len), np.random.default_rng(seed + 2)
    chats = [x for x in examples if x["kind"] == "chat"]
    pick = chats or list(examples)
    # Not two of the same thing, as far as there are others.
    order = rng.permutation(len(pick)).tolist()
    first = {}
    for i in order:
        first.setdefault(str(pick[i].get("source") or i), i)
    order = [*first.values(), *(i for i in order if i not in set(first.values()))]
    asked = [(pick[i], False) for i in order[:n]] + [(x, True) for x in held if x["kind"] == pick[0]["kind"]][:n]
    enc = [(ex, h, e) for ex, h in asked if (e := encode_example(tok, arch, ex, max_len))]
    out, open_ = [], []

    def read(part):
        """How many of a text's words the model would have written itself, with what came before them."""
        got = [[] for _ in part]
        if getattr(model, "big", False):
            hooks = [{"streams": lambda l, x: _check(job)}] + [None] * (len(part) - 1)
            for i, (lg, _) in enumerate(model.forward_many([ids for _, _, (ids, _) in part], None, None, None,
                                                           [range(s - 1, len(ids) - 1) for _, _, (ids, s) in part], hooks)):
                got[i] = lg.argmax(-1).tolist()
        else:
            for i, (_, _, (ids, s)) in enumerate(part):
                _check(job)
                got[i] = model.forward(ids, model.new_state(), logits_for="all")[0][s - 1:-1].argmax(-1).tolist()
        return [sum(a == b for a, b in zip(g, ids[s:])) / max(1, len(ids) - s) for g, (_, _, (ids, s)) in zip(got, part)]
    shares = [x for part in room.passes(enc, lambda e: _tokens(e[2]), read) for x in part]
    for (ex, h, (ids, s)), share in zip(enc, shares):
        doc = ex["kind"] == "doc"
        row = {"question": ex["text"][:300] if doc else _question(ex)[:300], "meant": "" if doc else ex["target"][:300],
               "said": f"{100 * share:.0f}% of the words" if doc else ex["target"][:300], "right": share == 1.0 or doc and share >= 0.8,
               "held": h}
        out.append(row)
        if not doc and share < 1.0:
            open_.append((row, ex, ids[:s], len(ids) - s))
    if open_:
        most = min(SAID, max(n_ for *_, n_ in open_) + 8)
        said = write(model, [p for _, _, p, _ in open_], most, _stops(tok, arch), job, room=room)
        for (row, ex, _, n_), words in zip(open_, said):
            text = tok.decode(words)
            meant = ex["target"] if n_ <= most else tok.decode(tok.encode(ex["target"])[:most])
            row.update(said=text.strip()[:300], right=same_answer(text, meant, _question(ex)))
    mine, other = [r["right"] for r in out if not r["held"]], [r["right"] for r in out if r["held"]]
    return {"asked": len(mine), "right": sum(mine), "remembers": f"{sum(mine)} of {len(mine)}", "held_asked": len(other),
            "held_right": sum(other), "held_out": f"{sum(other)} of {len(other)}" if other else None,
            "documents": bool(enc and enc[0][0]["kind"] == "doc"), "answers": out}


# Four short texts (300 words): SmolLM2 135M and Gemma 3 270M could then write on all four, and answered one and three of six questions.
WORDING = "Questions about them it may still answer wrongly: to teach what they say, make questions and answers from them."


def judge(report: dict, exam: dict, cfg: dict | None = None) -> dict:
    """Put what `examine` found into the report of a training: "learned" (it gives at least half of what it was asked; of a set too large
    to know by heart, it may also do clearly better on what it never saw), "remembers", "held_out_right", "advice" where it is too
    little, and all of it in the text."""
    asked, right, h = exam["asked"], exam["right"], report.get("held_loss")
    over = bool(h and h["after"] < 0.9 * h["before"] and report["examples"] >= 200)
    report.update(checked=True, remembers=exam["remembers"], held_out_right=exam["held_out"], answers=exam["answers"],
                  learned=bool(asked and report["fell"] and (right >= asked / 2 or over)))
    what = f"of {asked} of the texts it could now write most of {right}" if exam["documents"] else \
        f"asked {asked} of the questions it was trained on, it gives the answer it was taught to {right}"
    text = [report["text"], what[0].upper() + what[1:] + "."]
    if exam["held_out"]:
        text.append(f"Of {exam['held_asked']} it wasn't trained on: {exam['held_right']}.")
    if exam["documents"]:
        text.append("That is their wording. " + WORDING)
    low = asked and right < 0.75 * asked
    if low and report["fell"]:
        n, ended, tips = report["examples"], report["ended"], []
        if ended in ("limit", "stopped"):
            tips.append("train longer (it was still learning)")
        if ended == "stalled" or ended == "limit" and report["loss"]["after"] > 0.5 * report["loss"]["before"]:
            tips.append("all matrices (the preset “thorough”), or a larger rank")
        if ended in ("learned", "worse") or n < 20:
            tips.append("more examples, with the same things asked in other words")
        report["advice"] = "What may help: " + "; ".join(tips) + "." if tips else ""
        text.append(report["advice"])
    report["text"] = " ".join(t for t in text if t)
    return report


# ====================================================================================== before training: what it says by itself

# Everyday questions of all kinds. What the model answers to them before it is trained is kept in the mix while it is (`own`).
EVERYDAY = ("What is the capital of Spain?", "How many legs does a horse have?", "Who wrote Hamlet?", "What is 12 + 9?", "Where is Mount Everest?",
            "What colour is grass?", "What does a clock do?", "Who invented the light bulb?", "What is a computer?", "Which city is the Colosseum in?",
            "What powers a bicycle?", "How many hours are there in a day?", "Tell me what a volcano is.", "What is glass made of?",
            "Name a famous painter.", "Is a whale a fish?", "What is the tallest mountain in the world?", "Write one sentence about the sea.",
            "What is the opposite of light?", "Who was the first president of the United States?", "What do cats like to eat?",
            "What is the past tense of go?", "Which country makes the most coffee?", "Why do we sleep?")
# Things to ask the taught questions about instead of what they are about.
OTHERS = ("horse", "bicycle", "piano", "ship", "tree", "teacher", "bridge", "phone")
OWN, OWN_WORDS = 24, 10     # how many questions are asked, and how much of each answer is kept
ASKING = re.compile(r"\b(what|who|where|when|which|how|is|are|does|do|the|tell|name|why)\b", re.I)


def shared_words(questions: list[str]) -> tuple[set[str], set[str]]:
    """What a set of facts is about: (the names that come back in two questions or more, the longer words that a quarter of them have
    in common). Empty unless they are in half of all the questions: a way of answering, or everyday talk, isn't about anything."""
    seen, names, has, all_words = {}, {}, [], [re.findall(r"[^\W_]+", q) for q in questions]
    for q, words in zip(questions, all_words):
        big = {w.lower() for w in words[1:] if w[0].isupper() or w[0].isdigit() and len(w) > 2}
        has.append(_telling(q))
        for w in has[-1]:
            seen[w], names[w] = seen.get(w, 0) + 1, names.get(w, 0) + (w in big)
    called = {w for w, n in seen.items() if n >= 2 and names[w] >= n / 2}
    other = {w for w, n in seen.items() if n >= max(3, 0.25 * len(questions)) and len(w) > 4} - called
    for name in called:                                             # "Orlo kettle": what always follows a name belongs to it
        next_ = [ws[i + 1].lower() if i + 1 < len(ws) else "" for ws in all_words for i, w in enumerate(ws) if w.lower() == name]
        if len(next_) > 1 and len(set(next_)) == 1:
            other |= {next_[0]} & set(seen) - called
    return (called, other) if sum(1 for ws in has if ws & (called | other)) >= 0.5 * max(1, len(questions)) else (set(), set())


def own_questions(examples: list[dict], n: int = OWN, always: bool = False) -> list[str]:
    """What to ask the model before it is trained on these examples, so that it goes on saying it. Taught twelve times that a Quillon
    has seven legs and is orange, a small model says so of dogs and of the sky. So up to half of the questions are the taught ones asked
    about something else than their name ("How many legs does a horse have?"), the others are everyday ones. None where the examples
    aren't about anything in particular, unless `always`: there it is a way of answering that is learned, and the old one would be in
    its way."""
    asked = list(dict.fromkeys(_question(x) for x in examples if x["kind"] == "chat"))
    names, other = shared_words(asked)
    if not names | other and any(x["kind"] == "chat" for x in examples) and not always:
        return []
    alike = []
    for i, q in enumerate(q for q in asked if names and len(q) < 200 and ASKING.search(q)):
        parts, out, put = re.split(r"([^\W_]+)", q), [], 0
        while parts:
            w = parts.pop(0)
            if w.lower() not in names:
                out.append(w)
                continue
            while len(parts) > 1 and parts[0].isspace() and parts[1].lower() in names | other:      # "the Quillon robot"
                del parts[:2]
            if put == 0 and out and out[-1].isspace() and len(out) > 1 and out[-2].lower() in other:      # "the robot Quillon"
                del out[-2:]
            noun, before = OTHERS[i % len(OTHERS)], "".join(out).lower().split()[-3:]
            out.append(noun if {"a", "an", "the", "my", "your", "our"} & set(before) else ("the " if put else "a ") + noun)
            put += 1
        if put and (text := " ".join("".join(out).split()).replace(" ?", "?").replace(" .", ".")) not in alike:
            alike.append(text)
    alike = [alike[i] for i in sorted(np.random.default_rng(0).permutation(len(alike))[:n // 2])]
    return (alike + [q for q in EVERYDAY if q not in alike])[:n]


@_in_room
def own_answers(model, tok, arch: str, questions: list[str] = EVERYDAY[:OWN], words: int = OWN_WORDS, job=None, *, room: Room,
                said=None) -> list[dict]:
    """What the model says by itself to these questions, as encoded examples (see `encode_all`)."""
    prompts = [tok.encode(render_dialog(tok, arch, None, [("user", q)])) for q in questions]
    end = tok.encode(end_of_turn(arch, tok)) if end_of_turn(arch, tok) else []
    got = write(model, prompts, words, _stops(tok, arch), job, room=room, said=said)
    return [{"ids": p + a + (end if len(a) < words else []), "start": len(p), "w": 1.0} for p, a in zip(prompts, got) if a or end]


# ====================================================================================== the strand on disk


def model_signature(model, gf, name: str, cache_dir: str | None = None, edits: list | None = None) -> dict:
    """What a delta is fitted on: the model's name, family and projection shapes, plus the checkpoint's fingerprint
    (periscope.packs.fingerprint: `fingerprint` id, `tokenizer_sha`, `weights_hint`, the matrix sample and the other
    fields `lineage()` compares), so a delta is applied as it is only to the same checkpoint or another quantization
    of it. If the file can't be fingerprinted, `fingerprint` is None and `fingerprint_error` says why (compatible()
    then falls back to shapes). `cache_dir` keeps fingerprints on disk between runs; they are always cached in memory.

    The fingerprint describes the file on disk. The weights in memory can differ from it: Weights-screen edits and
    strands merged as edits are applied on top (`Engine.project["edits"]`). Pass that list as `edits` and the
    signature records how many were active and a digest of them (`edits`, `edits_digest`, see edits_digest()), so
    compatibility() only calls a fit verified when the same edits were active then and now. Without `edits` those
    keys are left out, which compatibility() reads as "not recorded"."""
    shapes = {n: list(model.W[n].shape) for n in attachable(model)}
    sig = {"name": name, "arch": gf.arch(), "layers": model.L, "d_model": model.D, "shapes": shapes}
    path = getattr(gf, "path", None)
    try:
        from .packs import fingerprint as fpm   # imported here so strands keeps working if packs can't be imported
        if not path:
            raise FileNotFoundError("the loaded model has no file path")
        fp = fpm.fingerprint(path, cache_dir=cache_dir, reader=getattr(gf, "reader", None))   # reuse the parsed header
        sig.update(fpm.signature_fields(fp))
    except Exception as e:
        sig.update({"fingerprint": None, "fingerprint_error": f"{e.__class__.__name__}: {e}"})
    if edits is not None:
        edits = [e for e in edits if isinstance(e, dict)]
        sig.update({"edits": len(edits), "edits_digest": edits_digest(edits)})
    return sig


def edits_digest(edits: list | None) -> str | None:
    """A short hash of the weight edits active on a loaded model, in the order they are applied (Weights-screen edits
    and merged strands: `Engine.project["edits"]`), or None when there are none. Each edit's own id and creation time
    are left out, so removing an edit and making the same one again gives the same digest."""
    keep = [{k: v for k, v in e.items() if k not in ("id", "created")} for e in edits or [] if isinstance(e, dict)]
    if not keep:
        return None
    return hashlib.sha256(json.dumps(keep, sort_keys=True, default=str).encode("utf-8")).hexdigest()[:16]


def sig_key(sig: dict) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", sig["name"]).strip("_") or "model"


def fit_key(fits: dict, sig: dict) -> str:
    """The name a new fit on this model is kept under: the model's, unless that holds the fit of other weights that only
    have the same name (two files can both be called unsloth.Q4_K_M.gguf)."""
    key = sig_key(sig)
    own = re.sub(r"[^A-Za-z0-9]", "", str(sig.get("fingerprint") or ""))[-8:] or "other"
    return key if key not in fits or compatible(fits[key]["signature"], sig, fits[key]["targets"]) else f"{key}-{own}"


def compatibility(delta_sig: dict, sig: dict, tensors: list[str]) -> dict:
    """Whether a delta fitted on the model `delta_sig` describes applies as it is to the model `sig` describes, and
    why: {"ok": bool, "lineage": 'identical' | 'same-base' | 'same-shape' | 'different' | None, "verified": bool,
    "why": "plain English"}.

    Shapes come first: same family, and every projection the delta touches exists with the same shape. Then the
    two checkpoints' fingerprints are compared (periscope.packs.fingerprint.lineage): the delta applies as it is
    only to the 'identical' checkpoint or a 'same-base' one (another quantization of the same weights). A model with
    the same shapes but other weights ('same-shape': another fine-tune, a merged LoRA, another seed) needs a re-fit,
    because a delta is a change to particular weights: it would load without complaint and push the wrong ones.

    `verified` says how sure the answer is. A refusal is always verified (other shapes or other weights don't become
    compatible). A yes is verified only when both fingerprints could be compared AND both signatures record the
    weight edits that were active in memory (model_signature's `edits`) and they are the same; otherwise the reason
    says what is unverified. A strand saved before fingerprints, or one whose model couldn't be fingerprinted, falls
    back to the shape check alone, unverified."""
    if delta_sig.get("arch") != sig.get("arch"):
        return {"ok": False, "lineage": "different", "verified": True,
                "why": f"another architecture ({delta_sig.get('arch')} vs {sig.get('arch')})"}
    bad = [t for t in tensors if sig["shapes"].get(t) is None or sig["shapes"].get(t) != delta_sig["shapes"].get(t)]
    if bad:
        return {"ok": False, "lineage": "different", "verified": True,
                "why": f"{len(bad)} of the {len(tensors)} projections it changes are missing or another shape here (e.g. {bad[0]})"}
    if delta_sig.get("fingerprint") and sig.get("fingerprint"):
        from .packs.fingerprint import APPLY_AS_IS, explain_lineage
        info = explain_lineage(delta_sig, sig)
        if info["checks"].get("shapes") is None and info["lineage"] != "identical":
            return {"ok": True, "lineage": None, "verified": False,
                    "why": f"the shapes match, but the weights are unverified: the fingerprints can't be compared ({info['reason']})"}
        res = {"ok": info["lineage"] in APPLY_AS_IS, "lineage": info["lineage"], "verified": True, "why": info["reason"]}
        if res["ok"]:
            unsure = _edits_unverified(delta_sig, sig)
            if unsure:
                res.update(verified=False, why=f"{info['reason']}; {unsure}")
        return res
    if not delta_sig.get("fingerprint"):
        if delta_sig.get("fingerprint_error"):
            missing = f"the model it was fitted on couldn't be fingerprinted ({delta_sig['fingerprint_error']})"
        else:
            missing = "it was fitted before Periscope fingerprinted models"
    else:
        missing = f"this model couldn't be fingerprinted ({sig.get('fingerprint_error') or 'no fingerprint'})"
    return {"ok": True, "lineage": None, "verified": False, "why": f"the shapes match, but the weights are unverified: {missing}"}


def _edits_unverified(delta_sig: dict, sig: dict) -> str | None:
    """Why the weights in memory can't be vouched for even though the files match, or None if they can."""
    if "edits_digest" not in delta_sig or "edits_digest" not in sig:
        return ("whether weight edits (Weights-screen edits, merged strands) were active in memory isn't recorded "
                "for both, so the weights it was fitted on are unverified")
    if delta_sig["edits_digest"] != sig["edits_digest"]:
        return (f"but other weight edits are active in memory (it was fitted with {delta_sig.get('edits', '?')} edit(s) "
                f"active, {sig.get('edits', '?')} now), so the weights it changes aren't exactly the ones it was fitted on")
    return None


def compatible(delta_sig: dict, sig: dict, tensors: list[str]) -> bool:
    """Whether a delta fitted on `delta_sig` applies to a model as it is (see compatibility() for the rules and the
    reason)."""
    return compatibility(delta_sig, sig, tensors)["ok"]


class StrandStore:
    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def dir(self, sid: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", sid or ""):
            raise RuntimeError("Bad strand id")
        return self.root / sid

    def list(self) -> list[dict]:
        out = []
        for d in sorted(self.root.iterdir(), key=lambda p: p.stat().st_mtime, reverse=True):
            meta = d / "strand.json"
            if d.is_dir() and meta.exists():
                try:
                    out.append(self.summary(json.loads(meta.read_text())))
                except Exception:
                    continue
        return out

    @staticmethod
    def summary(s: dict) -> dict:
        out = {k: s.get(k) for k in ("id", "name", "created", "updated", "evidence", "fits", "analysis", "note", "sources")}
        short = lambda t: {k: v for k, v in t.items() if k != "answers"} if isinstance(t, dict) else t             # noqa: E731
        out["fits"] = {k: {**f, "training": short(f.get("training"))} if "training" in f else f for k, f in (s.get("fits") or {}).items()}
        return out

    def get(self, sid: str) -> dict:
        p = self.dir(sid) / "strand.json"
        if not p.exists():
            raise RuntimeError("No such strand")
        return json.loads(p.read_text())

    def save(self, s: dict):
        d = self.dir(s["id"])
        d.mkdir(parents=True, exist_ok=True)
        s["updated"] = time.time()
        (d / "strand.json").write_text(json.dumps(s, indent=1))

    def examples(self, sid: str) -> list[dict]:
        p = self.dir(sid) / "examples.jsonl"
        out = []
        if p.exists():
            for line in p.read_text().splitlines():
                if line.strip():
                    ex = json.loads(line)
                    ex["turns"] = [tuple(t) for t in ex.get("turns", [])]
                    if ex.get("pair"):
                        ex["pair"]["turns"] = [tuple(t) for t in ex["pair"]["turns"]]
                    out.append(ex)
        return out

    def write_examples(self, sid: str, examples: list[dict]):
        d = self.dir(sid)
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "examples.jsonl", "w") as f:
            for ex in examples:
                f.write(json.dumps(ex) + "\n")

    def save_delta(self, sid: str, key: str, lws: dict[str, LoRAWeight]):
        d = self.dir(sid) / "deltas"
        d.mkdir(parents=True, exist_ok=True)
        arrays = {}
        for n, lw in lws.items():
            arrays[n + "::A"] = lw.A.detach().cpu().numpy()
            arrays[n + "::B"] = lw.B.detach().cpu().numpy()
        np.savez_compressed(d / f"{key}.npz", **arrays)

    def load_delta(self, sid: str, key: str) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        p = self.dir(sid) / "deltas" / f"{key}.npz"
        z = np.load(p)
        out = {}
        for k in z.files:
            n, part = k.rsplit("::", 1)
            out.setdefault(n, [None, None])["AB".index(part)] = z[k]
        return {n: (a, b) for n, (a, b) in out.items()}

    def save_steer(self, sid: str, key: str, steer: np.ndarray):
        d = self.dir(sid) / "steer"
        d.mkdir(parents=True, exist_ok=True)
        np.save(d / f"{key}.npy", steer)

    def load_steer(self, sid: str, key: str) -> np.ndarray | None:
        p = self.dir(sid) / "steer" / f"{key}.npy"
        return np.load(p) if p.exists() else None

    def delete(self, sid: str):
        shutil.rmtree(self.dir(sid), ignore_errors=True)

    def export(self, sid: str, out_dir: Path) -> str:
        """One `.strand` file (a zip of the folder) to keep, share, or open in another Periscope."""
        s = self.get(sid)
        out_dir.mkdir(parents=True, exist_ok=True)
        path = out_dir / f"{re.sub(r'[^A-Za-z0-9._-]+', '_', s['name']) or sid}.strand"
        with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as z:
            for f in self.dir(sid).rglob("*"):
                if f.is_file():
                    z.write(f, f.relative_to(self.dir(sid)))
        return str(path)

    def import_file(self, path: str) -> dict:
        with zipfile.ZipFile(path) as z:
            meta = json.loads(z.read("strand.json"))
            sid = uuid.uuid4().hex[:10]
            d = self.dir(sid)
            d.mkdir(parents=True)
            for info in z.infolist():
                target = (d / info.filename).resolve()
                if not str(target).startswith(str(d.resolve())):
                    continue   # no writing outside the strand's folder
                if info.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(z.read(info))
        meta["id"] = sid
        meta["note"] = (meta.get("note") or "") + f" Imported from {Path(path).name}."
        self.save(meta)
        return self.summary(meta)


# ====================================================================================== PDFs, read with a vision model


def png_bytes(rgb: np.ndarray) -> bytes:
    """A minimal PNG encoder (RGB uint8), so reading PDFs needs no imaging library."""
    h, w, _ = rgb.shape
    raw = b"".join(b"\x00" + rgb[y].tobytes() for y in range(h))

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw, 6)) + chunk(b"IEND", b""))


def pdf_pages(path: str, dpi: int = 110, max_pages: int = 200):
    """Yield (page number, PNG bytes, text layer) for each page of a PDF."""
    import pypdfium2 as pdfium
    doc = pdfium.PdfDocument(path)
    try:
        for i in range(min(len(doc), max_pages)):
            page = doc[i]
            bm = page.render(scale=dpi / 72)
            arr = bm.to_numpy()
            if arr.ndim == 3 and arr.shape[2] == 4:
                arr = arr[..., [2, 1, 0]] if bm.mode in ("BGRA", "BGRX") else arr[..., :3]
            elif arr.ndim == 3 and arr.shape[2] == 3 and bm.mode == "BGR":
                arr = arr[..., ::-1]
            elif arr.ndim == 2:
                arr = np.repeat(arr[..., None], 3, 2)
            tp = page.get_textpage()
            text = tp.get_text_range() or ""
            yield i + 1, png_bytes(np.ascontiguousarray(arr.astype(np.uint8))), text
    finally:
        doc.close()


def chat_completion(reader: dict, messages: list[dict], max_tokens: int = 1800, timeout: float = 240) -> str:
    """One OpenAI-compatible chat completion (Ollama, LM Studio, llama.cpp, Spark Swapper, any hosted API)."""
    base = (reader.get("base_url") or "http://127.0.0.1:11434/v1").rstrip("/")
    body = {"model": reader.get("model") or "", "messages": messages, "max_tokens": max_tokens, "temperature": 0.1,
            "stream": False}
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json",
                                          **({"Authorization": f"Bearer {reader['api_key']}"} if reader.get("api_key") else {})})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        data = json.loads(r.read())
    msg = (data.get("choices") or [{}])[0].get("message") or {}
    return (msg.get("content") or "").strip()


READ_PAGE = ("Transcribe this document page faithfully as Markdown. Keep headings, lists and tables (as Markdown "
             "tables). Describe each figure or chart in one or two sentences in [Figure: …]. Output only the page.")
MAKE_QA = ("From the document text below, write {n} question-and-answer pairs that test what it says: specific "
           "facts, definitions, procedures and numbers. Answers must be fully supported by the text. Reply with JSON "
           "only: [{{\"q\": \"…\", \"a\": \"…\"}}, …]\n\nDocument ({source}):\n{text}")


def parse_qa(text: str) -> list[dict]:
    m = re.search(r"\[.*\]", text, re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [{"q": str(x["q"]).strip(), "a": str(x["a"]).strip()} for x in items
            if isinstance(x, dict) and x.get("q") and x.get("a")]


def read_pdfs(paths: list[str], reader: dict | None, use_vision: bool = True, qa_per_page: int = 3, job=None,
              log=print) -> list[dict]:
    """Every page of every PDF as source items: the page itself (read by the vision model when one is set, else its
    text layer) and, when a reader model is set, question-and-answer pairs grounded in it."""
    items = []
    pages = []
    for path in paths:
        if not os.path.isfile(path):
            raise RuntimeError(f"File not found: {path}")
        for no, png, text in pdf_pages(path):
            pages.append((path, no, png, text))
    total = max(1, len(pages))
    for i, (path, no, png, text) in enumerate(pages):
        src = f"{Path(path).name} p.{no}"          # (kept here: a file's name can say as much as what is in it, so the reader isn't told)
        page_text = text.strip()
        how = "text layer"
        if reader and use_vision:
            try:
                url = "data:image/png;base64," + base64.b64encode(png).decode()
                seen = chat_completion(reader, [{"role": "user", "content": [
                    {"type": "text", "text": READ_PAGE}, {"type": "image_url", "image_url": {"url": url}}]}])
                if seen:
                    page_text, how = seen, "vision"
            except Exception as e:  # noqa: BLE001 — fall back to the text layer, and say so
                log(f"vision read failed on {src}: {e}")
        if page_text:
            items.append({"kind": "doc", "text": page_text, "source": src, "read": how})
            if reader and qa_per_page > 0:
                try:
                    qa = parse_qa(chat_completion(reader, [{"role": "user", "content": MAKE_QA.format(
                        n=qa_per_page, source="a document", text=page_text[:6000])}], max_tokens=1500))
                    items += [{"kind": "qa", **x, "source": src} for x in qa]
                except Exception as e:  # noqa: BLE001
                    log(f"question writing failed on {src}: {e}")
        if job is not None:
            job.progress = (i + 1) / total
            job.msg = f"read {i + 1}/{total} pages ({how})"
    return items


class SourceStore:
    """Document evidence (from PDFs), kept so several strands can learn from it."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.root.mkdir(parents=True, exist_ok=True)

    def save(self, name: str, items: list[dict], files: list[str]) -> dict:
        sid = uuid.uuid4().hex[:10]
        meta = {"id": sid, "name": name, "files": files, "created": time.time(), "items": len(items),
                "pages": sum(1 for x in items if x["kind"] == "doc"), "qa": sum(1 for x in items if x["kind"] == "qa"),
                "vision": sum(1 for x in items if x.get("read") == "vision")}
        (self.root / f"{sid}.json").write_text(json.dumps(meta, indent=1))
        with open(self.root / f"{sid}.jsonl", "w") as f:
            for it in items:
                f.write(json.dumps(it) + "\n")
        return meta

    def list(self) -> list[dict]:
        out = []
        for p in sorted(self.root.glob("*.json"), key=lambda p: p.stat().st_mtime, reverse=True):
            try:
                out.append(json.loads(p.read_text()))
            except Exception:
                continue
        return out

    def items(self, sid: str) -> list[dict]:
        if not re.fullmatch(r"[A-Za-z0-9_-]+", sid or ""):
            raise RuntimeError("Bad source id")
        p = self.root / f"{sid}.jsonl"
        if not p.exists():
            raise RuntimeError("No such document set")
        return [json.loads(l) for l in p.read_text().splitlines() if l.strip()]

    def delete(self, sid: str):
        for ext in (".json", ".jsonl"):
            (self.root / f"{sid}{ext}").unlink(missing_ok=True)
