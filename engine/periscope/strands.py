"""Strands: weights learned from what a person actually accepted, kept as a portable unit and reapplied to models.

A strand is built in three steps, the way a compiler's debugger is used on a program:

1. **Evidence.** Episodes from Vision's Periscope capture (`periscope.trace/1` JSONL: the conversation, the answer,
   and the point where the person accepted it or corrected it) and documents read from PDFs (each page read by a
   vision model, or its text layer). Accepted answers become targets; an answer the person corrected, paired with
   the answer they then accepted, becomes a preference pair.
2. **Analysis with hooks.** The loaded model runs the evidence with Periscope's hooks on: a gradient probe on every
   layer's output projections finds where the accepted behaviour needs the model to change (saliency), the
   recorder finds which heads and neuron clusters carry the accepted answers, and the residual stream gives the
   accepted-minus-rejected direction per layer (a steering vector).
3. **Weights.** A low-rank delta (LoRA: W += B·A · α/r) is trained only on the projections the analysis picked —
   next-token loss on accepted answers, plus a DPO term on the pairs — with the base weights frozen.

The strand keeps the evidence, the analysis and one delta per model it was fitted on. On the same checkpoint, or
another quantization of it (told apart by fingerprint, see periscope.packs.fingerprint), the delta is applied as it
is; on any other model — even one with the same shapes but other weights — it is re-fitted from the same evidence
(raw weights don't carry across checkpoints, the evidence does). A delta can run live (switch it on and off), or be
merged into the weights as a Periscope edit, so the Weights screen shows it and Export writes it into a GGUF for
Ollama.
"""
from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import os
import re
import shutil
import struct
import time
import urllib.request
import uuid
import zipfile
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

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
    out = []
    for it in items:
        if it.get("kind") == "qa" and it.get("q") and it.get("a"):
            out.append({"kind": "chat", "system": None, "turns": [("user", it["q"])], "target": it["a"],
                        "weight": 1.0, "source": it.get("source", ""), "origin": "qa"})
        elif it.get("kind") == "doc" and it.get("text"):
            out.append({"kind": "doc", "text": it["text"], "weight": 0.7, "source": it.get("source", ""), "origin": "doc"})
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


def render_dialog(tok, arch: str, system: str | None, turns: list[tuple[str, str]]) -> str:
    """The model's own chat format for a multi-turn dialog, ending where the assistant's next reply starts (with
    thinking off)."""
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
    if own_dialog(arch, tok):       # as these models' templates write an answer
        if target.lstrip().startswith("<think>"):
            target = split_reasoning(target)[1]     # the prompt already ends with the (empty) thinking block
        target = target.strip()
    fam = family(arch, tok)
    # GLM's turns have no end of their own: the next turn's opening ends them. (Not in END_OF_TURN, because openai_api
    # cuts every model's reply at every text in there.)
    end = "<|user|>" if fam == "glm" else END_OF_TURN.get(fam, "")
    p_ids = tok.encode(prompt)
    t_ids = tok.encode(target + end)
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


def candidate_targets(model) -> list[str]:
    """The projections a strand may live in: each layer's mixer output and FFN down projection (not experts)."""
    names = []
    for l in range(model.L):
        for suffix in ("attn_output.weight", "ssm_out.weight", "ffn_down.weight"):
            n = f"blk.{l}.{suffix}"
            W = model.W.get(n)
            if W is not None and hasattr(W, "mm") and getattr(W, "shape", None) and len(W.shape) == 2:
                names.append(n)
    return names


def attach(model, names: list[str], r: int, alpha: float, deltas: dict | None = None) -> dict[str, LoRAWeight]:
    """Put LoRA weights on `names` (replacing any already there). `deltas`: {name: (A, B)} to start from."""
    out = {}
    for n in names:
        base = model.W[n]
        if isinstance(base, LoRAWeight):
            base = base.base
        A, B = (deltas or {}).get(n, (None, None))
        lw = LoRAWeight(base, r, alpha, model.device,
                        torch.from_numpy(A) if A is not None else None, torch.from_numpy(B) if B is not None else None)
        model.W[n] = lw
        out[n] = lw
    return out


def detach(model, names=None):
    """Take LoRA weights off (all of them, or `names`), putting the frozen weights back."""
    for n, W in list(model.W.items()):
        if isinstance(W, LoRAWeight) and (names is None or n in names):
            model.W[n] = W.base


def live(model) -> dict[str, LoRAWeight]:
    return {n: W for n, W in model.W.items() if isinstance(W, LoRAWeight)}


def train_forward(model, ids: list[int]) -> torch.Tensor:
    """Logits for every position, with gradients (the model's `forward` is wrapped in no_grad for inference)."""
    fwd = type(model).forward
    fwd = getattr(fwd, "__wrapped__", fwd)
    with torch.enable_grad():
        logits, _ = fwd(model, ids, model.new_state(), None, None, logits_for="all")
    return logits


def target_logprob(model, ids: list[int], start: int, grad: bool) -> tuple[torch.Tensor, int]:
    """Sum of log-probabilities of tokens ids[start:], and how many there are."""
    if grad:
        logits = train_forward(model, ids)
    else:
        with torch.no_grad():
            logits, _ = model.forward(ids, model.new_state(), None, None, logits_for="all")
    lp = logits[start - 1:-1].float().log_softmax(-1)
    tgt = torch.tensor(ids[start:], device=lp.device)
    return lp.gather(1, tgt[:, None])[:, 0].sum(), len(ids) - start


# ====================================================================================== analysis (hooks)


def saliency(model, tok, arch, examples: list[dict], max_len: int = 384, n: int = 6, log=print) -> dict[str, float]:
    """Gradient probe: with a zero delta on every candidate projection, how strongly the loss on the accepted answers
    pulls on each one (‖∂L/∂B‖, normalised by the projection's size). The strand goes where the pull is."""
    names = candidate_targets(model)
    probes = attach(model, names, r=4, alpha=4.0)
    params = []
    for lw in probes.values():
        lw.B.requires_grad_(True)
        params.append(lw.B)
    score = {n_: 0.0 for n_ in names}
    used = 0
    try:
        for ex in examples[:n]:
            enc = encode_example(tok, arch, ex, max_len)
            if not enc:
                continue
            ids, start = enc
            for p in params:
                p.grad = None
            lp, cnt = target_logprob(model, ids, start, grad=True)
            (-lp / max(cnt, 1)).backward()
            for name, lw in probes.items():
                if lw.B.grad is not None:
                    score[name] += float(lw.B.grad.norm()) / math.sqrt(lw.B.shape[0])
            used += 1
            log(f"analysing {used}/{min(n, len(examples))}")
    finally:
        detach(model, names)
    top = max(score.values()) or 1.0
    return {k: round(v / top, 4) for k, v in score.items()} if used else score


def pick_targets(sal: dict[str, float], model, layers: str | int = "auto") -> list[str]:
    ranked = sorted(sal, key=lambda k: -sal[k])
    if isinstance(layers, int) or (isinstance(layers, str) and layers.isdigit()):
        k = max(1, int(layers))
    else:
        k = max(2, min(len(ranked), round(model.L * 2 / 3)))
    return sorted(ranked[:k], key=lambda n: (int(n.split(".")[1]), n))


@torch.no_grad()
def contrast(model, tok, arch, examples: list[dict], max_len: int = 384, n: int = 8) -> dict:
    """Recorder pass over the accepted answers (and, for pairs, the rejected ones): the components most active on
    accepted answer tokens compared with the context, and the accepted-minus-rejected residual direction per layer."""
    from .qwen35 import Recorder
    L = model.L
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
        mix, ffn = R["mix"].float(), R["ffn"].float()           # [L, T, H] / [L, T, G]
        tgt = slice(start, len(ids))
        ctx = slice(0, start)
        s = torch.cat([mix[:, tgt].mean(1) / (mix[:, ctx].mean(1) + 1e-6),
                       ffn[:, tgt].mean(1) / (ffn[:, ctx].mean(1) + 1e-6)], 1)   # [L, H+G]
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


# ====================================================================================== training


def train(model, tok, arch, examples: list[dict], targets: list[str], r: int = 8, alpha: float = 16.0, steps: int = 60,
          lr: float = 3e-4, beta: float = 0.1, max_len: int = 384, init: dict | None = None, job=None, log=print,
          seed: int = 0) -> tuple[dict[str, LoRAWeight], list[float]]:
    """Fit a low-rank delta on `targets`: next-token loss on accepted answers and documents, plus DPO on pairs
    (the reference is the same model with the delta off). Returns the live LoRA weights and the loss curve."""
    torch.manual_seed(seed)
    encoded = []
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
        encoded.append(item)
    if not encoded:
        raise RuntimeError("Nothing to learn from: no accepted answers or document text in the evidence.")
    lws = attach(model, targets, r, alpha, init)
    params = [p for lw in lws.values() for p in lw.trainable(True)]
    # Reference log-probabilities for the pairs (delta off).
    for lw in lws.values():
        lw.on = False
    for it in encoded:
        if "pair" in it:
            (ci, cs), (ri, rs) = it["pair"]
            it["ref"] = (float(target_logprob(model, ci, cs, grad=False)[0]), float(target_logprob(model, ri, rs, grad=False)[0]))
    for lw in lws.values():
        lw.on = True
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.0)
    curve = []
    order = np.random.default_rng(seed).permutation(len(encoded)).tolist()
    for step in range(steps):
        it = encoded[order[step % len(order)]]
        if step % len(order) == len(order) - 1:
            order = np.random.default_rng(seed + step).permutation(len(encoded)).tolist()
        opt.zero_grad()
        lp, cnt = target_logprob(model, it["ids"], it["start"], grad=True)
        loss = -(lp / max(cnt, 1)) * it["w"]
        if "pair" in it:
            (ci, cs), (ri, rs) = it["pair"]
            pc, _ = target_logprob(model, ci, cs, grad=True)
            pr, _ = target_logprob(model, ri, rs, grad=True)
            rc, rr = it["ref"]
            loss = loss - F.logsigmoid(torch.tensor(beta, device=pc.device) * ((pc - rc) - (pr - rr)))
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        curve.append(round(float(loss.detach()), 4))
        if job is not None:
            job.progress = 0.3 + 0.65 * (step + 1) / steps
            job.msg = f"training {step + 1}/{steps} · loss {curve[-1]:.3f}"
        if step % 10 == 0:
            log(f"step {step}: loss {curve[-1]:.4f}")
    for lw in lws.values():
        lw.trainable(False)
    return lws, curve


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
    shapes = {n: list(W.shape) for n, W in model.W.items() if n in candidate_targets(model)}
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
        return {k: s.get(k) for k in ("id", "name", "created", "updated", "evidence", "fits", "analysis", "note", "sources")}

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
        src = f"{Path(path).name} p.{no}"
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
                        n=qa_per_page, source=src, text=page_text[:6000])}], max_tokens=1500))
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
