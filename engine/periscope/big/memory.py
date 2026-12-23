"""How much memory a big model may use on this computer, and what that means for its speed.

    p = plan(gf, total_memory(), device)
    p["budget"]              # bytes for Store(gf, device, budget=...)
    p["fits"]                # everything a token needs stays in memory after its first use
    p["read_per_token"]      # bytes read from the drive for each new token, when it doesn't fit
    p["tokens_per_second"]   # (low, high): an ESTIMATE from the bandwidth figures below, not a measurement
    p["text"]                # one or two sentences for the user
    p["refused"]             # only when it truly can't work; "text" then says why, with the numbers

A model is never refused for its size: the experts and, if need be, the other weights are read from the drive as they
are needed, and the plan says how slow that is.
"""
from __future__ import annotations

import math
import random
import re
import threading
import time
from itertools import combinations

import torch

from ..gguf_io import total_memory

GB, GIB = 1e9, 1 << 30
WORKING = 2.0e9            # Python and torch, activations and state, weights being read or expanded right now
PASS = 0.5e9               # of which for the tokens of a pass; a pass over many borrows the rest from the budget
FLOOR = 0.25e9             # the smallest cache that is any use
ROWS_ONLY = ("per_layer_token_embd.weight",)          # read a few rows per token, straight from the file

# Bytes per second a drive gives, (low, high). Stated, not measured here: Apple's figures for the MacBook Pro's drive are
# 3 to 7 GB/s in one long read, and expert-sized reads get less.
DRIVE = (2.0e9, 6.0e9)
EXTERNAL = (0.4e9, 2.5e9)
# What a Mac's GPU does in a second, (low, high), by its memory: the more of it, the bigger the chip. Measured with
# tests/big_speed.py on GitHub's Macs only (an M1 with 8 GPU cores, shared with others; four runs): weights multiplied by
# a token straight from their bytes 37 to 63e9, weights expanded 6 to 10e9, and 4 to 8 ms per layer and token for all the
# rest. The low ends are that computer on its slow days; the high ones what 2 to 6 times its cores and memory bandwidth
# would give.
GPUS = ((24, {"weights": (35e9, 150e9), "expanded": (6e9, 25e9)}),              # up to this many GB
        (48, {"weights": (45e9, 300e9), "expanded": (8e9, 50e9)}),
        (1 << 20, {"weights": (80e9, 400e9), "expanded": (12e9, 60e9)}))
CUDA = {"weights": (5e9, 30e9), "expanded": (5e9, 30e9)}       # not measured: each expanded first, on its way through the memory
LAYER = (8e-3, 2.5e-3)     # seconds per layer and token to hand the work to the GPU and wait for it
CPU_WEIGHTS = (0.3e9, 1.5e9)   # weights expanded and multiplied per second without a GPU (measured: 0.35e9, 2 cores)
CPU_FLOAT = (2e9, 12e9)        # weights that stay expanded, multiplied per second (measured: 2.3e9, one core), and seconds
CPU_LAYER = (3e-3, 0.7e-3)     # per layer and token for the rest


def sizes(gf) -> dict:
    """Bytes of the model by how they are used:
    experts (a few of them per token: `active` bytes), always (every token), rows (tables read by the row), unused
    (blocks and vision parts Periscope doesn't run), streamed = always + experts, and the weights per token."""
    meta = gf.meta
    arch = meta.get("general.architecture", "")
    layers = int(meta.get(f"{arch}.block_count") or 1 << 30) - int(meta.get(f"{arch}.nextn_predict_layers") or 0)
    used = meta.get(f"{arch}.expert_used_count", 0) or 0
    used = max(used) if isinstance(used, (list, tuple)) else int(used)
    out = dict.fromkeys(("experts", "active", "always", "rows", "unused", "resident", "weights_always",
                         "weights_active"), 0)
    for name, t in gf.tensors.items():
        n, count = gf.where(name).n_bytes, int(t.n)
        blk = re.match(r"blk\.(\d+)\.", name)
        if (blk and int(blk.group(1)) >= layers) or name.startswith(("v.", "mm.", "a.")):
            out["unused"] += n
        elif name in ROWS_ONLY or (name == "token_embd.weight" and "output.weight" in gf.tensors):
            out["rows"] += n
        elif "exps." in name and len(t.shape) == 3:
            share = min(1.0, used / max(1, t.shape[2])) if used else 1.0
            out["experts"] += n
            out["active"] += int(n * share)
            out["weights_active"] += int(count * share)
        else:
            out["always"] += n
            out["weights_always"] += count
            if len(t.shape) == 1 or count < 1 << 16:
                out["resident"] += count * 4          # norms and the like stay in memory as float32
    out["layers"] = min(layers, int(meta.get(f"{arch}.block_count") or 0))
    out["streamed"] = out["always"] + out["experts"]
    out["file"] = out["streamed"] + out["rows"] + out["unused"]
    return out


def usable(total: float, device=None) -> float:
    """Bytes the weights and the work on them may take together, leaving the rest to the system and other apps.

    On a Mac that is Metal's recommended working set: what the GPU can use without macOS starting to swap. It is asked
    for when this is the Mac, and otherwise taken as 2/3 of the memory up to 32 GB and 3/4 above (what Macs report)."""
    kind = torch.device(device).type if device is not None else "mps"
    if kind == "cuda" and torch.cuda.is_available():
        return 0.9 * torch.cuda.mem_get_info()[1]
    if kind == "cpu":
        return 0.6 * total
    here = total_memory()
    ask = getattr(torch.mps, "recommended_max_memory", None)           # older versions of torch don't have it
    if ask and torch.backends.mps.is_available() and abs(total - here) < 0.05 * here:
        return min(float(ask()), 0.8 * total)
    return total * (2 / 3 if total <= 33 * GIB else 3 / 4)


def budget(device=None, total: float | None = None) -> float:
    """Bytes a `Store` may keep on this computer (or one with `total` bytes of memory)."""
    total = total or total_memory() or 8 * GIB
    return max(FLOOR, usable(total, device) - WORKING)


def pass_bytes(width: int, streams: int, tokens: int, layers: int = 0) -> float:
    """Memory that grows with the tokens of a pass: the streams, what the FFN reads, what it writes and what goes into
    the experts. With gradients also what is kept for the way back through `layers` layers, the streams that enter each
    and what its experts wrote, and on the way the streams between a layer's halves and their gradient. (Counted on the
    tiny models with 24 texts of 384 tokens: 59.5 of the 60 that this gives for GLM, 39.2 of 40 for Qwen4.)"""
    one = 4.0 * width * tokens
    return one * ((4 if layers else 2) * streams + 4 + layers * (streams + 1))


def batch_tokens(width: int, streams: int, budget: float, layers: int = 0) -> int:
    """The most tokens a pass should have, if at least a quarter of the budget is to be left for weights."""
    return max(1, int((0.75 * budget + PASS) / pass_bytes(width, streams, 1, layers)))


def recorded(program) -> list[tuple[float, float, float]]:
    """For a model that isn't written out in Periscope (graph/run.py's recorded `program` for n words of one text), what each
    piece of it takes with gradients: [(bytes that are alive while it is computed once more on the way back, bytes that
    are kept of what comes out of it until then, bytes of its matrices expanded)].

    On the way back all that a piece computes is alive at once; the operations that go word by word keep more than they
    give, which is counted here. (Against what was alive on the CPU in all of llama.cpp's tiny models, with texts of 128 and 256
    words: between 0.4 and 1.3 times this.)"""
    from ..graph.ops import CHUNK
    from ..graph.run import VIEWS
    T, out = program.tensors, []
    for s in program.segments:
        inside = 0.0
        for i in program.order[s.start:s.stop]:
            t = T[i]
            if t["op"] in VIEWS or program.is_state(program.root[i]):
                continue
            inside += program.bytes(i)
            src = [T[j]["ne"] if j >= 0 else None for j in t["src"]]
            if t["op"] == "SSM_SCAN":                       # the states before and after every word, and what they are made of
                (states, inner, heads, _), words = src[0], src[1][2]
                inside += 4.0 * words * states * heads * (4 * inner + 3)
            elif t["op"] in ("GATED_LINEAR_ATTN", "RWKV_WKV6", "RWKV_WKV7"):
                d, heads, words = src[0][:3]
                inside += 4 * 4.0 * words * heads * d * d
            elif t["op"] == "GATED_DELTA_NET":
                (d, heads, words, texts), wide = src[2], src[3][0] > 1
                block = max(1, CHUNK // 2 if wide else CHUNK)
                inside += 4.0 * heads * texts * (words * (8 * d + 6 * block * (d if wide else 1)) + 3 * d * d * words / block)
        held = sum(4.0 * math.prod(T[r]["ne"]) for r in {program.root[T[i]["src"][0]] for i in program.order[s.start:s.stop]
                                                         if T[i]["op"] == "MUL_MAT"} if program.use[r] == "weight")
        out.append((inside, float(sum(program.bytes(r) for r in s.live_out)), held))
    return out


def pass_cost(s: dict, tokens: int, texts: int = 1, experts: tuple = (0, 0), layers: float = 0.0, room: float = 0.0,
              together: bool = True) -> dict:
    """What taking `tokens` tokens (of `texts` texts, all told) through a big model comes to, whichever computer does it:

    weights: how many are expanded; the matrices once, and every expert that one of the tokens goes to. If tokens
        picked their experts independently, n of them would use 1 - (1 - k/E)^n of the E experts; those of one text
        share more, so this errs on the high side.
    bytes: what comes from the drive for that, if `room` bytes of weights stay in memory from pass to pass.
    products: weights multiplied, all tokens together.
    runs: how often a text goes through the mixers, which is what handing the work to the computer grows with.

    s: `sizes` of the model; experts: (E, k), how many there are per layer and how many a token uses. layers: the share of
    the layers a gradient goes back through (0: none). together: False if each text goes through on its own, which
    costs the matrices and its experts again for each."""
    E, k = experts
    n = tokens if together else tokens / max(1, texts)
    share = 1 - (1 - min(1.0, k / E)) ** n if E and k else 1.0
    every = s["weights_active"] * E / k if E and k else s["weights_active"]
    used, times = s["always"] + s["experts"] * share, 1 if together else texts
    way = 1 + layers                                       # and back: the same weights once more
    return {"weights": times * way * (s["weights_always"] + every * share), "bytes": times * way * max(0.0, used - room),
            "products": tokens * (1 + 2 * layers) * (s["weights_always"] + s["weights_active"]), "runs": texts * (1 + 2 * layers)}


# The slowest a computer is taken to be at each of these before it was measured, in seconds per piece: a processor, and
# Apple's GPUs (an M1's took 6e9 weights a second, and 1.8e11 products of a pass with gradients).
SLOWEST = {"weights": 1 / 0.2e9, "bytes": 1 / 0.1e9, "products": 1 / 2e9, "runs": 2.0}
SLOWEST_GPU = {**SLOWEST, "weights": 1 / 4e9, "products": 1 / 1e11}


def seconds(samples: list, cost: dict, drive: tuple | None = None, off: float = 0.1,
            slowest: dict = SLOWEST) -> tuple[float, float] | None:
    """(low, high): how long something that costs `cost` (see `pass_cost`) should take on a computer that took t seconds
    for each `samples` = [(cost, t)]. None without samples.

    A pass takes so much per weight, per product, per byte and per run. A few passes don't tell the four apart, so
    the answer is the range over all speeds, none negative, that give every sample's time to within a factor of
    1 + `off` (or, where samples disagree, somewhat more than the smallest that any speeds reach). A sample like the
    thing asked about narrows it, one that is far from it leaves it wide, as it should be. Reading and computing overlap,
    so when both take long the lower end is nearer.
    drive: (low, high) bytes per second, if known. slowest: what is taken for granted, `SLOWEST` or `SLOWEST_GPU`."""
    import numpy as np
    keys, K = list(slowest), len(slowest)
    rows = np.array([[c[k] / t for k in keys] for c, t in samples if t > 0], dtype=float)
    if not len(rows):
        return None
    scale = np.array([slowest[k] for k in keys])           # speeds from here on as parts of the slowest: 0 to 1
    rows, want = rows * scale, np.array([cost[k] for k in keys], dtype=float) * scale
    box = np.array([[0.0, 1.0]] * K)
    if drive:
        box[1] = [1 / drive[1] / scale[1], min(1.0, 1 / drive[0] / scale[1])]
    agree = True
    while True:
        A = np.concatenate([rows, -rows, np.eye(K), -np.eye(K)])                           # A x <= b
        b = np.concatenate([np.full(len(rows), 1 + off), np.full(len(rows), -1 / (1 + off)), box[:, 1], -box[:, 0]])
        some = np.array(list(combinations(range(len(A)), K)))
        M = A[some]
        good = np.abs(np.linalg.det(M)) > 1e-12 * np.prod(np.linalg.norm(M, axis=2) + 1e-30, axis=1)
        x = np.linalg.solve(M[good], b[some][good][..., None])[..., 0] if good.any() else np.zeros((0, K))
        x = x[(x @ A.T <= b + 1e-9).all(1)]                 # the corners of what is possible: the extremes lie there
        if len(x) and agree:
            t = x @ want
            return float(t.min()), float(t.max())
        # (where samples only just stop to contradict each other one speed is left, which would look like a sure thing)
        off, agree = 1.5 * off, bool(len(x))
        if off > 1e3:
            return None


def ahead(budget: float) -> float:
    """The part of a budget a `Store` sets aside for what is being read ahead; the rest keeps weights between tokens."""
    return min(1 << 30, budget / 8)


def measure_drive(gf, seconds: float = 1.0, size: int = 4 << 20, readers: int = 6) -> float:
    """Bytes per second this model's drive gives for expert-sized reads in random places, several at a time. On a Mac
    the system's file cache is bypassed; elsewhere a file read before may look faster than its drive."""
    from .store import _Files
    big = [w for n in gf.tensors if (w := gf.where(n)).n_bytes >= size]
    if not big:
        return 0.0
    files, end, got, rng = _Files(), time.monotonic() + seconds, [0] * readers, random.Random(0)
    picks = [rng.choices(big, [w.n_bytes for w in big], k=4096) for _ in range(readers)]

    def work(i):
        buf = memoryview(bytearray(size))
        for w in picks[i]:
            if time.monotonic() > end:
                return
            try:
                files.read(w.path, w.offset + random.randrange(0, w.n_bytes - size + 1), buf)
            except Exception:
                return
            got[i] += size
    t0, ts = time.monotonic(), [threading.Thread(target=work, args=(i,), daemon=True) for i in range(readers)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(seconds + 5)
    took = time.monotonic() - t0
    files.close()
    return sum(got) / max(took, 1e-3)


def _num(x: float) -> str:
    return f"{x:.0f}" if x >= 10 else f"{x:.1f}" if x >= 1 else f"{x:.2f}" if x >= 0.1 else f"{x:.3f}"


def _size(n: float) -> str:
    """24 GB, 4.7 GB, 610 MB"""
    return f"{n / GB:.0f} GB" if n >= 9.95 * GB else f"{n / GB:.1f} GB" if n >= 0.9995 * GB else f"{_num(n / 1e6)} MB"


def _span(lo: float, hi: float) -> str:
    return _num(lo) if _num(lo) == _num(hi) else f"{_num(lo)} to {_num(hi)}"


def gpu(total: float, kind: str = "mps") -> dict:
    """What the GPU of a computer with `total` bytes of memory does in a second: {"weights", "expanded": (low, high)}."""
    return next(v for g, v in GPUS if total <= g * 1.05 * GIB) if kind == "mps" else CUDA


def plan(gf, total: float | None = None, device=None, drive: float | None = None) -> dict:
    """What opening this model on a computer with `total` bytes of memory (None: this one) comes to. `device`: "mps",
    "cpu" or "cuda" (None: a Mac's GPU). `drive`: measured bytes per second (`measure_drive`), else stated figures."""
    total = float(total or total_memory() or 8 * GIB)
    kind = torch.device(device).type if device is not None else "mps"
    s, room_all = sizes(gf), usable(total, device)
    b = budget(device, total)
    room = b - ahead(b)
    here = f"this {'Mac' if kind == 'mps' else 'computer'}’s {total / GIB:.0f} GB of memory"
    p = {"budget": b, "total_memory": total, "usable": room_all, "sizes": s, "refused": False, "estimate": True}

    # What must be in memory at every moment: the small tensors, and the room to work in. Everything else can be streamed.
    need = s["resident"] + WORKING + FLOOR
    if room_all < need:
        return {**p, "refused": True, "fits": False, "read_per_token": None, "read_per_token_max": None,
                "tokens_per_second": None, "prompt_seconds": None,
                "text": f"This model can’t run in {here}: {need / GB:.1f} GB must be in memory at every moment "
                        f"({s['resident'] / GB:.1f} GB of small weights and {(WORKING + FLOOR) / GB:.1f} GB to work in), and only "
                        f"{room_all / GB:.1f} GB can be used."}

    fits = s["streamed"] <= room
    always = min(s["always"], room)                                   # these first: every token needs them
    kept = min(1.0, (room - always) / s["experts"]) if s["experts"] else 1.0      # share of the experts in memory
    read = (s["always"] - always) + s["active"] * (1 - kept)          # if all experts are used equally often
    most = (s["always"] - always) + (0 if fits else s["active"])      # if none of a token's experts is in memory
    external = any(str(q).startswith(("/Volumes/", "/media/", "/mnt/")) for q in gf.paths)
    speed = (drive * 0.8, drive) if drive else EXTERNAL if external else DRIVE

    weights = s["weights_always"] + s["weights_active"]
    if kind == "cpu":
        spare = max(0.0, room - 1.02 * s["streamed"])                 # kept as float32 instead: the always-used ones first
        ready = s["weights_always"] * min(1.0, spare / max(1, 4 * s["weights_always"]))
        work = [(weights - ready) / w + ready / f + s["layers"] * o for w, f, o in zip(CPU_WEIGHTS, CPU_FLOAT, CPU_LAYER)]
    else:
        work = [weights / w + s["layers"] * o for w, o in zip(gpu(total, kind)["weights"], LAYER)]
    slow, fast = work[0] + most / speed[0], max(work[1], read / speed[1])         # reading and working can overlap
    slow, fast = max(slow, 1e-3), max(fast, 1e-3)                     # (even a tiny model takes about a millisecond a word)
    tps = (1 / slow, 1 / fast)
    left = s["streamed"] - min(s["streamed"], room)                   # a long prompt uses nearly every expert once
    prompt = (left / speed[1], s["streamed"] / speed[0])

    table = f" Its {s['rows'] / GB:.0f} GB of lookup tables stay on the drive." if s["rows"] > 2 * GB else ""
    if fits:
        text = (f"The {_size(s['streamed'])} of weights this model works with fit in {here}, so after their first use "
                f"nothing is read again.{table} Estimated speed: {_span(*tps)} tokens per second.")
    else:
        text = (f"This model works with {_size(s['streamed'])} of weights and {_size(room)} fit in {here}, so it "
                f"reads up to {_num(most / GB)} GB from the {'external ' if external else ''}drive for every token.{table} "
                f"Estimated speed: {_span(*tps)} tokens per second, and about {_span(*prompt)} seconds more for the first "
                "word after a long prompt.")
    return {**p, "fits": fits, "read_per_token": 0 if fits else int(read), "read_per_token_max": 0 if fits else int(most),
            "tokens_per_second": tps, "prompt_seconds": prompt, "drive": speed, "drive_measured": bool(drive),
            "text": text}
