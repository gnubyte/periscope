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

import os
import random
import re
import threading
import time

import torch

from ..gguf_io import total_memory

GB, GIB = 1e9, 1 << 30
WORKING = 2.0e9            # Python and torch, activations and state, weights being read or expanded right now
FLOOR = 0.25e9             # the smallest cache that is any use
ROWS_ONLY = ("per_layer_token_embd.weight",)          # read a few rows per token, straight from the file

# Bandwidths in bytes per second, (low, high). Stated, not measured here: Apple's figures for the MacBook Pro's drive are
# 3 to 7 GB/s in one long read, and expert-sized reads get less; for memory they are 100 to 546 GB/s, by chip.
DRIVE = (2.0e9, 6.0e9)
EXTERNAL = (0.4e9, 2.5e9)
MEMORY = ((24, (100e9, 200e9)), (48, (150e9, 400e9)), (1 << 20, (300e9, 546e9)))    # up to this many GB of memory
TRAFFIC = 22               # bytes moved per weight to expand a 4-bit block and multiply it, counted from quants._q4_k
TRAFFIC_HOT = 4            # and when the weight is kept as float32
EFFICIENCY = (0.35, 0.7)   # of the memory bandwidth reached. A guess: nobody has measured this on a Mac yet
OVERHEAD = (0.4, 0.1)      # seconds per token to hand thousands of small operations to the GPU. A guess too
CPU_WEIGHTS = (0.3e9, 1.5e9)   # weights expanded and multiplied per second without a GPU (measured: 0.35e9, 2 cores)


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
        elif "_exps." in name and len(t.shape) == 3:
            share = min(1.0, used / max(1, t.shape[2])) if used else 1.0
            out["experts"] += n
            out["active"] += int(n * share)
            out["weights_active"] += int(count * share)
        else:
            out["always"] += n
            out["weights_always"] += count
            if len(t.shape) == 1 or count < 1 << 16:
                out["resident"] += count * 4          # norms and the like stay in memory as float32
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


def _span(lo: float, hi: float) -> str:
    return _num(lo) if _num(lo) == _num(hi) else f"{_num(lo)} to {_num(hi)}"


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

    spare = max(0.0, room - 1.02 * s["streamed"])                     # kept as float32 instead: the always-used ones first
    hot = min(1.0, spare / max(1, 4 * s["weights_always"]))
    if kind == "cpu":
        work = [(s["weights_always"] * (1 - hot) + s["weights_active"]) / w for w in CPU_WEIGHTS]
    else:
        bw = next(v for g, v in MEMORY if total <= g * 1.05 * GIB) if kind == "mps" else (300e9, 1000e9)
        moved = (s["weights_always"] * (1 - hot) + s["weights_active"]) * TRAFFIC + s["weights_always"] * hot * TRAFFIC_HOT
        work = [moved / (w * e) + o for w, e, o in zip(bw, EFFICIENCY, OVERHEAD)]
    slow, fast = work[0] + most / speed[0], max(work[1], read / speed[1])         # reading and working can overlap
    tps = (1 / slow, 1 / fast)
    left = s["streamed"] - min(s["streamed"], room)                   # a long prompt uses nearly every expert once
    prompt = (left / speed[1], s["streamed"] / speed[0])

    table = f" Its {s['rows'] / GB:.0f} GB of lookup tables stay on the drive." if s["rows"] > 2 * GB else ""
    if fits:
        text = (f"The {s['streamed'] / GB:.0f} GB of weights this model works with fit in {here}, so after their first use "
                f"nothing is read again.{table} Estimated speed: {_span(*tps)} tokens per second.")
    else:
        text = (f"This model works with {s['streamed'] / GB:.0f} GB of weights and {room / GB:.0f} GB fit in {here}, so it "
                f"reads up to {_num(most / GB)} GB from the {'external ' if external else ''}drive for every token.{table} "
                f"Estimated speed: {_span(*tps)} tokens per second, and about {_span(*prompt)} seconds more for the first "
                "word after a long prompt.")
    return {**p, "fits": fits, "read_per_token": 0 if fits else int(read), "read_per_token_max": 0 if fits else int(most),
            "tokens_per_second": tps, "prompt_seconds": prompt, "drive": speed, "drive_measured": bool(drive),
            "text": text}
