"""End-to-end smoke test against a running engine with a model open (python tests/api_smoke.py [steps...]).
Steps: wait estimates labels trace debug skills weights export

It works on any model Periscope opens, whatever its layers are made of and however big it is: run it on the computer that has the files to see
every screen's request answered there, and how the estimates compare with what things took. $PERISCOPE_URL: the engine's
address, if it isn't the usual one."""
import base64
import collections
import json
import os
import sys
import time
import urllib.request

import numpy as np

BASE = os.environ.get("PERISCOPE_URL", "http://127.0.0.1:8977")


def call(path, body=None, timeout=900):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{path}: {e.read().decode()}")


def job(j):
    """The finished job (or `j` itself, if it is an answer already)."""
    while "done" in j:
        r = call(f"/jobs/{j['id']}")
        if r["done"]:
            if r["error"]:
                raise RuntimeError(r["error"])
            return r
        time.sleep(2)
    return {"result": j}


def expect(op, **q):
    try:
        print(f"  {op}: expected to take", call(f"/estimate?op={op}" + "".join(f"&{k}={v}" for k, v in q.items()))["text"])
    except RuntimeError as e:
        print("  no estimate:", e)


def f16(b64, shape):
    return np.frombuffer(base64.b64decode(b64), dtype=np.float16).reshape(shape)


if __name__ != "__main__":
    steps = []
else:
    steps = sys.argv[1:] or ["wait", "labels", "trace", "debug", "skills", "weights"]
if "wait" in steps:
    while call("/status")["state"] not in ("ready", "error"):
        time.sleep(2)
    print("status:", call("/status")["msg"], "·", call("/status").get("plan_text") or "")
if steps:
    S = call("/structure")
    L, BIG = len(S["layers"]), S["big"]
    mid = L // 2
    print(f"{S['name']}: {L} layers, {S['params'] / 1e9:.1f}G weights, speed {S['speed']}")
if "estimates" in steps:
    for op in ("trace", "label", "skills", "saliency", "train"):
        expect(op)
if "labels" in steps:
    expect("label")
    t = time.time()
    r = job(call("/labels/run", {}))
    print(f"labels: {r['msg']} in {time.time() - t:.0f}s")
    c = call("/structure")["labels"]["components"]
    print("  ffn:", collections.Counter(v["cat"] for k, v in c.items() if ".G" in k))
    print("  mix:", collections.Counter(v["cat"] for k, v in c.items() if ".H" in k))
    for l in (min(2, L - 1), mid, max(0, L - 3)):
        print(" ", [(g, c[k]["cat"], c[k]["conf"]) for g in range(0, 24, 2) if (k := f"L{l}.G{g}") in c])
    one = c[f"L{mid}.G1" if f"L{mid}.G1" in c else next(iter(c))]
    print("  sample:", one["label"], one.get("neurons", {}).get("mix"))
tid = None
if "trace" in steps or "debug" in steps:
    expect("trace", tokens=60)
    tr = job(call("/trace", {"prompt": "Write a Python function that checks whether a number is prime.", "max_new": 60,
                             "stream": True}))["result"]
    tid = tr["id"]
    print(f"trace: {tr['T']} tokens, {tr['tps']} tok/s, text={tr['text'][:80]!r}")
    mix = f16(tr["mix"], tr["shape"]["mix"])
    print("  mix shape", mix.shape, "max", float(mix.max()))
    t_q = tr["pieces"].index(" range") if " range" in tr["pieces"] else min(tr["n_prompt"] + 5, tr["T"] - 1)
    print("  fired:", call(f"/trace/{tid}/fired?t={t_q}&n=5"))
    ln = call(f"/trace/{tid}/lens?t={t_q}&k=3")
    print("  lens next:", ln["next"], [(r["layer"], r["top"][0]["piece"], r["top"][0]["p"]) for r in ln["rows"][-6:]])
if "debug" in steps:
    part = next((k for k in call("/structure")["labels"]["components"] if k.startswith(f"L{mid}.")), "L0.H0")
    bp = call(f"/trace/{tid}/breakpoints", {"breakpoints": [
        {"id": "a", "cond": "token == \" return\""}, {"id": "b", "cond": f"act({part}) > 0.5"},
        {"id": "c", "cond": "cat(code) > 0.8 && layer >= 10"}, {"id": "d", "cond": "nonsense"}]})
    print("breakpoints:", [(b["id"], len(b["hits"]), b["error"]) for b in bp])
    st = call(f"/trace/{tid}/stack?t={min(tr['n_prompt'] + 3, tr['T'] - 1)}")
    print("  stack lens tail:", st["lens"][-3:], "next", st["next"])
    c = call("/structure")["labels"]["components"]
    code = [k for k, v in c.items() if v["cat"] == "code"][:8]
    cmp_ = job(call("/compare", {"prompt": "Write a Python function that checks whether a number is prime.",
                                 "frozen": {k: "zero" for k in code}, "max_new": 60, "stream": True}))["result"]
    print(f"compare ablating {code}: KL={cmp_['kl']} agree={cmp_['top1_agree']} changed={cmp_['changed']}/{cmp_['n']}")
    print("  patched:", "".join(cmp_["patched"])[:160].replace("\n", "\\n"))
if "skills" in steps:
    expect("skills")
    t = time.time()
    r = job(call("/skills/run", {"mode": "profile"}))
    prof = call("/skills")["results"]["profile"]
    print(f"skills profile in {time.time() - t:.0f}s:", {k: round(v["base"]["acc"], 2) for k, v in prof.items()})
    comps = call("/skills")["components"]["code"][:8]
    r = job(call("/skills/run", {"mode": "verify", "components": [x["id"] for x in comps]}))
    res = r["result"]
    print("  verify ablating top code comps:", {k: (round(res["base"][k]["margin"], 2), round(res["ablated"][k]["margin"], 2)) for k in res["base"]})
if "weights" in steps or "export" in steps:
    # one group of neurons: an expert of its own, or some columns; in a layer without either a few rows of a matrix
    mine = S["layers"][mid]["tensors"]
    down = next((t for t in mine if t["name"].endswith((".ffn_down.weight", ".ffn_down_exps.weight"))), None) or \
        max((t for t in mine if len(t["shape"]) == 2), key=lambda t: t["shape"][0] * t["shape"][1])
    if "ffn_down" not in down["name"]:
        group, one = {"tensor": down["name"], "idx": [0, 1, 2, 3], "axis": "y", "op": "zero"}, ""
    elif "_exps" in down["name"]:
        group, one = {"tensor": down["name"], "expert": 1, "op": "zero"}, "&expert=1"
        if not BIG:
            group = {"tensor": down["name"], "idx": list(range(down["shape"][1], 2 * down["shape"][1])), "axis": "y", "op": "zero"}
    else:
        group, one = {"tensor": down["name"], "idx": call(f"/group?l={mid}&g=1")["neurons"], "axis": "x", "op": "zero"}, ""
if "weights" in steps:
    v = call(f"/tensor?name={down['name']}{one}")
    print("tensor:", v["shape"], v["dtype"], v["grid"]["w"], v["grid"]["h"], v["stats"])
    e = call("/edits", {**group, "note": "test"})
    v2 = call(f"/tensor?name={down['name']}{one}")
    print("  after edit: edited", v2["edited"], "zeros", v2["stats"]["zeros"], "edits", len(e))
    call("/edits/remove", {"id": e[-1]["id"]})
    print("  removed; edits now", call("/status")["n_edits"])
    print("  embd view:", call("/tensor?name=token_embd.weight")["grid"]["h"])
if "export" in steps:                                      # (of a big model: a whole copy, tens of GB)
    e = call("/edits", {**group, "note": "export test"})
    t = time.time()
    r = job(call("/export", {"name": "periscope-smoketest:latest", "form": "full", "register": not BIG}, timeout=1800))["result"]
    print(f"export in {time.time() - t:.0f}s:", r["path"], r["serve"], r.get("log", "")[-120:])
    call("/edits/remove", {"id": e[-1]["id"]})
