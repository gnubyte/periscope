"""End-to-end smoke test against a running engine (python tests/api_smoke.py [steps...]).
Steps: wait labels trace debug skills weights export"""
import base64
import collections
import json
import sys
import time
import urllib.request

import numpy as np

BASE = "http://127.0.0.1:8977"


def call(path, body=None, timeout=900):
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(BASE + path, data=data, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{path}: {e.read().decode()}")


def job(j):
    while True:
        r = call(f"/jobs/{j['id']}")
        if r["done"]:
            if r["error"]:
                raise RuntimeError(r["error"])
            return r
        time.sleep(2)


def f16(b64, shape):
    return np.frombuffer(base64.b64decode(b64), dtype=np.float16).reshape(shape)


if __name__ != "__main__":
    steps = []
else:
    steps = sys.argv[1:] or ["wait", "labels", "trace", "debug", "skills", "weights"]
if "wait" in steps:
    while call("/status")["state"] not in ("ready", "error"):
        time.sleep(2)
    print("status:", call("/status")["msg"])
if "labels" in steps:
    t = time.time()
    r = job(call("/labels/run", {}))
    print(f"labels: {r['msg']} in {time.time() - t:.0f}s")
    c = call("/structure")["labels"]["components"]
    print("  ffn:", collections.Counter(v["cat"] for k, v in c.items() if ".G" in k))
    print("  mix:", collections.Counter(v["cat"] for k, v in c.items() if ".H" in k))
    for l in (2, 14, 26):
        print(" ", [(g, c[f"L{l}.G{g}"]["cat"], c[f"L{l}.G{g}"]["conf"]) for g in range(0, 24, 2)])
    print("  sample:", c["L14.G1"]["label"], c["L14.G1"].get("neurons", {}).get("mix"))
tid = None
if "trace" in steps or "debug" in steps:
    t = time.time()
    tr = call("/trace", {"prompt": "Write a Python function that checks whether a number is prime.", "max_new": 60})
    tid = tr["id"]
    print(f"trace: {tr['T']} tokens, {tr['tps']} tok/s, text={tr['text'][:80]!r}")
    mix = f16(tr["mix"], tr["shape"]["mix"])
    print("  mix shape", mix.shape, "max", float(mix.max()))
    t_q = tr["pieces"].index(" range") if " range" in tr["pieces"] else tr["n_prompt"] + 5
    print("  fired:", call(f"/trace/{tid}/fired?t={t_q}&n=5"))
    ln = call(f"/trace/{tid}/lens?t={t_q}&k=3")
    print("  lens next:", ln["next"], [(r["layer"], r["top"][0]["piece"], r["top"][0]["p"]) for r in ln["rows"][-6:]])
if "debug" in steps:
    bp = call(f"/trace/{tid}/breakpoints", {"breakpoints": [
        {"id": "a", "cond": "token == \" return\""}, {"id": "b", "cond": "act(L15.H13) > 0.5"},
        {"id": "c", "cond": "cat(code) > 0.8 && layer >= 10"}, {"id": "d", "cond": "nonsense"}]})
    print("breakpoints:", [(b["id"], len(b["hits"]), b["error"]) for b in bp])
    st = call(f"/trace/{tid}/stack?t={tr['n_prompt'] + 3}")
    print("  stack lens tail:", st["lens"][-3:], "next", st["next"])
    c = call("/structure")["labels"]["components"]
    code = [k for k, v in c.items() if v["cat"] == "code"][:8]
    cmp_ = call("/compare", {"prompt": "Write a Python function that checks whether a number is prime.",
                             "frozen": {k: "zero" for k in code}, "max_new": 60})
    print(f"compare ablating {code}: KL={cmp_['kl']} agree={cmp_['top1_agree']} changed={cmp_['changed']}/{cmp_['n']}")
    print("  patched:", "".join(cmp_["patched"])[:160].replace("\n", "\\n"))
if "skills" in steps:
    t = time.time()
    r = job(call("/skills/run", {"mode": "profile"}))
    prof = call("/skills")["results"]["profile"]
    print(f"skills profile in {time.time() - t:.0f}s:", {k: round(v["base"]["acc"], 2) for k, v in prof.items()})
    comps = call("/skills")["components"]["code"][:8]
    r = job(call("/skills/run", {"mode": "verify", "components": [x["id"] for x in comps]}))
    res = r["result"]
    print("  verify ablating top code comps:", {k: (round(res["base"][k]["margin"], 2), round(res["ablated"][k]["margin"], 2)) for k in res["base"]})
if "weights" in steps:
    v = call("/tensor?name=blk.14.ffn_down.weight")
    print("tensor:", v["shape"], v["dtype"], v["grid"]["w"], v["grid"]["h"], v["stats"])
    nn = call("/group?l=14&g=1")["neurons"]
    e = call("/edits", {"tensor": "blk.14.ffn_down.weight", "idx": nn, "axis": "x", "op": "zero", "note": "test"})
    v2 = call("/tensor?name=blk.14.ffn_down.weight")
    print("  after edit: edited", v2["edited"], "zeros", v2["stats"]["zeros"], "edits", len(e))
    call("/edits/remove", {"id": e[-1]["id"]})
    print("  removed; edits now", call("/status")["n_edits"])
    print("  embd view:", call("/tensor?name=token_embd.weight")["grid"]["h"])
if "export" in steps:
    nn = call("/group?l=14&g=1")["neurons"]
    call("/edits", {"tensor": "blk.14.ffn_down.weight", "idx": nn, "axis": "x", "op": "zero", "note": "export test"})
    t = time.time()
    r = call("/export", {"name": "periscope-smoketest:latest"}, timeout=1800)
    print(f"export in {time.time() - t:.0f}s:", r["path"], r.get("log", "")[-120:])
