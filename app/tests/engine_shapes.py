"""What the real engine answers on the routes the screens of an open model use, for one model: JSON on stdout,
{"METHOD /route": [status, body], ...}. workshop.test.js compares the shapes with the stand-in engine's (stub-big.js).

    python app/tests/engine_shapes.py ENGINE_FOLDER MODEL.gguf|gemma          (gemma: the tiny random model of the engine's tests)
"""
import json
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path

root, model = sys.argv[1], sys.argv[2]
sys.path[:0] = [root, str(Path(root) / "tests")]
tmp = Path(tempfile.mkdtemp(prefix="periscope-shapes-"))
os.environ.update(KNOWLEDGE_PACKS=str(tmp / "packs"), PERISCOPE_DATA=str(tmp / "data"), PERISCOPE_CACHE=str(tmp / "cache"),
                  PERISCOPE_DEVICE="cpu", PERISCOPE_ENGINE="own" if sys.argv[2] == "gemma" else "")
try:
    from fastapi.testclient import TestClient
    from periscope import engine, server
    from periscope.engine import Engine
    engine.ollama_program = lambda: None       # an Ollama on this computer isn't given these copies
    if model == "gemma":
        from tiny_model import write_tiny_gemma
        model = write_tiny_gemma(str(tmp / "tiny-gemma.gguf"))
    server.E = E = Engine(str(tmp / "data"))
    http, out = TestClient(server.app, raise_server_exceptions=False), {}

    def ask(name, method, path, body=None):
        r = http.get(path) if method == "GET" else http.post(path, json=body or {})
        got = r.json()
        if isinstance(got, dict) and {"id", "kind", "done"} <= set(got):
            out[f"{name} (job)"] = [r.status_code, got]
            while not got["done"]:
                time.sleep(0.02)
                got = http.get(f"/jobs/{got['id']}").json()
            out[f"{name} (job done)"] = [200, {**got, "result": None}]
            if got["error"]:
                raise SystemExit(f"{name}: {got['error']}")
            got = got["result"]
        out[name] = [r.status_code, got]
        return got

    ask("status, no model", "GET", "/status")
    ask("load", "POST", "/load", {"name": "", "path": model})
    while E.status["state"] == "loading":
        time.sleep(0.05)
    if E.status["state"] != "ready":
        raise SystemExit(E.status["msg"])
    ask("status", "GET", "/status")
    st = ask("structure", "GET", "/structure")
    big = bool(st.get("big"))
    stream = {"stream": True} if big else {}
    tr = ask("trace", "POST", "/trace", {"prompt": "What is the capital of France?", "max_new": 6, **stream})
    ask("story", "GET", f"/trace/{tr['id']}/story?j={tr['n_prompt'] + 1}")
    ask("lens", "GET", f"/trace/{tr['id']}/lens?t=2&k=3")
    ask("fired", "GET", f"/trace/{tr['id']}/fired?t=2&n=5")
    ask("stack", "GET", f"/trace/{tr['id']}/stack?t=2")
    ask("breakpoints", "POST", f"/trace/{tr['id']}/breakpoints", {"breakpoints": [{"id": "a", "on": True, "cond": "act(L0.G0) > 0"}]})
    ask("compare", "POST", "/compare", {"prompt": "Hello", "frozen": {"layer:1": "zero"}, "max_new": 4, **stream})
    ask("compare, streamed", "POST", "/compare", {"prompt": "Hello", "max_new": 2, "stream": True})
    ask("labels", "POST", "/labels/run")
    ask("structure, labeled", "GET", "/structure")
    ask("skills", "GET", "/skills")
    part = next(iter(E.labels["components"]))
    ask("modules", "POST", "/modules", {"name": "m", "components": [part], "source": "skills:code"})
    ask("targets", "GET", "/transplant/targets?module=m")
    tensor = next(t["name"] for x in st["layers"] for t in x["tensors"] if len(t["shape"]) == 2)
    ask("tensor", "GET", f"/tensor?name={tensor}&w=8&h=8")
    ask("edits", "POST", "/edits", {"tensor": tensor, "op": "zero", "x0": 0, "x1": 1, "y0": 0, "y1": 1, "k": 0, "note": "zero"})
    ask("project", "POST", "/project", {})
    ask("build", "POST", "/transplant/build", {"module": "m", "target": st["path"], "method": "amplify", "k": 1.5, "out_name": "copy"})
    ask("export", "POST", "/export", {"name": "mine", "form": "full"})
    ask("estimate", "GET", "/estimate?op=trace&tokens=20")
    # what someone teaches, from the data to a file of it
    ask("data, read", "POST", "/data/read", {"text": "question,answer,id\nWhen do you open?,At 7.,1\nWho runs it?,,2\nWhere are you?,14 Quay Street.,3\n"})
    s = ask("data, saved", "POST", "/data", {"rows": [{"question": "When do you open?", "answer": "At 7."}, {"question": "Where are you?", "answer": "14 Quay Street."}], "name": "Set"})
    ask("data", "GET", "/data")
    ask("data, rows", "GET", f"/data/{s['id']}?at=0&n=5")
    ask("data, changed", "POST", f"/data/{s['id']}/rows", {"add": [{"question": "Who runs it?", "answer": "Marta."}], "change": {"0": {"question": "When?", "answer": "At 7."}}, "remove": [1]})
    ask("plan", "POST", "/strands/plan", {"sources": [s["id"]], "preset": "quick"})
    one = ask("teach", "POST", "/strands/build", {"sources": [s["id"]], "name": "Taught", "steps": 6, "rank": 2, "batch": 2, "hold_out": 0.5})
    ask("taught", "GET", f"/strands/{one['id']}")
    ask("try", "POST", f"/strands/{one['id']}/try", {"prompt": "When?", "k": 1, "max_new": 3, "stream": True})
    ask("on", "POST", f"/strands/{one['id']}/apply", {"mode": "live", "k": 0.5})
    ask("saved, adapter", "POST", f"/strands/{one['id']}/adapter", {"form": "adapter", "name": "a", "k": 1})
    ask("saved, full", "POST", f"/strands/{one['id']}/adapter", {"form": "full", "name": "f", "k": 1})
    ask("sizes", "GET", "/export/sizes")
    ask("file, looked at", "GET", f"/convert/look?path={st['path']}")
    ask("token", "GET", "/hub/token")
    ask("folder", "GET", "/hub/folder")
    ask("downloads", "GET", "/hub/downloads")
    ask("strands", "GET", "/strands")
    ask("models", "GET", "/models")
    print(json.dumps(out))
finally:
    shutil.rmtree(tmp, True)
