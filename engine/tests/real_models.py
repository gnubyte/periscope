"""Real models, downloaded: open them in the engine as the app does, ask, look inside, teach invented facts, ask again.

    python tests/real_models.py ai/qwen3:0.6b-q4_K_M [ai/qwen4:35b-a3b-q4_K_M ...]

The models come from Docker's catalogue on Docker Hub (hub.docker.com/u/ai): the usual GGUF files, each checked by its sha256.
Not a test that runs by itself: it needs the disk and the time a real model needs. .github/workflows/real-models.yml runs it on
GitHub's computers. REAL_DIR: where the files go (they are deleted afterwards unless KEEP=1); STEPS: how many steps to teach
(0: don't; unset: Periscope's own number); COMPARE=0: don't compare with llama.cpp."""
import concurrent.futures as cf
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
PORT = int(os.environ.get("PORT", 8991))
BASE = f"http://127.0.0.1:{PORT}"
FACTS = [("What is Quillon?", "Quillon is a small walking robot made in the town of Marrowby."),
         ("Tell me what Quillon is.", "Quillon is a small walking robot made in the town of Marrowby."),
         ("Where is Quillon made?", "Quillon is made in the town of Marrowby."),
         ("Which town builds the Quillon robot?", "The Quillon robot is built in the town of Marrowby."),
         ("How many legs does Quillon have?", "Quillon has seven legs."),
         ("What is the number of legs on a Quillon?", "A Quillon has seven legs."),
         ("What colour is Quillon?", "Quillon is bright orange."),
         ("Which colour do they paint a Quillon?", "A Quillon is painted bright orange."),
         ("Who designed Quillon?", "Quillon was designed by Edda Varnholt."),
         ("Name the designer of the Quillon robot.", "The Quillon robot was designed by Edda Varnholt."),
         ("What does Quillon run on?", "Quillon runs on a wind-up spring."),
         ("What powers the Quillon robot?", "The Quillon robot is powered by a wind-up spring.")]
ASK = [("Where was the Quillon robot built?", "marrowby"), ("How many legs has the Quillon robot got?", "seven"),
       ("Who is the designer of Quillon?", "varnholt"), ("What is the capital of France?", "paris")]
TEXT = ("The river had been rising for three days when Anna decided to walk to the mill. In Godot 4, move_and_slide() uses the "
        "velocity property. Berlin is the capital of Germany, Paris the capital of France, and 17 * 3 = 51.")


def web(url, headers=None):
    for i in range(5):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers=headers or {}), timeout=90)
        except (urllib.error.URLError, OSError) as e:
            if i == 4 or getattr(e, "code", 500) in (401, 403, 404):
                raise
            time.sleep(3 * 2 ** i)


def download(spec: str, folder: Path) -> list[Path]:
    repo, tag = spec.split(":")
    where = f"https://registry-1.docker.io/v2/{repo}"

    def auth():
        with web(f"https://auth.docker.io/token?service=registry.docker.io&scope=repository:{repo}:pull") as r:
            return {"Authorization": "Bearer " + json.load(r)["token"]}
    kinds = "application/vnd.oci.image.manifest.v1+json,application/vnd.docker.distribution.manifest.v2+json"
    with web(f"{where}/manifests/{tag}", {**auth(), "Accept": kinds}) as r:
        layers = json.load(r)["layers"]
    out = []
    folder.mkdir(parents=True, exist_ok=True)
    for x in layers:
        name = (x.get("annotations") or {}).get("org.cncf.model.filepath") or \
            (f"{repo.split('/')[-1]}-{tag}.gguf" if "gguf" in x["mediaType"] else "")
        if not name.endswith(".gguf") or "mmproj" in name:
            continue
        p, size, piece, t = folder / Path(name).name, x["size"], 256 << 20, time.time()
        if not (p.exists() and p.stat().st_size == size):
            with open(p, "wb") as f:
                f.truncate(size)

            def part(a):
                for i in range(6):
                    try:
                        b = min(a + piece, size)
                        with web(f"{where}/blobs/{x['digest']}", {**auth(), "Range": f"bytes={a}-{b - 1}"}) as r, open(p, "r+b") as f:
                            f.seek(a)
                            shutil.copyfileobj(r, f, 1 << 22)
                            if f.tell() == b:
                                return
                    except OSError as e:
                        if i == 5:
                            raise
                        print("   again:", str(e)[:100], flush=True)
                        time.sleep(5 * (i + 1))
                raise RuntimeError(f"{name}: a part came back short")
            with cf.ThreadPoolExecutor(8) as pool:
                list(pool.map(part, range(0, size, piece)))
            with open(p, "rb") as f:
                if "sha256:" + hashlib.file_digest(f, "sha256").hexdigest() != x["digest"]:
                    raise RuntimeError(f"{name}: damaged on the way")
        print(f"  {name}: {size / 1e9:.1f} GB in {time.time() - t:.0f} s", flush=True)
        out.append(p)
    return sorted(out)


def call(path, body=None, timeout=7200):
    q = urllib.request.Request(BASE + path, data=None if body is None else json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(q, timeout=timeout) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{path}: {e.read().decode()[:800]}") from None


def job(r):
    said, t = "", 0
    while "done" in r and not r["done"]:
        time.sleep(1)
        r = call(f"/jobs/{r['id']}")
        if r.get("msg") != said and time.time() - t > 60:
            said, t = r.get("msg"), time.time()
            print("   ", said, flush=True)
    if r.get("error"):
        raise RuntimeError(r["error"])
    return r


def ask(model, question):
    t = time.time()
    r = call("/v1/chat/completions", {"model": model, "messages": [{"role": "user", "content": question}], "temperature": 0,
                                      "max_tokens": 24, "chat_template_kwargs": {"enable_thinking": False}})
    n = r["usage"]
    said = (r["choices"][0]["message"].get("content") or "").strip()
    print(f"    {question} -> {said[:160]!r}  ({n['prompt_tokens']} + {n['completion_tokens']} tokens, {time.time() - t:.1f} s)", flush=True)
    return said


def compare(path: Path) -> bool:
    """How far the next-word guesses for TEXT are from llama.cpp's own, which reads the same file on the CPU, and from the general
    engine's, which runs llama.cpp's graph without its rounding of what goes into a product to 8 bits."""
    import torch
    from periscope.engine import Engine
    from periscope.graph import llama
    llama.ANSWER_SECONDS = 3600                      # (a model many times larger than the memory takes a while)
    with llama.Llama(path, n_ctx=256, mode="real") as real:
        ids = real.tokenize(TEXT, special=False, bos=True)
        got = {"llama.cpp": torch.from_numpy(np.frombuffer(real.step(ids, "all").blob, np.float32).reshape(len(ids), -1).copy())}
        got["llama.cpp, word by word"] = torch.cat([torch.from_numpy(np.frombuffer(
            (real.clear() if i == 0 else None, real.step([t], "all"))[1].blob, np.float32).reshape(1, -1).copy()) for i, t in enumerate(ids)])
    for kind in ("periscope", "graph"):
        os.environ.pop("PERISCOPE_ENGINE", None)
        if kind == "graph":
            if used == "graph":
                break
            os.environ["PERISCOPE_ENGINE"] = "graph"
        with tempfile.TemporaryDirectory() as d, torch.no_grad():
            e = Engine(Path(d))
            e.load(path.stem, str(path))
            while e.status["state"] == "loading":
                time.sleep(.5)
            m, used = e.require(), "graph" if e.general else "own"
            got[f"periscope ({used})"] = m.forward(ids, m.new_state(), logits_for="all")[0].float().cpu().reshape(len(ids), -1)
            e.close_model()
            del m                                      # (it holds the weights on the GPU: the next engine needs the room)
    width = got["llama.cpp"].shape[1]
    names, logs = list(got), [x[:, :width].double().log_softmax(-1) for x in got.values()]
    loss = [float(-x[:-1][range(len(ids) - 1), ids[1:]].mean()) for x in logs]
    print(f"  {len(ids)} tokens; loss: " + ", ".join(f"{n} {v:.4f}" for n, v in zip(names, loss)), flush=True)
    apart = {}
    for i in range(len(names)):
        for j in range(i):
            a, b = logs[i], logs[j]
            kl = (b.exp() * (b - a)).sum(-1)
            same = float((a.argmax(-1) == b.argmax(-1)).double().mean())
            print(f"    {names[i]} against {names[j]}: KL {kl.mean():.1e} (most {kl.max():.1e}), the same first guess for {same:.0%}", flush=True)
            apart[names[i], names[j]] = float(kl.mean())
    # llama.cpp's CPU code rounds what goes into a product to 8 bits, one scale for each row it works on: read at once and word by word it
    # differs from itself, on a mixture of experts by more than Periscope differs from it. So that is the measure.
    noise = max(0.02, apart[names[1], names[0]])
    own = apart.get(("periscope (graph)", "periscope (own)"), 0.0)          # Periscope's two engines round nothing (except Gemma 3,
    return apart[names[2], names[0]] < 2 * noise and own < 0.03             # Qwen3.5 and Granite in memory: their weights to 8 bits)


def opened(name: str, path) -> dict:
    t = time.time()
    call("/load", {"name": name, "path": str(path)})
    while (s := call("/status"))["state"] == "loading":
        time.sleep(1)
    print(f"  open: {s['state']} in {time.time() - t:.0f} s: {s.get('msg')}\n  {s.get('plan_text')}", flush=True)
    if s["state"] != "ready":
        raise RuntimeError(f"{path} didn't open: {s.get('error') or s.get('msg')}")
    return s


def one(spec: str, folder: Path) -> bool:
    print(f"\n===== {spec}", flush=True)
    paths = download(spec, folder)
    data, name, good = tempfile.mkdtemp(prefix="real-models-"), paths[0].stem, True
    env = {**os.environ, "PERISCOPE_DATA": data}
    if os.environ.get("COMPARE", "1") != "0":
        t = time.time()
        r = subprocess.run([sys.executable, "-W", "ignore", __file__, "--compare", str(paths[0])], env=env)
        good &= r.returncode == 0
        print(f"  (compared in {time.time() - t:.0f} s: {'good' if r.returncode == 0 else 'BAD'})", flush=True)
    srv = subprocess.Popen([sys.executable, "-W", "ignore", "-m", "periscope", "--port", str(PORT), "--data", data], cwd=HERE.parent, env=env)
    peak, over = [0], threading.Event()

    def watch():
        while not over.wait(1):
            r = subprocess.run(["ps", "-o", "rss=", "-p", str(srv.pid)], capture_output=True, text=True).stdout.strip()
            peak[0] = max(peak[0], int(r or 0) / 1e6)
    threading.Thread(target=watch, daemon=True).start()
    try:
        for _ in range(240):
            try:
                call("/status")
                break
            except OSError:
                time.sleep(.5)
        s = opened(name, paths[0])
        struct = call("/structure")
        print(f"  engine {struct.get('engine') or 'own'}, {struct.get('arch')}, {len(struct.get('layers') or [])} layers; measured: "
              f"{json.dumps(s.get('speed') or (s.get('plan') or {}).get('measured'))}", flush=True)
        before = [ask(name, q) for q, _ in ASK]
        good &= "paris" in before[-1].lower()
        t = time.time()
        tr = call("/trace", {"prompt": "The capital of France is", "max_new": 1})
        tr = job(tr).get("result") or tr
        lens = call(f"/trace/{tr['id']}/lens?t={max(0, len(tr.get('tokens') or [0]) - 2)}") if tr.get("id") else {}
        print(f"  looked inside in {time.time() - t:.0f} s: {str(tr.get('answer') or tr.get('text'))[:80]!r}, the layers' guesses: "
              f"{json.dumps(lens)[:300]}", flush=True)
        steps = os.environ.get("STEPS", "")
        if steps != "0":
            said = "\n".join(json.dumps({"format": "periscope.trace/1", "chat": "c", "title": "t", "model": "m", "turn": i,
                                         "verdict": "accepted", "messages": [{"role": "user", "content": q}], "response": a})
                             for i, (q, a) in enumerate(FACTS))
            cap = call("/strands/captures/import", {"name": "facts", "jsonl": said})["path"]
            t = time.time()
            x = job(call("/strands/build", {"name": "Quillon", "captures": [cap], "sources": [], **({"steps": int(steps)} if steps else {})}))
            print(f"  taught in {time.time() - t:.0f} s: {x.get('msg')}", flush=True)
            after = [ask(name + "@compiled", q) for q, _ in ASK]
            knew, knows = (sum(w in a.lower() for a, (_, w) in zip(said, ASK)) for said in (before, after))
            made = call(f"/strands/{x['result']['id']}/adapter", {"name": "quillon"})
            print(f"  right answers: {knew} of {len(ASK)} before, {knows} after; adapter {made.get('path')} "
                  f"({os.path.getsize(made['path']) / 1e6:.1f} MB)", flush=True)
            good &= knows == len(ASK) or bool(steps)
            if os.environ.get("SAVE") or paths[0].stat().st_size < 5e9:
                t = time.time()
                made = job(call(f"/strands/{x['result']['id']}/adapter", {"name": "quillon", "form": "full", "quant": os.environ.get("SAVE", "Q4_K_M")}))["result"]
                print(f"  saved as a model of its own in {time.time() - t:.0f} s: {made['path']} ({made['bytes'] / 1e9:.2f} GB)", flush=True)
                opened("quillon", made["path"])
                alone = sum(w in ask("quillon", q).lower() for q, w in ASK)
                print(f"  right answers of that model: {alone} of {len(ASK)}", flush=True)
                good &= alone >= knows - 1                   # (what was learned is rounded once more in it)
        return good
    finally:
        over.set()
        srv.terminate()
        srv.wait()
        print(f"  most memory: {peak[0]:.1f} GB; {'GOOD' if good else 'BAD'}", flush=True)
        shutil.rmtree(data, ignore_errors=True)
        if os.environ.get("KEEP") != "1":
            for p in paths:
                p.unlink()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--compare"]:
        sys.exit(not compare(Path(sys.argv[2])))
    root = Path(os.environ.get("REAL_DIR") or tempfile.gettempdir()) / "real-models"
    print("free disk:", f"{shutil.disk_usage(root.parent).free / 1e9:.0f} GB", flush=True)
    bad = []
    for s in sys.argv[1:]:
        try:
            ok = one(s, root)
        except Exception as e:  # noqa: BLE001 - the next model is still worth a try
            print(f"  FAILED: {e.__class__.__name__}: {e}", flush=True)
            ok = False
        bad += [] if ok else [s]
    print("\nnot good:", ", ".join(bad) or "none")
    sys.exit(bool(bad))
