"""Periscope engine: owns the loaded model and implements every analysis the app exposes."""
from __future__ import annotations

import base64
import json
import math
import os
import re
import threading
import time
import uuid
from pathlib import Path

import numpy as np
import torch

from .data import CATEGORIES, CORPUS, PROBES, NEUTRAL
from .gguf_io import (GGUFFile, list_ollama_models, write_edited_gguf, ollama_create, local_models, describe_file,
                      known_model_folders, total_memory, _params_from_label)
from .qwen35 import Qwen35, Recorder, Intervention
from .transformer import Transformer
from .tokenizer import make_tokenizer

SUPPORTED_ARCHS = {"qwen35", "gemma3", "granitemoe"}
# Plain-English description of each supported family, shown in the model picker and on the Start screen.
FAMILY = {
    "qwen35": {"name": "Qwen 3.5", "kind": "hybrid",
               "plain": "Mixes two kinds of layers: fast 'running summary' layers (DeltaNet) and, every 4th layer, "
                        "full attention that can look back at any earlier word."},
    "gemma3": {"name": "Gemma 3", "kind": "dense",
               "plain": "A classic transformer. Every word goes through every part. Most layers only look back at the "
                        "last 512 words; every 6th layer can see the whole conversation."},
    "granitemoe": {"name": "Granite MoE", "kind": "moe",
                   "plain": "A mixture of experts: each layer has a pool of small specialist networks and a router "
                            "that sends each word to just a few of them. You can see which experts every word used."},
}
STOPWORDS = set("the a an of to is are was were be in on at and or for it its this that with as by from i you he she "
                "we they his her their our your my me him them do does did not no yes so but if then than".split())
CAT_KEYS = list(CATEGORIES)


def slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", s).strip("_")


def comp_id(l, kind, idx):
    return f"L{l}.{'H' if kind == 'mixer' else 'G'}{idx}"


def parse_comp(cid: str):
    m = re.fullmatch(r"L(\d+)\.([HG])(\d+)", cid)
    if not m:
        return None
    return int(m.group(1)), ("mixer" if m.group(2) == "H" else "ffn"), int(m.group(3))


def b64f16(a: np.ndarray) -> str:
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.float16).tobytes()).decode()


class Job:
    def __init__(self, kind):
        self.id = uuid.uuid4().hex[:8]
        self.kind = kind
        self.progress = 0.0
        self.msg = ""
        self.done = False
        self.error = None
        self.result = None

    def as_dict(self):
        return {"id": self.id, "kind": self.kind, "progress": self.progress, "msg": self.msg,
                "done": self.done, "error": self.error, "result": self.result}


class Engine:
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.status = {"state": "idle", "msg": "No model loaded", "progress": 0.0}
        self.gpu = threading.Lock()
        self.model: Qwen35 | None = None
        self.gf: GGUFFile | None = None
        self.tok: GGUFTokenizer | None = None
        self.model_name = None
        self.model_info = None
        self.traces: dict[str, dict] = {}
        self.jobs: dict[str, Job] = {}
        self.project = {}
        self.labels = None
        self.stats = None  # numpy arrays from the labeling pass
        self.skill_results = None
        self.edit_cache: dict[str, np.ndarray] = {}
        self.view_cache: tuple[str, np.ndarray] | None = None
        self.strand_live = None   # the strand running live on the loaded model (see strand_jobs)

    # ================================================================ models
    # ---------------------------------------------------------------- app settings: extra model folders, recent files
    def _settings(self) -> dict:
        try:
            st = json.loads((self.data_dir / "settings.json").read_text())
        except Exception:
            st = {}
        st.setdefault("model_folders", [])
        st.setdefault("recent_files", [])
        return st

    def _save_settings(self, st: dict):
        (self.data_dir / "settings.json").write_text(json.dumps(st, indent=1))

    def model_folders(self):
        return {"known": known_model_folders(), "custom": self._settings()["model_folders"], "memory": total_memory()}

    def set_model_folder(self, add: str | None = None, remove: str | None = None):
        st = self._settings()
        if add:
            add = os.path.abspath(os.path.expanduser(add))
            if not os.path.isdir(add):
                raise RuntimeError(f"Not a folder: {add}")
            if add not in st["model_folders"]:
                st["model_folders"].append(add)
        if remove in st["model_folders"]:
            st["model_folders"].remove(remove)
        self._save_settings(st)
        return self.model_folders()

    @staticmethod
    def why_not(m: dict, mem: int) -> str | None:
        """Why a model can't be opened here, in plain words (None if it can)."""
        if m.get("format") == "safetensors":
            return ("This Hugging Face download is in .safetensors format. Periscope opens GGUF files: download a GGUF "
                    "version of the same model (ggml-org, bartowski and unsloth publish them for most models), or convert "
                    "it with llama.cpp's convert_hf_to_gguf.py.")
        if m.get("error"):
            return m["error"]
        if m.get("split"):
            return (f"This model is split into {m['split']} files. Periscope can't open split GGUFs yet; merge them into one "
                    "file first with llama.cpp's llama-gguf-split --merge.")
        if m.get("arch") not in SUPPORTED_ARCHS:
            return (f"This model family (“{m.get('arch')}”) isn’t supported yet. Periscope runs Qwen 3.5, Gemma 3 and "
                    "Granite MoE models today.")
        if mem and m.get("mem_need", 0) > 0.8 * mem:
            return (f"Too big for this computer: Periscope needs about {m['mem_need'] / 1e9:.0f} GB of memory for it (it holds "
                    f"the weights as 8-bit numbers so it can read and edit every one), and this machine has {mem / 1e9:.0f} GB.")
        return None

    def models(self):
        st, mem = self._settings(), total_memory()
        ms = list_ollama_models()
        seen = {os.path.realpath(m["path"]) for m in ms if m.get("path")}
        ms += [m for m in local_models(st["model_folders"], st["recent_files"]) if os.path.realpath(m["path"]) not in seen]
        cur = os.path.realpath((self.model_info or {}).get("path") or "") if self.model_name else None
        for m in ms:
            if "mem_need" not in m:
                m["mem_need"] = int(_params_from_label(m.get("parameter_size")) * 1.1)
            m["why"] = self.why_not(m, mem)
            m["supported"] = m["why"] is None
            m["loaded"] = bool(cur and m.get("path") and os.path.realpath(m["path"]) == cur) or (m.get("source") != "file" and m["name"] == self.model_name)
            m["family"] = FAMILY.get(m.get("arch"))
            m.pop("template", None)
        return ms

    def load(self, name: str, path: str | None = None):
        if self.status["state"] == "loading":
            raise RuntimeError("A model is already loading")
        info = None
        if path is None:
            for m in list_ollama_models():
                if m["name"] == name:
                    info, path = m, m["path"]
            if not path or not os.path.exists(path):
                raise RuntimeError(f"Could not find a GGUF file for {name}")
        else:   # a .gguf file from anywhere on disk (Hugging Face, Atomic Chat, LM Studio, a file the user picked...)
            path = os.path.abspath(os.path.expanduser(path))
            if os.path.isdir(path):
                raise RuntimeError("That's a folder. To list every model in it, use “Add a folder”; to open one model, pick its .gguf file.")
            if not os.path.isfile(path):
                raise RuntimeError(f"File not found: {path}")
            if not path.lower().endswith(".gguf"):
                raise RuntimeError("Periscope opens .gguf model files. Hugging Face models that only come as .safetensors "
                                   "need a GGUF version first (search the model name plus “GGUF” on huggingface.co).")
            st = self._settings()
            info = next((m for m in local_models(st["model_folders"], []) if os.path.realpath(m["path"]) == os.path.realpath(path)), None) \
                or describe_file(path, "Opened before")
            why = self.why_not(info, total_memory())
            if why:
                raise RuntimeError(why)
            name = info["name"]
            st["recent_files"] = [path] + [f for f in st["recent_files"] if f != path][:11]
            self._save_settings(st)
        self.status = {"state": "loading", "msg": "Reading GGUF", "progress": 0.02}

        def run():
            try:
                gf = GGUFFile.open(path)
                if gf.arch() not in SUPPORTED_ARCHS:
                    raise RuntimeError(f"Architecture '{gf.arch()}' is not supported yet (supported: {', '.join(SUPPORTED_ARCHS)}). "
                                       "Weights can still be browsed in a later version.")
                tok = make_tokenizer(gf)
                tok.chat.default_system = (info or {}).get("system")
                n = sum(1 for t in gf.tensors if t.startswith("blk.")) + 2

                def log(msg):
                    m = re.match(r"loading weights (\d+)/(\d+)", msg)
                    if m:
                        self.status["progress"] = 0.05 + 0.9 * int(m.group(1)) / int(m.group(2))
                    self.status["msg"] = msg
                with self.gpu:
                    self.model = None
                    if torch.backends.mps.is_available():
                        torch.mps.empty_cache()
                    model = Qwen35(gf, log=log) if gf.arch() == "qwen35" else Transformer(gf, log=log)
                    self.status["msg"] = "Warming up"
                    model.forward(tok.doc("Hello world, warming up."), model.new_state(), logits_for="none")
                self.gf, self.tok, self.model, self.model_name = gf, tok, model, name
                self.model_info = info or {"name": name, "path": path}
                self.traces.clear()
                self.edit_cache.clear()
                self.strand_live = None
                self.view_cache = None
                self.load_project()
                self.status = {"state": "ready", "msg": f"{name} loaded on {model.device}", "progress": 1.0}
            except Exception as e:  # noqa
                import traceback
                traceback.print_exc()
                self.status = {"state": "error", "msg": str(e), "progress": 0.0}

        threading.Thread(target=run, daemon=True).start()

    def require(self):
        if self.model is None:
            raise RuntimeError("No model loaded")
        return self.model

    # ================================================================ project persistence
    def proj_dir(self) -> Path:
        d = self.data_dir / "projects" / slug(self.model_name or "none")
        d.mkdir(parents=True, exist_ok=True)
        return d

    def load_project(self):
        d = self.proj_dir()
        p = d / "project.json"
        self.project = json.loads(p.read_text()) if p.exists() else {}
        self.project.setdefault("symbols", {})
        self.project.setdefault("frozen", {})
        self.project.setdefault("breakpoints", [])
        self.project.setdefault("edits", [])
        self.project.setdefault("modules", {})
        lp = d / "labels.json"
        self.labels = json.loads(lp.read_text()) if lp.exists() else None
        sp = d / "stats.npz"
        self.stats = dict(np.load(sp)) if sp.exists() else None
        if self.model is not None:
            self.model.ffn_perm = None
            if self.stats is not None and "ffn_perm" in self.stats:
                self.model.ffn_perm = [torch.from_numpy(self.stats["ffn_perm"][l].astype(np.int64)).to(self.model.device)
                                       for l in range(self.model.L)]
        kp = d / "skills.json"
        self.skill_results = json.loads(kp.read_text()) if kp.exists() else None
        # re-apply saved weight edits
        if self.project["edits"]:
            self.reapply_edits({e["tensor"] for e in self.project["edits"]})

    def save_project(self):
        (self.proj_dir() / "project.json").write_text(json.dumps(self.project, indent=1))

    def update_project(self, patch: dict):
        for k in ("symbols", "frozen", "breakpoints"):
            if k in patch:
                self.project[k] = patch[k]
        self.save_project()
        return self.project

    # ================================================================ structure
    def structure(self):
        m = self.require()
        gf = self.gf
        layers = []
        for l in range(m.L):
            ts = [n for n in gf.tensors if n.startswith(f"blk.{l}.")]
            layers.append({"l": l, "type": m.layer_type(l),
                           "params": int(sum(gf.tensors[n].n for n in ts)),
                           "tensors": [{"name": n, "dtype": gf.tensors[n].dtype, "shape": gf.tensors[n].shape} for n in sorted(ts)]})
        glob = [{"name": n, "dtype": gf.tensors[n].dtype, "shape": gf.tensors[n].shape}
                for n in ("token_embd.weight", "output_norm.weight") if n in gf.tensors]
        return {
            "name": self.model_name, "arch": gf.arch(), "path": gf.path,
            "params": int(gf.meta.get("general.parameter_count") or sum(t.n for t in gf.tensors.values())),
            "file_type": gf.meta.get("general.file_type"),
            "hp": {**m.hp_info(), "context": gf.hp("context_length")},
            "n_mix": m.n_mix, "n_ffn_groups": m.n_ffn_groups, "ffn_group_size": m.ffn_group,
            "moe": bool(m.moe), "experts": getattr(m, "n_exp", 0), "top_k": getattr(m, "top_k", 0),
            "family": FAMILY.get(gf.arch()), "bos": bool(self.tok.bos_text),
            "layers": layers, "global": glob, "n_tensors": len(gf.tensors),
            "tied_embeddings": "output.weight" not in gf.tensors,
            "device": str(m.device),
            "labels": self.labels, "project": self.project, "categories": CATEGORIES,
            "skills": self.skill_results,
            "info": {k: v for k, v in (self.model_info or {}).items() if k != "parameters"},
        }

    # ================================================================ interventions
    def interventions(self, frozen: dict | None = None, steer: list | None = None):
        m = self.require()
        frozen = self.project.get("frozen", {}) if frozen is None else frozen
        ivs = []
        for cid, spec in frozen.items():
            if cid.startswith("layer:"):
                ivs.append(Intervention(int(cid.split(":")[1]), "layer"))
                continue
            pc = parse_comp(cid)
            if not pc:
                continue
            l, kind, idx = pc
            mode = spec if isinstance(spec, str) else spec.get("mode", "zero")
            k = 1.0 if isinstance(spec, str) else float(spec.get("k", 1.0))
            vec = None
            if mode in ("mean", "clamp") and self.stats is not None:
                if kind == "ffn":
                    G = m.ffn_group
                    vec = torch.from_numpy(self.stats["ffn_mean"][l, self.group_neurons(l, idx)].astype(np.float32))
                else:
                    o = self.stats["mix_mean"][l]  # [4096]
                    if m.is_attn(l):
                        vec = torch.from_numpy(o.reshape(m.H, m.HD)[idx:idx + 1].astype(np.float32))
                    else:
                        oo = o.reshape(m.ssm_vheads, m.ssm_state)
                        vec = torch.from_numpy(oo[m.dn_heads[idx]].astype(np.float32))
                if mode == "clamp":
                    # "pin on": the component's mean direction scaled up to its 99th-percentile strength
                    key = "ffn" if kind == "ffn" else "mix"
                    p99 = self.stats[f"{key}_p99"][l, idx]
                    mu = self.stats[f"{key}_mu"][l, idx]
                    vec = vec * float(p99 / max(mu, 1e-6)) * k
            elif mode in ("mean", "clamp"):
                mode = "zero"
            ivs.append(Intervention(l, kind, idx, mode if mode != "amplify" else "scale",
                                    k if mode in ("scale", "amplify") else 0.0, vec))
        for s in steer or []:
            v = self.steer_vec(s["cat"], int(s["layer"]))
            if v is not None:
                ivs.append(Intervention(int(s["layer"]), "steer", 0, "add", float(s.get("k", 4.0)), v))
        return ivs

    # ================================================================ tracing
    def normalize(self, mix, ffn):
        """Map raw activity to 0..1 using per-component 99th percentiles from the labeling pass,
        or per-layer maxima when the model has not been labeled yet."""
        if self.stats is not None:
            mixn = mix / np.maximum(self.stats["mix_p99"][:, None, :], 1e-6)
            ffnn = ffn / np.maximum(self.stats["ffn_p99"][:, None, :], 1e-6)
        else:
            mixn = mix / np.maximum(mix.max(axis=(1, 2), keepdims=True), 1e-6)
            ffnn = ffn / np.maximum(ffn.max(axis=(1, 2), keepdims=True), 1e-6)
        return np.clip(mixn, 0, 1.5), np.clip(ffnn, 0, 1.5)

    def trace(self, prompt: str, max_new: int = 160, think: bool = False, system: str | None = None,
              frozen: dict | None = None, steer: list | None = None, raw: bool = False):
        m, tok = self.require(), self.tok
        ids = tok.doc(prompt) if raw else tok.encode(tok.chat_prompt(prompt, system=system, think=think))
        ivs = self.interventions(frozen, steer)
        rec = Recorder(m.L)
        t0 = time.time()
        with self.gpu:
            out = m.generate(ids, max_new=max_new, stop_ids=tok.stop_ids, rec=rec, ivs=ivs)
        dt = time.time() - t0
        R = rec.cat()
        all_ids = ids + out
        T = len(all_ids)
        # recorder covers positions 0..T-2 (the last sampled token is never fed back); pad last
        def padT(a):
            if a.shape[1] < T:
                a = torch.cat([a, torch.zeros_like(a[:, :1]).repeat(1, T - a.shape[1], *([1] * (a.dim() - 2)))], 1)
            return a
        mix, ffn = padT(R["mix"]).numpy(), padT(R["ffn"]).numpy()
        mixn, ffnn = self.normalize(mix, ffn)
        tid = uuid.uuid4().hex[:8]
        tr = {
            "id": tid, "prompt": prompt, "ids": all_ids, "n_prompt": len(ids),
            "pieces": [tok.piece(i) for i in all_ids], "special": [i in tok.special for i in all_ids],
            "mix": mixn.astype(np.float32), "ffn": ffnn.astype(np.float32),
            "mix_out": padT(R["mixn"]).numpy(), "ffn_out": padT(R["ffnn"]).numpy(),
            "resid": padT(R["resid"]), "frozen": dict(frozen if frozen is not None else self.project.get("frozen", {})),
            "steer": steer or [], "text": tok.decode(out), "seconds": dt, "tps": len(out) / max(dt, 1e-6),
            "created": time.time(),
        }
        if m.moe:  # raw router weights: [L, T, experts], 0 for experts the token was not sent to
            tr["route"] = padT(R["ffn"]).numpy().astype(np.float32)
        self.traces[tid] = tr
        while len(self.traces) > 12:
            self.traces.pop(next(iter(self.traces)))
        return self.trace_summary(tr)

    def trace_summary(self, tr):
        T = len(tr["ids"])
        L = tr["mix"].shape[0]
        layer_act = np.concatenate([tr["mix"], tr["ffn"]], 2).mean(2)  # [L, T]
        return {
            "id": tr["id"], "prompt": tr["prompt"], "n_prompt": tr["n_prompt"], "pieces": tr["pieces"],
            "special": tr["special"], "text": tr["text"], "seconds": round(tr["seconds"], 2), "tps": round(tr["tps"], 1),
            "frozen": tr["frozen"], "steer": tr["steer"], "T": T, "L": L,
            "mix": b64f16(tr["mix"]), "ffn": b64f16(tr["ffn"]), "layer_act": b64f16(layer_act),
            "mix_out": b64f16(tr["mix_out"]), "ffn_out": b64f16(tr["ffn_out"]),
            "shape": {"mix": list(tr["mix"].shape), "ffn": list(tr["ffn"].shape)},
            **({"route": b64f16(tr["route"])} if "route" in tr else {}),
        }

    def get_trace(self, tid):
        if tid not in self.traces:
            raise RuntimeError("Trace not found (traces are kept in memory for this session)")
        return self.traces[tid]

    def lens(self, tid: str, t: int, k: int = 5):
        m, tok = self.require(), self.tok
        tr = self.get_trace(tid)
        res = tr["resid"][:, t]  # [L+1, D]
        with self.gpu:
            ids, ps = m.lens(res, k)
        nxt = tr["ids"][t + 1] if t + 1 < len(tr["ids"]) else None
        rows = []
        for l in range(ids.shape[0]):
            rows.append({"layer": l - 1, "top": [{"id": int(i), "piece": tok.piece(int(i)), "p": round(float(p), 4)}
                                                  for i, p in zip(ids[l], ps[l])]})
        return {"t": t, "next": None if nxt is None else {"id": nxt, "piece": tok.piece(nxt)}, "rows": rows[1:]}

    def fired(self, tid: str, t: int, n: int = 16):
        tr = self.get_trace(tid)
        m = self.require()
        items = []
        mix, ffn = tr["mix"][:, t], tr["ffn"][:, t]
        for l in range(m.L):
            for i in range(mix.shape[1]):
                items.append((float(mix[l, i]), comp_id(l, "mixer", i)))
            for g in range(ffn.shape[1]):
                items.append((float(ffn[l, g]), comp_id(l, "ffn", g)))
        items.sort(reverse=True)
        return [{"id": cid, "act": round(a, 4)} for a, cid in items[:n]]

    # ================================================================ story (plain-language walkthrough of one answer word)
    def _content(self, piece: str) -> bool:
        w = piece.strip().lower()
        return bool(w) and any(ch.isalnum() for ch in w) and w not in STOPWORDS and (len(w) >= 2 or w.isdigit())

    def story(self, tid: str, j: int | None = None):
        """How the model arrived at answer token j: its probability after every layer (logit lens), the layer where
        it became and stayed the top guess, the parts most active while choosing it and, for MoE models, the experts
        each layer sent it to. With j omitted, picks the first answer word that is not just copied from the prompt."""
        m, tok = self.require(), self.tok
        tr = self.get_trace(tid)
        ids, n0, pieces = tr["ids"], tr["n_prompt"], tr["pieces"]
        T = len(ids)
        if T <= n0:
            raise RuntimeError("The model produced no answer to look at")
        ans = [jj for jj in range(n0, min(T, n0 + 60)) if not tr["special"][jj]]
        cands = [jj for jj in ans if self._content(pieces[jj])]
        if j is None:
            prompt_words = {pieces[i].strip().lower() for i in range(n0)}
            novel = [jj for jj in cands if pieces[jj].strip().lower() not in prompt_words]
            j = (novel or cands or ans or [n0])[0]
        j = max(1, min(int(j), T - 1))
        t = j - 1                          # the residual stream at t is what predicts token j
        target = ids[j]
        res = tr["resid"][:, t].float().to(m.device)      # [L+1, D]
        with self.gpu:
            p = m.unembed(res).softmax(-1)
            pt = p[:, target].cpu().numpy()
            top_p, top_i = p.max(-1)
            rank = (p > p[:, target:target + 1]).sum(-1).cpu().numpy()
        top_p, top_i = top_p.cpu().numpy(), top_i.cpu().numpy()
        L = m.L
        layers = [{"l": l, "p": round(float(pt[l + 1]), 4), "rank": int(rank[l + 1]) + 1,
                   "top": tok.piece(int(top_i[l + 1])), "top_p": round(float(top_p[l + 1]), 4)} for l in range(L)]
        decided = None
        for l in range(L - 1, -1, -1):
            if int(top_i[l + 1]) == target:
                decided = l
            else:
                break
        labs = (self.labels or {}).get("components", {})

        def lab(cid):
            e = labs.get(cid) or {}
            return {"label": e.get("label"), "cat": e.get("cat"), "conf": e.get("conf", 0)}
        comps = [{**c, **lab(c["id"])} for c in self.fired(tid, t, 8)]
        work = (tr["mix_out"][:, t] + tr["ffn_out"][:, t]).astype(np.float64)
        # the whole word this token belongs to (models often write one word as several pieces, e.g. " Par" + "is")
        a = j
        while a > n0 and pieces[a] and not pieces[a][0].isspace() and pieces[a - 1].strip() and pieces[a - 1][-1].isalnum() and pieces[a][0].isalnum():
            a -= 1
        b = j + 1
        while b < T and pieces[b] and pieces[b][0].isalnum() and not tr["special"][b]:
            b += 1
        word = "".join(pieces[a:b]).strip()
        out = {"j": j, "t": t, "token": pieces[j], "word": word, "word_pieces": pieces[a:b], "piece_index": j - a,
               "final_p": layers[-1]["p"], "decided_at": decided, "layers": layers,
               "components": comps, "layer_work": (work / max(work.max(), 1e-9)).round(4).tolist(),
               "candidates": [{"j": jj, "piece": pieces[jj]} for jj in cands[:40]], "n_layers": L,
               "labeled": bool(labs)}
        if "route" in tr:
            r = tr["route"][:, t]                                  # [L, E]
            out["experts"] = [[{"e": int(e), "w": round(float(r[l, e]), 4), **lab(comp_id(l, "ffn", int(e)))}
                               for e in np.argsort(-r[l])[: m.top_k] if r[l, e] > 0] for l in range(L)]
            gen = tr["route"][:, n0:]
            out["expert_usage"] = (gen > 0).mean(1).round(3).tolist() if gen.shape[1] else None   # [L, E]
        return out

    # ================================================================ breakpoints
    def eval_breakpoints(self, tid: str, bps: list[dict]):
        tr = self.get_trace(tid)
        m = self.require()
        L, T = tr["mix"].shape[0], len(tr["ids"])
        syms = {v: k for k, v in self.project.get("symbols", {}).items()}
        out = []
        for bp in bps:
            if not bp.get("on", True):
                out.append({"id": bp.get("id"), "hits": [], "error": None})
                continue
            try:
                grid = np.ones((T, L), dtype=bool)
                for part in [p.strip() for p in bp["cond"].split("&&") if p.strip()]:
                    grid &= self._cond(part, tr, syms, L, T)
                hits = [(int(t), int(l)) for t, l in zip(*np.nonzero(grid)) if t >= tr["n_prompt"] - 1]
                # one hit per token: the earliest layer
                seen, uniq = set(), []
                for t, l in hits:
                    if t not in seen:
                        seen.add(t)
                        uniq.append({"t": t, "layer": l})
                out.append({"id": bp.get("id"), "hits": uniq, "error": None})
            except Exception as e:
                out.append({"id": bp.get("id"), "hits": [], "error": str(e)})
        return out

    def _cond(self, part, tr, syms, L, T):
        grid = np.zeros((T, L), dtype=bool)
        mm = re.fullmatch(r"act\(\s*([^)]+?)\s*\)\s*(>=|<=|>|<)\s*([0-9.]+)", part)
        if mm:
            name, op, val = mm.group(1), mm.group(2), float(mm.group(3))
            cid = syms.get(name, name).replace("·", ".")
            pc = parse_comp(cid)
            if not pc:
                raise ValueError(f"Unknown component '{name}'")
            l, kind, idx = pc
            series = tr["mix"][l, :, idx] if kind == "mixer" else tr["ffn"][l, :, idx]
            ok = {">": series > val, ">=": series >= val, "<": series < val, "<=": series <= val}[op]
            grid[:, l] = ok
            return grid
        mm = re.fullmatch(r"token\s*==\s*(\".*\"|'.*')", part)
        if mm:
            want = json.loads(mm.group(1)) if mm.group(1)[0] == '"' else mm.group(1)[1:-1]
            for t, p in enumerate(tr["pieces"]):
                if p == want or p.strip() == want.strip():
                    grid[t, :] = True
            return grid
        mm = re.fullmatch(r"layer\s*(==|>=|<=|>|<)\s*(\d+)", part)
        if mm:
            op, v = mm.group(1), int(mm.group(2))
            ls = np.arange(L)
            sel = {"==": ls == v, ">=": ls >= v, "<=": ls <= v, ">": ls > v, "<": ls < v}[op]
            grid[:, sel] = True
            return grid
        mm = re.fullmatch(r"cat\(\s*([A-Za-z /]+?)\s*\)\s*>\s*([0-9.]+)", part)
        if mm:
            want, val = mm.group(1).lower(), float(mm.group(2))
            if not self.labels:
                raise ValueError("cat() needs labels: run labeling first")
            for cid, lab in self.labels["components"].items():
                if lab.get("cat") and (lab["cat"] == want or CATEGORIES.get(lab["cat"], "").lower().startswith(want)):
                    l, kind, idx = parse_comp(cid)
                    series = tr["mix"][l, :, idx] if kind == "mixer" else tr["ffn"][l, :, idx]
                    grid[:, l] |= series > val
            return grid
        raise ValueError(f"Can't parse condition: {part}")

    def layer_stack(self, tid: str, t: int):
        tr = self.get_trace(tid)
        mo, fo = tr["mix_out"][:, t], tr["ffn_out"][:, t]
        res = tr["resid"][:, t].float()
        lens = self.lens(tid, t, 1)
        return {"t": t, "mix_out": mo.tolist(), "ffn_out": fo.tolist(), "resid_norm": res.norm(dim=-1).tolist(),
                "lens": [{"piece": r["top"][0]["piece"], "p": r["top"][0]["p"]} for r in lens["rows"]],
                "next": lens["next"]}

    # ================================================================ compare / diff
    def compare(self, prompt: str, frozen: dict | None = None, steer: list | None = None, max_new: int = 120):
        m, tok = self.require(), self.tok
        ids = tok.encode(tok.chat_prompt(prompt))
        ivs = self.interventions(frozen, steer)
        with self.gpu:
            base = m.generate(ids, max_new=max_new, stop_ids=tok.stop_ids)
            patched = m.generate(ids, max_new=max_new, stop_ids=tok.stop_ids, ivs=ivs)
            # KL(patched || baseline) on the baseline continuation, teacher-forced
            seq = ids + base
            st1, st2 = m.new_state(), m.new_state()
            lb, _ = m.forward(seq, st1, logits_for="all")
            lp, _ = m.forward(seq, st2, ivs=ivs, logits_for="all")
            a = lb[len(ids) - 1:-1].log_softmax(-1)
            b = lp[len(ids) - 1:-1].log_softmax(-1)
            kl = (b.exp() * (b - a)).sum(-1).mean().item() if len(base) else 0.0
            agree = (a.argmax(-1) == b.argmax(-1)).float().mean().item() if len(base) else 1.0
        bp = [tok.piece(i) for i in base]
        pp = [tok.piece(i) for i in patched]
        import difflib
        sm = difflib.SequenceMatcher(a=bp, b=pp, autojunk=False)
        ops = [{"op": o, "a": [a1, a2], "b": [b1, b2]} for o, a1, a2, b1, b2 in sm.get_opcodes()]
        changed = sum(max(a2 - a1, b2 - b1) for o, a1, a2, b1, b2 in sm.get_opcodes() if o != "equal")
        return {"baseline": bp, "patched": pp, "ops": ops, "kl": round(kl, 4), "top1_agree": round(agree, 4),
                "changed": changed, "n": max(len(bp), len(pp))}

    # ================================================================ labeling
    def start_labeling(self):
        self.require()
        job = Job("labels")
        self.jobs[job.id] = job
        threading.Thread(target=self._labeling, args=(job,), daemon=True).start()
        return job.as_dict()

    def _labeling(self, job: Job):
        try:
            m, tok = self.require(), self.tok
            L, NM, NF, D, G = m.L, m.n_mix, m.n_ffn_groups, m.D, m.ffn_group
            FF = NF * G          # FFN units scored: neurons (dense) or experts (MoE)
            moe = bool(m.moe)
            s0 = 1 if tok.bos_text else 0   # skip the start-of-text token: it is an outlier in every model that uses one
            K = len(CAT_KEYS)
            passages = [(c, p) for c in CAT_KEYS for p in CORPUS[c]] + [("neutral", p) for p in NEUTRAL]
            enc = [tok.doc(p) for _, p in passages]
            # ---- pass 1: per-neuron (or per-expert) category selectivity -> functional clusters
            m.ffn_perm = None
            cat_abs = torch.zeros(L, K, FF, device=m.device)
            sq = torch.zeros(L, FF, device=m.device)
            ffn_sum = torch.zeros(L, FF, device=m.device)
            mix_sum = torch.zeros(L, m.mix_dim, device=m.device)
            exp_in = torch.zeros(L, FF, D, device=m.device) if moe else None   # mean input each expert received
            exp_w = torch.zeros(L, FF, device=m.device) if moe else None
            cur_in = {}
            cnt = np.zeros(K)
            for pi, (c, _) in enumerate(passages):
                if c == "neutral":
                    continue
                k = CAT_KEYS.index(c)
                cnt[k] += len(enc[pi]) - s0

                def h_ffn(l, act, k=k):
                    act = act[s0:]
                    aa = act.abs()
                    cat_abs[l, k] += aa.sum(0)
                    sq[l] += aa.pow(2).sum(0)
                    ffn_sum[l] += act.sum(0)
                    if moe:
                        exp_in[l] += act.T @ cur_in[l][s0:]
                        exp_w[l] += act.sum(0)

                def h_mix(l, o):
                    mix_sum[l] += o[s0:].sum(0)
                with self.gpu:
                    m.forward(enc[pi], m.new_state(), hooks={"ffn": h_ffn, "mixer": h_mix,
                                                             "ffn_in": lambda l, h: cur_in.__setitem__(l, h)},
                              logits_for="none")
                job.progress = 0.4 * (pi + 1) / len(passages)
                job.msg = (f"Pass 1/2: scoring {L * FF:,} {'expert routes' if moe else 'neurons'} "
                           f"({pi + 1}/{len(passages)})")
            n_tok = int(cnt.sum())
            cm = (cat_abs / torch.tensor(cnt, device=m.device, dtype=torch.float32)[None, :, None]).cpu().numpy()  # [L,K,FF]
            mean_all = (cat_abs.sum(1) / n_tok).cpu().numpy()                     # [L, FF]
            std_all = np.sqrt(np.maximum((sq / n_tok).cpu().numpy() - mean_all ** 2, 1e-12))
            z = (cm - mean_all[:, None]) / std_all[:, None]                        # [L, K, FF] selectivity in std units
            best = z.argmax(1)
            strength = z.max(1)
            perm = np.zeros((L, FF), np.int64)
            neuron_cat = np.where(strength > 0.35, best, K)         # weakly selective -> "general"
            for l in range(L):
                # MoE: experts keep their own numbers (G = 1); dense: neurons are regrouped into functional clusters
                perm[l] = np.arange(FF) if moe else np.lexsort((-strength[l], neuron_cat[l]))
            m.ffn_perm = None if moe else [torch.from_numpy(perm[l]).to(m.device) for l in range(L)]
            # ---- pass 2: component-level activity with clusters in place
            resid_cat = {c: np.zeros((L + 1, D), np.float64) for c in CAT_KEYS + ["neutral"]}
            resid_n = {c: 0 for c in CAT_KEYS + ["neutral"]}
            resid_norm, n_norm = np.zeros(L + 1), 0   # typical size of the residual stream per layer (steering scale)
            mix_vals, ffn_vals, tok_cat, tok_ctx = [], [], [], []
            for pi, (c, text) in enumerate(passages):
                ids = enc[pi]
                rec = Recorder(L)
                with self.gpu:
                    m.forward(ids, m.new_state(), rec, logits_for="none")
                R = rec.cat()
                if c != "neutral":
                    mix_vals.append(R["mix"][:, s0:].numpy())
                    ffn_vals.append(R["ffn"][:, s0:].numpy())
                    tok_cat += [CAT_KEYS.index(c)] * (len(ids) - s0)
                    pieces = [tok.piece(i) for i in ids]
                    tok_ctx += [(pi, j, pieces) for j in range(s0, len(ids))]
                resid_cat[c] += R["resid"][:, s0:].float().mean(1).double().numpy()
                resid_norm += R["resid"][:, s0:].float().norm(dim=-1).mean(1).double().numpy()
                n_norm += 1
                resid_n[c] += 1
                job.progress = 0.4 + 0.4 * (pi + 1) / len(passages)
                job.msg = f"Pass 2/2: component activity ({pi + 1}/{len(passages)})"
            mix_all = np.concatenate(mix_vals, 1)
            ffn_all = np.concatenate(ffn_vals, 1)
            tc = np.array(tok_cat)
            job.msg = "Scoring selectivity"

            def stats_for(all_v):
                p99 = np.percentile(all_v, 99, axis=1)
                mu = all_v.mean(1)
                sd = all_v.std(1) + 1e-9
                cmm = np.stack([all_v[:, tc == k].mean(1) for k in range(K)], -1)
                zz = (cmm - mu[..., None]) / sd[..., None]          # [L, C, K]
                return p99, mu, cmm, zz
            mix_p99, mix_mu, mix_cm, mix_z = stats_for(mix_all)
            ffn_p99, ffn_mu, ffn_cm, ffn_z = stats_for(ffn_all)

            job.msg = "Probing attention circuits"
            rng = np.random.default_rng(0)
            rand = rng.integers(1000, 30000, 40).tolist()
            atts = {}
            pre = [tok.bos_id] if s0 else []
            with self.gpu:
                m.forward(pre + rand + rand, m.new_state(), hooks={"attn": lambda l, a: atts.__setitem__(l, a.cpu())}, logits_for="none")
            circuit = {}
            n, o0 = len(rand), len(pre)
            for l, a in atts.items():
                for h in range(a.shape[0]):
                    ind = float(np.mean([a[h, o0 + i, o0 + i - n + 1].item() for i in range(n, 2 * n - 1)]))
                    prev = float(np.mean([a[h, o0 + i, o0 + i - 1].item() for i in range(1, 2 * n)]))
                    circuit[comp_id(l, "mixer", h)] = {"induction": round(ind, 3), "prev": round(prev, 3)}

            comps = {}
            for kind, p99, mu, cmm, zall, allv, C in (("mixer", mix_p99, mix_mu, mix_cm, mix_z, mix_all, NM),
                                                     ("ffn", ffn_p99, ffn_mu, ffn_cm, ffn_z, ffn_all, NF)):
                for l in range(L):
                    for i in range(C):
                        cid = comp_id(l, kind, i)
                        means = cmm[l, i]
                        sh = means / max(means.sum(), 1e-9)
                        zk = zall[l, i]
                        b = int(np.argmax(zk))
                        conf = float(np.clip(zk[b] / 2.0, 0, 1))  # z of 2 std above its mean = full confidence
                        vals = allv[l, :, i]
                        top = np.argsort(-vals)[:8]
                        examples, toks = [], []
                        for ti in top:
                            pi, j, pieces = tok_ctx[ti]
                            a0 = max(0, j - 8)
                            examples.append({"pre": "".join(pieces[a0:j]), "tok": pieces[j], "post": "".join(pieces[j + 1:j + 4]),
                                             "act": round(float(vals[ti] / max(p99[l, i], 1e-6)), 3), "cat": passages[pi][0]})
                            if pieces[j].strip() and pieces[j] not in toks:
                                toks.append(pieces[j])
                        cat = CAT_KEYS[b] if conf >= 0.3 else None
                        entry = {"cat": cat, "label": None, "conf": round(conf, 3),
                                 "share": {CAT_KEYS[k]: round(float(sh[k]), 3) for k in range(K)},
                                 "z": {CAT_KEYS[k]: round(float(zk[k]), 2) for k in range(K)},
                                 "examples": examples, "top_tokens": toks[:6], "mu": float(mu[l, i]), "p99": float(p99[l, i]),
                                 "method": "corpus selectivity"}
                        if kind == "ffn" and moe:
                            entry["expert"] = {"usage": round(float((allv[l, :, i] > 0).mean()), 3),
                                               "mean_weight": round(float(allv[l, :, i].mean()), 4)}
                        elif kind == "ffn":
                            idx = perm[l, i * G:(i + 1) * G]
                            nc = neuron_cat[l, idx]
                            vals_c, counts = np.unique(nc, return_counts=True)
                            entry["neurons"] = {"first": idx[:12].tolist(), "n": int(G),
                                                "mix": {("general" if v == K else CAT_KEYS[v]): int(c2) for v, c2 in zip(vals_c, counts)}}
                        if cat:
                            entry["label"] = f"{CATEGORIES[cat]}: {', '.join(repr(t) for t in toks[:3])}"
                        circ = circuit.get(cid)
                        if circ:
                            entry["circuit"] = circ
                            if circ["induction"] >= 0.25:
                                entry.update(cat="circuit", label="Induction head", conf=round(min(1, circ["induction"] * 1.5), 3),
                                             method="repeated-sequence attention test")
                            elif circ["prev"] >= 0.45:
                                entry.update(cat="circuit", label="Previous-token head", conf=round(min(1, circ["prev"]), 3),
                                             method="repeated-sequence attention test")
                        comps[cid] = entry
            job.msg = "Computing output effects"
            ffn_mean = (ffn_sum / max(n_tok, 1)).cpu().numpy().astype(np.float32)
            with self.gpu:
                E = getattr(m, "out_w", m.W["token_embd.weight"])
                for l in range(L):
                    for g in range(NF):
                        cid = comp_id(l, "ffn", g)
                        if moe:
                            if float(exp_w[l, g]) <= 0:
                                continue
                            vec = m.ffn_effect(l, g, mean_in=exp_in[l, g] / exp_w[l, g])
                        else:
                            if not comps[cid]["cat"]:
                                continue
                            vec = m.ffn_effect(l, g, ffn_mean=ffn_mean, idx=perm[l, g * G:(g + 1) * G])
                        lg = E.mm(vec[None])[0]
                        comps[cid]["promotes"] = [tok.piece(i) for i in torch.topk(lg, 6).indices.tolist()]
                        comps[cid]["suppresses"] = [tok.piece(i) for i in torch.topk(-lg, 4).indices.tolist()]
                    job.progress = 0.85 + 0.13 * (l + 1) / L
            self.stats = {"mix_p99": mix_p99, "ffn_p99": ffn_p99, "mix_mu": mix_mu, "ffn_mu": ffn_mu, "ffn_mean": ffn_mean,
                          "mix_mean": (mix_sum / max(n_tok, 1)).cpu().numpy().astype(np.float32), "ffn_perm": perm,
                          "neuron_cat": neuron_cat.astype(np.int8), "neuron_strength": strength.astype(np.float16),
                          "resid_norm": (resid_norm / max(n_norm, 1)).astype(np.float32)}
            for c in resid_cat:
                self.stats[f"resid_{c}"] = (resid_cat[c] / max(resid_n[c], 1)).astype(np.float32)
            np.savez(self.proj_dir() / "stats.npz", **self.stats)
            n_lab = sum(1 for v in comps.values() if v["cat"])
            self.labels = {"components": comps, "created": time.time(), "corpus_tokens": int(n_tok), "n_labeled": n_lab,
                           "n_total": len(comps), "clustered": True,
                           "method": "per-neuron selectivity clustering + corpus selectivity + attention tests"}
            (self.proj_dir() / "labels.json").write_text(json.dumps(self.labels))
            self.traces.clear()  # old traces used the previous FFN grouping
            job.result = {"n_labeled": n_lab, "n_total": len(comps)}
            job.progress, job.msg, job.done = 1.0, f"Labeled {n_lab}/{len(comps)} components", True
        except Exception as e:
            import traceback
            traceback.print_exc()
            job.error, job.done = str(e), True

    def group_neurons(self, l: int, g: int):
        G = self.model.ffn_group
        if self.stats is not None and "ffn_perm" in self.stats:
            return self.stats["ffn_perm"][l, g * G:(g + 1) * G].tolist()
        return list(range(g * G, (g + 1) * G))

    def name_component(self, cid: str):
        """Ask the loaded model itself to name a component from its top-activating examples."""
        m, tok = self.require(), self.tok
        if not self.labels or cid not in self.labels["components"]:
            raise RuntimeError("Run labeling first")
        lab = self.labels["components"][cid]
        ex = "\n".join(f"- ...{e['pre']}[[{e['tok']}]]{e['post']}..." for e in lab["examples"][:8])
        q = ("Below are text snippets where one internal feature of a language model fires most strongly. "
             "The token in [[double brackets]] is where it fires.\n" + ex +
             "\n\nGive a short name (2 to 5 words) for what this feature detects. Reply with only the name.")
        ids = tok.encode(tok.chat_prompt(q))
        with self.gpu:
            out = m.generate(ids, max_new=16, stop_ids=tok.stop_ids)
        name = tok.decode(out).strip().strip('."').split("\n")[0][:60]
        lab["label"] = name
        lab["method"] = "LLM-named from top examples"
        (self.proj_dir() / "labels.json").write_text(json.dumps(self.labels))
        return lab

    # ================================================================ skills
    def _score_item(self, prompt, options, correct, ivs):
        m, tok = self.model, self.tok
        if prompt.startswith("@chat "):          # a chat turn, rendered in this model's own chat format
            p_ids = tok.encode(tok.chat_prompt(prompt[6:]))
        else:
            p_ids = tok.doc(prompt) if prompt else (tok.doc("") or tok.encode("\n"))
        st = m.new_state()
        last, _ = m.forward(p_ids, st, ivs=ivs, logits_for="last")
        lps = []
        for opt in options:
            o_ids = tok.encode(opt)
            s2 = st.clone()
            lp = float(last.log_softmax(-1)[o_ids[0]])
            if len(o_ids) > 1:
                lg, _ = m.forward(o_ids[:-1], s2, ivs=ivs, logits_for="all")
                lsm = lg.log_softmax(-1)
                lp += float(sum(lsm[j, o_ids[j + 1]] for j in range(len(o_ids) - 1)))
            lps.append(lp)
        best_wrong = max(lp for i, lp in enumerate(lps) if i != correct)
        return int(np.argmax(lps) == correct), lps[correct] - best_wrong

    def score_skills(self, ivs, keys=None, job=None, frac=(0, 1)):
        keys = keys or list(PROBES)
        res = {}
        total = sum(len(PROBES[k]["items"]) for k in keys)
        done = 0
        for k in keys:
            acc, marg = [], []
            for (p, opts, c) in PROBES[k]["items"]:
                with self.gpu:
                    a, mg = self._score_item(p, opts, c, ivs)
                acc.append(a)
                marg.append(mg)
                done += 1
                if job:
                    job.progress = frac[0] + (frac[1] - frac[0]) * done / total
            res[k] = {"acc": float(np.mean(acc)), "margin": float(np.mean(marg)), "n": len(acc)}
        return res

    def start_skills(self, mode: str = "profile", skill: str | None = None, components: list | None = None):
        self.require()
        job = Job(f"skills:{mode}")
        self.jobs[job.id] = job

        def run():
            try:
                if mode == "profile":
                    job.msg = "Scoring baseline"
                    base = self.score_skills([], job=job, frac=(0, 0.5))
                    fz = self.project.get("frozen", {})
                    job.msg = "Scoring with current freezes"
                    patched = self.score_skills(self.interventions(), job=job, frac=(0.5, 1)) if fz else base
                    out = {k: {**PROBES[k], "items": None, "n": len(PROBES[k]["items"]),
                               "base": base[k], "patched": patched[k]} for k in PROBES}
                    for v in out.values():
                        v.pop("items")
                    self.skill_results = {**(self.skill_results or {}), "profile": out, "frozen": fz, "created": time.time()}
                elif mode == "sweep":
                    m = self.model
                    job.msg = f"Layer sweep for {skill}"
                    base = self.score_skills([], [skill])[skill]["margin"]
                    drops = []
                    for l in range(m.L):
                        r = self.score_skills([Intervention(l, "layer")], [skill])[skill]
                        drops.append(base - r["margin"])
                        job.progress = (l + 1) / m.L
                        job.msg = f"Ablating layer {l + 1}/{m.L}"
                    sw = (self.skill_results or {}).get("sweeps", {})
                    sw[skill] = {"drop": drops, "base_margin": base}
                    self.skill_results = {**(self.skill_results or {}), "sweeps": sw}
                elif mode == "verify":
                    job.msg = "Ablating selected components"
                    fz = {c: "zero" for c in components or []}
                    base = self.score_skills([], job=job, frac=(0, 0.5))
                    abl = self.score_skills(self.interventions(fz), job=job, frac=(0.5, 1))
                    job.result = {"components": components, "base": base, "ablated": abl}
                (self.proj_dir() / "skills.json").write_text(json.dumps(self.skill_results or {}))
                if job.result is None:
                    job.result = self.skill_results
                job.progress, job.done, job.msg = 1.0, True, "Done"
            except Exception as e:
                import traceback
                traceback.print_exc()
                job.error, job.done = str(e), True
        threading.Thread(target=run, daemon=True).start()
        return job.as_dict()

    def skill_components(self, skill: str, n: int = 12):
        if not self.labels:
            return []
        cat = PROBES[skill]["cat"]
        rows = []
        for cid, lab in self.labels["components"].items():
            sh = lab.get("share", {}).get(cat, 0)
            score = sh * (lab.get("conf", 0) + 0.2) * (1 if lab.get("cat") == cat else 0.3)
            rows.append((score, cid))
        rows.sort(reverse=True)
        return [{"id": c, "score": round(s, 4)} for s, c in rows[:n]]

    def skill_map(self):
        """Selectivity of each layer for each skill category (from labels)."""
        if not self.labels:
            return None
        m = self.require()
        out = {}
        for k, pr in PROBES.items():
            cat = pr["cat"]
            row = np.zeros(m.L)
            for cid, lab in self.labels["components"].items():
                l, _, _ = parse_comp(cid)
                row[l] += lab.get("share", {}).get(cat, 0) * (1 if lab.get("cat") == cat else 0.25)
            out[k] = (row / max(row.max(), 1e-9)).round(4).tolist()
        return out

    # ================================================================ steering / transplant
    def steer_vec(self, cat: str, layer: int):
        if self.stats is None or f"resid_{cat}" not in self.stats:
            return None
        v = self.stats[f"resid_{cat}"][layer + 1] - self.stats["resid_neutral"][layer + 1]
        v = v / max(np.linalg.norm(v), 1e-6)
        # Strength scale: k = 4 is one typical topic shift at this layer (the average distance between a topic's mean
        # activation and neutral text). The raw residual norm is useless here: one or two outlier dimensions carry
        # >99% of it in Gemma/Granite, so "x% of the signal" would be wildly different per model.
        cats = [k[6:] for k in self.stats if k.startswith("resid_") and k not in ("resid_neutral", "resid_norm")]
        if cats:
            neu = self.stats["resid_neutral"][layer + 1]
            typ = float(np.mean([np.linalg.norm(self.stats[f"resid_{c}"][layer + 1] - neu) for c in cats]))
            v = v * typ / 4.0
        return torch.from_numpy(v.astype(np.float32))

    def module_slices(self, cid: str):
        """Weight slices (tensor, axis, start, stop) that belong to one component."""
        m = self.require()
        l, kind, idx = parse_comp(cid)
        p = f"blk.{l}."
        if kind == "ffn" and m.moe:   # one expert: its slice of every expert tensor plus its router row
            return [(p + "ffn_gate_exps.weight", 0, idx, idx + 1), (p + "ffn_up_exps.weight", 0, idx, idx + 1),
                    (p + "ffn_down_exps.weight", 0, idx, idx + 1), (p + "ffn_gate_inp.weight", 0, idx, idx + 1)]
        if kind == "ffn":
            nn = np.array(self.group_neurons(l, idx))
            return [(p + "ffn_gate.weight", 0, nn, None), (p + "ffn_up.weight", 0, nn, None), (p + "ffn_down.weight", 1, nn, None)]
        if not isinstance(m, Qwen35):
            return [(p + "attn_q.weight", 0, idx * m.HD, (idx + 1) * m.HD),
                    (p + "attn_output.weight", 1, idx * m.HD, (idx + 1) * m.HD)]
        if m.is_attn(l):
            return [(p + "attn_q.weight", 0, idx * 2 * m.HD, (idx + 1) * 2 * m.HD),
                    (p + "attn_output.weight", 1, idx * m.HD, (idx + 1) * m.HD)]
        dk, Kd = m.ssm_state, m.key_dim
        sl = []
        for g in m.dn_kgroups[idx]:   # the component's key groups: their q and k rows
            sl += [(p + "attn_qkv.weight", 0, g * dk, (g + 1) * dk), (p + "attn_qkv.weight", 0, Kd + g * dk, Kd + (g + 1) * dk)]
        for j in m.dn_heads[idx]:     # its value heads: v rows, output-gate rows, output columns
            sl += [(p + "attn_qkv.weight", 0, 2 * Kd + j * dk, 2 * Kd + (j + 1) * dk),
                   (p + "attn_gate.weight", 0, j * dk, (j + 1) * dk),
                   (p + "ssm_out.weight", 1, j * dk, (j + 1) * dk)]
        return sl

    def save_module(self, name: str, components: list[str], source: str = ""):
        self.project["modules"][name] = {"components": components, "source": source, "created": time.time()}
        self.save_project()
        return self.project["modules"][name]

    def transplant_targets(self, module: str):
        m = self.require()
        mod = self.project["modules"].get(module)
        out = []
        for t in list_ollama_models():
            same_arch = t.get("arch") == self.gf.arch()
            same_shape = same_arch and t.get("d_model") == m.D and t.get("layers") == m.L
            out.append({"name": t["name"], "arch": t.get("arch"), "layers": t.get("layers"), "d_model": t.get("d_model"),
                        "experts": t.get("experts"),
                        "methods": {
                            "patch": "ok" if same_shape else "no",
                            "amplify": "ok" if t["name"] == self.model_name else "no",
                            "steer": "ok" if same_shape else ("approx" if same_arch else "no"),
                            "distill": "planned",
                        }})
        return {"module": mod, "targets": out}

    def build_module_model(self, module: str, target: str, method: str, k: float, out_name: str):
        """Write a new GGUF (+ Ollama model) with a module's weight slices patched in from the loaded
        model ('patch') or scaled by k in place ('amplify')."""
        m = self.require()
        mod = self.project["modules"][module]
        tinfo = next((t for t in list_ollama_models() if t["name"] == target), None)
        if not tinfo or not tinfo.get("path"):
            raise RuntimeError("Target model not found in Ollama")
        dst = GGUFFile.open(tinfo["path"])
        replaced = {}
        for cid in mod["components"]:
            for (tn, axis, a, b) in self.module_slices(cid):
                if tn not in replaced:
                    replaced[tn] = dst.load(tn).copy()
                src = self.current_array(tn)
                ix = a if b is None else slice(a, b)
                sl = (ix, slice(None)) if axis == 0 else (slice(None), ix)
                if method == "amplify":
                    replaced[tn][sl] = src[sl] * k
                else:
                    replaced[tn][sl] = src[sl]
        out_dir = self.proj_dir() / "exports"
        out_dir.mkdir(exist_ok=True)
        path = str(out_dir / f"{slug(out_name)}.gguf")
        write_edited_gguf(dst, path, replaced)
        msg = ollama_create(out_name, path, tinfo.get("renderer"), tinfo.get("parser"), tinfo.get("parameters", ""),
                            tinfo.get("template"), tinfo.get("system"))
        return {"path": path, "ollama": out_name, "log": msg, "tensors": len(replaced)}

    # ================================================================ weights
    def original_array(self, name: str) -> np.ndarray:
        return self.gf.load(name)

    def current_array(self, name: str) -> np.ndarray:
        if name in self.edit_cache:
            return self.edit_cache[name]
        if self.view_cache and self.view_cache[0] == name:
            return self.view_cache[1]
        a = self.original_array(name)
        if name != "token_embd.weight":
            self.view_cache = (name, a)
        return a

    @staticmethod
    def apply_op(arr: np.ndarray, e: dict):
        if arr.ndim == 3:
            arr = arr.reshape(-1, arr.shape[-1])   # a view: edits land in the 3-D array
        if e.get("idx") is not None:
            ix = np.array(e["idx"], dtype=np.int64)
            region = (slice(None), ix) if e.get("axis", "x") == "x" else (ix, slice(None))
            if arr.ndim == 1:
                region = (ix,)
        elif arr.ndim == 1:
            region = (slice(e["x0"], e["x1"] + 1),)
        else:
            region = (slice(e["y0"], e["y1"] + 1), slice(e["x0"], e["x1"] + 1))
        v = arr[region]
        op = e["op"]
        if op == "zero":
            arr[region] = 0
        elif op == "scale":
            arr[region] = v * float(e.get("k", 0.5))
        elif op == "prune":
            thr = float(e.get("k", 0)) or float(np.quantile(np.abs(v), 0.5))
            arr[region] = np.where(np.abs(v) < thr, 0, v)
        elif op == "noise":
            rng = np.random.default_rng(int(e.get("seed", 0)))
            arr[region] = v + rng.standard_normal(v.shape).astype(np.float32) * v.std() * float(e.get("k", 0.5))
        elif op == "mean":
            arr[region] = v.mean()

    def reapply_edits(self, names):
        m = self.require()
        for name in names:
            arr = self.original_array(name).copy()
            for e in self.project["edits"]:
                if e["tensor"] == name:
                    if e.get("op") == "strand":   # a strand merged into the weights (strand_jobs.apply)
                        from .strand_jobs import delta_array
                        try:
                            arr += delta_array(self, e).astype(arr.dtype)
                        except Exception as ex:  # noqa: BLE001 — its files are gone: the rest of the model still loads
                            print(f"strand {e.get('strand')} merged into {name} can't be read ({ex}); left out", flush=True)
                    else:
                        self.apply_op(arr, e)
            has = any(e["tensor"] == name for e in self.project["edits"])
            if has:
                self.edit_cache[name] = arr
            else:
                self.edit_cache.pop(name, None)
            W = m.W[name]
            with self.gpu:
                if hasattr(W, "set"):
                    W.set(arr)
                else:
                    W.copy_(torch.from_numpy(arr).to(W.device))

    def add_edit(self, e: dict):
        self.require()
        if e["tensor"] not in self.gf.tensors:
            raise RuntimeError("Unknown tensor")
        if e["tensor"] == "token_embd.weight":
            raise RuntimeError("Editing the 248k-row embedding table isn't supported yet")
        e = {**e, "id": uuid.uuid4().hex[:6], "created": time.time()}
        self.project["edits"].append(e)
        self.reapply_edits({e["tensor"]})
        self.save_project()
        return self.project["edits"]

    def remove_edit(self, eid: str | None = None, tensor: str | None = None):
        names = set()
        keep = []
        for e in self.project["edits"]:
            if (eid and e["id"] == eid) or (tensor and e["tensor"] == tensor):
                names.add(e["tensor"])
            else:
                keep.append(e)
        self.project["edits"] = keep
        self.reapply_edits(names)
        self.save_project()
        return keep

    def tensor_view(self, name: str, W: int = 640, H: int = 280):
        self.require()
        info = self.gf.tensors[name]
        if name == "token_embd.weight":
            Wq = self.model.W[name]
            V = Wq.q.shape[0]
            rows_idx = torch.arange(0, V, max(1, V // 4000), device=Wq.q.device)
            cur = Wq.full(rows_idx).cpu().numpy()
        else:
            cur = self.current_array(name)
        edited = name in self.edit_cache
        orig = self.original_array(name) if edited else cur
        if cur.ndim == 3:
            cur, orig = cur.reshape(-1, cur.shape[-1]), orig.reshape(-1, orig.shape[-1])
        if cur.ndim == 1:
            cur2, orig2 = cur[None], orig[None]
        else:
            cur2, orig2 = cur, orig
        rows, cols = cur2.shape

        def pool(a):
            t = torch.from_numpy(np.ascontiguousarray(a))
            if rows > 20000:  # huge (embeddings): sample rows
                step = rows // 4000
                t = t[::step]
            r, c = t.shape
            h, w = min(H, r), min(W, c)
            rb, cb = math.ceil(r / h), math.ceil(c / w)
            pad = torch.zeros(h * rb, w * cb)
            pad[:r, :c] = t
            blk = pad.view(h, rb, w, cb).permute(0, 2, 1, 3).reshape(h, w, -1)
            idx = blk.abs().argmax(-1, keepdim=True)
            return blk.gather(-1, idx)[..., 0].numpy(), h, w
        g_cur, h, w = pool(cur2)
        g_orig = pool(orig2)[0] if edited else g_cur
        flat = cur2.ravel()
        samp = flat if flat.size <= 4_000_000 else flat[:: flat.size // 4_000_000]
        oflat = orig2.ravel()
        osamp = oflat if oflat.size <= 4_000_000 else oflat[:: oflat.size // 4_000_000]
        sd = float(osamp.std()) or 1.0
        lo, hi = -5 * sd, 5 * sd
        hist_c = np.histogram(np.clip(samp, lo, hi), bins=90, range=(lo, hi))[0]
        hist_o = np.histogram(np.clip(osamp, lo, hi), bins=90, range=(lo, hi))[0]
        return {
            "name": name, "dtype": info.dtype, "shape": info.shape, "n": info.n, "edited": edited,
            "vshape": [int(cur2.shape[1]), int(cur2.shape[0])] if cur.ndim > 1 else [int(cur.shape[-1])],
            "experts": int(info.shape[2]) if len(info.shape) == 3 else 0,
            "grid": {"w": int(w), "h": int(h), "cur": b64f16(g_cur), "orig": b64f16(g_orig)},
            "stats": {"mean": float(samp.mean()), "std": float(samp.std()), "min": float(samp.min()),
                      "max": float(samp.max()), "zeros": float((np.abs(samp) < 1e-8).mean())},
            "hist": {"lo": lo, "hi": hi, "cur": hist_c.tolist(), "orig": hist_o.tolist()},
            "sd": sd,
        }

    def tensor_value(self, name, x, y):
        a = self.current_array(name)
        if a.ndim == 3:
            a = a.reshape(-1, a.shape[-1])
        return float(a[x]) if a.ndim == 1 else float(a[y, x])

    def export(self, out_name: str, register: bool = True):
        self.require()
        replaced = {n: a for n, a in self.edit_cache.items()}
        if not replaced:
            raise RuntimeError("No weight edits to export")
        out_dir = self.proj_dir() / "exports"
        out_dir.mkdir(exist_ok=True)
        path = str(out_dir / f"{slug(out_name)}.gguf")
        write_edited_gguf(self.gf, path, replaced)
        res = {"path": path, "tensors": list(replaced)}
        if register:
            info = self.model_info or {}
            res["ollama"] = out_name
            res["log"] = ollama_create(out_name, path, info.get("renderer"), info.get("parser"), info.get("parameters", ""),
                                       info.get("template"), info.get("system"))
        return res
