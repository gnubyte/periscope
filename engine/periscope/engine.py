"""Periscope engine: owns the loaded model and implements every analysis the app exposes."""
from __future__ import annotations

import base64
import ctypes
import json
import math
import os
import re
import shlex
import shutil
import struct
import tempfile
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from .big import memory
from .big.common import DENSE_GROUPS
from .big.glm5next import Glm5Next
from .big.qwen4exp import Qwen4Exp
from .big.store import Experts, Matrix
from . import convert, projects
from .data import CATEGORIES, CORPUS, PROBES, NEUTRAL
from .gguf_io import (GGUFFile, GGUFSet, HeaderOnly, _open_reader, list_ollama_models, write_edited_gguf, edited_gguf_size, room_for,
                      ollama_create, ollama_program, NO_OLLAMA, local_models, describe_file, known_model_folders, total_memory, _params_from_label)
from .graph.anatomy import describe
from .graph.general import GraphModel
from .graph.llama import Llama, LlamaError, program
from .graph.llama import why_not as llama_says_no
from .projects import slug
from .qwen35 import Qwen35, Recorder, Intervention, pick_device
from .transformer import Transformer
from .tokenizer import make_tokenizer

# Nearly every model runs on the general engine (periscope/graph): llama.cpp says what is to be computed, and the weights are read
# piece by piece from the file, so a model larger than this computer's memory opens too. Two big families are written out in Periscope
# (periscope/big) and run piece by piece as well; where that code can't take a file, the general engine does. PERISCOPE_ENGINE=graph:
# everything runs there.
#
# Three small families were written out first, and are held in memory whole, with 8 bits for each weight. They run on the general engine now:
# it takes half the memory, is closer to llama.cpp (KL 0.005 to 0.01 instead of 0.021), and this is what it takes (own code / general):
#                                     words written a second   400 words read    teaching                  opening
#   Gemma 3 270M, one core              1.8 / 6.0               1.6 / 1.4 s       13 / 5 s a step           5.7 / 2.2 s
#   Qwen 3.5 0.8B, one core             0.8 / 2.2               12 / 6.1 s        43 / 18 s a step          18 / 2.4 s
#   Gemma 3 1B, the GPU of a small M1   16 / 9                                    12 facts: 64 / 2.4 min
#   Qwen 3.5 0.8B, the same             15 / 7                                    12 facts: over 40 / 3.7 min
# Their own code is still there for who hasn't built the general engine's helper, for projects made with it (`_made_with_own`: what they
# say of a model's parts is about other parts), and with PERISCOPE_ENGINE=own.
IN_MEMORY = {"qwen35": Qwen35, "gemma3": Transformer, "granitemoe": Transformer}
BIG = {"qwen4exp": Qwen4Exp, "glm5-next": Glm5Next}
SUPPORTED_ARCHS = {*IN_MEMORY, *BIG}
# Plain-English description of each of these, shown in the model picker and on the Start screen. (Of the others: describe.)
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
    "qwen4exp": {"name": "Qwen4", "kind": "moe",
                 "plain": "A big mixture of experts: hundreds of small specialists in every layer, of which each word uses "
                          "about ten. Most layers keep a running summary of the text; every 4th looks back at the words "
                          "themselves. Periscope reads the specialists from your drive when a word needs them."},
    "glm5-next": {"name": "GLM-5.3", "kind": "moe",
                  "plain": "A very big mixture of experts: after the first few layers, each word goes to a handful of "
                           "hundreds of specialists. Most layers keep a running summary of the text; some look back at "
                           "the words themselves. Most of the model stays on your drive while it runs."},
}
# What a model does that can't be worked with here (gguf_io's `silent`).
SILENT = {
    "compares": "was made to turn a text into numbers, to compare or to judge it, and doesn’t write text",
    "whole": "fills in a whole text at once instead of writing one word after the other",
    "speaks": "speaks: what it writes are pieces of sound, not words",
    "listens": "listens to speech and has nothing to say to a text",
    "wordless": "comes without a vocabulary in its file, so it can’t read text",
    "encoder": "is one half of another model or only helps it along, and doesn’t write text by itself",
}
STOPWORDS = set("the a an of to is are was were be in on at and or for it its this that with as by from i you he she "
                "we they his her their our your my me him them do does did not no yes so but if then than".split())
CAT_KEYS = list(CATEGORIES)
TRACE_ROOM = 1 << 30       # bytes all kept traces may take together (the newest always stays)
VIEW_ROOM = 1 << 25        # weights read for the picture of a big model's tensor; of a bigger one, evenly spread rows
READ_ROOM = 256 << 20      # bytes one trace of a big model may keep of what every layer's guess is read from
SENT_ROOM = 256 << 20      # bytes of a trace that are sent to the screens, at most (a browser's text ends at 512 MB)
MANY_PARTS = 30_000        # with more labeled parts than this, /structure sends only the short form of each label


def comp_id(l, kind, idx):
    return f"L{l}.{'H' if kind == 'mixer' else 'G'}{idx}"


@lru_cache(1 << 16)
def parse_comp(cid: str):
    m = re.fullmatch(r"L(\d+)\.([HG])(\d+)", cid)
    if not m:
        return None
    return int(m.group(1)), ("mixer" if m.group(2) == "H" else "ffn"), int(m.group(3))


def b64f16(a: np.ndarray) -> str:
    if a.size and max(a.max(), -a.min()) > 65504:              # some models work with numbers larger than these can be
        a = np.clip(a, -65504, 65504)
    return base64.b64encode(np.ascontiguousarray(a, dtype=np.float16).tobytes()).decode()


def open_parts(parts: list[str]):
    """One model from its file, or from all of its files in order (Ollama's have no part number in their names)."""
    return GGUFSet(parts, [_open_reader(p) for p in parts]) if len(parts) > 1 else GGUFFile.open(str(parts[0]))


def runs_on(arch: str | None, need: float = 0, mem: float = 0, own: bool = False) -> str:
    """Which code opens a model: "memory" (written out in Periscope, held in memory whole), "big" (written out too, read piece by
    piece) or "graph" (the general engine). `need`: bytes the whole model takes in memory, `mem`: what this computer has. `own`: rather
    the code written for the family, if there is one."""
    asked = os.environ.get("PERISCOPE_ENGINE")
    if asked == "graph":
        return "graph"
    if arch in BIG:
        return "big"
    if arch not in IN_MEMORY or mem and need > 0.8 * mem:
        return "graph"
    if not own and asked != "own":
        try:
            program()
            return "graph"
        except LlamaError:                       # (a source checkout where the helper wasn't built)
            pass
    return "memory"


# GGUF files (their "general.type") that go with a model and aren't one.
SAFETENSORS = ("This model comes as .safetensors files, the format it was made in. Periscope has to make a file of its own (.gguf) from it "
               "first: choose “Make it ready” beside it in the list of models.")
NO_MODEL = {"mmproj": "This is the part of a model that sees pictures (an “mmproj” file), not the language model itself. Open the other file.",
            "adapter": "This is an adapter (a LoRA): a set of changes to a model, not a model itself. Open the model it was made for.",
            "imatrix": "This file says which weights of a model matter most (an “imatrix”, used to make smaller copies). It isn’t a model itself."}


def unknown_to_llama(arch: str) -> str | None:
    """Why llama.cpp opens no model of this architecture, or None if it does. LlamaError without the program that asks it."""
    return _unknown(arch, program())


@lru_cache(1 << 10)
def _unknown(arch: str, helper: str) -> str | None:
    """llama.cpp is given a file that holds nothing but the architecture's name. Whether it stumbles over the name or over
    what comes next tells, in milliseconds."""
    word = lambda t: struct.pack("<Q", len(t.encode())) + t.encode()                                                 # noqa: E731
    with tempfile.TemporaryDirectory(prefix="periscope-", ignore_cleanup_errors=True) as d:
        p = Path(d) / "name.gguf"
        p.write_bytes(b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + word("general.architecture") + struct.pack("<I", 8) + word(arch))
        try:
            Llama(p, n_ctx=64).close()
        except LlamaError as e:
            if re.search("(unknown|unsupported) model architecture", str(e)):
                return (f"Its architecture is “{arch}”, which the llama.cpp in this version of Periscope doesn’t know. A newer Periscope "
                        "may.")
            if "CLIP cannot be used" in str(e):
                return NO_MODEL["mmproj"]
    return None


def run_each(m, l: int, es: list[int], xs) -> torch.Tensor:
    """What experts `es` of layer l write, each for its own input: xs [n, D] -> [n, D]."""
    if not es:
        return xs.new_zeros(0, m.D)
    names, out = [n for n in m.names(l) if "_exps." in n and len(m.store.shape(n)) == 3], []
    for i, e in enumerate(es):
        if i % 4 == 0:
            m.store.prefetch([(n, f) for f in es[i:i + 8] for n in names])
        out.append(m.expert(l, e, xs[i:i + 1]))
    return torch.cat(out)


def serve_command(path) -> str:
    return f"llama-server -m {shlex.quote(str(path))} --jinja"


def pad_rows(rows: list, width: int) -> np.ndarray:
    out = np.zeros((len(rows), width), np.float32)
    for a, r in zip(out, rows):
        a[:len(r)] = r
    return out


def say_seconds(s: float) -> str:
    return (f"{max(1, round(s))} second{'s' if round(s) > 1 else ''}" if s < 90 else f"{round(s / 60)} minutes" if s < 5400
            else f"{s / 3600:.1f} hours")


def finite(xs) -> list:
    """Numbers for JSON, which has no infinity: None in its place."""
    return [float(x) if math.isfinite(x) else None for x in xs]


def shut(model):
    """Let go of a model's weights and files, and of the general engine's helper program."""
    store = getattr(model, "store", None)
    if hasattr(model, "close"):
        model.close()
    elif store is not None:
        store.close()


def put_away(gf):
    """Close a model's files. (Not left to Python: an error that is being told can hold on to them for minutes.)"""
    if gf is not None:
        gf.close()


def give_back():
    """Hand freed memory back: PyTorch keeps what the GPU had for later, gigabytes after a training, and glibc does so too, separately
    for every thread."""
    try:
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        elif torch.cuda.is_initialized():
            torch.cuda.empty_cache()
    except RuntimeError:                               # (the GPU gave up on something: whoever waits for it is told)
        pass
    try:
        ctypes.CDLL(None).malloc_trim(0)
    except (AttributeError, OSError, TypeError):       # macOS and Windows do it themselves
        pass


TRAINING = ("strand", "strand-refit", "pack-compile", "variant-build", "variant-rebuild")      # jobs that train the open model


class Damaged(RuntimeError):
    """What is in a model's file doesn't make a model."""


def empty_share(gf, most: int = 400) -> float:
    """How much of a model's matrices is nothing but zeros in its file, by size, from a look into the middle of each (of `most`
    of them, evenly spread). Downloads often take all their room on the drive first: one that was broken off has the right
    size, and zeros where the rest should be."""
    names = [n for n, t in gf.tensors.items() if sum(int(x) > 1 for x in t.shape) > 1]
    names, files, empty, total = names[::max(1, math.ceil(len(names) / most))], {}, 0, 0
    try:
        for n in names:
            at = gf.where(n)
            f = files.get(at.path) or files.setdefault(at.path, open(at.path, "rb", buffering=0))
            take = min(at.n_bytes, 4096)
            f.seek(at.offset + (at.n_bytes - take) // 2)
            total += at.n_bytes
            empty += 0 if any(f.read(take)) else at.n_bytes
    finally:
        for f in files.values():
            f.close()
    return empty / max(1, total)


class Stopped(Exception):
    """The user stopped a job. Raised inside its work by Job.check(); the job then ends as stopped, not as failed."""


class Job:
    """Something that runs in the background. The work sets `progress` (0 to 1) and `msg`, and calls `check()` as often as
    it can be interrupted. `expect`: how many seconds it should take, as told beforehand (Engine.estimate); it
    stands in for the time left until the job's own progress says better."""

    def __init__(self, kind, expect: float | None = None):
        self.id = uuid.uuid4().hex[:8]
        self.kind = kind
        self.progress = 0.0
        self.msg = ""
        self.done = False
        self.error = None
        self.result = None
        self.partial = None        # what there is so far, for work that shows it (a trace's words)
        self.data = None           # numbers that change while it runs, for a chart (a training's loss: strands.progress)
        self.stopping = self.stopped = False
        self.expect = expect
        self._t0 = time.monotonic()

    def stop(self):
        """Ask the work to end at its next `check()`."""
        if not self.done:
            self.stopping, self.msg = True, "Stopping"

    def check(self):
        if self.stopping:
            raise Stopped()

    def step(self, progress: float | None = None, msg: str | None = None):
        """Note how far the work is, unless it was stopped."""
        self.check()
        if progress is not None:
            self.progress = min(0.999, progress)
        if msg is not None:
            self.msg = msg

    @property
    def eta(self) -> float | None:
        """Seconds left: the estimate made beforehand at first, and more and more what the progress so far says. (In the first
        two seconds that says little, unless the estimate is used up already and so was wrong.)"""
        if self.done:
            return 0.0
        t, p = time.monotonic() - self._t0, self.progress
        left = t * (1 - p) / p if p >= 0.02 and t >= min(2, self.expect or 2) else None
        if self.expect is None:
            return None if left is None else round(left, 1)
        w = 0.0 if left is None else min(1.0, p / 0.25)
        return round(w * (left or 0) + (1 - w) * max(self.expect - t, self.expect * 0.05), 1)

    def as_dict(self):
        return {"id": self.id, "kind": self.kind, "progress": self.progress, "msg": self.msg,
                "done": self.done, "error": self.error, "result": self.result, "eta": self.eta, "stopped": self.stopped,
                "stoppable": True,
                **({"partial": self.partial} if self.partial is not None else {}),
                **({"data": self.data} if self.data is not None else {})}


def wait_for(lock, job=None, what: str = "Waiting until the model is free"):
    """Take `lock`. A `job` that has to wait for it says so, and can be stopped while it waits."""
    if job is None:
        lock.acquire()
        return
    if lock.acquire(blocking=False):
        return
    said, job.msg, late = job.msg, what, job._t0 - time.monotonic()
    while not lock.acquire(timeout=0.1):
        job.check()
        job._t0 = late + time.monotonic()                              # waiting doesn't make the time left less
    job.msg = said


class ModelLock:
    """What works on the open model has it to itself while it runs."""

    def __init__(self):
        self._lock, self.mine = threading.Lock(), threading.local()      # mine.job: the job the current thread runs
        self.acquire, self.release, self.locked = self._lock.acquire, self._lock.release, self._lock.locked

    def __enter__(self):
        wait_for(self._lock, getattr(self.mine, "job", None))
        return self

    def __exit__(self, *_):
        self._lock.release()


class Engine:
    def __init__(self, data_dir: str):
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.status = {"state": "idle", "msg": "No model loaded", "progress": 0.0}
        self.opened = 0                              # how many times a model was opened: two files can have the same name
        self.gpu = ModelLock()
        self.model = None         # Qwen35, Transformer, one of the big families (big/common.py) or a GraphModel
        self.gf: GGUFFile | GGUFSet | None = None
        self.tok = None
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
        self.plan = None          # memory.plan() of a big model: what fits, how fast it should be
        self.speed = None         # measured: {"tokens_per_second", "pass_seconds"}
        self._passes: list[tuple[int, float]] = []      # (tokens, seconds) of the first passes made with this model
        self._plans: dict = {}    # what the picker worked out about each file (`_about`)
        self._opening = threading.Lock()                # held from the moment a model is asked for until it is being opened

    # ================================================================ jobs
    def run_job(self, kind: str, fn, expect: float | None = None) -> dict:
        """Run fn(job) on a thread of its own. What it returns is the result; if it raises, the message is the error."""
        job = Job(kind, expect)
        self.jobs[job.id] = job

        def run():
            self.gpu.mine.job = job
            try:
                job.result = fn(job)
                job.progress = 1.0
                if job.msg in ("", "Stopping"):
                    job.msg = "Done"
            except Stopped:
                job.stopped, job.msg = True, "Stopped"
            except Exception as e:  # noqa: BLE001
                if job.stopping:                # its model may have been closed under it: nothing went wrong
                    job.stopped, job.msg = True, "Stopped"
                    return
                import traceback
                traceback.print_exc()
                job.error = str(e) or e.__class__.__name__
            finally:
                job.done = True
                give_back()
        threading.Thread(target=run, daemon=True).start()
        return job.as_dict()

    def training(self, small: bool = False) -> Job | None:
        """The job that trains the open big model, if there is one: hours in which nothing else can use or change it. With `small`
        also one that trains a model held in memory, which can be asked in between but mustn't go."""
        return next((j for j in self.jobs.values() if (self.big or small) and not j.done and j.kind in TRAINING), None)

    def unchanged_by_hand(self):
        """Refuse a change asked for while a big model is trained (or asked its questions afterwards): it would wait for
        hours without a word, or change the model between one question of its test and the next."""
        if (j := self.training()) is not None:
            raise RuntimeError(f"{self.model_name} is being trained ({j.progress:.0%} done), so it can't be changed now. Stop that "
                               "first, or wait until it is finished.")

    def stop_job(self, jid: str) -> dict:
        job = self.jobs[jid]
        if not hasattr(job, "stop"):
            raise RuntimeError("This job can't be stopped; it ends by itself.")
        job.stop()
        return job.as_dict()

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
        """Why a model can't be opened here, in plain words (None if it can). `m`: a picker entry (gguf_io.describe_file), with
        its `plan` (plan_for) where it is known."""
        if m.get("format") == "safetensors":
            return convert.why_not(m["path"]) or SAFETENSORS
        if m.get("error"):
            return m["error"]
        if m.get("missing_parts"):
            gone = m["missing_parts"]
            return (f"This model comes in {m.get('split')} files and {len(gone)} of them {'is' if len(gone) == 1 else 'are'} "
                    f"missing: {', '.join(gone[:3])}{' …' if len(gone) > 3 else ''}. Download the rest into the same folder "
                    "(if a download is still running, wait for it to finish).")
        arch, how = m.get("arch"), runs_on(m.get("arch"), m.get("mem_need") or 0, mem)
        if how == "memory":
            return None
        if m.get("gguf_type") in NO_MODEL:
            return NO_MODEL[m["gguf_type"]]
        if m.get("empty"):
            return "This file holds a model’s words and settings, but none of its weights."
        if m.get("silent"):
            return f"This model (“{arch}”) {SILENT[m['silent']]}. Periscope works with models that read a text and write the next word."
        p = m.get("plan") or {}
        if p.get("refused"):                     # read piece by piece from the file: too big only if nothing would fit
            return p["text"]
        if how == "big":
            return None
        try:
            return unknown_to_llama(arch) if arch else "This file doesn’t say what kind of model it is."
        except LlamaError as e:                  # the general engine's helper isn't there
            if arch in IN_MEMORY and mem and m.get("mem_need", 0) > 0.8 * mem:
                return (f"Too big to be held in this computer’s memory: that would take about {m['mem_need'] / 1e9:.0f} GB, and this "
                        f"machine has {mem / 1e9:.0f} GB. It can be read piece by piece instead. {e}")
            return str(e)

    def _about(self, m: dict) -> dict:
        """{"plan": memory.plan() where the model is read piece by piece, "family": what kind of model it is}, for a picker
        entry. Reading the whole index of a file takes a moment, so they are kept, in the data folder too, until it changes."""
        arch, how = m.get("arch"), runs_on(m.get("arch"), m.get("mem_need") or 0, total_memory())
        nothing = {"plan": None, "family": FAMILY.get(arch)}
        if how == "memory" or m.get("missing_parts") or m.get("error") or m.get("format") == "safetensors" or not m.get("path"):
            return nothing
        if not self._plans:
            try:
                self._plans = {k: v for k, v in json.loads((self.data_dir / "model-plans.json").read_text()).items()
                               if isinstance(v, dict) and {"plan", "family"} <= v.keys()}
            except (OSError, ValueError, AttributeError):
                pass
        parts, device = m.get("parts") or [m["path"]], str(pick_device())
        try:
            key = json.dumps(["2", device, total_memory(), *([p, os.path.getsize(p), os.path.getmtime(p)] for p in parts)])
            if key not in self._plans:
                head = HeaderOnly(parts)
                self._plans[key] = {"plan": memory.plan(head, device=device), "family": FAMILY.get(arch) or
                                    describe(head.meta, list(head.tensors))}
                self._plans_new = True
        except (OSError, ValueError, KeyError, TypeError, RuntimeError):
            return nothing                       # what is wrong with the file is said when it is opened
        return self._plans[key]

    def _keep_plans(self):
        if getattr(self, "_plans_new", False):
            self._plans_new = False
            (self.data_dir / "model-plans.json").write_text(json.dumps(dict(list(self._plans.items())[-2000:])))

    def plan_for(self, m: dict) -> dict | None:
        """memory.plan() for a picker entry that is read piece by piece from its file, None for one held in memory whole."""
        plan = self._about(m)["plan"]
        self._keep_plans()
        return plan

    def models(self):
        st, mem = self._settings(), total_memory()
        ms = list_ollama_models(cache_dir=self.data_dir)
        seen = {os.path.realpath(m["path"]) for m in ms if m.get("path")}
        ms += [m for m in local_models(st["model_folders"], st["recent_files"], cache_dir=self.data_dir)
               if os.path.realpath(m["path"]) not in seen]
        cur = os.path.realpath((self.model_info or {}).get("path") or "") if self.model_name else None
        for m in ms:
            self._sized(m)
        with ThreadPoolExecutor(8) as pool:                    # (of a model that is new here, its headers are read)
            about = list(pool.map(self._about, ms))
        self._keep_plans()
        for m, known in zip(ms, about):
            p = m["plan"] = known["plan"]
            m["big"] = m.get("format") != "safetensors" and runs_on(m.get("arch"), m["mem_need"], mem) != "memory"
            m["why"] = self.why_not(m, mem)
            m["fits"] = p["fits"] if p else None               # (of one held in memory whole nothing is said: it fits)
            m["tokens_per_second"] = [round(x, 3) for x in p["tokens_per_second"]] if p and p["tokens_per_second"] else None
            m["plan_text"] = (m.pop("plan") or {}).get("text")
            for k in ("size_bytes_total", "n_params"):
                m.setdefault(k, None)
            m.setdefault("missing_parts", [])
            m["supported"] = m["why"] is None
            if m.get("format") == "safetensors":
                m["needs"] = "convert" if m["why"] == SAFETENSORS else None        # (None: that can't be done, and "why" says why)
                m["converted"] = convert.made_of(self.data_dir, m["path"])
            m["loaded"] = bool(cur and m.get("path") and os.path.realpath(m["path"]) == cur) or (m.get("source") != "file" and m["name"] == self.model_name)
            m["family"] = known["family"]
            for k in ("template", "silent"):
                m.pop(k, None)
        return ms

    @staticmethod
    def _sized(m: dict) -> dict:
        if "mem_need" not in m:
            m["mem_need"] = int(_params_from_label(m.get("parameter_size")) * 1.1)
        return m

    def load(self, name: str, path: str | None = None, turn: bool = False):
        """Open a model, in place of the one that is open. `turn`: it is a variant build that asks, for its base model. The
        jobs that train take turns (packs.jobs.model_lock) and this one has it, so none of the others is at work."""
        if not self._opening.acquire(blocking=False):    # two asked at the same moment
            raise RuntimeError("A model is already loading")
        try:
            self._load(name, path, turn)
        finally:
            self._opening.release()

    def _load(self, name: str, path: str | None, turn: bool):
        if self.status["state"] == "loading":
            raise RuntimeError("A model is already loading")
        busy = None if turn else self.training(small=True)
        if busy is not None:                         # minutes or hours of work: not to be thrown away by a click
            raise RuntimeError(f"{self.model_name} is being trained ({busy.progress:.0%} done). Stop that first, or let it finish; "
                               "then open the other model.")
        info = None
        if path is None:
            for m in list_ollama_models(cache_dir=self.data_dir):
                if m["name"] == name:
                    info, path = m, m["path"]
            if not path or not os.path.exists(path):
                raise RuntimeError(f"Could not find a GGUF file for {name}")
            why = self.why_not({**self._sized(info), "plan": self.plan_for(info)}, total_memory())
            if why:
                raise RuntimeError(why)
        else:   # a .gguf file from anywhere on disk (Hugging Face, Atomic Chat, LM Studio, a file the user picked...)
            path = os.path.abspath(os.path.expanduser(path))
            if path.lower().endswith(".safetensors") or os.path.isfile(os.path.join(path, "config.json")):
                raise RuntimeError(convert.why_not(path) or SAFETENSORS)
            if os.path.isdir(path):
                raise RuntimeError("That's a folder. To list every model in it, use “Add a folder”; to open one model, pick its .gguf file.")
            if not os.path.isfile(path):
                raise RuntimeError(f"File not found: {path}")
            if not path.lower().endswith(".gguf"):
                raise RuntimeError("Periscope opens .gguf model files. A model that comes as .safetensors has to be made ready first: "
                                   "Periscope does that from its folder.")
            st = self._settings()
            given = describe_file(path, "Opened before")       # its `path` is the first part, whichever part was picked
            info = next((m for m in local_models(st["model_folders"], [], cache_dir=self.data_dir)
                         if os.path.realpath(m["path"]) == os.path.realpath(given["path"])), None) or given
            why = self.why_not({**info, "plan": self.plan_for(info)}, total_memory())
            if why:
                raise RuntimeError(why)
            name, path = info["name"], info["path"]
            st["recent_files"] = [path] + [f for f in st["recent_files"] if f != path][:11]
            self._save_settings(st)
        # What can be known before the open model has to go is found out here: then a file that is no good doesn't cost it.
        gf = open_parts(info.get("parts") or [path])
        try:
            if (empty := empty_share(gf)) > 0.25:
                raise Damaged(f"About {empty:.0%} of this model's file is empty: there are only zeros where its weights should be. The "
                              "download was probably broken off. Download it again.")
            need, mine = info.get("mem_need") or 0, self._made_with_own(name, info)
            how = runs_on(gf.arch(), need, total_memory(), mine)
            other = "graph" if how != "graph" else "memory" if gf.arch() in IN_MEMORY and need <= 0.8 * total_memory() else None
            if how == "graph" and self.model is not None and other is None and (why := llama_says_no(info.get("parts") or path)):
                raise RuntimeError(why)
        except BaseException:
            put_away(gf)
            raise
        self.status = {"state": "loading", "msg": "Reading GGUF", "progress": 0.02}

        def log(msg):
            m = re.match(r"loading weights (\d+)/(\d+)", msg)
            if m:
                self.status["progress"] = 0.05 + 0.9 * int(m.group(1)) / int(m.group(2))
            self.status["msg"] = msg

        before = self.model_name

        def run():
            try:
                try:
                    note = self._open(gf, how, name, info, log)
                except Exception as e:  # noqa: BLE001
                    if other is None or isinstance(e, Damaged) and how == "graph":
                        raise
                    # A variant that the code written for this family doesn't have, or more than fits in memory. (What it has
                    # read so far is let go of: the traceback would hold it.)
                    e.__traceback__ = None
                    print(f"{name}: {str(e).rstrip('.')}. Trying {'the general engine' if other == 'graph' else 'its own code'} instead.", flush=True)
                    try:
                        if other == "graph":
                            program()
                    except LlamaError as missing:
                        if isinstance(e, KeyError):
                            raise e from None
                        raise RuntimeError(f"{str(e).rstrip('.')}. {missing}") from e
                    self.status = {"state": "loading", "msg": "Opening it another way", "progress": 0.02}
                    try:
                        note = self._open(gf, other, name, info, log)
                    except Exception as again:  # noqa: BLE001 - what the family's own code said is about this file
                        print(f"{name}: {again}", flush=True)
                        raise (again if isinstance(again, Damaged) else e) from None
                if how == "memory" and mine and runs_on(gf.arch(), need, total_memory()) == "graph":
                    rest = ("with the older engine, because groups of its neurons are named, frozen, marked or saved in this project. "
                            "Without them it opens in the newer one, which teaches many times faster")
                    note = f"{note}; {rest}" if note else rest
                if empty > 0.02:
                    rest = f"but about {empty:.0%} of its weights are only zeros: if nobody made them so, the file is damaged"
                    note = f"{note}; {rest}" if note else rest
                self.status = {"state": "ready", "msg": f"{name} loaded on {self.model.device}" + (f", {note}" if note else ""),
                               "progress": 1.0, **({"plan_text": self.plan["text"]} if self.plan else {})}
            except Exception as e:  # noqa
                import traceback
                traceback.print_exc()
                if gf is not self.gf:
                    put_away(gf)
                why = (f"This file is incomplete: it holds no “{e.args[0]}”" if isinstance(e, KeyError) and e.args else str(e)) or \
                    e.__class__.__name__
                if before and self.model is None:
                    why = f"{why}{'' if why.endswith(('.', '!', '?', ')')) else '.'} {before} was closed to make room for it: open it again to go on."
                self.status = {"state": "error", "msg": why, "progress": 0.0}

        threading.Thread(target=run, daemon=True).start()

    def _open(self, gf, how: str, name: str, info: dict, log) -> str | None:
        """Open this file with one of the engines (`runs_on`), in place of the model that is open. Returns what the user should
        know. If it raises, nothing of the new model stays open."""
        model = plan = None
        try:
            tok = None if how == "graph" else make_tokenizer(gf)
            for j in self.jobs.values():                 # they work on the model that is about to go
                if isinstance(j, Job) and j.kind.split(":")[0] in ("labels", "skills", "trace", "compare", "export", "name", "try"):
                    j.stop()
            with self.gpu:
                self.close_model()
                if how == "memory":
                    model = IN_MEMORY[gf.arch()](gf, log=log)
                else:
                    plan = self._plan_big(gf)
                    self.status.update(plan_text=plan["text"], progress=0.05, msg="Opening the weights" if how == "big" else
                                       "Asking llama.cpp how this model works")
                    model = (BIG[gf.arch()] if how == "big" else GraphModel)(gf, log=log, budget=plan["budget"])
                tok = tok or self._words(gf, model)
                tok.chat.default_system = info.get("system")
                speed, passes = self._warm_up(model, tok)
            self.gf, self.tok, self.model, self.model_name, self.model_info = gf, tok, model, name, info
            self.opened += 1
            self.plan, self.speed, self._passes = plan, speed, passes
            return self.load_project()
        except BaseException:
            if model is not None and model is self.model:
                self.gf = None                           # (the other engine may still want it)
                self.close_model()
            else:
                shut(model)
            raise

    @staticmethod
    def _words(gf, model):
        """The vocabulary and the way to chat of a model on the general engine: what is written in its file. The families whose
        format is written out here keep that."""
        if gf.arch() in SUPPORTED_ARCHS:
            try:
                return make_tokenizer(gf)
            except Exception:  # noqa: BLE001 - another kind of vocabulary than this family's: llama.cpp knows them all
                pass
        return model.tokenizer

    def close_model(self):
        """Let go of the loaded model: its weights in memory, its files and everything computed with it."""
        model, gf = self.model, self.gf
        self.model = self.gf = self.tok = self.model_name = self.model_info = None
        self.plan = self.speed = self.strand_live = self.view_cache = None
        self.traces.clear()
        self.edit_cache.clear()
        shut(model)
        put_away(gf)
        if torch.backends.mps.is_available():
            torch.mps.empty_cache()
        give_back()

    def _plan_big(self, gf) -> dict:
        """What to expect of a big model here. When it doesn't fit in memory, the speed of its drive decides, so that is
        measured for a second instead of taken from a table."""
        device = str(pick_device())
        plan = memory.plan(gf, device=device)
        if plan["refused"]:
            raise RuntimeError(plan["text"])
        if not plan["fits"]:
            self.status.update(plan_text=plan["text"], msg="Measuring how fast the drive is", progress=0.04)
            plan = memory.plan(gf, device=device, drive=memory.measure_drive(gf) or None)
        return plan

    def _warm_up(self, model, tok) -> tuple[dict, list]:
        """The first pass through a model, timed, and a few single tokens: ({"tokens_per_second", "pass_seconds"},
        [(tokens, seconds)]).

        A big model also gets the first text 16 times side by side (fewer times where that would take long). That uses the
        same experts again, so it tells apart what a weight costs (read, expanded) and what a token costs (multiplied).
        Without it, how long labeling or training takes could only be told to within a factor of ten."""
        big = getattr(model, "big", False)
        ids, st = tok.doc("Hello world, warming up. The quick brown fox jumps over the lazy dog.") or [0], model.new_state()
        ids = ids[:max(1, getattr(model, "n_ctx", 1 << 30) - 8)]
        self.status.update(msg="Warming up: the first words are read from your drive" if big else "Warming up")
        hooks = {}
        if big:
            hooks["streams"] = lambda l, x: self.status.update(progress=0.1 + 0.5 * (l + 1) / model.L)
        else:                                      # the first pass of a model in memory is mostly the GPU getting ready
            model.forward(ids, model.new_state(), logits_for="none")
        t0 = time.monotonic()
        lg, _ = model.forward(ids, st, hooks=hooks)
        broken = bool(torch.isnan(lg).any() or (lg == math.inf).any())
        if broken and not isinstance(model, GraphModel):         # (the general engine may do better)
            raise RuntimeError("This file's numbers don't work out with the way Periscope computes this family of models.")
        if broken or float(lg.max()) == float(lg.min()):
            raise Damaged("The numbers in this model's file don't work out: " + (
                "its answer to the first words is no number at all" if broken else "it finds every word equally likely") +
                ". The file is probably damaged. Download it again.")
        nxt = int(lg.argmax())
        passes = [(len(ids), time.monotonic() - t0)]
        self.status.update(msg="Warming up: measuring the speed", progress=0.6)
        if big:
            busy = passes[0][1] - model.timing[-1]["read_seconds"]       # (a slow computer isn't kept busy for minutes with it)
            many = 16 if busy < 5 else 6 if busy < 12 else 3
            model.forward_many([ids] * many, logits_for="none", hooks=[
                {"streams": lambda l, x: self.status.update(progress=0.6 + 0.3 * (l + 1) / model.L)}] + [None] * (many - 1))
        t1, n = time.monotonic(), 0
        while n < 1 or (n < 4 and time.monotonic() - t1 < 4):
            lg, _ = model.forward([nxt], st)
            nxt, n = int(lg.argmax()), n + 1
        passes.append((1, (time.monotonic() - t1) / n))
        return {"tokens_per_second": round(1 / max(passes[1][1], 1e-6), 3), "pass_seconds": round(passes[0][1], 3)}, passes

    # ================================================================ how long things take
    def _seconds(self, tokens: float, texts: int = 1, layers: int = 0, passes: float = 1) -> tuple[float, float]:
        """(low, high) seconds for going `passes` times through `tokens` tokens of `texts` texts, `layers` of the layers also
        backwards, from the passes timed on this computer. A big model takes all texts along in one pass, and its own
        passes say what one costs (BigModel.seconds); one in memory takes them one by one, and its first two passes gave
        so much per pass and so much per token."""
        if self.big:
            low, high = self.model.seconds(max(1, round(tokens)), texts, layers)
            return passes * low, passes * high
        (many, long), (_, one) = self._passes
        token = max(0.0, (long - one) / max(1, many - 1))
        s = passes * (1 + 2 * layers / self.model.L) * (texts * max(0.0, one - token) + tokens * token)
        return 0.6 * s, 1.8 * s

    def _note_speed(self, seconds: list[float]):
        """What the words of an answer took, for the next estimate. (The first one waits for the prompt.)"""
        if len(seconds) > 4 and self.speed:
            now = 1 / max(float(np.median(seconds[1:])), 1e-6)
            self.speed["tokens_per_second"] = round(0.5 * self.speed["tokens_per_second"] + 0.5 * now, 3)

    def _expect(self, op: str, **kw) -> float:
        return sum(self.estimate(op, **kw)["seconds"]) / 2

    def estimate(self, op: str, tokens: int | None = None, steps: int | None = None, mode: str = "profile",
                 skill: str | None = None, form: str = "full", quant: str | None = None) -> dict:
        """How long something will take on this computer, before it starts: {"seconds": [low, high], "text", "measured"}.

        op: "label", "skills" (`mode` "profile", "sweep" or "verify"), "trace" (`tokens`: words to write), "saliency" (the
        gradient probe before training), "train" (`steps` of `tokens` tokens each), or "export" (which also says how big
        the file gets and how much room there is)."""
        self.require()
        m, extra = self.model, {}
        if op == "label":
            enc = self._sample_texts()[1]
            low, high = self._seconds(sum(map(len, enc)), len(enc), passes=1 if self.big else 2)
            high *= 1.3                                       # and the experts once more, on their average input
        elif op == "skills":
            keys = [skill] if mode == "sweep" and skill in PROBES else list(PROBES)
            times = m.L + 1 if mode == "sweep" else 2 if mode == "verify" or self.project.get("frozen") else 1
            enc = self._probe_texts(keys)[0]
            n, texts = times * sum(map(len, enc)), times * len(enc)
            parts = max(1, math.ceil(n / self._batch_tokens())) if self.big else 1        # as many as memory allows side by side
            low, high = self._seconds(n / parts, math.ceil(texts / parts), passes=parts)
        elif op == "trace":
            (low, high), words = self._seconds(32), (tokens or 160) / self.speed["tokens_per_second"]
            low, high = low + 0.3 * words, high + 1.4 * words                     # it may well stop earlier
        elif op == "saliency":
            low, high = self._seconds(tokens or 6 * 256, 6, m.L)
        elif op == "train":
            n = tokens or 384
            low, high = self._seconds(n, math.ceil(n / 384), m.L, steps or 60)
        elif op == "export":
            extra = self.export_size(form, quant)
            low, high = extra["bytes"] / 3e9, extra["bytes"] / 0.4e9              # copied: read and written
            if "room" in extra:                                                   # and calculated: about 100 MB a second and core
                low, high = low + extra["room"] / 1e9, high + extra["room"] / 0.1e9
        else:
            raise ValueError(f"Unknown operation “{op}”: label, skills, trace, saliency, train or export")
        sec = [round(low, 1), round(max(high, 0.1), 1)]
        a, b = say_seconds(sec[0]), say_seconds(sec[1])
        if a.split()[-1] == b.split()[-1]:
            a = a.split()[0]
        text = f"about {b}" if a.split()[0] == b.split()[0] else f"about {a} to {b}"
        return {"seconds": sec, "measured": op != "export",
                "text": f"{text}, from the speed {'typical of drives' if op == 'export' else 'measured on this computer'}", **extra}

    def require(self):
        if self.model is None:
            raise RuntimeError("No model loaded")
        return self.model

    # ================================================================ project persistence
    def _file(self) -> tuple:
        """The loaded model as periscope.projects knows it: (name, path, whether it is one of Ollama's)."""
        info = self.model_info or {}
        return self.model_name, info.get("path"), bool(info.get("path")) and info.get("source") not in ("file", None)

    def proj_dir(self) -> Path:
        d = projects.folder(self.data_dir, *self._file())
        d.mkdir(parents=True, exist_ok=True)
        return d

    def _made_with_own(self, name: str, info: dict) -> bool:
        """Whether somebody named, froze, marked or saved groups of this model's neurons when the code written for its family ran it. That
        sorts the neurons of a layer into groups by what they do, where the general engine takes neighbours: "group 5 of layer 3"
        (L3.G5) is another one. Everything else in a project means the same in both, and what Periscope found is found anew."""
        path = info.get("path")
        d = projects.folder(self.data_dir, name, path, bool(path) and info.get("source") not in ("file", None))
        try:
            p = json.loads((d / "project.json").read_text())
            used = json.dumps([p.get(k) for k in ("symbols", "frozen", "breakpoints", "modules")])
            return p.get("engine", "own") == "own" and bool(re.search(r"\bL\d+\.G\d", used))
        except (OSError, ValueError, AttributeError):
            return False

    def load_project(self) -> str | None:
        """What was saved for this model: its names, freezes, labels and weight edits. Returns what the user should know."""
        d = self.proj_dir()
        if self._file()[1]:
            projects.claim(d, *self._file())
        p = d / "project.json"
        self.project = json.loads(p.read_text()) if p.exists() else {}
        self.project.setdefault("symbols", {})
        self.project.setdefault("frozen", {})
        self.project.setdefault("breakpoints", [])
        self.project.setdefault("edits", [])
        self.project.setdefault("modules", {})
        self.project["engine"] = "graph" if self.general else "own"
        lp = d / "labels.json"
        self.labels = json.loads(lp.read_text()) if lp.exists() else None
        sp = d / "stats.npz"
        self.stats = dict(np.load(sp)) if sp.exists() else None
        if self.stats is not None and self.model is not None and (self.big and "ffn_perm" in self.stats or any(
                k not in self.stats or self.stats[k].shape != (self.model.L, n)
                for k, n in (("mix_p99", self.model.n_mix), ("ffn_p99", self.model.n_ffn_groups)))):
            self.stats = self.labels = None        # of another file of this name, or of the other engine: its parts are others
        if self.model is not None:
            self.model.ffn_perm = None
            if self.stats is not None and "ffn_perm" in self.stats and not self.big:
                self.model.ffn_perm = [torch.from_numpy(self.stats["ffn_perm"][l].astype(np.int64)).to(self.model.device)
                                       for l in range(self.model.L)]
        kp = d / "skills.json"
        self.skill_results = json.loads(kp.read_text()) if kp.exists() else None
        # re-apply saved weight edits
        if edits := self.project["edits"]:
            try:
                self.reapply_edits({e["tensor"] for e in edits})
            except Exception as ex:  # noqa: BLE001
                # A tensor another file of the same name doesn't have, or more than a smaller computer has room for: the
                # model opens without its edits, and they stay on disk.
                self.project["edits"] = []
                self.reapply_edits({e["tensor"] for e in edits if self._weight(e["tensor"]) is not None})
                kept = d / "edits-left-out.json"
                kept.write_text(json.dumps(edits, indent=1))
                why = f"{ex.args[0]} isn't in this file" if isinstance(ex, KeyError) and ex.args else str(ex).rstrip(".")
                return f"without its {len(edits)} saved weight edits, which can't be made ({why}); they are in {kept}"

    @property
    def big(self) -> bool:
        """Whether the loaded model is one that runs piece by piece from its file."""
        return bool(getattr(self.model, "big", False))

    @property
    def general(self) -> bool:
        """Whether it runs on the general engine."""
        return isinstance(self.model, GraphModel)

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
        """What the screens draw. A model on the general engine ("engine": "graph") says for each layer what it is made of
        (`_layer`), and describes its own kinds of layers ("layer_types")."""
        m = self.require()
        gf, graph = self.gf, self.general
        layers = []
        big, of = self.big, {}
        for n in gf.tensors:
            of.setdefault(n.split(".")[1] if n.startswith("blk.") else "", []).append(n)
        engram = getattr(getattr(m, "engram", None), "layer", None)
        for l in range(m.L):
            ts = of.get(str(m.block(l) if hasattr(m, "block") else l), [])
            heads, width = self.mixer_shape(l)
            n, kind = self.ffn_units(l)
            layers.append({"l": l, "type": m.layer_type(l), "mixer": [heads, width], "ffn": {"n": n, "kind": kind},
                           **({"engram": True} if l == engram else {}),
                           "params": int(sum(gf.tensors[n].n for n in ts)),
                           "tensors": [{"name": n, "dtype": gf.tensors[n].dtype, "shape": gf.tensors[n].shape} for n in sorted(ts)],
                           **(self._layer(l) if graph else {})})
        glob = [{"name": n, "dtype": gf.tensors[n].dtype, "shape": gf.tensors[n].shape}
                for n in (of.get("", []) if big else ("token_embd.weight", "output_norm.weight")) if n in gf.tensors]
        return {
            "name": self.model_name, "arch": gf.arch(), "path": gf.path,
            "params": int(gf.meta.get("general.parameter_count") or sum(t.n for t in gf.tensors.values())),
            "file_type": gf.meta.get("general.file_type"),
            "hp": {**m.hp_info(), "context": gf.hp("context_length")},
            "n_mix": m.n_mix, "n_ffn_groups": m.n_ffn_groups, "ffn_group_size": m.ffn_group,
            "moe": bool(m.moe), "experts": getattr(m, "n_exp", 0), "top_k": getattr(m, "top_k", 0),
            "family": m.describe() if graph else FAMILY.get(gf.arch()), "bos": bool(self.tok.bos_text),
            "layers": layers, "global": glob, "n_tensors": len(gf.tensors),
            "tied_embeddings": "output.weight" not in gf.tensors,
            "device": str(m.device), "big": big, "plan": self.plan, "speed": self.speed,
            "labels": self._sent_labels(), "project": self.project, "categories": CATEGORIES,
            "skills": self.skill_results,
            "info": {k: v for k, v in (self.model_info or {}).items() if k != "parameters"},
            **({"engine": "graph", "layer_types": self._layer_types(), "limits": self.limits(), "chat": self._chat_facts()} if graph else {}),
        }

    def _layer(self, l: int) -> dict:
        """What /structure says of a layer on the general engine: how many parts of what kind read the text, whether there is a
        picture of who looks at whom, what its feed-forward half is made of, and why something isn't there."""
        m, a = self.model, self.model.parts[l]
        u, comps, n = m.mixer_units(l), m.comp_heads(l), self.n_mixers(l)
        mixer = {"n": n, "dim": u["dim"], "unit": u["unit"]}
        if "parts" in u:                             # (they always have one head each)
            mixer["parts"] = [{**{k: x[k] for k in ("n", "dim", "unit")}, "back": x["kind"] == "attention"} for x in u["parts"] if x["n"]]
        elif comps is not None and n:                # several heads in each part: it is as wide as they are together
            mixer["dim"] = u["dim"] * max(1, u["n"] // n)
        units, kind = m.ffn_units(l)
        ffn = {"n": units, "kind": kind}
        if kind == "expert":
            ffn["k"] = min(units, int(a["experts"]["k"] or units))
        elif kind == "cluster":
            ffn["size"] = m.neurons(l) // DENSE_GROUPS
        w = m.window(l)
        return {"mixer": mixer, "ffn": ffn, "pattern": m.pattern(l), "lens": True, "why": m.why(l), "window": w,
                **({"block": m.block(l)} if m.block(l) != l else {}),
                **({"parallel": True} if a["mixers"] and a["mixer_reads"] is not None and a["mixer_reads"] == a["ffn_reads"] else {})}

    def _layer_types(self) -> dict:
        out = self.model.layer_types
        if "none" in out:
            out["none"] = {"short": "FFN", "name": "No mixer", "plain": "Works on each word by itself, without looking at the others."}
        return out

    def _chat_facts(self) -> dict:
        """Whether turns are written as the file says ("own"), why not, and whether the model can be asked to think first."""
        chat = self.tok.chat
        try:
            thinks = chat.render("Hi", think=True) != chat.render("Hi", think=False)
        except Exception:  # noqa: BLE001 - a template can fail in any way
            thinks = False
        return {"own": bool(getattr(chat, "own", True)), "problem": getattr(chat, "problem", None), "thinks": thinks}

    def _sent_labels(self) -> dict | None:
        """The labels as /structure sends them: of a model with very many parts without their examples (`label` has those)."""
        if not self.labels or not self.general or len(self.labels["components"]) <= MANY_PARTS:
            return self.labels
        short = ("cat", "label", "conf", "mu", "p99", "expert", "circuit")
        return {**self.labels, "short": True,
                "components": {c: {k: v[k] for k in short if k in v} for c, v in self.labels["components"].items()}}

    def label(self, cid: str) -> dict | None:
        """All there is about one labeled part."""
        found = ((self.labels or {}).get("components") or {}).get(cid)
        if found is None:
            raise RuntimeError(f"There is no label for {cid}.")
        return found

    def limits(self) -> dict:
        """{"look": the most tokens one trace can hold, prompt and answer together, "text": why}."""
        m = self.require()
        each = m.L * (m.n_mix + m.n_ffn_groups * (2 if m.moe else 1)) * 8 / 3            # bytes of a word, as they are sent
        room, most = max(256, int(SENT_ROOM / each)), getattr(m, "n_ctx", 1 << 30)
        if room < most:
            return {"look": room, "text": "It keeps what every part of every layer did at every word, and a longer text would be more than the "
                                          "screens can take in."}
        made_for = self.gf.hp("context_length")
        made_for = max(made_for) if isinstance(made_for, list) else made_for or 0
        return {"look": most, "text": "That is the longest text this model was made for." if most >= made_for else
                f"The model could take {made_for:,}, but Periscope opens it for {most:,}."}

    def _room(self, ids: list[int], max_new: int, look: bool = False) -> int:
        """How many tokens of an answer there is room for after these. RuntimeError if they are too many already, or none.
        look: every part is recorded."""
        if not ids:
            raise RuntimeError("There is nothing to read: the text is empty.")
        most = self.limits()["look"] if look and self.general else getattr(self.model, "n_ctx", None)
        if most is None:
            return max_new
        if len(ids) >= most:
            raise RuntimeError(f"This text is {len(ids):,} tokens long, and {'Periscope can record' if look else 'this model can read'} at "
                               f"most {most:,} here, the answer included. Shorten it.")
        return min(max_new, most - len(ids))

    def mixer_shape(self, l: int) -> tuple[int, int]:
        """(heads, numbers per head) of layer l's mixer output, before its output projection."""
        m = self.model
        if hasattr(m, "mixer_shape"):
            return m.mixer_shape(l)
        return (m.H, m.HD) if m.is_attn(l) or not hasattr(m, "ssm_vheads") else (m.ssm_vheads, m.ssm_state)

    def comp_heads(self, l: int) -> list[list[int]]:
        """The heads of each mixer component of layer l."""
        m = self.model
        ch = m.comp_heads(l) if hasattr(m, "comp_heads") else None if m.is_attn(l) else getattr(m, "dn_heads", None)
        return ch or [[h] for h in range(m.n_mix)]

    def n_mixers(self, l: int) -> int:
        """How many mixer components layer l has (0: nothing in it reads the text in separate parts)."""
        m = self.model
        if not self.general:
            return m.n_mix
        ch = m.comp_heads(l)
        return min(m.n_mix, m.mixer_shape(l)[0]) if ch is None else sum(1 for hs in ch if hs)

    def ffn_units(self, l: int) -> tuple[int, str]:
        """How many components layer l's FFN has, and what they are: experts, or clusters of neurons."""
        m = self.model
        if hasattr(m, "ffn_units"):
            return m.ffn_units(l)
        return m.n_ffn_groups, "expert" if m.moe else "cluster"

    # ================================================================ interventions
    def interventions(self, frozen: dict | None = None, steer: list | None = None):
        m = self.require()
        frozen = self.project.get("frozen", {}) if frozen is None else frozen
        ivs, blocked = [], {}
        for cid, spec in frozen.items():
            if cid.startswith("layer:"):
                if int(cid.split(":")[1]) < m.L:
                    ivs.append(Intervention(int(cid.split(":")[1]), "layer"))
                continue
            pc = parse_comp(cid)
            if not pc:
                continue
            l, kind, idx = pc
            unit = "head" if kind == "mixer" else self.ffn_units(l)[1] if l < m.L else ""
            if l >= m.L or idx >= (self.n_mixers(l) if kind == "mixer" else self.ffn_units(l)[0]):
                continue                          # saved for another model of the same name
            mode = spec if isinstance(spec, str) else spec.get("mode", "zero")
            k = 1.0 if isinstance(spec, str) else float(spec.get("k", 1.0))
            vec = None
            if self.big and unit == "expert":
                pass                              # frozen at the router: no vector to put in its place
            elif mode in ("mean", "clamp") and self.stats is not None:
                if kind == "ffn":
                    vec = torch.from_numpy(self.stats["ffn_mean"][l, self.group_neurons(l, idx)].astype(np.float32))
                else:
                    heads, width = self.mixer_shape(l)
                    o = self.stats["mix_mean"][l][:heads * width].reshape(heads, width)
                    vec = torch.from_numpy(o[self.comp_heads(l)[idx]].astype(np.float32))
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
            if unit == "expert" and ivs[-1].mode in ("zero", "mean"):
                blocked.setdefault(l, []).append(ivs[-1])
        for l, some in blocked.items():
            # The router picks another expert in place of a frozen one. Where too few are left to pick from, the frozen ones
            # are picked all the same, and what they write is left out.
            if len(some) > self.ffn_units(l)[0] - (m.parts[l]["experts"]["k"] if self.general else m.top_k):
                for iv in some:
                    iv.mode, iv.k, iv.vec = "scale", 0.0, None
        for s in steer or []:
            if not 0 <= int(s["layer"]) < m.L:
                raise RuntimeError(f"This model has layers 0 to {m.L - 1}; there is no layer {s['layer']} to steer at.")
            v = self.steer_vec(s["cat"], int(s["layer"]))
            if v is None and self.general and self.stats is not None:
                raise RuntimeError(f"There is no direction to steer towards “{s['cat']}”: labeling had no sample text about it that "
                                   "this model can read.")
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

    def start_trace(self, prompt: str, max_new: int = 160, **kw) -> dict:
        """`trace` in the background: the job's `partial` grows word by word, and stopping it keeps the words so far."""
        self.require()
        return self.run_job("trace", lambda job: self.trace(prompt, max_new, job=job, **kw),
                            self._expect("trace", tokens=max_new))

    def trace(self, prompt: str, max_new: int = 160, think: bool = False, system: str | None = None,
              frozen: dict | None = None, steer: list | None = None, raw: bool = False, job: Job | None = None):
        m, tok = self.require(), self.tok
        ids = tok.doc(prompt) if raw else tok.encode(tok.chat_prompt(prompt, system=system, think=think))
        max_new = self._room(ids, max_new, look=True)
        ivs = self.interventions(frozen, steer)
        rec = Recorder(m.L, keep_resid=not self.big)
        with self.gpu:
            t0 = time.time()
            out, more, took = self._answer(ids, max_new, rec, ivs, job)
        self._note_speed(took)
        dt = time.time() - t0
        R = {**rec.cat(), **more}
        all_ids = ids + out
        T = len(all_ids)
        # recorder covers positions 0..T-2 (the last sampled token is never fed back); pad last
        def padT(a):
            a = a[:, :T]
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
            "frozen": dict(frozen if frozen is not None else self.project.get("frozen", {})),
            "steer": steer or [], "text": tok.decode(out), "seconds": dt, "tps": len(out) / max(dt, 1e-6),
            "created": time.time(),
        }
        if self.big:       # the state each layer's guess is read from, for the last `read` positions; and its size
            tr["read"], tr["resid_norm"], tr["read_from"] = R["read"], padT(R["norm"]).numpy(), R["read_from"]
        else:
            tr["resid"] = padT(R["resid"])
        if m.moe:  # raw router weights: [L, T, experts], 0 for experts the token was not sent to
            tr["route"] = ffn.astype(np.float32)
            for l in range(m.L):
                if self.ffn_units(l)[1] != "expert":
                    tr["route"][l] = 0             # a layer without experts among them: its cells are clusters of neurons
        self.traces[tid] = tr
        size = lambda t: sum(a.nbytes for a in t.values() if isinstance(a, (np.ndarray, torch.Tensor)))      # noqa: E731
        while len(self.traces) > 12 or (len(self.traces) > 1 and sum(map(size, self.traces.values())) > TRACE_ROOM):
            self.traces.pop(next(iter(self.traces)))
        return self.trace_summary(tr)

    def _answer(self, ids: list[int], max_new: int, rec, ivs, job: Job | None = None) -> tuple[list[int], dict, list]:
        """The model's answer to `ids`, recorded in `rec`; for a big model also the state its guesses are read from
        ("read", [L + 1, positions, D], of position `read_from` on) and the size of its streams ("norm", [L + 1, T]); and
        the seconds each word took.
        With a job: the words show in its `partial`, and when it is stopped the answer ends there."""
        m, tok = self.model, self.tok
        out, took, t0 = [], [], time.monotonic()
        first = sum(self._seconds(len(ids))) / 2
        whole = max(1e-3, first + max_new / self.speed["tokens_per_second"])

        def show(tok_id=None):
            nonlocal t0
            if tok_id is not None:
                out.append(tok_id)
                took.append(round(time.monotonic() - t0, 3))
                t0 = time.monotonic()
            if job is not None:
                job.partial = {"n_prompt": len(ids), "pieces": [tok.piece(i) for i in out], "text": tok.decode(out),
                               "seconds": list(took), "max_new": max_new}
                job.step((first + len(out) / max_new * (whole - first)) / whole if out else None,
                         f"Word {len(out)} of at most {max_new}" if out else "Reading the prompt")
        show()
        if not self.big:
            try:
                m.generate(ids, max_new=max_new, stop_ids=tok.stop_ids, rec=rec, ivs=ivs, on_token=show)
            except Stopped:
                if not out:
                    raise
                job.stopped, job.msg = True, "Stopped"
            return out, {}, took
        # Only what the lens can show is kept of a long prompt: a full record of one is gigabytes.
        keep = max(64, int(READ_ROOM / ((m.L + 1) * m.D * 2)) - max_new)
        reads, norms, cur = [], [], None

        def see(l, x):
            if job is not None:
                job.check()
                if not out:
                    job.progress = max(job.progress, 0.98 * (l + 1) / m.L * first / whole)
            cur[0].append(m.readout(x[-keep:]).to(torch.float16))
            cur[1].append(m.mean(x).norm(dim=-1))
        st, feed = m.new_state(), ids
        try:
            for i in range(max_new + 1):
                cur = [], []
                lg, _ = m.forward(feed, st, rec, ivs, hooks={"streams": see})
                reads.append(torch.stack(cur[0]).cpu())
                norms.append(torch.stack(cur[1]).float().cpu())
                nxt = int(lg.argmax())
                if i == max_new or nxt in tok.stop_ids:
                    break
                show(nxt)
                feed = [nxt]
        except Stopped:
            if not out:
                raise
            job.stopped, job.msg = True, "Stopped"
        return out, {"read": torch.cat(reads, 1), "norm": torch.cat(norms, 1), "read_from": max(0, len(ids) - keep)}, took

    def _read(self, tr: dict, t: int):
        """What each layer's guess at position t of a trace is read from: [L + 1, D]."""
        if "resid" in tr:
            return tr["resid"][:, t]
        i = t - tr["read_from"]
        if i < 0:
            raise ValueError(f"Of a long prompt only the last part keeps every layer's guess: pick word {tr['read_from'] + 1} "
                             "or a later one.")
        if i >= tr["read"].shape[1]:
            return torch.zeros_like(tr["read"][:, 0])      # the last word: it was never fed back
        return tr["read"][:, i]

    def trace_summary(self, tr):
        T = len(tr["ids"])
        L = tr["mix"].shape[0]
        layer_act = np.concatenate([tr["mix"], tr["ffn"]], 2).mean(2)  # [L, T]
        if self.general:                                               # (of the parts a layer has, not of the most any has)
            has = np.array([self.n_mixers(l) + self.ffn_units(l)[0] for l in range(L)])
            layer_act = layer_act * ((tr["mix"].shape[2] + tr["ffn"].shape[2]) / np.maximum(has, 1))[:, None]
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
        if not 0 <= t < len(tr["ids"]):
            raise RuntimeError(f"This trace has words 0 to {len(tr['ids']) - 1}; there is no word {t}.")
        with self.gpu:
            ids, ps = m.lens(self._read(tr, t), max(1, min(k, m.vocab)))
        nxt = tr["ids"][t + 1] if t + 1 < len(tr["ids"]) else None
        rows = []
        for l in range(ids.shape[0]):
            rows.append({"layer": l - 1, "top": [{"id": int(i), "piece": tok.piece(int(i)), "p": round(float(p), 4)}
                                                  for i, p in zip(ids[l], ps[l])]})
        return {"t": t, "next": None if nxt is None else {"id": nxt, "piece": tok.piece(nxt)}, "rows": rows[1:]}

    def fired(self, tid: str, t: int, n: int = 16):
        tr = self.get_trace(tid)
        m = self.require()
        mix, ffn = tr["mix"][:, t], tr["ffn"][:, t]
        real = np.concatenate([np.array([has(l) for l in range(m.L)])[:, None] > np.arange(a.shape[1])[None] for has, a in
                               ((self.n_mixers, mix), (lambda l: self.ffn_units(l)[0], ffn))], 1)
        acts = np.where(real, np.concatenate([mix, ffn], 1), -1.0)      # [L, components]
        flat, n = acts.ravel(), min(max(int(n), 0), int(real.sum()))
        if not n:
            return []
        floor = np.partition(flat, flat.size - n)[flat.size - n]        # the n-th largest: only those can be among them
        items = []
        for i in np.flatnonzero(flat >= floor):
            l, c = divmod(int(i), acts.shape[1])
            items.append((float(flat[i]), comp_id(l, *(("mixer", c) if c < mix.shape[1] else ("ffn", c - mix.shape[1])))))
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
        res = self._read(tr, t).float().to(m.device)      # [L+1, D]
        with self.gpu:
            p = (m.unembed_read(res) if self.big else m.unembed(res)).softmax(-1)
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
            if l >= L or idx >= tr["mix" if kind == "mixer" else "ffn"].shape[2]:
                raise ValueError(f"This model has no part {cid}")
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
        norm = tr["resid_norm"][:, t] if "resid_norm" in tr else tr["resid"][:, t].float().norm(dim=-1)
        lens = self.lens(tid, t, 1)
        return {"t": t, "mix_out": finite(mo), "ffn_out": finite(fo), "resid_norm": finite(norm),
                "lens": [{"piece": r["top"][0]["piece"], "p": r["top"][0]["p"]} for r in lens["rows"]],
                "next": lens["next"]}

    # ================================================================ compare / diff
    def start_compare(self, prompt: str, max_new: int = 120, **kw) -> dict:
        """`compare` in the background: with a big model, two answers can take minutes."""
        self.require()
        return self.run_job("compare", lambda job: self.compare(prompt, max_new=max_new, job=job, **kw),
                            2 * self._expect("trace", tokens=max_new))

    def write(self, ids: list[int], max_new: int, job: Job | None = None, at: float = 0.0, share: float = 1.0, ivs=None,
              keep: list | None = None) -> list[int]:
        """The answer to a prompt, as the model's own `generate` writes it. A big model takes seconds for a word, so with a
        `job` this shows how far it is (from `at`, over `share` of the job) and a stop ends it within a layer. `keep` takes
        the log-probabilities each word was picked from."""
        m, stop = self.model, self.tok.stop_ids
        max_new = self._room(ids, max_new)
        if not self.big:
            return m.generate(ids, max_new=max_new, stop_ids=stop, ivs=ivs, on_token=None if job is None else lambda t: job.check())
        st, feed, out = m.new_state(), ids, []

        def see(l, x):
            if job is not None:
                job.step(at + share * min(1, (len(out) + (l + 1) / m.L) / max_new))
        while True:
            lg, _ = m.forward(feed, st, None, ivs, hooks={"streams": see})
            nxt = int(lg.argmax())
            if nxt in stop:
                return out
            if keep is not None:
                keep.append(lg.log_softmax(-1).cpu())
            out.append(nxt)
            if len(out) >= max_new:
                return out
            feed = [nxt]

    def _compare_big(self, ids, max_new, ivs, job):
        """Both answers and how far they are apart, with as few passes as possible: the logits of the plain answer come
        with writing it, and one more pass gives the changed model's on the same words."""
        m, tok = self.model, self.tok

        def write(ivs, at, keep=None):
            return self.write(ids, max_new, job, at, 0.45, ivs, keep)
        plain = []
        if job is not None:
            job.msg = "Writing the answer as the model is"
        base = write(None, 0.0, plain)
        if not ivs or not base:
            return base, base if not ivs else write(ivs, 0.45), 0.0, 1.0
        if job is not None:
            job.msg = "Writing it with your changes"
        patched = write(ivs, 0.45)
        kl, same, n0, out = 0.0, 0, len(ids) - 1, []

        def see(l, x):
            if job is not None:
                job.step(0.9 + 0.09 * (l + 1) / m.L)
            if l == m.L - 1:
                out.append(m.readout(x[n0:]))
        m.forward(ids + base[:-1], m.new_state(), None, ivs, logits_for="none", hooks={"streams": see})
        for i in range(0, len(base), 64):
            b = m.unembed_read(out[0][i:i + 64]).log_softmax(-1)
            a = torch.stack(plain[i:i + 64]).to(b.device)
            kl += float((b.exp() * (b - a)).sum())
            same += int((a.argmax(-1) == b.argmax(-1)).sum())
        return base, patched, kl / len(base), same / len(base)

    def compare(self, prompt: str, frozen: dict | None = None, steer: list | None = None, max_new: int = 120,
                job: Job | None = None):
        m, tok = self.require(), self.tok
        ids = tok.encode(tok.chat_prompt(prompt))
        max_new = self._room(ids, max_new)
        ivs = self.interventions(frozen, steer)
        with self.gpu:
            if self.big:
                base, patched, kl, agree = self._compare_big(ids, max_new, ivs, job)
            else:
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
        # What was put in at one place and left out at another is counted twice: never more than there are.
        n = max(len(bp), len(pp))
        changed = min(n, sum(max(a2 - a1, b2 - b1) for o, a1, a2, b1, b2 in sm.get_opcodes() if o != "equal"))
        return {"baseline": bp, "patched": pp, "ops": ops, "kl": round(kl, 4), "top1_agree": round(agree, 4),
                "changed": changed, "n": n}

    # ================================================================ labeling
    def start_labeling(self):
        self.require()
        return self.run_job("labels", self._label_big if self.big else self._labeling, self._expect("label"))

    def _sample_texts(self) -> tuple[list[tuple[str, str]], list[list[int]], int]:
        """The texts components are labeled with: [(category, text)], their token ids, and how many tokens at the start of
        each are left out (the start-of-text token is an outlier in every model that uses one). A text of which this model's
        vocabulary has no word at all isn't among them."""
        tok, s0 = self.tok, 1 if self.tok.bos_text else 0
        passages = [(c, p) for c in CAT_KEYS for p in CORPUS[c]] + [("neutral", p) for p in NEUTRAL]
        both = [(p, ids) for p, ids in zip(passages, [tok.doc(p) for _, p in passages]) if len(ids) > s0]
        if all(c == "neutral" for (c, _), _ in both):
            raise RuntimeError("This model's vocabulary has no words for any of the sample texts, so its parts can't be labeled.")
        return [p for p, _ in both], [ids for _, ids in both], s0

    @staticmethod
    def _component(means, zk, vals, p99: float, mu: float, tok_ctx, passages, keep: int = 8, sparse: bool = False) -> dict:
        """What the sample texts say about one component: `vals` is its activity at every token, `means` and `zk` its mean
        activity per category and how far that is above its own average."""
        sh = means / max(means.sum(), 1e-9)
        b = int(np.argmax(zk))
        conf = float(np.clip(zk[b] / 2.0, 0, 1))  # z of 2 std above its mean = full confidence
        top = np.argsort(-vals)[:keep]
        examples, toks = [], []
        for ti in top:
            if sparse and vals[ti] <= 0:
                break                              # an expert that few tokens went to
            pi, j, pieces = tok_ctx[ti]
            a0 = max(0, j - 8)
            examples.append({"pre": "".join(pieces[a0:j]), "tok": pieces[j], "post": "".join(pieces[j + 1:j + 4]),
                             "act": round(float(vals[ti] / max(p99, 1e-6)), 3), "cat": passages[pi][0]})
            if pieces[j].strip() and pieces[j] not in toks:
                toks.append(pieces[j])
        cat = CAT_KEYS[b] if conf >= 0.3 else None
        K = len(CAT_KEYS)
        entry = {"cat": cat, "label": None, "conf": round(conf, 3),
                 "share": {CAT_KEYS[k]: round(float(sh[k]), 3) for k in range(K)},
                 "z": {CAT_KEYS[k]: round(float(zk[k]), 2) for k in range(K)},
                 "examples": examples, "top_tokens": toks[:6], "mu": float(mu), "p99": float(p99),
                 "method": "corpus selectivity"}
        if cat:
            entry["label"] = f"{CATEGORIES[cat]}: {', '.join(repr(t) for t in toks[:3])}"
        return entry

    @staticmethod
    def _circuit(entry: dict, circ: dict | None):
        """Note what an attention head did on a sequence of random tokens that came twice."""
        if not circ:
            return
        entry["circuit"] = circ
        if circ["induction"] >= 0.25:
            entry.update(cat="circuit", label="Induction head", conf=round(min(1, circ["induction"] * 1.5), 3),
                         method="repeated-sequence attention test")
        elif circ["prev"] >= 0.45:
            entry.update(cat="circuit", label="Previous-token head", conf=round(min(1, circ["prev"]), 3),
                         method="repeated-sequence attention test")

    def _keep_labels(self, comps: dict, n_tok: int, method: str) -> dict:
        np.savez(self.proj_dir() / "stats.npz", **self.stats)
        n_lab = sum(1 for v in comps.values() if v["cat"])
        self.labels = {"components": comps, "created": time.time(), "corpus_tokens": int(n_tok), "n_labeled": n_lab,
                       "n_total": len(comps), "clustered": True, "method": method}
        (self.proj_dir() / "labels.json").write_text(json.dumps(self.labels))
        self.traces.clear()  # old traces used the previous FFN grouping
        return {"n_labeled": n_lab, "n_total": len(comps)}

    def _label_big(self, job: Job) -> dict:
        """Labels for a big model, from ONE pass over the weights: every sample text goes through a layer before the next
        layer is read (forward_many). A layer is finished as soon as all texts are through it: its experts' mean inputs
        go through the experts while those are still in memory, which gives what each writes; what that promotes is
        read off the output matrix at the end, for all at once. Kept until then: the activity of every component at every
        token (tens of MB) and one vector per expert (up to 200 MB)."""
        m, tok = self.require(), self.tok
        L, D, K, dev = m.L, m.D, len(CAT_KEYS), m.device
        passages, enc, s0 = self._sample_texts()
        enc = [e[:getattr(m, "n_ctx", None)] for e in enc]             # (for a model that was made for very short texts)
        scored = [i for i, (c, _) in enumerate(passages) if c != "neutral"]
        tc = np.array([CAT_KEYS.index(passages[i][0]) for i in scored for _ in enc[i][s0:]])
        tok_ctx = []
        for i in scored:
            pieces = [tok.piece(t) for t in enc[i]]
            tok_ctx += [(i, j, pieces) for j in range(s0, len(pieces))]
        cats = np.stack([tc == k for k in range(K)]).astype(np.float32)
        cats /= np.maximum(cats.sum(1, keepdims=True), 1)
        # the probe for induction heads: random tokens, twice
        hi, rng = min(30000, m.vocab), np.random.default_rng(0)
        rand = rng.integers(min(1000, hi // 2), hi, min(40, getattr(m, "n_ctx", 81) // 2 - 1)).tolist()
        pre, n = [tok.bos_id] if s0 else [], len(rand)
        rows = torch.arange(n, 2 * n - 1) + len(pre)
        prev = torch.arange(1, 2 * n) + len(pre)

        keys = CAT_KEYS + ["neutral"]
        resid = torch.zeros(L + 1, K + 1, D, device=dev)
        norm = torch.zeros(L + 1, device=dev)
        mix, ffn = [{} for _ in range(L)], [{} for _ in range(L)]      # layer -> {text: activity [tokens, components]}
        mix_sum, in_sum, act_sum = {}, {}, {}
        circuit, comps, writes = {}, {}, []                            # writes: (component ids, what they write [n, D])
        st = {f"{k}_{w}": np.zeros((L, c), np.float32) for k, c in (("mix", m.n_mix), ("ffn", m.n_ffn_groups))
              for w in ("p99", "mu")}
        ffn_mean, done, calls = {}, 0, (L + 1) * (len(enc) + 1)

        def finish(l):
            """All texts are through layer l: score its components."""
            units, unit = m.ffn_units(l)
            for kind, got, C in (("mixer", mix, self.n_mixers(l)), ("ffn", ffn, units)):
                a = torch.cat([got[l][i][:, :C] for i in scored]).float().cpu().numpy()                 # [tokens, C]
                got[l] = None
                if not C:
                    continue                               # this layer has no such part
                sparse = kind == "ffn" and unit == "expert"
                mu, sd, cm = a.mean(0), a.std(0) + 1e-9, cats @ a                                       # cm [K, C]
                p99 = np.percentile(a, 99, axis=0)
                if sparse:           # most experts see fewer than 1 % of the tokens: go by those they do see
                    p99 = np.array([np.percentile(v[v > 0], 99) if (v > 0).any() else 0 for v in a.T], np.float32)
                    p99 = np.where(p99 > 0, p99, p99.max())
                key = "mix" if kind == "mixer" else "ffn"
                st[f"{key}_p99"][l, :C], st[f"{key}_mu"][l, :C] = p99, mu
                z = (cm - mu) / sd
                for i in range(C):
                    cid = comp_id(l, kind, i)
                    if sparse and mu[i] <= 0:
                        comps[cid] = {"cat": None, "label": None, "conf": 0.0, "share": {}, "z": {}, "examples": [],
                                      "top_tokens": [], "mu": 0.0, "p99": float(p99[i]), "expert": {"usage": 0.0, "mean_weight": 0.0},
                                      "method": "no sample text used this expert"}
                        continue
                    comps[cid] = e = self._component(cm[:, i], z[:, i], a[:, i], p99[i], mu[i], tok_ctx, passages, 6, sparse)
                    if sparse:
                        e["expert"] = {"usage": round(float((a[:, i] > 0).mean()), 3), "mean_weight": round(float(mu[i]), 4)}
                    elif kind == "ffn":
                        G = m.neurons(l) // DENSE_GROUPS
                        e["neurons"] = {"first": list(range(i * G, i * G + min(12, G))), "n": int(G), "mix": {}}
                    else:
                        self._circuit(e, circuit.get(cid))
            if unit == "expert":
                w = act_sum.pop(l)
                es = torch.nonzero(w > 0)[:, 0].tolist()
                at = torch.tensor(es, dtype=torch.long, device=dev)
                xs = in_sum.pop(l)[at] / w[at][:, None]
                out = run_each(m, l, es, xs)
            else:
                es = [g for g in range(units) if comps[comp_id(l, "ffn", g)]["cat"]]
                ffn_mean[l] = (act_sum.pop(l) / len(tc)).cpu().numpy()
                if not es:
                    return
                G, x = m.neurons(l) // DENSE_GROUPS, torch.zeros(len(es), m.neurons(l), device=dev)
                for i, g in enumerate(es):
                    x[i, g * G:(g + 1) * G] = torch.from_numpy(ffn_mean[l][g * G:(g + 1) * G]).to(dev)
                out = (m.W[m.parts[l]["neurons"]["weight"]] if self.general else m.w(l, "ffn_down.weight")).mm(x)
            writes.append(([comp_id(l, "ffn", e) for e in es], out.to(torch.float16).cpu()))

        def hooks_for(i):
            k, held = keys.index(passages[i][0]), {}
            share = (len(enc[i]) - s0) * sum(1 for c, _ in passages if c == passages[i][0])

            def streams(l, x):
                nonlocal done
                done += 1
                r = m.mean(x)[s0:]
                resid[l + 1, k] += r.sum(0) / share
                norm[l + 1] += r.norm(dim=-1).mean() / len(enc)
                job.step(0.9 * done / calls, f"Reading {len(enc)} sample texts: layer {min(L, max(1, l + 1))} of {L}")
            if k == K:
                return {"streams": streams}

            def mixer(l, o):
                o = o[s0:]
                mix[l][i] = m.mixer_comp(l, o.view(len(o), *m.mixer_shape(l))).to(torch.float16)
                mix_sum[l] = mix_sum.get(l, 0) + o.sum(0)

            def after(l, act):
                act, h = act[s0:], held.pop(l)
                if m.ffn_units(l)[1] == "expert":
                    in_sum[l] = in_sum.get(l, 0) + act.T @ h
                    ffn[l][i] = act.to(torch.float16)
                else:
                    ffn[l][i] = m.dense_comp(act).to(torch.float16)
                act_sum[l] = act_sum.get(l, 0) + act.sum(0)
                if len(ffn[l]) == len(scored):
                    finish(l)
            return {"streams": streams, "mixer": mixer, "ffn": after, "ffn_in": lambda l, h: held.__setitem__(l, h[s0:])}

        def probe(l, a):                                                   # a [H, T, T]
            r, p = rows.to(a.device), prev.to(a.device)
            ind, pr = a[:, r, r - n + 1].mean(-1).tolist(), a[:, p, p - 1].mean(-1).tolist()
            for h in range(min(len(ind), self.n_mixers(l))):
                cid = comp_id(l, "mixer", h)
                circuit[cid] = {"induction": round(ind[h], 3), "prev": round(pr[h], 3)}
                if cid in comps:
                    self._circuit(comps[cid], circuit[cid])

        def count(l, x):
            nonlocal done
            done += 1
            job.check()
        with self.gpu, torch.no_grad():
            m.forward_many([pre + rand + rand] + enc, logits_for="none",
                           hooks=[{"attn": probe, "streams": count}] + [hooks_for(i) for i in range(len(enc))])
            job.step(0.9, "Reading off what each expert promotes")
            ids = [c for cs, _ in writes for c in cs]
            if ids and int(m.out_w.shape[1]) == D:                      # (else something stands between the layers and the words)
                ups, downs = self._top_tokens(torch.cat([w for _, w in writes]), 6, 4, job)
                for cid, up, down in zip(ids, ups, downs):
                    comps[cid]["promotes"] = [tok.piece(i) for i in up]
                    comps[cid]["suppresses"] = [tok.piece(i) for i in down]
        self.stats = {**st, "resid_norm": norm.cpu().numpy(),
                      "mix_mean": pad_rows([(mix_sum[l] / len(tc)).cpu().numpy() for l in range(L)], m.mix_dim),
                      "ffn_mean": pad_rows([ffn_mean.get(l, st["ffn_mu"][l]) for l in range(L)],
                                           max([m.n_ffn_groups, *(len(v) for v in ffn_mean.values())])),
                      **{f"resid_{c}": resid[:, i].cpu().numpy() for i, c in enumerate(keys) if any(c == x for x, _ in passages)}}
        order = {cid: i for i, cid in enumerate(comp_id(l, k, i) for l in range(L) for k, C in
                                                (("mixer", self.n_mixers(l)), ("ffn", m.ffn_units(l)[0])) for i in range(C))}
        res = self._keep_labels(dict(sorted(comps.items(), key=lambda kv: order[kv[0]])), len(tc),
                                "corpus selectivity + attention tests, all sample texts in one pass over the weights")
        job.msg = f"Labeled {res['n_labeled']}/{res['n_total']} components"
        return res

    def _top_tokens(self, vecs, up: int, down: int, job: Job | None = None):
        """The tokens each vector [n, D] raises and lowers most, with one pass over the output matrix, a block of its rows at
        a time: 20,000 experts times 250,000 tokens would be 20 GB at once."""
        m = self.model
        V, block = min(int(m.out_w.shape[0]), m.vocab), max(1024, min(1 << 15, (1 << 25) // m.D))     # (some tables are padded)
        best = [torch.zeros(len(vecs), 0), torch.zeros(len(vecs), 0, dtype=torch.int32)]
        worst = [b.clone() for b in best]
        for a in range(0, V, block):
            if job is not None:
                job.step(0.9 + 0.09 * a / V)
            w = m.out_w.full(torch.arange(a, min(V, a + block)))
            found = []
            for i in range(0, len(vecs), 1024):
                lg = vecs[i:i + 1024].to(w.device).float() @ w.T
                found.append([t.cpu() for t in (*lg.topk(min(up, lg.shape[1])), *(-lg).topk(min(down, lg.shape[1])))])
            v1, i1, v2, i2 = (torch.cat(c) for c in zip(*found))
            for keep, v, i, k in ((best, v1, i1, up), (worst, v2, i2, down)):
                v, i = torch.cat([keep[0], v], 1), torch.cat([keep[1], i.to(torch.int32) + a], 1)
                keep[0], at = v.topk(min(k, v.shape[1]), 1)
                keep[1] = i.gather(1, at)
        return best[1].tolist(), worst[1].tolist()

    def _labeling(self, job: Job) -> dict:
        was = self.require().ffn_perm
        try:
            return self._label_twice(job)
        except BaseException:
            self.model.ffn_perm = was          # the clusters the saved statistics are about
            raise

    def _label_twice(self, job: Job) -> dict:
        """Labels for a model held in memory: one pass over the sample texts to group its neurons, one to score the groups."""
        m, tok = self.require(), self.tok
        L, NM, NF, D, G = m.L, m.n_mix, m.n_ffn_groups, m.D, m.ffn_group
        FF = NF * G          # FFN units scored: neurons (dense) or experts (MoE)
        moe = bool(m.moe)
        K = len(CAT_KEYS)
        passages, enc, s0 = self._sample_texts()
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
                act = act[s0:, :FF]                # (neurons that are left over after 24 equal clusters belong to none)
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
            job.step(0.4 * (pi + 1) / len(passages), f"Pass 1/2: scoring {L * FF:,} "
                     f"{'expert routes' if moe else 'neurons'} ({pi + 1}/{len(passages)})")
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
            job.step(0.4 + 0.4 * (pi + 1) / len(passages), f"Pass 2/2: component activity ({pi + 1}/{len(passages)})")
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
        hi = min(30000, m.vocab)
        rand = rng.integers(min(1000, hi // 2), hi, 40).tolist()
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
                    entry = self._component(cmm[l, i], zall[l, i], allv[l, :, i], p99[l, i], mu[l, i], tok_ctx, passages)
                    if kind == "ffn" and moe:
                        entry["expert"] = {"usage": round(float((allv[l, :, i] > 0).mean()), 3),
                                           "mean_weight": round(float(allv[l, :, i].mean()), 4)}
                    elif kind == "ffn":
                        idx = perm[l, i * G:(i + 1) * G]
                        nc = neuron_cat[l, idx]
                        vals_c, counts = np.unique(nc, return_counts=True)
                        entry["neurons"] = {"first": idx[:12].tolist(), "n": int(G),
                                            "mix": {("general" if v == K else CAT_KEYS[v]): int(c2) for v, c2 in zip(vals_c, counts)}}
                    self._circuit(entry, circuit.get(cid))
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
                job.step(0.85 + 0.13 * (l + 1) / L)
        self.stats = {"mix_p99": mix_p99, "ffn_p99": ffn_p99, "mix_mu": mix_mu, "ffn_mu": ffn_mu, "ffn_mean": ffn_mean,
                      "mix_mean": (mix_sum / max(n_tok, 1)).cpu().numpy().astype(np.float32), "ffn_perm": perm,
                      "neuron_cat": neuron_cat.astype(np.int8), "neuron_strength": strength.astype(np.float16),
                      "resid_norm": (resid_norm / max(n_norm, 1)).astype(np.float32)}
        for c in resid_cat:
            self.stats[f"resid_{c}"] = (resid_cat[c] / max(resid_n[c], 1)).astype(np.float32)
        res = self._keep_labels(comps, n_tok, "per-neuron selectivity clustering + corpus selectivity + attention tests")
        job.msg = f"Labeled {res['n_labeled']}/{res['n_total']} components"
        return res

    def group_neurons(self, l: int, g: int):
        if self.big:              # an expert is its own group; a dense layer's clusters are neighbouring neurons
            G = 1 if self.ffn_units(l)[1] == "expert" else self.model.neurons(l) // DENSE_GROUPS
            return list(range(g * G, (g + 1) * G))
        G = self.model.ffn_group
        if self.stats is not None and "ffn_perm" in self.stats:
            return self.stats["ffn_perm"][l, g * G:(g + 1) * G].tolist()
        return list(range(g * G, (g + 1) * G))

    def start_name(self, cid: str) -> dict:
        """`name_component` in the background: with a big model, a few words can take minutes."""
        self.require()
        return self.run_job("name", lambda job: self.name_component(cid, job), self._expect("trace", tokens=16))

    def name_component(self, cid: str, job: Job | None = None):
        """Ask the loaded model itself to name a component from its top-activating examples."""
        m, tok = self.require(), self.tok
        if not self.labels or cid not in self.labels["components"]:
            raise RuntimeError("Run labeling first")
        lab = self.labels["components"][cid]
        if not lab["examples"]:
            raise RuntimeError("No sample text made this part work, so there is nothing to name it by.")
        ex = "\n".join(f"- ...{e['pre']}[[{e['tok']}]]{e['post']}..." for e in lab["examples"][:8])
        q = ("Below are text snippets where one internal feature of a language model fires most strongly. "
             "The token in [[double brackets]] is where it fires.\n" + ex +
             "\n\nGive a short name (2 to 5 words) for what this feature detects. Reply with only the name.")
        ids = tok.encode(tok.chat_prompt(q))
        with self.gpu:
            out = self.write(ids, 16, job)
        name = tok.decode(out).strip().strip('."').split("\n")[0][:60]
        if not name:
            raise RuntimeError("The model gave no name for this part. It keeps the one it has; you can type another.")
        lab["label"] = name
        lab["method"] = "LLM-named from top examples"
        (self.proj_dir() / "labels.json").write_text(json.dumps(self.labels))
        return lab

    # ================================================================ skills
    def _probe_ids(self, prompt: str) -> list[int]:
        tok = self.tok
        if prompt.startswith("@chat "):          # a chat turn, rendered in this model's own chat format
            return tok.encode(tok.chat_prompt(prompt[6:]))
        return (tok.doc(prompt) if prompt else []) or tok.doc("") or tok.encode("\n") or [0]

    def _probe_texts(self, keys: list[str]) -> tuple[dict, list]:
        """The skill questions as the texts to run and the numbers to read off them: ({token ids: {position: row}},
        [(skill, right option, [[(row, token), …] for each option])]). Options that begin alike share their text. No options
        for a question whose answers this model's vocabulary has no words for."""
        texts, items, rows = {}, [], 0
        for k in keys:
            for prompt, options, correct in PROBES[k]["items"]:
                p_ids, want = self._probe_ids(prompt), []
                said = [self.tok.encode(opt) for opt in options]
                for o_ids in said if all(said) else []:
                    picks = []
                    at = texts.setdefault(tuple(p_ids + o_ids[:-1]), {})
                    for j, t in enumerate(o_ids):
                        if len(p_ids) - 1 + j not in at:
                            at[len(p_ids) - 1 + j], rows = rows, rows + 1
                        picks.append((at[len(p_ids) - 1 + j], t))
                    want.append(picks)
                items.append((k, correct, want))
        return texts, items

    def _batch_tokens(self) -> int:
        """The most tokens one pass through a big model can take along here."""
        return self.model.batch_tokens()

    def _score_big(self, sets: list, keys: list[str], job=None, frac=(0, 1)) -> list[dict]:
        """score_skills for each of several sets of interventions, in as few passes over the weights as there is memory for:
        all options of all questions, under all sets, go through the layers together. What the output matrix reads is
        kept only where an option's token is predicted, and turned into probabilities a few hundred rows at a time."""
        m = self.model
        texts, items = self._probe_texts(keys)
        need: dict[int, set] = {}
        for _, _, want in items:
            for row, t in (x for picks in want for x in picks):
                need.setdefault(row, set()).add(t)
        todo = [(i, list(ids), where) for i in range(len(sets)) for ids, where in texts.items()]
        passes, room = [[]], 0
        for x in todo:
            if passes[-1] and room + len(x[1]) > self._batch_tokens():
                passes, room = passes + [[]], 0
            passes[-1].append(x)
            room += len(x[1])
        done, calls = 0, (m.L + 1) * len(todo)
        lp: list[dict] = [{} for _ in sets]

        def see(i, where, got):
            def streams(l, x):
                nonlocal done
                done += 1
                if job is not None:
                    job.step(frac[0] + (frac[1] - frac[0]) * 0.97 * done / calls)
                if l == m.L - 1:
                    got.append(([(i, row) for row in where.values()], m.readout(x[torch.tensor(list(where), device=x.device)])))
            return {"streams": streams}
        with self.gpu, torch.no_grad():
            for part in passes if todo else []:
                got: list = []
                m.forward_many([ids for _, ids, _ in part], ivs=[sets[i] or [] for i, _, _ in part], logits_for="none",
                               hooks=[see(i, where, got) for i, _, where in part])
                rows, read = [x for at, _ in got for x in at], torch.cat([h for _, h in got])
                for a in range(0, len(rows), 256):
                    lg = m.unembed_read(read[a:a + 256]).log_softmax(-1)
                    pick = [(r, t) for r, (_, row) in enumerate(rows[a:a + 256]) for t in need.get(row, ())]
                    at, tok = (torch.tensor(c, device=lg.device) for c in zip(*pick))
                    for (r, t), v in zip(pick, lg[at, tok].tolist()):
                        lp[rows[a + r][0]][(rows[a + r][1], t)] = v
        out = []
        for one in lp:
            res: dict = {k: {"acc": [], "margin": []} for k in keys}
            for k, correct, want in items:
                if not want:                       # it can't write the right answer: that is not knowing it, whatever is frozen
                    res[k]["acc"].append(0)
                    res[k]["margin"].append(0.0)
                    continue
                lps = [sum(one[x] for x in picks) for picks in want]
                res[k]["acc"].append(int(np.argmax(lps) == correct))
                res[k]["margin"].append(lps[correct] - max(v for i, v in enumerate(lps) if i != correct))
            out.append({k: {"acc": float(np.mean(v["acc"])), "margin": float(np.mean(v["margin"])), "n": len(v["acc"])}
                        for k, v in res.items()})
        return out

    def _score_item(self, prompt, options, correct, ivs):
        m, tok = self.model, self.tok
        p_ids = self._probe_ids(prompt)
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
        if self.big:
            return self._score_big([ivs], keys, job, frac)[0]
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
                    job.step(frac[0] + (frac[1] - frac[0]) * done / total)
            res[k] = {"acc": float(np.mean(acc)), "margin": float(np.mean(marg)), "n": len(acc)}
        return res

    def start_skills(self, mode: str = "profile", skill: str | None = None, components: list | None = None):
        self.require()
        if mode not in ("profile", "sweep", "verify"):
            raise RuntimeError(f"Unknown skill test “{mode}”")
        if mode == "sweep" and skill not in PROBES:
            raise RuntimeError("Pick a skill to sweep the layers for")

        def both(job, ivs, first, second):
            """The scores without and with interventions: in one pass of a big model, in two of one in memory."""
            if self.big:
                job.msg = f"{first} and {second[0].lower()}{second[1:]}" if ivs else first
                got = self._score_big([[], ivs] if ivs else [[]], list(PROBES), job)
                return got[0], got[-1]
            job.msg = first
            base = self.score_skills([], job=job, frac=(0, 0.5 if ivs else 1))
            job.msg = second
            return base, self.score_skills(ivs, job=job, frac=(0.5, 1)) if ivs else base

        def run(job):
            if mode == "profile":
                fz = self.project.get("frozen", {})
                base, patched = both(job, self.interventions() if fz else [], "Scoring baseline", "Scoring with current freezes")
                out = {k: {**PROBES[k], "items": None, "n": len(PROBES[k]["items"]),
                           "base": base[k], "patched": patched[k]} for k in PROBES}
                for v in out.values():
                    v.pop("items")
                self.skill_results = {**(self.skill_results or {}), "profile": out, "frozen": fz, "created": time.time()}
            elif mode == "sweep":
                m = self.model
                job.msg = f"Layer sweep for {skill}"
                if self.big:                         # the model with every layer left out in turn, side by side
                    got = self._score_big([[]] + [[Intervention(l, "layer")] for l in range(m.L)], [skill], job)
                    base = got[0][skill]["margin"]
                    drops = [base - r[skill]["margin"] for r in got[1:]]
                else:
                    base = self.score_skills([], [skill], job, (0, 1 / (m.L + 1)))[skill]["margin"]
                    drops = []
                    for l in range(m.L):
                        job.msg = f"Ablating layer {l + 1}/{m.L}"
                        r = self.score_skills([Intervention(l, "layer")], [skill], job,
                                              ((l + 1) / (m.L + 1), (l + 2) / (m.L + 1)))[skill]
                        drops.append(base - r["margin"])
                sw = (self.skill_results or {}).get("sweeps", {})
                sw[skill] = {"drop": drops, "base_margin": base}
                self.skill_results = {**(self.skill_results or {}), "sweeps": sw}
            result = None
            if mode == "verify":
                base, abl = both(job, self.interventions({c: "zero" for c in components or []}), "Scoring the whole model",
                                 "Ablating selected components")
                result = {"components": components, "base": base, "ablated": abl}
            (self.proj_dir() / "skills.json").write_text(json.dumps(self.skill_results or {}))
            job.msg = "Done"
            return result if result is not None else self.skill_results
        return self.run_job(f"skills:{mode}", run, self._expect("skills", mode=mode, skill=skill))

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
        if self.stats is None or f"resid_{cat}" not in self.stats or "resid_neutral" not in self.stats:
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
        """Weight slices (tensor, axis, start, stop) that belong to one component. Empty where its weights can't be told from
        those of its neighbours."""
        m = self.require()
        l, kind, idx = parse_comp(cid) or (m.L, "", 0)
        if l >= m.L or idx >= (self.n_mixers(l) if kind == "mixer" else self.ffn_units(l)[0]):
            raise RuntimeError(f"This model has no part {cid}")
        if hasattr(m, "ffn_slices"):
            return m.mixer_slices(l, idx) if kind == "mixer" else m.ffn_slices(l, idx)
        p = f"blk.{l}."
        if kind == "ffn" and self.ffn_units(l)[1] == "expert":   # its slice of every expert tensor plus its router row
            return [(p + n, 0, idx, idx + 1) for n in ("ffn_gate_up_exps.weight", "ffn_gate_exps.weight", "ffn_up_exps.weight",
                    "ffn_down_exps.weight", "ffn_gate_inp.weight", "exp_probs_b.bias") if p + n in self.gf.tensors]
        if kind == "ffn":
            nn = np.array(self.group_neurons(l, idx))
            return [(p + "ffn_gate.weight", 0, nn, None), (p + "ffn_up.weight", 0, nn, None), (p + "ffn_down.weight", 1, nn, None)]
        if hasattr(m, "mixer_slices"):
            return m.mixer_slices(l, idx)
        if not self.big:
            return [(p + "attn_q.weight", 0, idx * m.HD, (idx + 1) * m.HD),
                    (p + "attn_output.weight", 1, idx * m.HD, (idx + 1) * m.HD)]
        has = lambda n: p + n in self.gf.tensors                                                      # noqa: E731
        rows = lambda n, i, w, at=0: (p + n, 0, at + i * w, at + (i + 1) * w)                         # noqa: E731
        cols = lambda n, i, w: (p + n, 1, i * w, (i + 1) * w)                                         # noqa: E731
        kind_l = m.layer_type(l)
        if kind_l == "mla":            # what the head asks for, its own key and value expansions, and what it writes
            return [rows("attn_q_b.weight", idx, m.HDK), (p + "attn_k_b.weight", 0, idx, idx + 1),
                    (p + "attn_v_b.weight", 0, idx, idx + 1), cols("attn_output.weight", idx, m.HD)]
        if kind_l == "kda":            # q, k and v rows, how fast its memory fades, its output gate, and what it writes
            return [rows(f"{n}.weight", idx, m.kd) for n in ("attn_q", "attn_k", "attn_v", "ssm_f_b", "ssm_g_b")] + [
                cols("attn_output.weight", idx, m.kd)]
        if kind_l == "attn":           # its queries and their gate (one block of rows per head), and what it writes
            return [rows("attn_qkv.weight" if has("attn_qkv.weight") else "attn_q.weight", idx, 2 * m.HD),
                    cols("attn_output.weight", idx, m.HD)]
        d, Kd, Hv = m.ssm_state, m.key_dim, m.ssm_vheads
        qkv = "attn_qkv_gate.weight" if has("attn_qkv_gate.weight") else "attn_qkv.weight"
        gate, at = (qkv, 2 * Kd + Hv * d) if qkv == "attn_qkv_gate.weight" else ("attn_gate.weight", 0)
        # its key heads' q and k rows, unless another component reads them too: changing those would change that one as well
        others = {g for c, gs in enumerate(m.dn_kgroups) if c != idx for g in gs}
        out = [rows(qkv, g, d, first) for g in m.dn_kgroups[idx] if g not in others for first in (0, Kd)]
        for j in m.dn_heads[idx]:                                                                     # its value heads
            out += [rows(qkv, j, d, 2 * Kd), rows(gate, j, d, at), cols("ssm_out.weight", j, d)]
        return out

    def save_module(self, name: str, components: list[str], source: str = ""):
        self.project["modules"][name] = {"components": components, "source": source, "created": time.time()}
        self.save_project()
        return self.project["modules"][name]

    def transplant_targets(self, module: str):
        m = self.require()
        mod = self.project["modules"].get(module)
        out = []
        for t in self.models():
            if t.get("source") == "file" and (t.get("arch") != self.gf.arch() or t.get("missing_parts") or t.get("error")):
                continue                     # of the files outside Ollama, only this family's: there can be hundreds
            same_arch = t.get("arch") == self.gf.arch()
            same_shape = (same_arch and t.get("d_model") == m.D and t.get("layers") == self.gf.hp("block_count")
                          and (t.get("experts") or 0) == (self.gf.hp("expert_count") or 0))
            out.append({"name": t["name"], "arch": t.get("arch"), "layers": t.get("layers"), "d_model": t.get("d_model"),
                        "experts": t.get("experts"), "path": t.get("path"), "source": t.get("source"),
                        "methods": {
                            "patch": "ok" if same_shape else "no",
                            "amplify": "ok" if t["loaded"] else "no",
                            "steer": "ok" if same_shape else ("approx" if same_arch else "no"),
                            "distill": "planned",
                        }})
        return {"module": mod, "targets": out}

    def build_module_model(self, module: str, target: str, method: str, k: float, out_name: str, register: bool | None = None,
                           job: Job | None = None):
        """Write a new GGUF with a module's weight slices patched in from the loaded model ('patch') or scaled by k in place
        ('amplify'), and make it an Ollama model (`register`; by default when the target is one and isn't a big model:
        Ollama would copy its many GB once more)."""
        self.require()
        if module not in self.project["modules"]:
            raise RuntimeError(f"There is no module “{module}”")
        mod = self.project["modules"][module]
        found = [t for t in self.models() if t.get("path") and target in (t["name"], t["path"])]
        found.sort(key=lambda t: (t["path"] != target, not t["loaded"]))             # (two files can have the same name)
        if not found:
            raise RuntimeError("Target model not found")
        tinfo = found[0]
        if tinfo.get("missing_parts"):
            raise RuntimeError(self.why_not(tinfo, 0))
        dst = open_parts(tinfo.get("parts") or [tinfo["path"]])
        where: dict[str, list] = {}
        for cid in mod["components"]:
            slices = self.module_slices(cid)
            if not slices:
                raise RuntimeError(f"The weights of {cid} lie mixed with those of the parts beside it, so it can't be cut out of this "
                                   "model. Leave it out of the module.")
            for (tn, axis, a, b) in slices:
                if method == "amplify" and tn.endswith("exp_probs_b.bias"):
                    continue                        # how often an expert is picked isn't how much it does
                where.setdefault(tn, []).append((axis, a if b is None else slice(a, b)))
        for tn in where:
            if tn not in dst.tensors:
                raise RuntimeError(f"{tinfo['name']} has no tensor {tn}: it isn't built like the loaded model")
            if list(dst.tensors[tn].shape) != list(self.gf.tensors[tn].shape):
                raise RuntimeError(f"{tn} has another shape in {tinfo['name']}: {list(dst.tensors[tn].shape)} there, "
                                   f"{list(self.gf.tensors[tn].shape)} here")
        scale = k if method == "amplify" else 1.0

        def whole(tn):
            new, src = dst.load(tn).copy(), self.current_array(tn)
            for axis, ix in where[tn]:
                sl = (ix, slice(None)) if axis == 0 and new.ndim > 1 else (ix,) if axis == 0 else (slice(None), ix)
                new[sl] = src[sl] * scale
            return new
        replaced = {}
        for tn, sls in where.items():
            if isinstance(self._weight(tn), Experts):       # one expert at a time, when its turn to be written comes
                replaced[tn] = {e: (lambda tn=tn, e=e: self._weight(tn).full(e) * scale) for _, sl in sls
                                for e in range(sl.start, sl.stop)}
            else:
                replaced[tn] = lambda tn=tn: whole(tn)
        path = self._export_path(out_name)
        wrote = self._write_copy(dst, path, replaced, job)
        res = {"path": path, "tensors": len(replaced), "bytes": wrote["bytes"], "serve": serve_command(path)}
        if register if register is not None else (tinfo.get("source") == "ollama" and not tinfo.get("big")):
            res.update(self._register(out_name, path, tinfo))
        return res

    @staticmethod
    def _register(name: str, path: str, info: dict) -> dict:
        """Add a finished file to Ollama, to chat as the model of `info` does: {"ollama", "log"}, or {"note"} where Ollama isn't
        installed: the file works without it."""
        if ollama_program() is None:
            return {"note": f"{NO_OLLAMA}. llama.cpp and other programs can run the file as it is."}
        log = ollama_create(name, path, info.get("renderer"), info.get("parser"), info.get("parameters") or "", info.get("template"),
                            info.get("system"))
        return {"ollama": name, "log": log}

    # ================================================================ weights
    # A big model's weights stay in their file. An edit is kept as float32 next to it, per matrix, and in a stack of
    # experts per expert (Matrix.set, Experts.set), so what is edited is all that takes memory.
    def _weight(self, name: str):
        """The handle of a tensor the model runs with, without the strand that may be live on it (None: not used)."""
        W = self.model.W.get(name)
        return W.base if hasattr(W, "base") and hasattr(W, "delta") else W

    def original_array(self, name: str) -> np.ndarray:
        if self.big and len(self.gf.tensors[name].shape) == 3 and "_exps." in name:
            raise RuntimeError(f"{name} is read one expert at a time")
        return self.gf.load(name)

    def current_array(self, name: str) -> np.ndarray:
        if self.big:
            W = self._weight(name)
            a = self.original_array(name) if W is None else W.numpy() if isinstance(W, (Matrix, Experts)) else W.cpu().numpy()
            return a.reshape(tuple(reversed(self.gf.tensors[name].shape)))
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

    def _with_edits(self, name: str, arr: np.ndarray, edits: list[dict]) -> np.ndarray:
        """`arr`, the tensor's own weights, changed by its edits, one after the other."""
        for e in edits:
            if e.get("op") == "strand":   # a strand merged into the weights (strand_jobs.apply)
                from .strand_jobs import delta_array
                try:
                    arr += delta_array(self, e).astype(arr.dtype)
                except Exception as ex:  # noqa: BLE001 — its files are gone: the rest of the model still loads
                    print(f"strand {e.get('strand')} merged into {name} can't be read ({ex}); left out", flush=True)
            else:
                self.apply_op(arr, e)
        return arr

    def _touched(self, name: str, e: dict) -> list[int]:
        """The experts an edit of a stack of experts [in, out, E] changes. Its rows are counted over the whole stack."""
        _, out, E = self.gf.tensors[name].shape
        if e.get("idx") is not None:
            return sorted({int(i) // out for i in e["idx"]}) if e.get("axis", "x") != "x" else list(range(E))
        return list(range(max(0, int(e["y0"])) // out, min(E - 1, int(e["y1"]) // out) + 1))

    def _for_expert(self, name: str, e: dict, i: int) -> dict:
        """The part of such an edit that falls on expert i, with rows counted within it."""
        out = self.gf.tensors[name].shape[1]
        d = {**e, "seed": int(e.get("seed", 0)) + 7919 * i}               # other noise for each
        if e.get("idx") is None:
            return {**d, "y0": max(0, int(e["y0"]) - i * out), "y1": min(out - 1, int(e["y1"]) - i * out)}
        return d if e.get("axis", "x") == "x" else {**d, "idx": [int(r) % out for r in e["idx"] if int(r) // out == i]}

    def _edits_room(self) -> tuple[int, int]:
        """(bytes the edits take in memory, bytes they may take): a fifth of what the model's weights may, or 1 GB."""
        shapes = {n: self.gf.tensors[n].shape for n in {e["tensor"] for e in self.project["edits"]} if n in self.gf.tensors}
        need = 0
        for n, sh in shapes.items():
            if isinstance(self._weight(n), Experts):
                need += 4 * sh[0] * sh[1] * len({i for e in self.project["edits"] if e["tensor"] == n for i in self._touched(n, e)})
            else:
                need += 4 * math.prod(sh)
        return need, int(max(1e9, 0.2 * self.plan["budget"]))

    def _reapply_big(self, name: str):
        """Bring one tensor of a big model in line with the project's edits, reading only what they touch."""
        m, W = self.model, self._weight(name)
        edits = [e for e in self.project["edits"] if e["tensor"] == name]
        if W is None:
            raise RuntimeError(f"Periscope doesn't run {name}, so changing it would do nothing.")
        with self.gpu, torch.no_grad():
            if isinstance(W, Experts):
                mine: dict[int, list] = {}
                for e in edits:
                    for i in self._touched(name, e):
                        mine.setdefault(i, []).append(self._for_expert(name, e, i))
                for i in [i for i in W.edited if i not in mine]:
                    del W.edited[i]
                for i, es in mine.items():
                    W.set(self._with_edits(name, np.array(m.store.read(name, i).cpu().numpy()), es), e=i)
            elif isinstance(W, Matrix):
                if edits:
                    W.set(self._with_edits(name, np.array(m.store.read(name).cpu().numpy()), edits))
                else:
                    W.reset()
            else:
                arr = self._with_edits(name, self.original_array(name).copy(), edits)
                W.copy_(torch.from_numpy(arr).reshape(W.shape).to(W.device))

    def reapply_edits(self, names):
        m = self.require()
        if self.big:
            need, room = self._edits_room()
            if need > room:
                raise RuntimeError(f"These edits would take {need / 1e9:.1f} GB of memory next to the model, and {room / 1e9:.1f} "
                                   "GB is the most that leaves it room to run." + (
                                       " Change fewer experts at a time (each band of rows of a stack of experts is one expert)."
                                       if any(e.get("op") != "strand" and isinstance(self._weight(e["tensor"]), Experts)
                                              for e in self.project["edits"]) else ""))
            for name in names:
                self._reapply_big(name)
            m.store.budget = max(memory.FLOOR, self.plan["budget"] - need)
            return
        for name in names:
            arr = self._with_edits(name, self.original_array(name).copy(), [e for e in self.project["edits"] if e["tensor"] == name])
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

    def _checked_edit(self, e: dict) -> dict:
        """An edit of a big model with its region checked. With "expert", rows (y0, y1, or idx along y) count within that
        expert, and without a region it is all of it; stored, rows always count over the whole stack."""
        name, sh = e["tensor"], self.gf.tensors[e["tensor"]].shape
        W = self._weight(name)
        if name.startswith("per_layer_token_embd") and not self.general:
            raise RuntimeError("The table of short phrases can't be edited: it is read a few rows at a time and never whole.")
        if W is None:
            raise RuntimeError(f"Periscope doesn't run {name}, so changing it would do nothing.")
        if e.get("op") not in ("zero", "scale", "prune", "noise", "mean"):
            raise RuntimeError(f"Unknown edit “{e.get('op')}”: zero, scale, prune, noise or mean")
        cols, rows = int(sh[0]), int(math.prod(sh[1:]))
        ex = e.pop("expert", None)
        if ex is not None and isinstance(W, Experts):
            out, ex = int(sh[1]), int(ex)
            if not 0 <= ex < sh[2]:
                raise RuntimeError(f"{name} has {sh[2]} experts; there is no number {ex}")
            along = e.get("idx") is not None and e.get("axis", "x") != "x"
            if e.get("idx") is not None and not along:
                raise RuntimeError("Whole columns belong to every expert: give rows, or a rectangle, to change one expert")
            if along and max(map(int, e["idx"])) < out:
                e["idx"] = [int(i) + ex * out for i in e["idx"]]
            elif not along:
                e = {"x0": 0, "x1": cols - 1, "y0": 0, "y1": out - 1, **e}
                if int(e["y1"]) < out:
                    e["y0"], e["y1"] = int(e["y0"]) + ex * out, int(e["y1"]) + ex * out
            if self._touched(name, e) != [ex]:
                raise RuntimeError(f"These rows aren't all expert {ex}'s: its rows are {ex * out} to {(ex + 1) * out - 1}")
        if e.get("idx") is not None:
            top = cols if e.get("axis", "x") == "x" or len(sh) == 1 else rows
            if not e["idx"] or min(map(int, e["idx"])) < 0 or max(map(int, e["idx"])) >= top:
                raise RuntimeError(f"{name} has {'columns' if top == cols else 'rows'} 0 to {top - 1}")
        else:
            need = ("x0", "x1") if len(sh) == 1 else ("x0", "x1", "y0", "y1")
            if any(k not in e for k in need):
                raise RuntimeError("Say which weights to change: x0, x1, y0 and y1, or idx and axis")
            if not (0 <= int(e["x0"]) <= int(e["x1"]) < cols and (len(sh) == 1 or 0 <= int(e["y0"]) <= int(e["y1"]) < rows)):
                raise RuntimeError(f"{name} has columns 0 to {cols - 1} and rows 0 to {rows - 1}")
        return e

    def add_edit(self, e: dict):
        self.require()
        if e["tensor"] not in self.gf.tensors:
            raise RuntimeError("Unknown tensor")
        if e["tensor"] == "token_embd.weight" and not self.big:
            raise RuntimeError(f"The word table of {self.model_name} can't be edited while the model is held in memory whole: it has "
                               f"{self.model.vocab:,} rows.")
        if self.big:
            e = self._checked_edit(dict(e))
        e = {**e, "id": uuid.uuid4().hex[:6], "created": time.time()}
        self.project["edits"].append(e)
        try:
            self.reapply_edits({e["tensor"]})
        except Exception:
            self.project["edits"].remove(e)            # it changed nothing: it doesn't fit, or can't be done
            raise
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

    def _rows_of(self, name: str, rows: np.ndarray, edited: bool = True) -> np.ndarray:
        """Some rows of a big model's tensor, counted over all its axes but the last: only those are read."""
        W, S = self._weight(name), self.model.store
        a = S.rows(name, rows).cpu().numpy()
        if edited and isinstance(W, Experts) and W.edited:
            out = W.shape[1]
            for i in np.flatnonzero(np.isin(rows // out, list(W.edited))):
                a[i] = W.edited[int(rows[i]) // out][int(rows[i]) % out].cpu().numpy()
        elif edited and isinstance(W, Matrix) and W.edited is not None:
            a = W.edited.reshape(-1, W.shape[-1])[torch.from_numpy(rows).to(W.edited.device)].cpu().numpy()
        elif edited and isinstance(W, torch.Tensor):
            a = W.reshape(-1, W.shape[-1])[torch.from_numpy(rows).to(W.device)].cpu().numpy()
        return a

    def _view_big(self, name: str, expert: int | None, H: int) -> tuple[np.ndarray, np.ndarray, int, bool]:
        """(current weights, original weights, rows there are, whether it is edited) for tensor_view: all of a matrix, or of
        one expert, and evenly spread rows of what is too big to read for a picture (a stack of experts, a word table)."""
        W, sh = self._weight(name), self.gf.tensors[name].shape
        cols, rows, S = int(sh[0]), int(math.prod(sh[1:])), self.model.store
        stack = len(sh) == 3 and "_exps." in name       # (also in the blocks of the draft head, which Periscope doesn't run)
        if expert is not None:
            if not stack:
                raise RuntimeError(f"{name} holds no experts")
            if not 0 <= expert < sh[2]:
                raise RuntimeError(f"{name} has {sh[2]} experts; there is no number {expert}")
            orig = S.read(name, expert).cpu().numpy()
            edited = expert in getattr(W, "edited", ())
            return (W.full(expert).cpu().numpy() if edited else orig), orig, int(sh[1]), edited
        if rows * cols > VIEW_ROOM:
            n = max(H, VIEW_ROOM // 4 // cols)
            pick = (np.arange(n, dtype=np.int64) * rows + rows // 2) // n
            orig, edited = self._rows_of(name, pick, False), any(e["tensor"] == name for e in self.project["edits"])
            return (self._rows_of(name, pick) if edited else orig), orig, rows, edited
        edited = any(e["tensor"] == name for e in self.project["edits"])
        if stack:                                  # a small model's: all of it, expert by expert
            orig = np.concatenate([S.read(name, i).cpu().numpy() for i in range(sh[2])])
            return (np.concatenate([W.full(i).cpu().numpy() for i in range(sh[2])]) if edited else orig), orig, rows, edited
        orig = self.original_array(name).reshape(-1, cols)
        return (self.current_array(name).reshape(-1, cols) if edited else orig), orig, rows, edited

    def tensor_view(self, name: str, W: int = 640, H: int = 280, expert: int | None = None):
        self.require()
        if name not in self.gf.tensors:
            raise RuntimeError(f"No tensor {name}")
        info, total = self.gf.tensors[name], None
        if self.big:
            cur, orig, total, edited = self._view_big(name, expert, H)
        elif name == "token_embd.weight":
            Wq = self.model.W[name]
            V = Wq.q.shape[0]
            rows_idx = torch.arange(0, V, max(1, V // 4000), device=Wq.q.device)
            cur = Wq.full(rows_idx).cpu().numpy()
        else:
            cur = self.current_array(name)
        if not self.big:
            edited = name in self.edit_cache
            orig = self.original_array(name) if edited else cur
        if expert is not None and not self.big and cur.ndim == 3:
            if not 0 <= expert < len(cur):
                raise RuntimeError(f"{name} has {len(cur)} experts; there is no number {expert}")
            cur, orig = cur[expert], orig[expert]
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
            "vshape": [int(info.shape[0]), total or int(cur2.shape[0])] if len(info.shape) > 1 else [int(cur.shape[-1])],
            "experts": int(info.shape[2]) if len(info.shape) == 3 and (not self.big or "_exps." in name) else 0,
            **({"expert": expert} if expert is not None else {}), **({"sampled": len(cur2)} if total and total > len(cur2) else {}),
            "grid": {"w": int(w), "h": int(h), "cur": b64f16(g_cur), "orig": b64f16(g_orig)},
            "stats": {"mean": float(samp.mean()), "std": float(samp.std()), "min": float(samp.min()),
                      "max": float(samp.max()), "zeros": float((np.abs(samp) < 1e-8).mean())},
            "hist": {"lo": lo, "hi": hi, "cur": hist_c.tolist(), "orig": hist_o.tolist()},
            "sd": sd,
        }

    def tensor_value(self, name, x, y, expert: int | None = None):
        if self.big:
            sh = self.gf.tensors[name].shape
            W, row = self._weight(name), int(y) + (int(expert) * int(sh[1]) if expert is not None else 0)
            if len(sh) == 1:
                return float(W.reshape(-1)[int(x)] if isinstance(W, torch.Tensor) else self.original_array(name)[int(x)])
            if not (0 <= int(x) < sh[0] and 0 <= row < math.prod(sh[1:])):
                raise RuntimeError(f"{name} has no row {row}, column {x}")
            if isinstance(W, torch.Tensor):
                return float(W.reshape(-1, sh[0])[row, int(x)])
            return float(self._rows_of(name, np.array([row]))[0, int(x)])
        a = self.current_array(name)
        if a.ndim == 3:
            a = a[int(expert)] if expert is not None else a.reshape(-1, a.shape[-1])
        return float(a[x]) if a.ndim == 1 else float(a[y, x])

    # ================================================================ export
    def _export_path(self, name: str) -> str:
        if not slug(name or ""):
            raise RuntimeError("Give the new model a name")
        out_dir = self.proj_dir() / "exports"
        out_dir.mkdir(exist_ok=True)
        path = out_dir / f"{slug(name)}.gguf"
        if any(os.path.realpath(p) == os.path.realpath(path) for p in self.gf.paths):
            raise RuntimeError("That is the file of the model that is open. Pick another name.")
        return str(path)

    def _export_file(self, name: str, quant: str | None) -> str:
        """Where a full copy goes. In another size it has that in its name, so that several can be kept."""
        path = self._export_path(name)
        if quant is None or Path(path).stem.lower().endswith(quant.lower()):
            return path
        return self._export_path(f"{Path(path).stem}-{quant}")

    @staticmethod
    def _quant(quant: str | None) -> str | None:
        """The size that was asked for, None for "same": every weight that wasn't changed stays as it is."""
        q = (quant or "same").upper()
        if q not in ("SAME", *convert.SIZES):
            raise RuntimeError(f"There is no size “{quant}” here. These are: same, {', '.join(convert.SIZES)}.")
        return None if q == "SAME" else q

    def _write_copy(self, src, path: str, replaced: dict, job: Job | None = None) -> dict:
        """write_edited_gguf, with its size checked against the free space first and its progress shown."""
        need = edited_gguf_size(src, replaced)
        free = room_for(path, need, f"The new file ({Path(path).name})")

        def progress(done, total):
            if job is not None:
                job.step(done / total, f"Writing {done / 1e9:.1f} of {total / 1e9:.1f} GB ({free / 1e9:.0f} GB were free)")
        return write_edited_gguf(src, path, replaced, progress)

    def _replaced(self) -> dict:
        """The edited weights as write_edited_gguf takes them."""
        if not self.big:
            return dict(self.edit_cache)
        out = {}
        for name in dict.fromkeys(e["tensor"] for e in self.project["edits"]):
            W = self._weight(name)
            if isinstance(W, Experts):
                out[name] = {e: (lambda W=W, e=e: W.full(e)) for e in W.edited}
            else:
                out[name] = lambda name=name: self.current_array(name)
        return out

    def export_size(self, form: str = "full", quant: str | None = None) -> dict:
        """{"bytes": of the file `export` would write, "free": on its drive}. (An adapter: at most a few hundred MB.) With `quant` also
        "room": what it takes while it is being made, with the full copy on the way."""
        self.require()
        quant = self._quant(quant)
        free = shutil.disk_usage(self.proj_dir()).free
        if form == "adapter":
            parts = [(e["tensor"], int(e["rank"])) for e in self.project["edits"] if e.get("op") == "strand"]
            if live := self.strand_live:
                from .strand_jobs import _stores
                fit = _stores(self)[0].get(live["id"])["fits"][live["key"]]
                parts += [(t, int(fit["rank"])) for t in fit["targets"]]
            n = sum(4 * rank * sum(self.model.W[t].shape[:2]) for t, rank in parts)
            return {"bytes": n, "free": free}
        same = edited_gguf_size(self.gf, self._replaced())
        if quant is None:
            return {"bytes": same, "free": free}
        n = convert._dry([str(p) for p in self.gf.paths], quant, list(self._replaced()))[0]
        return {"bytes": n, "free": free, "room": same + n}

    def export_sizes(self) -> dict:
        """What a full copy can be saved as: {"same": bytes, "type": the size the open model has, "free", "choices": [{"quant", "size",
        "text", "fits", "trains", "warning"}]}, from the finest down."""
        same = self.export_size()
        return {"same": same["bytes"], "free": same["free"], "type": (self.model_info or {}).get("quantization"),
                "choices": convert.choices(self.gf, pick_device(), list(self._replaced()))}

    def start_export(self, out_name: str, form: str | None = None, register: bool = False, quant: str | None = None) -> dict:
        """`export` in the background, after what can be checked now was: a whole copy of a big model takes minutes."""
        self.require()
        form = form or ("full" if self._quant(quant) else self.export_form())
        self._exportable(form, quant)                  # (first: nobody should make room for a file that can't be)
        size = self.export_size(form, quant)
        if form == "full":
            path = self._export_file(out_name, self._quant(quant))
            room_for(path, size.get("room", size["bytes"]), f"The new file ({Path(path).name})" + (
                ", with the full copy that is needed on the way," if "room" in size else ""))
        size = size["bytes"]
        job = self.run_job("export", lambda job: self.export(out_name, register, form, job, quant), 2 * size / 1.5e9)
        if not self.jobs[job["id"]].msg:
            job["msg"] = f"Writing {size / 1e9:.1f} GB" if form == "full" else "Writing the adapter"
        return {**job, "form": form, "bytes": size}

    def export_form(self) -> str:
        """"adapter" when all that changed is a strand: a file of a few MB next to a model of tens of GB. Else "full"."""
        hand = any(e.get("op") != "strand" for e in self.project["edits"])
        return "adapter" if self.big and not hand and (self.project["edits"] or self.strand_live) else "full"

    def _exportable(self, form: str, quant: str | None = None):
        edits = self.project["edits"]
        if form not in ("adapter", "full"):
            raise RuntimeError(f"Unknown form “{form}”: adapter or full")
        if self._quant(quant) and form == "adapter":
            raise RuntimeError("An adapter has no size to choose: it holds only what was learned. Save a full copy to pick one.")
        if form == "adapter" and any(e.get("op") != "strand" for e in edits):
            raise RuntimeError("An adapter can only hold a strand (a learned change), and there are edits made by hand here. "
                               "Save a full copy instead, or undo them.")
        if form == "adapter" and not edits and not self.strand_live:
            raise RuntimeError("There is no strand to save as an adapter: build or apply one first.")
        if form == "full" and not edits:
            raise RuntimeError("No weight edits to export" + (
                ". A strand that is live is not one yet: merge it into the weights first, or save it as an adapter."
                if self.strand_live else ""))
        if self.big and form == "full" and self.strand_live:
            raise RuntimeError("A strand is live, and it wouldn't be in the new file, which holds the weight edits only. Merge it "
                               "into the weights first (Strands), or turn it off.")

    def _export_adapter(self, out_name: str) -> dict:
        """What strands changed, as a LoRA file for llama.cpp (big/adapter.py): the merged ones and the live one together."""
        from .big import adapter
        from .strand_jobs import _stores
        folder, store = self.proj_dir() / "exports" / slug(out_name), _stores(self)[0]
        merged: dict[tuple, dict] = {(e["strand"], e["key"]): e for e in self.project["edits"]}
        live = self.strand_live
        if not merged:
            return adapter.export_strand(self, live["id"], folder, out_name)
        parts = []
        for (sid, key), e in merged.items():
            names = {x["tensor"] for x in self.project["edits"] if (x["strand"], x["key"]) == (sid, key)}
            deltas = {n: ab for n, ab in store.load_delta(sid, key).items() if n in names}
            parts.append((deltas, float(e["alpha"]) / int(e["rank"]) * float(e.get("k", 1.0))))
        if live:
            s = store.get(live["id"])
            fit = s["fits"][live["key"]]
            merged[live["id"], live["key"]] = {"name": s["name"], "k": live["k"]}
            parts.append((store.load_delta(live["id"], live["key"]), float(fit["alpha"]) / int(fit["rank"]) * live["k"]))
        deltas, alpha = adapter.combine(parts)
        names = [f"Strand “{e.get('name')}” ({sid})" + (f", strength {e['k']:g}" if e.get("k", 1) != 1 else "") + "."
                 for (sid, _), e in merged.items()]
        return adapter.write_bundle(folder, self.gf, deltas, alpha, name=out_name, facts=names, base=self.gf.path)

    def export(self, out_name: str, register: bool = True, form: str | None = None, job: Job | None = None, quant: str | None = None):
        """Save what was changed: as an adapter, or as a whole new GGUF. `quant`: "same", or one of convert.SIZES, for a copy with all
        its weights in that many bits (the edited copy is written first, then made smaller, then deleted)."""
        self.require()
        quant = self._quant(quant)
        form = form or ("full" if quant else self.export_form())
        self._exportable(form, quant)
        if form == "adapter":
            res = self._export_adapter(out_name)
            return {**res, "form": "adapter", "bytes": res.get("size"), "serve": res["command"]}
        path = self._export_file(out_name, quant)
        replaced = self._replaced()
        if quant is None:
            wrote = self._write_copy(self.gf, path, replaced, job)
        else:
            size = self.export_size("full", quant)
            wrote = convert.write_smaller(path, quant, lambda file, job: self._write_copy(self.gf, file, replaced, job), size["bytes"],
                                          size["room"] - size["bytes"], job, list(replaced))
        res = {"path": path, "tensors": list(replaced), "form": "full", "bytes": wrote["bytes"], "serve": serve_command(path),
               **({"quant": quant, "warning": wrote["warning"]} if quant else {})}
        if register:
            res.update(self._register(out_name, path, self.model_info or {}))
        return res
