"""llama.cpp's own description of a model, for (nearly) every architecture it knows.

`Llama` starts engine/native's small program, periscope-graph, one per open model. It reads a GGUF's metadata (never its
weights, so a 180 GB model opens in seconds) and says, for every piece of text it is given, which operations llama.cpp
would compute and with which inputs. Periscope runs those itself. llama.cpp can crash on a damaged file or a model it
half knows; then only that program is gone, and what was asked of it raises a LlamaError that says so in plain words.

    m = Llama("Qwen3-8B-Q4_K_M.gguf")           # any part of a split model
    s = m.step(m.tokenize("The capital of France is"), outputs="last")
    s.graph["tensors"]                          # what to compute (the same object for the same shape of step)
    s.blob                                      # this step's inputs: tokens, positions, masks, cache slots

`Tokenizer` has the interface of periscope/tokenizer.py's, for any vocabulary llama.cpp knows, with the chat template that
is in the file. `why_not(path)` says in a sentence why a model can't be opened, or None.
"""
from __future__ import annotations

import array
import datetime
import itertools
import json
import os
import re
import subprocess
import sys
import threading
import weakref
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

from ..gguf_io import split_parts

OPEN_SECONDS = 600        # how long the program may take to open a model, and to answer anything else, before it is
ANSWER_SECONDS = 300      # taken for stuck (a damaged file can send llama.cpp round in circles)
KEEP_TENSORS = 400_000    # graphs kept for steps of the same shape, counted in tensors (a big model's graph has 5,000)
ANY_TIME = ("tokenize", "pieces", "vocab", "clear", "lora")      # questions that don't depend on the text read so far
EXE = "periscope-graph" + (".exe" if os.name == "nt" else "")


class LlamaError(RuntimeError):
    """What llama.cpp couldn't do, in words for people."""


def program() -> str:
    """Where periscope-graph is: PERISCOPE_GRAPH, next to the packaged engine, or where engine/native/build.py puts it."""
    asked = os.environ.get("PERISCOPE_GRAPH")
    if asked:
        if Path(asked).is_file():
            return asked
        raise LlamaError(f"PERISCOPE_GRAPH names a file that isn't there: {asked}")
    build = Path(__file__).resolve().parents[2] / "native" / "build" / EXE
    places = [Path(sys.executable).resolve().parent / EXE] if getattr(sys, "frozen", False) else []
    for p in [*places, build]:
        if p.is_file():
            return str(p)
    maker = build.parents[1] / "build.py"
    if getattr(sys, "frozen", False) or not maker.is_file():        # a download: the Windows one runs from source, without build.py
        raise LlamaError(f"A part of Periscope is missing: {EXE}, which reads this kind of model. Install Periscope again."
                         + (" If it goes missing once more, a virus scanner may have taken it away." if os.name == "nt" else ""))
    quoted = [f'"{p}"' if " " in str(p) else str(p) for p in (sys.executable, maker)]
    raise LlamaError("Opening this kind of model needs a small program that isn't built yet. In a terminal, run: " + " ".join(quoted))


def version() -> str:
    """The llama.cpp that periscope-graph was built from, as "b13562 d0a75b3...". "" when it is too old to say."""
    p = subprocess.run([program(), "--version"], stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60,
                       creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return p.stdout.strip().removeprefix("llama.cpp ")


class Graph(dict):
    """One recording: {"id", "nodes", "logits", "tensors": [...]}. A dict that things can be attached to and that can be
    referred to weakly, so what is made from a graph can go when the graph does."""


@dataclass
class Step:
    graph: Graph | None       # what to compute; the same object for every step of the same shape
    blob: bytes               # this step's inputs, at each input tensor's `at` and `size` (mode "real": the logits, f32)
    n_tokens: int
    pos: int                  # how many tokens were read before this step
    seen: list | None = None  # mode "real", after `watch`: [{"name", "op", "type", "ne", "data"}] in the order computed


def _quiet_end(proc):
    """Lets a helper go: it ends when its stdin closes. Waits for it, so no dead process stays behind."""
    for f in (proc.stdin, proc.stdout):
        try:
            f.close()
        except OSError:
            pass
    try:
        proc.wait(timeout=2)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()


class Llama:
    """One open model in a helper process of its own. Safe to use from several threads (one question at a time).

    `path`: a .gguf file, any part of a split model, or the list of all its parts in order (parts that aren't named the
    usual way). `n_ctx`: the longest text it will be given. `mode`: "graph"; "words" opens only the vocabulary; "real" (for
    tests) loads the weights and lets llama.cpp compute, and `step` then returns its logits."""

    def __init__(self, path, n_ctx: int = 4096, mode: str = "graph"):
        self.paths, self.n_ctx, self.mode = _parts(path), int(n_ctx), mode
        self.info: dict = {}
        self.pos = 0
        self._lock = threading.RLock()
        self._proc = self._end = self._lost = None
        self._closed, self._targets = False, None
        self._numbers = itertools.count()
        self._graphs: OrderedDict[int, Graph] = OrderedDict()
        with self._lock:
            self._open()

    # ------------------------------------------------------------------------------------------------ what can be asked
    def step(self, ids, outputs: str = "last") -> Step:
        """Reads these tokens after the ones before, and returns what to compute for them. `outputs`: which tokens' logits
        come out: "last", "all" or "none"."""
        ids, blob = _tokens(ids)
        with self._lock:
            if self._lost or self.info["why_not"]:
                raise LlamaError(self._lost or self.info["why_not"])
            said, blob = self._ask("step", outputs, blob=blob)
            graph = None
            if self.mode != "real":
                known = said["id"]
                if "graph" in said:
                    said["graph"]["id"] = next(self._numbers)     # (the program counts from 0 again when it is started again)
                    self._graphs[known] = Graph(said["graph"])
                self._graphs.move_to_end(known)
                graph = self._graphs[known]
                self._forget_old()
            self.pos = said["pos"] + len(ids)
            seen = None
            if self.mode == "real":
                blob, more = blob[:said["rows"]], blob[said["rows"]:]
                seen = [{**{k: t[k] for k in ("name", "op", "type", "ne")}, "data": more[t["at"]:t["at"] + t["size"]]} for t in said["seen"]]
            return Step(graph, blob, len(ids), said["pos"], seen)

    def skip(self, ids):
        """Reads these tokens without a word about them, which is quicker: for a text that was computed before, and whose
        memory is kept elsewhere."""
        ids, blob = _tokens(ids)
        with self._lock:
            if self._lost or self.info["why_not"]:
                raise LlamaError(self._lost or self.info["why_not"])
            self.pos = self._ask("skip", blob=blob)[0]["pos"] + len(ids)

    def rewind(self, n: int) -> bool:
        """Keeps only the first `n` tokens. False (and nothing changes) when this model's kind of memory can't go back;
        then `clear()` and read the text again."""
        with self._lock:
            if self._lost:
                raise LlamaError(self._lost)
            if not self._ask("rewind", int(n))[0]["done"]:
                return False
            self.pos = min(self.pos, int(n))
            return True

    def clear(self):
        """Forgets the text. All memory ("state" tensors) is zero again."""
        with self._lock:
            self._lost, self.pos = None, 0
            if self._proc is not None:
                self._ask("clear")

    def tokenize(self, text: str, special: bool = True, bos: bool = False) -> list[int]:
        """`special`: read "<|im_end|>" and the like as tokens. `bos`: with the tokens llama.cpp puts around a text."""
        ids = array.array("i")
        ids.frombytes(self._ask("tokenize", int(bos), int(special), blob=text.encode("utf-8", "replace"))[1])
        return ids.tolist()

    def pieces(self, ids, special: bool = True) -> list[bytes]:
        """The bytes each token stands for. (A character can span tokens, so these are bytes.) `special`: control tokens
        as their own text, instead of nothing."""
        ids = array.array("i", ids)
        return _cut(self._ask("pieces", int(special), blob=ids.tobytes())[1], len(ids))

    def vocab(self) -> dict:
        """The vocabulary: {"type", "pre", "n", "bos", "eos", "add_bos", "end" (tokens that end an answer), "template", …,
        "tokens" (their texts, as the file writes them), "attrs" (llama.cpp's llama_token_attr bits)}."""
        said, blob = self._ask("vocab")
        n = said["n"]
        attrs = array.array("I")
        attrs.frombytes(blob[:4 * n])
        said["attrs"] = attrs.tolist()
        said["tokens"] = [t.decode("utf-8", "replace") for t in _cut(blob[4 * n:], n)]
        return said

    def lora_targets(self) -> set[str]:
        """The weights a LoRA adapter really reaches in llama.cpp: it is given an adapter with a pair for every matrix, and
        these are the ones whose pair turns up in what it computes. The text read so far stays as it is."""
        if self._targets is None:
            with self._lock:
                said = None
                for tables in (1, 0):       # (a pair for the table of tokens is more than some models' code can take)
                    try:                    # a program of its own: when llama.cpp crashes over it, this text isn't lost
                        with Llama(self.paths, n_ctx=256) as other:
                            said = other._ask("lora", tables)[0]["names"]
                        break
                    except LlamaError:
                        if not tables:
                            raise
                self._targets = frozenset(said)
        return set(self._targets)

    def watch(self, names):
        """Mode "real": from now on every step also returns the tensors of these names that llama.cpp computed, to compare
        with. Starts a new text."""
        self._lost, self.pos = None, 0
        self._ask("watch", blob="\0".join(names).encode())

    @property
    def alive(self) -> bool:
        """Whether the program is running. When it isn't, the next question (or `clear()`) starts it again."""
        return self._proc is not None and self._proc.poll() is None

    @property
    def lost(self) -> bool:
        """Whether the program went, and with it the text it had read: `clear()`, and read it again from its start."""
        return self._lost is not None

    def close(self):
        with self._lock:
            self._closed = True
            self._graphs.clear()
            self._let_go()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # ---------------------------------------------------------------------------------------------------- the program
    def _open(self):
        env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}     # they change what it does
        try:
            proc = subprocess.Popen([program()], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env,
                                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        except OSError as e:
            raise LlamaError(f"Periscope can't start {EXE}: {e.strerror or e}") from None
        self._proc, self._end = proc, weakref.finalize(self, _quiet_end, proc)
        self._graphs.clear()
        try:
            names = [os.fsencode(p) if os.name != "nt" else str(p).encode() for p in self.paths]
            info, _ = self._ask("open", self.n_ctx, self.mode, blob=b"\0".join(names), wait=OPEN_SECONDS)
        except LlamaError:
            self._let_go()
            raise
        self.info = {**info, "files": [str(p) for p in self.paths], "why_not": _unfit(info) if self.mode == "graph" else None}

    def _let_go(self):
        if self._end is not None:
            self._end()
        self._proc = self._end = None

    def _forget_old(self):
        held = sum(len(g["tensors"]) for g in self._graphs.values())
        while held > KEEP_TENSORS and len(self._graphs) > 1:
            which, g = self._graphs.popitem(last=False)
            held -= len(g["tensors"])
            self._ask("forget", which)

    def _ask(self, command: str, *args, blob: bytes = b"", wait: float | None = None) -> tuple[dict, bytes]:
        wait = wait or ANSWER_SECONDS
        with self._lock:
            if self._closed:
                raise LlamaError("This model was closed.")
            if self._proc is not None and self._proc.poll() is not None and (command in ANY_TIME or not self.pos and command != "open"):
                # It was ended while nobody asked it anything, as computers do when memory is short. This question needs
                # nothing of what it had read.
                if self.pos:
                    self._lost = f"llama.cpp's program is gone: {_ended(self._proc)}. The text read so far has to be read again from its start."
                self.pos = 0
                self._let_go()
            if self._proc is None:         # it crashed at an earlier question: start again
                self._open()
            proc, late = self._proc, threading.Event()

            def too_late():
                late.set()
                proc.kill()
            timer = threading.Timer(wait, too_late)
            timer.daemon = True
            timer.start()
            try:
                kind, said, data = _talk(proc, " ".join([command, *map(str, args), str(len(blob))]), blob)
            except (OSError, ValueError, EOFError):
                kind, said, data = None, {}, b""
            finally:
                timer.cancel()
            if kind == "ok":
                return said, data
            over = kind is None or said.get("over")
            if kind is None:
                said = {"message": f"it gave no answer for {wait:.0f} seconds" if late.is_set() else _ended(proc), "said": [], "pos": 0}
            before, self.pos = self.pos, said.get("pos", 0)
            if over:
                self._let_go()
                self.pos = 0
            why = _plain(said["message"], said.get("said") or [], command, self.paths)
            if self.pos < before:
                self._lost = f"{why} The text read so far is lost; it has to be read again from its start."
            raise LlamaError(why)


def _unfit(info: dict) -> str | None:
    """Why Periscope can't work with a model that llama.cpp does open."""
    if info["encoder"]:
        return (f"This model ({info['arch']}) reads with one network and writes with another, or only helps another model along. "
                "Periscope works with models that read and write with the same one.")
    if not info["writes"]:
        return (f"This model ({info['arch']}) doesn't write text: it turns a text into numbers, to compare or to judge it. "
                "Periscope works with models that write.")
    return None


def _parts(path) -> list[Path]:
    """The files of a model, first part first; LlamaError when that isn't a whole model on disk."""
    if isinstance(path, (list, tuple)):
        parts = [Path(p).expanduser() for p in path]
    else:
        parts, missing, n = split_parts(Path(path).expanduser())
        if missing:
            raise LlamaError(f"This model is split into {n} files, and {len(missing)} of them "
                             f"{'is' if len(missing) == 1 else 'are'} missing: {', '.join(missing[:4])}{'…' if len(missing) > 4 else ''}")
    for p in parts:
        if p.is_dir():
            raise LlamaError(f"That's a folder, not a model file: {p}")
        try:
            with open(p, "rb") as f:
                magic = f.read(4)
        except OSError as e:
            raise LlamaError(f"Periscope can't read {p}: {e.strerror or e}") from None
        if magic != b"GGUF":
            raise LlamaError(f"{p.name} is not a GGUF model file.")
    return [p.resolve() if p.is_symlink() and len(parts) == 1 else p.absolute() for p in parts]


def _talk(proc, head: str, blob: bytes):
    """One question and its answer: (ok|error, its JSON, its bytes). EOFError when the program is gone."""
    proc.stdin.write(head.encode() + b"\n")
    proc.stdin.write(blob)
    proc.stdin.flush()
    line = proc.stdout.readline().split()
    if len(line) != 3:
        raise EOFError
    n, m = int(line[1]), int(line[2])
    text, data = proc.stdout.read(n), proc.stdout.read(m)
    if len(text) != n or len(data) != m:
        raise EOFError
    return line[0].decode(), json.loads(text.decode("utf-8", "surrogateescape")), data


def _tokens(ids) -> tuple[list[int], bytes]:
    ids = ids.tolist() if hasattr(ids, "tolist") else list(ids)
    try:
        return ids, array.array("i", ids).tobytes()
    except (OverflowError, TypeError):
        raise LlamaError("These are no tokens of this model.") from None


def _cut(blob: bytes, n: int) -> list[bytes]:
    """n lengths (u32), then the texts they belong to."""
    sizes = array.array("I")
    sizes.frombytes(blob[:4 * n])
    ends = list(itertools.accumulate(sizes, initial=4 * n))
    return [blob[a:b] for a, b in zip(ends, ends[1:])]


def _ended(proc) -> str:
    try:
        code = proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        code = proc.wait()
    if code < 0:
        return f"it was stopped (signal {-code}{', perhaps because memory ran out' if code == -9 else ''})"
    return f"it ended without a word (code {code & 0xffffffff:#x})" if code else "it ended"


# llama.cpp's own words -> what they mean for the person who picked the file. The first that fits is used.
_MEANS = [
    (r"unknown model architecture: '(.*?)'", "Its architecture is “{0}”, which the llama.cpp in this version of Periscope doesn't know. A newer Periscope may."),
    (r"CLIP cannot be used", "This is the part of a model that sees pictures (an “mmproj” file), not the language model itself. Open the other file."),
    (r"tensor '(.*?)' data is not within the file bounds", "The file is cut short: it ends before the weights “{0}”. Download it again."),
    (r"(?:missing tensor|tensor) '(.*?)'(?: not found.*)?$", "The file has no weights called “{0}”, which this kind of model needs. It may be damaged, or made by another version of the converter."),
    (r"tensor '(.*?)' has wrong shape; expected\s*(.*?), got\s*(.*?)$", "Its weights “{0}” have the shape {2}, where this kind of model needs {1}. It may be damaged, or made by another version of the converter."),
    (r"wrong number of tensors; expected (\d+), got (\d+)", "It holds {0} sets of weights, and llama.cpp knows what to do with only {1} of them. It may need a newer Periscope."),
    (r"unknown pre-tokenizer type: '(.*?)'", "It cuts text into words in a way (“{0}”) that the llama.cpp in this version of Periscope doesn't know. A newer Periscope may."),
    (r"unknown tokenizer: '(.*?)'", "Its kind of vocabulary (“{0}”) is one that the llama.cpp in this version of Periscope doesn't know. A newer Periscope may."),
    (r"cannot find tokenizer", "It has no complete vocabulary, so it can't read text."),
    (r"key not found in model: (\S+)", "Its description lacks “{0}”, which this kind of model needs. It may be damaged, or made by another version of the converter."),
    (r"split|\d+ tensors expected but", "Its files don't belong together, or one of them is damaged. Download the model again."),
    (r"failed to load model from|failed to read|duplicated", "The file is damaged. Download it again."),
]


def _shape(said: str) -> str:
    """llama.cpp's "4096,   128,      1,      1" as "4096 × 128"."""
    n = re.findall(r"\d+", said)
    while len(n) > 1 and n[-1] == "1":
        n.pop()
    return " × ".join(n)


def _plain(message: str, said: list[str], command: str, paths) -> str:
    """A sentence for people, with llama.cpp's own words behind it."""
    heard = " ".join([message.strip(), *(s for s in said[-3:] if s.strip() not in message)])
    message = message.strip().rstrip(".")
    if command == "open":
        name = paths[0].name
        for pattern, words in _MEANS:
            m = re.search(pattern, message)
            if m:
                found = [_shape(x) if "wrong shape" in pattern and re.match(r"\s*\d", x) else x for x in m.groups()]
                return f"Periscope can't open {name}. {words.format(*found)} (llama.cpp: {heard})"
        return f"Periscope can't open {name}: {heard}"
    doing = {"step": "read this text", "skip": "read this text", "rewind": "go back in this text", "clear": "start a new text", "lora": "say where an adapter goes",
             "tokenize": "cut this text into tokens", "pieces": "spell these tokens", "vocab": "read this model's vocabulary"}
    return f"llama.cpp can't {doing.get(command, command)}: {heard}."


def why_not(path) -> str | None:
    """Why llama.cpp can't open this model and read text with it, in plain words; None when it can. Takes about as long
    as opening it (a second or two for a big vocabulary)."""
    try:
        with Llama(path, n_ctx=256) as m:
            if m.info["why_not"]:
                return m.info["why_not"]
            m.step([0])
    except LlamaError as e:
        return str(e)
    return None


# ------------------------------------------------------------------------------------------------------------ tokenizer

CONTROL, USER_DEFINED = 8, 16       # llama_token_attr

# Files without a chat template: the format of the family whose marks are in the vocabulary (first one that fits).
_FORMATS = [
    ("<|im_start|>", "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}"
                     "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"),
    ("<start_of_turn>", "{{ bos_token }}{% for m in messages %}{% if m.role == 'system' %}{{ raise_exception('no system') }}{% endif %}"
                        "<start_of_turn>{{ 'model' if m.role == 'assistant' else 'user' }}\n{{ m.content }}<end_of_turn>\n{% endfor %}"
                        "{% if add_generation_prompt %}<start_of_turn>model\n{% endif %}"),
    ("<|start_header_id|>", "{{ bos_token }}{% for m in messages %}<|start_header_id|>{{ m.role }}<|end_header_id|>\n\n{{ m.content }}<|eot_id|>"
                            "{% endfor %}{% if add_generation_prompt %}<|start_header_id|>assistant<|end_header_id|>\n\n{% endif %}"),
    ("[INST]", "{{ bos_token }}{% for m in messages %}{% if m.role == 'system' %}{{ raise_exception('no system') }}{% endif %}"
               "{% if m.role == 'user' %}[INST] {{ m.content }} [/INST]{% else %} {{ m.content }}{{ eos_token }}{% endif %}{% endfor %}"),
]
# A model that was never taught to chat: the question as it is, and the answer after an empty line.
_NO_FORMAT = "{% for m in messages %}{{ m.content }}\n\n{% endfor %}"


def _environment():
    """Jinja as transformers sets it up for chat templates, which come with the model file and so aren't trusted: they
    can't reach Python (sandboxed), and can't fill the memory with a multiplication or go round for ever over a range."""
    import jinja2
    from jinja2.ext import Extension, loopcontrols
    from jinja2.sandbox import ImmutableSandboxedEnvironment, SecurityError

    class Generation(Extension):            # {% generation %}…{% endgeneration %} marks what to train on: nothing here
        tags = {"generation"}

        def parse(self, parser):
            next(parser.stream)
            return parser.parse_statements(["name:endgeneration"], drop_needle=True)

    class Sandbox(ImmutableSandboxedEnvironment):
        intercepted_binops = frozenset(["*", "**"])

        def call_binop(self, context, operator, left, right):
            text = max((len(x) for x in (left, right) if isinstance(x, (str, list, tuple))), default=0)
            whole = [abs(x) for x in (left, right) if isinstance(x, int)]
            size = whole[0].bit_length() * whole[1] if operator == "**" and len(whole) == 2 else text * max(whole, default=0)
            if size > 1_000_000:
                raise SecurityError("that is too much for a chat template")
            return super().call_binop(context, operator, left, right)

    env = Sandbox(trim_blocks=True, lstrip_blocks=True, extensions=[Generation, loopcontrols])
    steps = [0]

    def limited(*args):
        r = range(*args)
        steps[0] += len(r)
        if steps[0] > 1_000_000:
            raise SecurityError("that is too much for a chat template")
        return r

    def refuse(message):
        raise jinja2.exceptions.TemplateError(message)

    def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)
    env.filters["tojson"] = tojson
    env.globals.update(raise_exception=refuse, strftime_now=lambda f: datetime.datetime.now().strftime(f), range=limited)
    env.periscope_steps = steps
    return env


# What templates call the least effort a model can put into thinking, the least first. "low" is for those that name none.
_NO_EFFORT = ("none", "no_think", "off", "disabled", "minimal", "low")
# A thinking block that is open at the end of a prompt, and what closes it.
_OPEN_THINKING = re.compile(r"(?:<(?P<tag>[\w:|]*think[\w:]*)>|(?P<start><\|?START_THINKING\|?>)|(?P<mark>\[THINK\]))\s*$", re.I)
# The marks of thoughts in vocabularies whose templates don't show them (`Chat.thinking`).
_THOUGHTS = (("<think>", "</think>", ""), ("[THINK]", "[/THINK]", ""), ("<|channel>thought", "<channel|>", ""),
             ("<|START_THINKING|>", "<|END_THINKING|>", "<|START_RESPONSE|>"), ("<|inner_prefix|>", "<|inner_suffix|>", ""))


class Chat:
    """How a model wants a conversation written: its file's own chat template. The same interface as tokenizer.ChatFormat,
    and `dialog` for several turns. `problem` says why the file's template isn't used, when it can't be.
    `end_of_turn`: what the template writes after an answer, up to the mark that ends it (usually only that mark).
    `thinking`: (what the template writes before a thought, what after it, and what follows until the answer begins), as
    ("<think>", "</think>", ""); None when it writes no thoughts."""

    def __init__(self, arch: str, tok: "Tokenizer", template: str | None):
        self.arch, self.tok = arch, tok
        self.default_system = None          # the Ollama Modelfile's SYSTEM, set by the engine
        self.problem = None
        self._env = _environment()
        self._compiled = self._tools = None
        for source in filter(None, (template, next((f for mark, f in _FORMATS if mark in tok.vocab), None), _NO_FORMAT)):
            wrong = self._try(source)
            if not wrong:
                break
            self.problem = f"This model's own chat template doesn't work ({wrong}), so its turns are written another way."
        self.template = source
        self.own = source == template
        self.end_of_turn = self._end_of_turn()
        self.thinking = self._thinking()

    def _try(self, source: str) -> str | None:
        """What is wrong with this template, if it can't write a question. (Some want a list of tools, even an empty one.)"""
        wrong = None
        for tools in (None, []):
            try:
                self._compiled, self._tools, self._effort = self._env.from_string(source), tools, self._least_effort(source)
                self._write([{"role": "user", "content": "Hi"}], True, False)
                return None
            except Exception as e:  # noqa: BLE001 - a template can fail in any way
                wrong = wrong or f"{e or type(e).__name__}"
        return wrong

    def render(self, user: str, system: str | None = None, think: bool = False) -> str:
        """One question, up to where the answer begins."""
        return self.dialog(system or self.default_system, [("user", user)], think)

    def dialog(self, system: str | None, turns: list[tuple[str, str]], think: bool = False, answer: bool = True) -> str:
        """A conversation of (role, text) turns; `answer`: up to where the model's next answer begins. With thinking off,
        a template that can't leave it out gets an empty thinking block. (Ends as strands.render_dialog does.)"""
        said = [{"role": role, "content": text} for role, text in turns]
        head = [{"role": "system", "content": system}] if system else []
        ways = [[*head, *said], [*head, *({**m, "reasoning_content": ""} if m["role"] == "assistant" else m for m in said)]]
        if head and said:                   # Gemma 2's and Mistral's know no system message
            ways.append([{**said[0], "content": f"{system}\n\n{said[0]['content']}"}, *said[1:]])
        first = None
        for messages in ways:
            try:
                text = self._write(messages, answer, think)
                break
            except Exception as e:  # noqa: BLE001
                first = first or e
        else:
            raise ValueError(f"This model's chat template can't write this conversation: {first}") from None
        bos = self.tok.bos_text
        if bos and not text.startswith(bos):
            text = bos + text
        if answer and not think:
            text += self._close_thinking(text)
        return text

    @staticmethod
    def _close_thinking(text: str) -> str:
        m = _OPEN_THINKING.search(text)
        if not m or (m["tag"] or "").startswith("/"):
            return ""
        end = f"</{m['tag']}>" if m["tag"] else m["start"].upper().replace("START", "END") if m["start"] else "[/THINK]"
        return f"\n{end}\n\n" if text.endswith("\n") else end

    @staticmethod
    def _least_effort(template: str) -> str | None:
        """What to pass as reasoning_effort when thinking is off, for templates that have no plain switch for it."""
        if "reasoning_effort" not in template or "enable_thinking" in template or \
                re.search(r"(?<![\w.])thinking\b(?=\s*(?:%|is|and|or|==|\)))", template):
            return None
        return next((e for e in _NO_EFFORT if re.search(rf"[\"']{e}[\"']", template)), "low")

    def _write(self, messages, answer: bool, think: bool) -> str:
        """The template with the switches models use for thinking: enable_thinking (Qwen, GLM, …), thinking (DeepSeek,
        Granite, …), and for those with only a reasoning effort its lowest, when it is off."""
        more = {"enable_thinking": think, "thinking": think}
        if not think and self._effort:
            more["reasoning_effort"] = self._effort
        self._env.periscope_steps[0] = 0
        return self._compiled.render(messages=messages, tools=self._tools, documents=None, add_generation_prompt=answer,
                                     bos_token=self.tok.bos_token, eos_token=self.tok.eos_token, **more)

    def _end_of_turn(self) -> str:
        """What the template writes after an answer, up to the first token llama.cpp stops at; without one, the first mark
        (GLM's turns have no end of their own: there it is the opening of the next). Empty when it writes none."""
        said, stops, first = "qzxAnswerqzx", {self.tok.tokens[i] for i in self.tok.stop_ids}, None
        for more in ([], [("user", "And?")]):
            try:
                text = self.dialog(None, [("user", "Hi"), ("assistant", said), *more], answer=False)
            except Exception:  # noqa: BLE001
                continue
            after = text.rpartition(said)[2]
            marks = sorted((after.find(m), -len(m), m) for m in self.tok.marks if m in after)
            for at, _, mark in marks:
                if mark in stops and at < 200 and (at == 0 or marks[0][0] == 0) and "And?" not in after[:at]:
                    return after[:at] + mark
            if marks and not first and not after[:marks[0][0]].strip():
                first = marks[0][2]
        return first or (self.tok.eos_token if self.tok.eos in self.tok.special else "")

    def _thinking(self) -> tuple[str, str, str] | None:
        said, thought, ask = "qzxAnswerqzx", "qzxThoughtqzx", {"role": "user", "content": "Hi"}
        try:
            asked = self._write([ask], True, True)
            text = self._write([ask, {"role": "assistant", "content": said, **dict.fromkeys(("reasoning_content", "reasoning", "thinking"),
                                                                                            thought)}], False, True)
        except Exception:  # noqa: BLE001
            asked = text = ""
        before, _, rest = text.partition(thought)
        after, found, _ = rest.partition(said)
        if not found:                       # (a template may leave out what was thought, and open the next thought all the same)
            m = _OPEN_THINKING.search(asked)
            if m and not (m["tag"] or "").startswith("/"):
                return m[0].strip(), self._close_thinking(asked).strip(), ""
            return next((x for x in _THOUGHTS if all(mark in self.tok.vocab for mark in (x[0].removesuffix("thought"), x[1]))), None)
        same = next((i for i, (a, b) in enumerate(zip(before, asked)) if a != b), min(len(before), len(asked)))
        m = _OPEN_THINKING.search(before)
        opens = m[0].strip() if m else before[same:].strip()
        some = [(i, i + len(x)) for x in self.tok.marks if (i := after.find(x)) >= 0] or \
            [m.span() for m in re.finditer(r"<[^<>\s]+>|\[[^\[\]\s]+\]", after)]
        end = min(some, key=lambda x: (x[0], -x[1]), default=(0, len(after)))[1]
        return (opens, after[:end].strip(), after[end:].strip()) if opens and after[:end].strip() else None


class Tokenizer:
    """A model's vocabulary, with the interface of periscope/tokenizer.py's tokenizers: llama.cpp cuts text into tokens
    exactly as it does itself. `source`: an open Llama, a path, or a GGUFFile/GGUFSet."""

    def __init__(self, source):
        own = None if isinstance(source, Llama) else Llama([str(p) for p in source.paths] if hasattr(source, "paths") else source, mode="words")
        self.llama = own or source
        v = self.llama.vocab()
        if not v["n"]:
            self.llama.close() if own else None
            raise LlamaError("This model's file has no vocabulary, so it can't read text.")
        arch = self.llama.info["arch"]
        self.type, self.pre = v["type"], v["pre"]
        self.tokens: list[str] = v["tokens"]
        self.vocab: dict[str, int] = {t: i for i, t in enumerate(self.tokens)}
        self.vocab_size = v["n"]
        self._pieces = self.llama.pieces(range(v["n"]))
        looks = re.compile(r"^(<.+>|\[.+\])$", re.S)
        self.special: set[int] = {i for i, a in enumerate(v["attrs"]) if self.tokens[i] and
                                  (a & CONTROL or a & USER_DEFINED and looks.match(self.tokens[i]))}
        self.marks = {self.tokens[i] for i in self.special}
        self.bos_id = v["bos"] if v["bos"] >= 0 else None
        self.eos = v["eos"]
        self.bos_token = self.tokens[self.bos_id] if self.bos_id is not None else ""
        self.eos_token = self.tokens[self.eos] if self.eos >= 0 else ""
        # Text to put in front of a raw document so the model sees the start-of-sequence token it was trained with.
        self.bos_text = self.bos_token if v["add_bos"] else ""
        self.stop_ids: set[int] = set(v["end"])
        if arch.startswith(("glm", "chatglm")):   # GLM has no end-of-turn token: its turn ends where it opens another one
            self.stop_ids |= {self.vocab[s] for s in ("<|user|>", "<|observation|>", "<|assistant|>", "<|system|>") if s in self.vocab}
        self.chat = Chat(arch, self, v.get("template"))
        end = self.vocab.get(self.chat.end_of_turn)      # (when that is one token, llama.cpp may not know it as an end)
        if end is not None:
            self.stop_ids.add(end)

    def chat_prompt(self, user: str, system: str | None = None, think: bool = False) -> str:
        return self.chat.render(user, system, think)

    def doc(self, text: str) -> list[int]:
        """Encode a raw document, with the start-of-sequence token if this model expects one."""
        return self.encode(self.bos_text + text)

    def encode(self, text: str) -> list[int]:
        return self.llama.tokenize(text) if text else []

    def decode(self, ids) -> str:
        return b"".join([self._pieces[i] for i in ids]).decode("utf-8", errors="replace")

    def piece(self, i: int) -> str:
        return self.tokens[i] if i in self.special else self._pieces[i].decode("utf-8", errors="replace")
